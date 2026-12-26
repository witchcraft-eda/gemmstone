//! Strict zero-heap-allocation verification under a counting `GlobalAlloc` across:
//! - Warm `*_into` buffer-reusing factorizations/decompositions (for both same-size and smaller-size
//!   matrices, and back to the larger size) across ALL 8 dense decompositions (`Lu`, `Cholesky`,
//!   `Qr`, `ColPivQr`, `Svd`, `GeneralizedSchur`, `Schur`, `HermitianEigen`), plus
//!   `Equilibration`, `MixedLu`, and `Mat` resize helpers;
//! - In-place solves (`Lu`, `Cholesky`, `Qr::solve_least_squares_into`, `ColPivQr`, `Svd`, `MixedLu`),
//!   iterative refinement, Hager–Higham `rcond_1`, and non-allocating eigenvalue iterators/writers.
use gemmstone_dense::{
    Cholesky, Col, ColPivQr, Complex, ConjTrans, Equilibration, Executor, GeneralizedSchur,
    HermitianEigen, LogmWorkspace, Lu, Mat, MemBuffer, MemStack, MixedLu, MixedLuOptions, Qr,
    Schur, Side, SqrtmWorkspace, Svd, SvdJob, VectorView, VectorViewMut, logm_scratch_req,
    matrix_norm_1, solve_col_piv_qr_least_squares_raw, solve_least_squares_raw,
    solve_with_cholesky_in_place, solve_with_factors_in_place, sqrtm_scratch_req,
};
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

fn real_spd(n: usize) -> Mat<f64> {
    let raw = Mat::from_fn(n, n, |r, c| {
        if r == c {
            (n as f64) * 2.0 + 4.0
        } else {
            (((r * 13 + c * 7) % 19) as f64 - 9.0) * 0.05
        }
    });
    Mat::from_fn(n, n, |r, c| 0.5 * (raw[(r, c)] + raw[(c, r)]))
}

fn complex_hpd(n: usize) -> Mat<Complex<f64>> {
    Mat::from_fn(n, n, |r, c| {
        if r == c {
            Complex::from_cartesian((n as f64) * 2.0 + 4.0, 0.0)
        } else if r > c {
            Complex::from_cartesian(
                (((r * 7 + c * 5) % 11) as f64 - 5.0) * 0.02,
                (((r * 3 + c * 11) % 7) as f64 - 3.0) * 0.02,
            )
        } else {
            Complex::from_cartesian(
                (((c * 7 + r * 5) % 11) as f64 - 5.0) * 0.02,
                -(((c * 3 + r * 11) % 7) as f64 - 3.0) * 0.02,
            )
        }
    })
}

#[test]
fn factor_in_place_and_solve_in_place_zero_heap_allocations() {
    let _guard = TrackGuard::lock();
    let n = 96; // > block size 64 so blocked LU/Cholesky/QR + SME2 GEMM paths are exercised.
    let a = real_spd(n);
    let a_c = complex_hpd(n);

    let req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
        .or(Lu::<f64>::solve_scratch_req_for(n, 2, Executor::Seq))
        .or(Lu::<f64>::refine_scratch_req(n, Executor::Seq))
        .or(Lu::<f64>::rcond_scratch_req(n, Executor::Seq))
        .or(Cholesky::<f64>::factor_scratch_req(n, Executor::Seq))
        .or(Cholesky::<f64>::solve_scratch_req_for(n, 2, Executor::Seq))
        .or(Cholesky::<f64>::rcond_scratch_req(n, Executor::Seq))
        .or(Qr::<f64>::factor_scratch_req(n, n, Executor::Seq))
        .or(Qr::<f64>::solve_scratch_req(n, n, 2, Executor::Seq))
        .or(ColPivQr::<f64>::factor_scratch_req(n, n, Executor::Seq))
        .or(ColPivQr::<f64>::solve_scratch_req(n, n, 2, Executor::Seq))
        .or(Lu::<Complex<f64>>::factor_scratch_req(n, Executor::Seq))
        .or(Lu::<Complex<f64>>::solve_scratch_req_for(
            n,
            2,
            Executor::Seq,
        ))
        .or(Lu::<Complex<f64>>::rcond_scratch_req(n, Executor::Seq))
        .or(Cholesky::<Complex<f64>>::factor_scratch_req(
            n,
            Executor::Seq,
        ))
        .or(Cholesky::<Complex<f64>>::solve_scratch_req_for(
            n,
            2,
            Executor::Seq,
        ))
        .or(Cholesky::<Complex<f64>>::rcond_scratch_req(
            n,
            Executor::Seq,
        ))
        .or(ColPivQr::<Complex<f64>>::factor_scratch_req(
            n,
            n,
            Executor::Seq,
        ))
        .or(ColPivQr::<Complex<f64>>::solve_scratch_req(
            n,
            n,
            2,
            Executor::Seq,
        ))
        .or(Svd::<f64>::compute_scratch_req(
            n,
            n,
            SvdJob::Thin,
            Executor::Seq,
        ))
        .or(Svd::<f64>::solve_scratch_req(n, n, 2, Executor::Seq))
        .or(MixedLu::<f64>::scratch_req(n, Executor::Seq));
    let mut buf = MemBuffer::new(req);

    let mut lu_ws = gemmstone_dense::LuWorkspace::new();
    lu_ws
        .factor_with(
            a.view(),
            gemmstone_dense::LuOptions::default(),
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    let mlu_owned = MixedLu::factor(a.view(), 4, Executor::Seq, MemStack::new(&mut buf)).unwrap();
    let chol_owned = Cholesky::factor(
        a.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let qr_owned = Qr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
    let mut cpqr_ws = gemmstone_dense::ColPivQrWorkspace::new();
    cpqr_ws
        .factor(a.view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap();
    let svd_owned = Svd::compute(
        a.view(),
        SvdJob::Thin,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let a_norm = matrix_norm_1(a.view()).unwrap();
    let ac_norm = matrix_norm_1(a_c.view()).unwrap();
    let lu_c_owned = Lu::factor_with_scratch(
        a_c.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut work_lu = a.clone();
    let mut work_chol = a.clone();
    let mut work_qr = a.clone();
    let mut work_cpqr = a.clone();
    let mut work_c = a_c.clone();
    let mut perm = vec![0usize; n];
    let mut perm_c = vec![0usize; n];
    let mut col_perm = vec![0usize; n];
    let mut tau = vec![0.0_f64; n];
    let b_orig = Mat::from_fn(n, 2, |r, c| (r + c + 1) as f64);
    let b_vec: Vec<f64> = (0..n).map(|r| (r + 1) as f64).collect();
    let mut rhs = b_orig.clone();
    let mut sol_cpqr = Mat::<f64>::zeros(n, 2);
    let mut sol_vec = b_vec.clone();
    let mut rhs_c = Mat::from_fn(n, 2, |r, c| {
        Complex::from_cartesian((r + c + 1) as f64, -1.0)
    });

    // Warm up SME feature detection once before enabling allocation tracking.
    Lu::factor_in_place(
        work_lu.view_mut(),
        &mut perm,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let matrix = Mat::from_row_major_vec(2, 2, vec![3.1, 0.25, 0.25, 3.1]).unwrap();
    let opts = MixedLuOptions {
        max_ir_steps: 0,
        ..Default::default()
    };
    let mut factor_mem = MemBuffer::new(MixedLu::<f64>::scratch_req(2, Executor::Seq));
    let mixed = MixedLu::factor(
        matrix.view(),
        2,
        Executor::Seq,
        MemStack::new(&mut factor_mem),
    )
    .unwrap();
    let mut solve_mem = MemBuffer::new(MixedLu::<f64>::solve_scratch_req(2, opts, Executor::Seq));

    assert_zero_allocations("in_place_factor_and_solve_suite", || {
        for config in [opts, MixedLuOptions::default()] {
            let mut x = [0.0; 2];
            let report = mixed
                .solve_with_original(
                    matrix.view(),
                    VectorView::from_slice(&[1., 2.]),
                    VectorViewMut::from_slice(&mut x),
                    config,
                    Executor::Seq,
                    MemStack::new(&mut solve_mem),
                )
                .unwrap();
            assert!(report.backward_error < 1e-13);
            if config.max_ir_steps == 0 {
                assert!(report.fgmres_iterations > 0);
            }
        }
        for _ in 0..3 {
            let lu = lu_ws
                .factor_with(
                    a.view(),
                    gemmstone_dense::LuOptions::default(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            rhs.view_mut().copy_from(b_orig.view()).unwrap();
            lu.solve_in_place(
                rhs.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            sol_vec.copy_from_slice(&b_vec);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut sol_vec),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            let _ = lu
                .refine_in_place(
                    a.view(),
                    VectorView::from_slice(&b_vec),
                    VectorViewMut::from_slice(&mut sol_vec),
                    2,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

            work_lu.view_mut().copy_from(a.view()).unwrap();
            Lu::factor_in_place(
                work_lu.view_mut(),
                &mut perm,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            rhs.view_mut().copy_from(b_orig.view()).unwrap();
            solve_with_factors_in_place(
                work_lu.view(),
                &perm,
                None,
                rhs.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

            work_chol.view_mut().copy_from(a.view()).unwrap();
            Cholesky::factor_in_place(
                work_chol.view_mut(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            rhs.view_mut().copy_from(b_orig.view()).unwrap();
            solve_with_cholesky_in_place(
                work_chol.view(),
                Side::Lower,
                rhs.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

            work_qr.view_mut().copy_from(a.view()).unwrap();
            Qr::factor_in_place(
                work_qr.view_mut(),
                &mut tau,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            rhs.view_mut().copy_from(b_orig.view()).unwrap();
            solve_least_squares_raw(
                work_qr.view(),
                &tau,
                rhs.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            qr_owned
                .solve_least_squares_into(
                    b_orig.view(),
                    sol_cpqr.view_mut(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

            work_c.view_mut().copy_from(a_c.view()).unwrap();
            Lu::factor_in_place(
                work_c.view_mut(),
                &mut perm_c,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            solve_with_factors_in_place(
                work_c.view(),
                &perm_c,
                None,
                rhs_c.view_mut(),
                ConjTrans::ConjTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            work_c.view_mut().copy_from(a_c.view()).unwrap();
            Cholesky::factor_in_place(
                work_c.view_mut(),
                Side::Upper,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            solve_with_cholesky_in_place(
                work_c.view(),
                Side::Upper,
                rhs_c.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

            let rc_lu = lu
                .estimate_rcond_1(a_norm, Executor::Seq, MemStack::new(&mut buf))
                .unwrap();
            let rc_chol = chol_owned
                .estimate_rcond_1(a_norm, Executor::Seq, MemStack::new(&mut buf))
                .unwrap();
            let rc_c = lu_c_owned
                .estimate_rcond_1(ac_norm, Executor::Seq, MemStack::new(&mut buf))
                .unwrap();
            assert!(rc_lu > 0.0 && rc_chol > 0.0 && rc_c > 0.0);

            let cpqr_owned = cpqr_ws
                .factor(a.view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
            cpqr_owned
                .solve_least_squares_into(
                    b_orig.view(),
                    sol_cpqr.view_mut(),
                    None,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            work_cpqr.view_mut().copy_from(a.view()).unwrap();
            ColPivQr::factor_in_place(
                work_cpqr.view_mut(),
                &mut tau,
                &mut col_perm,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            solve_col_piv_qr_least_squares_raw(
                work_cpqr.view(),
                &tau,
                &col_perm,
                b_orig.view(),
                sol_cpqr.view_mut(),
                None,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();

            svd_owned
                .solve_min_norm_into(
                    b_orig.view(),
                    sol_cpqr.view_mut(),
                    None,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

            let rep_ir = mlu_owned
                .solve_with_original(
                    a.view(),
                    VectorView::from_slice(&b_vec),
                    VectorViewMut::from_slice(&mut sol_vec),
                    MixedLuOptions {
                        force_mixed: true,
                        ..MixedLuOptions::default()
                    },
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            assert!(rep_ir.converged);

            let rep_fgmres = mlu_owned
                .solve_with_original(
                    a.view(),
                    VectorView::from_slice(&b_vec),
                    VectorViewMut::from_slice(&mut sol_vec),
                    MixedLuOptions {
                        max_ir_steps: 0,
                        max_fgmres_steps: 4,
                        force_mixed: true,
                        ..MixedLuOptions::default()
                    },
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            assert!(rep_fgmres.converged);
        }
    });

    assert!(sol_vec[0].is_finite());
    assert!(rhs_c[(0, 0)].is_finite());
}

#[test]
fn warm_into_reuse_zero_heap_allocations_across_all_eight_decompositions() {
    let _guard = TrackGuard::lock();
    // Dimensions exercising both blocked (> 64) and unblocked (< 64) as well as smaller sub-sizes.
    let n_big = 72usize;
    let n_small = 29usize;
    let m_rect_big = 90usize;
    let m_rect_small = 41usize;
    let n_eig_big = 22usize;
    let n_eig_small = 11usize;
    let n_qz_big = 14usize;
    let n_qz_small = 7usize;

    let a_big = real_spd(n_big);
    let a_small = real_spd(n_small);
    let rect_tall_big = Mat::from_fn(m_rect_big, n_big, |r, c| {
        if r == c {
            10.0
        } else {
            (((r * 17 + c * 5) % 23) as f64 - 11.0) * 0.05
        }
    });
    let rect_tall_small = Mat::from_fn(m_rect_small, n_small, |r, c| {
        if r == c {
            8.0
        } else {
            (((r * 13 + c * 11) % 19) as f64 - 9.0) * 0.05
        }
    });
    let rect_wide_big = Mat::from_fn(n_big, m_rect_big, |r, c| rect_tall_big[(c, r)]);
    let rect_wide_small = Mat::from_fn(n_small, m_rect_small, |r, c| rect_tall_small[(c, r)]);

    let rhs_tall_big = Mat::from_fn(m_rect_big, 2, |r, c| (r + c + 1) as f64);
    let rhs_tall_small = Mat::from_fn(m_rect_small, 2, |r, c| (r + 2 * c + 1) as f64);
    let mut sol_big = Mat::<f64>::zeros(n_big, 2);
    let mut sol_small = Mat::<f64>::zeros(n_small, 2);

    let svd_tall_big = Mat::from_fn(n_eig_big, 16, |r, c| {
        Complex::from_cartesian(
            ((r * 7 + c * 11) % 17) as f64 - 8.0,
            ((r * 5 + c * 3) % 13) as f64 - 6.0,
        )
    });
    let svd_wide_big = Mat::from_fn(16, n_eig_big, |r, c| svd_tall_big[(c, r)].conj());
    let svd_small = Mat::from_fn(n_eig_small, 7, |r, c| {
        Complex::from_cartesian((r + c + 1) as f64, (r as f64) - (c as f64))
    });

    let schur_big = Mat::from_fn(n_eig_big, n_eig_big, |r, c| {
        if r + 1 == c {
            2.0
        } else if r == c + 1 {
            -1.5
        } else {
            (((r * 19 + c * 7) % 29) as f64 - 14.0) * 0.08
        }
    });
    let schur_small = Mat::from_fn(n_eig_small, n_eig_small, |r, c| schur_big[(r, c)]);

    let qz_a_big = complex_hpd(n_qz_big);
    let qz_b_big = Mat::from_fn(n_qz_big, n_qz_big, |r, c| {
        if r == c {
            Complex::from_cartesian(2.0, 0.2)
        } else {
            Complex::from_cartesian(
                (((r * 5 + c * 9) % 13) as f64 - 6.0) * 0.04,
                (((r * 11 + c * 3) % 11) as f64 - 5.0) * 0.04,
            )
        }
    });
    let qz_a_small = complex_hpd(n_qz_small);
    let qz_b_small = Mat::from_fn(n_qz_small, n_qz_small, |r, c| qz_b_big[(r, c)]);

    let herm_r_big = real_spd(n_eig_big);
    let herm_r_small = real_spd(n_eig_small);
    let herm_c_big = complex_hpd(n_eig_big);
    let herm_c_small = complex_hpd(n_eig_small);

    let req = Lu::<f64>::factor_scratch_req(n_big, Executor::Seq)
        .or(Cholesky::<f64>::factor_scratch_req(n_big, Executor::Seq))
        .or(Qr::<f64>::factor_scratch_req(
            m_rect_big,
            n_big,
            Executor::Seq,
        ))
        .or(Qr::<f64>::solve_scratch_req(
            m_rect_big,
            n_big,
            2,
            Executor::Seq,
        ))
        .or(ColPivQr::<f64>::factor_scratch_req(
            m_rect_big,
            m_rect_big,
            Executor::Seq,
        ))
        .or(Svd::<Complex<f64>>::compute_scratch_req(
            n_eig_big,
            n_eig_big,
            SvdJob::Full,
            Executor::Seq,
        ))
        .or(GeneralizedSchur::<Complex<f64>>::compute_scratch_req(
            n_qz_big,
            Executor::Seq,
        ))
        .or(Schur::<f64>::compute_scratch_req(n_eig_big, Executor::Seq))
        .or(HermitianEigen::<f64>::compute_scratch_req(
            n_eig_big,
            Executor::Seq,
        ))
        .or(HermitianEigen::<Complex<f64>>::compute_scratch_req(
            n_eig_big,
            Executor::Seq,
        ))
        .or(MixedLu::<f64>::scratch_req(n_big, Executor::Seq));
    let mut buf = MemBuffer::new(req);

    // Construct empty workspaces (must themselves allocate 0 bytes on the heap).
    let (
        mut mat_ws,
        mut eq_ws,
        mut lu_ws,
        mut chol_ws,
        mut qr_ws,
        mut cpqr_ws,
        mut svd_ws,
        mut qz_ws,
        mut schur_ws,
        mut herm_r_ws,
        mut herm_c_ws,
        mut mixed_ws,
    ) = assert_zero_allocations("empty_constructors", || {
        (
            Mat::<f64>::empty(),
            Equilibration::<f64>::empty(),
            gemmstone_dense::LuWorkspace::<f64>::new(),
            gemmstone_dense::CholeskyWorkspace::<f64>::new(),
            gemmstone_dense::QrWorkspace::<f64>::new(),
            gemmstone_dense::ColPivQrWorkspace::<f64>::new(),
            gemmstone_dense::SvdWorkspace::<Complex<f64>>::new(),
            gemmstone_dense::GeneralizedSchurWorkspace::<Complex<f64>>::new(),
            gemmstone_dense::SchurWorkspace::<f64>::new(),
            gemmstone_dense::HermitianEigenWorkspace::<f64>::new(),
            gemmstone_dense::HermitianEigenWorkspace::<Complex<f64>>::new(),
            gemmstone_dense::MixedLuWorkspace::<f64>::new(),
        )
    });

    // Cold warmup at maximum dimensions so internal buffers reach peak capacity.
    mat_ws.resize_and_copy_from(rect_tall_big.view());
    eq_ws.compute_into(a_big.view()).unwrap();
    lu_ws
        .factor_with(
            a_big.view(),
            gemmstone_dense::LuOptions::default(),
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    chol_ws
        .factor(
            a_big.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    qr_ws
        .factor(
            rect_tall_big.view(),
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    cpqr_ws
        .factor(
            rect_wide_big.view(),
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    svd_ws
        .compute(
            svd_tall_big.view(),
            SvdJob::Full,
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    svd_ws
        .compute(
            svd_wide_big.view(),
            SvdJob::Full,
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    qz_ws
        .compute(
            qz_a_big.view(),
            qz_b_big.view(),
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    schur_ws
        .compute(schur_big.view(), (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap();
    herm_r_ws
        .compute(
            herm_r_big.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    herm_c_ws
        .compute(
            herm_c_big.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut buf)),
        )
        .unwrap();
    mixed_ws
        .factor(a_big.view(), 5, (Executor::Seq, MemStack::new(&mut buf)))
        .unwrap();

    let mut schur_eigs_out = [Complex::from_cartesian(0.0_f64, 0.0); 32];
    let mut qz_eigs_out = [Complex::from_cartesian(0.0_f64, 0.0); 32];

    // Strict 0-allocation verification across same-size, smaller-size, and back-to-larger-size!
    assert_zero_allocations(
        "warm_into_all_8_decompositions_same_and_smaller_sizes",
        || {
            // Mat + Equilibration
            mat_ws.resize_zeros(n_small, n_small);
            mat_ws.resize_identity(n_big);
            mat_ws.resize_and_copy_from(a_small.view());
            eq_ws.compute_and_apply_reuse(mat_ws.view_mut()).unwrap();
            mat_ws.resize_and_copy_from(a_big.view());
            eq_ws.compute_and_apply_reuse(mat_ws.view_mut()).unwrap();
            eq_ws.compute_into(a_small.view()).unwrap();
            eq_ws.compute_into(a_big.view()).unwrap();

            // 1. Lu (toggling equilibrate + smaller + larger + pivot_tol)
            lu_ws
                .factor_with(
                    a_small.view(),
                    gemmstone_dense::LuOptions::default().equilibrate(false),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            lu_ws
                .factor_with(
                    a_small.view(),
                    gemmstone_dense::LuOptions::default(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            lu_ws
                .factor_with(
                    a_big.view(),
                    gemmstone_dense::LuOptions::default().pivot_tolerance(0.0),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();

            // 2. Cholesky (Lower & Upper, smaller & larger)
            chol_ws
                .factor(
                    a_small.view(),
                    Side::Upper,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            chol_ws
                .factor(
                    a_big.view(),
                    Side::Lower,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();

            // 3. Qr + solve_least_squares_into (smaller & larger)
            qr_ws
                .factor(
                    rect_tall_small.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap()
                .solve_least_squares_into(
                    rhs_tall_small.view(),
                    sol_small.view_mut(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
            qr_ws
                .factor(
                    rect_tall_big.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap()
                .solve_least_squares_into(
                    rhs_tall_big.view(),
                    sol_big.view_mut(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

            // 4. ColPivQr (tall & wide, smaller & larger)
            cpqr_ws
                .factor(
                    rect_tall_small.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            cpqr_ws
                .factor(
                    rect_wide_small.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            cpqr_ws
                .factor(
                    rect_tall_big.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();

            // 5. Svd (ValuesOnly, Thin, Full, tall, wide, smaller, and back to Full larger)
            svd_ws
                .compute_values(svd_small.view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
            svd_ws
                .compute(
                    svd_small.view(),
                    SvdJob::Thin,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            svd_ws
                .compute(
                    svd_wide_big.view(),
                    SvdJob::Thin,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            let factor = svd_ws
                .compute(
                    svd_tall_big.view(),
                    SvdJob::Full,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            assert_eq!(factor.singular_values().len(), 16);

            // 6. GeneralizedSchur + non-allocating finite_eigenvalues_iter / write_finite_eigenvalues
            let factor = qz_ws
                .compute(
                    qz_a_small.view(),
                    qz_b_small.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            let n_fin_s = factor.write_finite_eigenvalues(1e-12, &mut qz_eigs_out);
            assert_eq!(n_fin_s, n_qz_small);
            let factor = qz_ws
                .compute(
                    qz_a_big.view(),
                    qz_b_big.view(),
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            let n_fin_b = factor.finite_eigenvalues_iter(1e-12).count();
            assert_eq!(n_fin_b, n_qz_big);

            // 7. Schur + non-allocating eigenvalues_iter / write_eigenvalues
            let factor = schur_ws
                .compute(schur_small.view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
            let n_sch_s = factor.write_eigenvalues(&mut schur_eigs_out);
            assert_eq!(n_sch_s, n_eig_small);
            let factor = schur_ws
                .compute(schur_big.view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
            assert_eq!(factor.eigenvalues_iter().count(), n_eig_big);

            // 8. HermitianEigen (real & complex, Lower & Upper, smaller & larger)
            herm_r_ws
                .compute(
                    herm_r_small.view(),
                    Side::Upper,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            herm_r_ws
                .compute(
                    herm_r_big.view(),
                    Side::Lower,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            herm_c_ws
                .compute(
                    herm_c_small.view(),
                    Side::Upper,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            let factor = herm_c_ws
                .compute(
                    herm_c_big.view(),
                    Side::Lower,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
            assert_eq!(factor.eigenvalues().len(), n_eig_big);

            // Bonus: MixedLu::factor_into smaller & larger
            mixed_ws
                .factor(a_small.view(), 5, (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
            mixed_ws
                .factor(a_big.view(), 5, (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
        },
    );

    // Also verify 0 heap allocations on warm `n >= 64` Level-3 blocked paths across
    // `HermitianEigen`, `Svd`, `Schur<f64>`, `Schur<Complex<f64>>`, and `ColPivQr`!
    let n_blk = 68usize;
    let a_blk_r = real_spd(n_blk);
    let a_blk_c = complex_hpd(n_blk);
    let schur_blk_c = Mat::from_fn(n_blk, n_blk, |r, c| {
        if r + 1 == c {
            Complex::from_cartesian(1.8, -0.4)
        } else if r == c + 1 {
            Complex::from_cartesian(-1.1, 0.3)
        } else {
            Complex::from_cartesian(
                (((r * 13 + c * 7) % 23) as f64 - 11.0) * 0.04,
                (((r * 5 + c * 17) % 19) as f64 - 9.0) * 0.03,
            )
        }
    });
    let blk_req = HermitianEigen::<Complex<f64>>::compute_scratch_req(n_blk, Executor::Seq)
        .or(HermitianEigen::<f64>::compute_scratch_req(
            n_blk,
            Executor::Seq,
        ))
        .or(Svd::<f64>::compute_scratch_req(
            n_blk,
            n_blk,
            SvdJob::Full,
            Executor::Seq,
        ))
        .or(Schur::<f64>::compute_scratch_req(n_blk, Executor::Seq))
        .or(Schur::<Complex<f64>>::compute_scratch_req(
            n_blk,
            Executor::Seq,
        ))
        .or(ColPivQr::<Complex<f64>>::factor_scratch_req(
            n_blk,
            n_blk,
            Executor::Seq,
        ));
    let mut blk_buf = MemBuffer::new(blk_req);

    let (mut he_blk_r, mut he_blk_c, mut svd_blk, mut sch_blk_r, mut sch_blk_c, mut cp_blk_c) =
        assert_zero_allocations("blocked_empty_constructors", || {
            (
                gemmstone_dense::HermitianEigenWorkspace::<f64>::new(),
                gemmstone_dense::HermitianEigenWorkspace::<Complex<f64>>::new(),
                gemmstone_dense::SvdWorkspace::<f64>::new(),
                gemmstone_dense::SchurWorkspace::<f64>::new(),
                gemmstone_dense::SchurWorkspace::<Complex<f64>>::new(),
                gemmstone_dense::ColPivQrWorkspace::<Complex<f64>>::new(),
            )
        });

    he_blk_r
        .compute(
            a_blk_r.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut blk_buf)),
        )
        .unwrap();
    he_blk_c
        .compute(
            a_blk_c.view(),
            Side::Lower,
            (Executor::Seq, MemStack::new(&mut blk_buf)),
        )
        .unwrap();
    svd_blk
        .compute(
            a_blk_r.view(),
            SvdJob::Full,
            (Executor::Seq, MemStack::new(&mut blk_buf)),
        )
        .unwrap();
    sch_blk_r
        .compute(a_blk_r.view(), (Executor::Seq, MemStack::new(&mut blk_buf)))
        .unwrap();
    sch_blk_c
        .compute(
            schur_blk_c.view(),
            (Executor::Seq, MemStack::new(&mut blk_buf)),
        )
        .unwrap();
    cp_blk_c
        .factor(
            schur_blk_c.view(),
            (Executor::Seq, MemStack::new(&mut blk_buf)),
        )
        .unwrap();

    let mut blk_eigs_out = [Complex::from_cartesian(0.0_f64, 0.0); 68];
    assert_zero_allocations("warm_blocked_gemm_panel_decompositions", || {
        he_blk_r
            .compute(
                a_blk_r.view(),
                Side::Upper,
                (Executor::Seq, MemStack::new(&mut blk_buf)),
            )
            .unwrap();
        he_blk_c
            .compute(
                a_blk_c.view(),
                Side::Upper,
                (Executor::Seq, MemStack::new(&mut blk_buf)),
            )
            .unwrap();
        svd_blk
            .compute(
                a_blk_r.view(),
                SvdJob::Thin,
                (Executor::Seq, MemStack::new(&mut blk_buf)),
            )
            .unwrap();
        svd_blk
            .compute(
                a_blk_r.view(),
                SvdJob::Full,
                (Executor::Seq, MemStack::new(&mut blk_buf)),
            )
            .unwrap();
        let sch_blk_r = sch_blk_r
            .compute(a_blk_r.view(), (Executor::Seq, MemStack::new(&mut blk_buf)))
            .unwrap();
        assert_eq!(sch_blk_r.write_eigenvalues(&mut blk_eigs_out), n_blk);
        let sch_blk_c = sch_blk_c
            .compute(
                schur_blk_c.view(),
                (Executor::Seq, MemStack::new(&mut blk_buf)),
            )
            .unwrap();
        assert_eq!(sch_blk_c.write_eigenvalues(&mut blk_eigs_out), n_blk);
        let cp_blk_c = cp_blk_c
            .factor(
                schur_blk_c.view(),
                (Executor::Seq, MemStack::new(&mut blk_buf)),
            )
            .unwrap();
        assert_eq!(cp_blk_c.rank(), n_blk);
    });

    // Verify 0 heap allocations on warm `Col` buffer reuse and scalar reductions
    // (`dot`, `norm2`, `trace`, `norm_frobenius`, `determinant`, `log_determinant`).
    let mut col_ws = assert_zero_allocations("col_empty_constructor", Col::<f64>::empty);
    let col_ref = Col::from_fn(n_big, |i| (i + 1) as f64);
    col_ws.resize_and_copy_from(col_ref.view());
    assert_zero_allocations("warm_col_reuse_and_scalar_reductions", || {
        col_ws.resize_zeros(n_small);
        col_ws.resize_with(n_big, |i| (i as f64) * 0.5);
        col_ws.resize_and_copy_from(a_small.view().column(0).unwrap());
        col_ws.resize_and_copy_from(col_ref.view());
        let d = col_ws.dot(col_ref.view()).unwrap();
        let n2 = col_ws.norm2();
        let tr = a_big.trace().unwrap();
        let nf = a_big.norm_frobenius();
        let det = lu_ws
            .factor_with(
                a_big.view(),
                gemmstone_dense::LuOptions::default(),
                (Executor::Seq, &mut buf),
            )
            .unwrap()
            .determinant();
        let ldet = chol_ws
            .factor(a_big.view(), Side::Upper, (Executor::Seq, &mut buf))
            .unwrap()
            .log_determinant();
        assert!(d > 0.0 && n2 > 0.0 && tr > 0.0 && nf > 0.0 && det.is_finite() && ldet.is_finite());
    });
}

#[test]
fn warm_lq_expm_and_pivoted_ldlt_workspaces_zero_heap_allocations() {
    use gemmstone_dense::{
        ExpmWorkspace, Lq, LqWorkspace, PivotedLdltWorkspace, SaddleWorkspace, expm_scratch_req,
    };

    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;

    // 1. Wide `LqWorkspace` (real f64 & complex Complex<f64>) + `solve_min_norm_in_place`.
    let m = 24usize;
    let n = 40usize;
    let nrhs = 3usize;
    let a_wide_r = Mat::<f64>::from_fn(m, n, |r, c| {
        if r == c {
            4.0 + (r as f64) * 0.1
        } else {
            (((r * 11 + c * 7) % 17) as f64 - 8.0) * 0.05
        }
    });
    let a_wide_c = Mat::<Complex<f64>>::from_fn(m, n, |r, c| {
        if r == c {
            Complex::from_cartesian(4.0 + (r as f64) * 0.1, 0.25)
        } else {
            Complex::from_cartesian(
                (((r * 11 + c * 7) % 17) as f64 - 8.0) * 0.04,
                (((r * 5 + c * 13) % 13) as f64 - 6.0) * 0.03,
            )
        }
    });

    // 2. `ExpmWorkspace` (real f64 & complex Complex<f64>).
    let n_exp = 16usize;
    let a_exp_r = Mat::<f64>::from_fn(n_exp, n_exp, |r, c| {
        if r == c {
            -1.2
        } else {
            (((r * 7 + c * 3) % 11) as f64 - 5.0) * 0.08
        }
    });
    let a_exp_c = Mat::<Complex<f64>>::from_fn(n_exp, n_exp, |r, c| {
        if r == c {
            Complex::from_cartesian(-0.8, 0.5)
        } else {
            Complex::from_cartesian(
                (((r * 7 + c * 3) % 11) as f64 - 5.0) * 0.05,
                (((r * 5 + c * 9) % 7) as f64 - 3.0) * 0.04,
            )
        }
    });
    let mut exp_out_r = Mat::<f64>::zeros(n_exp, n_exp);
    let mut exp_out_c = Mat::<Complex<f64>>::zeros(n_exp, n_exp);

    // 3. `PivotedLdltWorkspace` + `SaddleWorkspace`.
    let n_primal = 10usize;
    let n_dual = 5usize;
    let h = real_spd(n_primal);
    let j_mat = Mat::<f64>::from_fn(n_dual, n_primal, |r, c| {
        if c == 2 * r {
            1.0
        } else if c == 2 * r + 1 {
            -0.6
        } else {
            0.0
        }
    });
    let sym_indef = Mat::<f64>::from_fn(n_primal, n_primal, |r, c| {
        if r == c {
            if r % 2 == 0 { 3.5 } else { -2.5 }
        } else {
            (((r + c) % 7) as f64 - 3.0) * 0.1
        }
    });

    let req = Lq::<f64>::factor_scratch_req(m, n, exec)
        .or(Lq::<f64>::solve_scratch_req(m, n, nrhs, exec))
        .or(Lq::<Complex<f64>>::factor_scratch_req(m, n, exec))
        .or(Lq::<Complex<f64>>::solve_scratch_req(m, n, nrhs, exec))
        .or(expm_scratch_req::<f64>(n_exp, exec))
        .or(expm_scratch_req::<Complex<f64>>(n_exp, exec));
    let mut buf = MemBuffer::new(req);

    // Construct empty workspaces (zero allocations).
    let (mut lq_r, mut lq_c, mut exp_r, mut exp_c, mut ldlt_ws, mut saddle_ws) =
        assert_zero_allocations("empty_lq_expm_ldlt_saddle_workspaces", || {
            (
                LqWorkspace::<f64>::new(),
                LqWorkspace::<Complex<f64>>::new(),
                ExpmWorkspace::<f64>::new(),
                ExpmWorkspace::<Complex<f64>>::new(),
                PivotedLdltWorkspace::new(),
                SaddleWorkspace::new(),
            )
        });

    // Warm up every workspace once.
    lq_r.factor(a_wide_r.view(), (exec, MemStack::new(&mut buf)))
        .unwrap();
    lq_c.factor(a_wide_c.view(), (exec, MemStack::new(&mut buf)))
        .unwrap();
    exp_r
        .compute_into(
            a_exp_r.view(),
            exp_out_r.view_mut(),
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    exp_c
        .compute_into(
            a_exp_c.view(),
            exp_out_c.view_mut(),
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    ldlt_ws
        .factor(
            sym_indef.view(),
            Side::Lower,
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    saddle_ws
        .factor(
            h.view(),
            j_mat.view(),
            None,
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();

    let mut rhs_lq_r =
        Mat::<f64>::from_fn(n, nrhs, |r, c| if r < m { (r + c + 1) as f64 } else { 0.0 });
    let mut rhs_lq_c = Mat::<Complex<f64>>::from_fn(n, nrhs, |r, c| {
        if r < m {
            Complex::from_cartesian((r + c + 1) as f64, -0.5)
        } else {
            Complex::from_cartesian(0.0, 0.0)
        }
    });
    let mut rhs_ldlt = Mat::<f64>::from_fn(n_primal, 2, |r, c| (r + c + 1) as f64);
    let mut rhs_saddle = Mat::<f64>::from_fn(n_primal + n_dual, 2, |r, c| (r + c + 1) as f64);

    assert_zero_allocations("warm_lq_expm_ldlt_saddle_hot_loop", || {
        for _ in 0..3 {
            let f_r = lq_r
                .factor(a_wide_r.view(), (exec, MemStack::new(&mut buf)))
                .unwrap();
            for c in 0..nrhs {
                for r in 0..n {
                    rhs_lq_r[(r, c)] = if r < m { (r + c + 1) as f64 } else { 0.0 };
                }
            }
            f_r.solve_min_norm_in_place(rhs_lq_r.view_mut(), exec, MemStack::new(&mut buf))
                .unwrap();

            let f_c = lq_c
                .factor(a_wide_c.view(), (exec, MemStack::new(&mut buf)))
                .unwrap();
            for c in 0..nrhs {
                for r in 0..n {
                    rhs_lq_c[(r, c)] = if r < m {
                        Complex::from_cartesian((r + c + 1) as f64, -0.5)
                    } else {
                        Complex::from_cartesian(0.0, 0.0)
                    };
                }
            }
            f_c.solve_min_norm_in_place(rhs_lq_c.view_mut(), exec, MemStack::new(&mut buf))
                .unwrap();

            exp_r
                .compute_into(
                    a_exp_r.view(),
                    exp_out_r.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
            exp_c
                .compute_into(
                    a_exp_c.view(),
                    exp_out_c.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();

            let ldlt = ldlt_ws
                .factor(
                    sym_indef.view(),
                    Side::Lower,
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
            ldlt.solve_in_place(rhs_ldlt.view_mut()).unwrap();

            let saddle = saddle_ws
                .factor(
                    h.view(),
                    j_mat.view(),
                    None,
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
            saddle.solve_in_place(rhs_saddle.view_mut()).unwrap();
        }
    });

    assert!(exp_out_r[(0, 0)].is_finite());
    assert!(exp_out_c[(0, 0)].re.is_finite());
}

#[test]
fn warm_sqrtm_and_logm_workspaces_zero_heap_allocations() {
    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;
    let n = 8;

    // Real matrix with `2×2` complex-conjugate Schur blocks and positive real eigenvalues.
    let a_real = Mat::from_fn(n, n, |r, c| {
        if r == c {
            4.0 + 0.5 * (r as f64)
        } else if r + 1 == c && r % 2 == 0 {
            -2.0
        } else if c + 1 == r && c % 2 == 0 {
            2.0
        } else if r < c {
            0.15 * (((r * 5 + c * 3) % 7) as f64 - 3.0)
        } else {
            0.05 * (((r * 7 + c * 2) % 5) as f64 - 2.0)
        }
    });

    let a_cplx = Mat::from_fn(n, n, |r, c| {
        if r == c {
            Complex::from_cartesian(3.5 + 0.4 * (r as f64), if r % 2 == 0 { 1.2 } else { -0.9 })
        } else {
            Complex::from_cartesian(
                0.08 * (((r * 7 + c * 3) % 9) as f64 - 4.0),
                0.06 * (((r * 5 + c * 11) % 7) as f64 - 3.0),
            )
        }
    });

    let req = sqrtm_scratch_req::<f64>(n, exec)
        .or(logm_scratch_req::<f64>(n, exec))
        .or(sqrtm_scratch_req::<Complex<f64>>(n, exec))
        .or(logm_scratch_req::<Complex<f64>>(n, exec));
    let mut buf = MemBuffer::new(req);

    let mut sqrt_r = SqrtmWorkspace::<f64>::new();
    let mut log_r = LogmWorkspace::<f64>::new();
    let mut sqrt_c = SqrtmWorkspace::<Complex<f64>>::new();
    let mut log_c = LogmWorkspace::<Complex<f64>>::new();

    let mut out_r = Mat::<f64>::zeros(n, n);
    let mut out_c = Mat::<Complex<f64>>::zeros(n, n);

    // Cold warmup populates all internal buffers.
    sqrt_r
        .compute_into(
            a_real.view(),
            out_r.view_mut(),
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    log_r
        .compute_into(
            a_real.view(),
            out_r.view_mut(),
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    sqrt_c
        .compute_into(
            a_cplx.view(),
            out_c.view_mut(),
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();
    log_c
        .compute_into(
            a_cplx.view(),
            out_c.view_mut(),
            (exec, MemStack::new(&mut buf)),
        )
        .unwrap();

    assert_zero_allocations("warm_sqrtm_and_logm_hot_loop", || {
        for _ in 0..3 {
            sqrt_r
                .compute_into(
                    a_real.view(),
                    out_r.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
            log_r
                .compute_into(
                    a_real.view(),
                    out_r.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
            sqrt_c
                .compute_into(
                    a_cplx.view(),
                    out_c.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
            log_c
                .compute_into(
                    a_cplx.view(),
                    out_c.view_mut(),
                    (exec, MemStack::new(&mut buf)),
                )
                .unwrap();
        }
    });

    assert!(out_r[(0, 0)].is_finite());
    assert!(out_c[(0, 0)].re.is_finite());
}

#[test]
fn warm_cholesky_rank1_updates_and_complex_symmetric_ldlt_zero_heap_allocations() {
    use gemmstone_dense::{
        CholeskyDowndateOptions, ComplexSymmetricLdlt, ComplexSymmetricLdltWorkspace, Magnitude,
        SolveError,
    };

    let _guard = TrackGuard::lock();
    let exec = Executor::Seq;

    // -------------------------------------------------------------------------
    // 1. Cholesky::rank1_update_with_scratch & rank1_downdate_with_scratch
    //    across real f64 and Complex<f64>, both Side::Lower and Side::Upper.
    // -------------------------------------------------------------------------
    let n_chol = 48usize;
    let a_real = real_spd(n_chol);
    let a_cplx = complex_hpd(n_chol);

    let v_real: Vec<f64> = (0..n_chol)
        .map(|i| (((i * 11 + 3) % 13) as f64 - 6.0) * 0.08)
        .collect();
    let v_cplx: Vec<Complex<f64>> = (0..n_chol)
        .map(|i| {
            Complex::from_cartesian(
                (((i * 7 + 5) % 11) as f64 - 5.0) * 0.06,
                (((i * 5 + 2) % 9) as f64 - 4.0) * 0.06,
            )
        })
        .collect();

    let mut chol_real_lo = Cholesky::new(a_real.view(), Side::Lower).unwrap();
    let mut chol_real_up = Cholesky::new(a_real.view(), Side::Upper).unwrap();
    let mut chol_cplx_lo = Cholesky::new(a_cplx.view(), Side::Lower).unwrap();
    let mut chol_cplx_up = Cholesky::new(a_cplx.view(), Side::Upper).unwrap();

    let orig_real_lo = chol_real_lo.clone();
    let orig_real_up = chol_real_up.clone();
    let orig_cplx_lo = chol_cplx_lo.clone();
    let orig_cplx_up = chol_cplx_up.clone();

    let req_real = Cholesky::<f64>::rank1_update_scratch_req(n_chol)
        .or(Cholesky::<f64>::rank1_downdate_scratch_req(n_chol));
    let req_cplx = Cholesky::<Complex<f64>>::rank1_update_scratch_req(n_chol)
        .or(Cholesky::<Complex<f64>>::rank1_downdate_scratch_req(n_chol));
    let mut buf_real = MemBuffer::new(req_real);
    let mut buf_cplx = MemBuffer::new(req_cplx);

    // Verify insufficient fixed scratch fails atomically without modifying factors.
    let err_upd = chol_real_lo.rank1_update_with_scratch(
        VectorView::from_slice(&v_real),
        1.25,
        MemStack::new(&mut []),
    );
    assert!(matches!(
        err_upd,
        Err(SolveError::InsufficientScratch { .. })
    ));

    let err_down = chol_real_lo.rank1_downdate_with_scratch(
        VectorView::from_slice(&v_real),
        1.25,
        MemStack::new(&mut []),
    );
    assert!(matches!(
        err_down,
        Err(SolveError::InsufficientScratch { .. })
    ));

    // Warm up once before enabling allocation tracking.
    chol_real_lo
        .rank1_update_with_scratch(
            VectorView::from_slice(&v_real),
            1.25,
            MemStack::new(&mut buf_real),
        )
        .unwrap();
    chol_real_lo
        .rank1_downdate_with_scratch(
            VectorView::from_slice(&v_real),
            1.25,
            MemStack::new(&mut buf_real),
        )
        .unwrap();

    let down_opts = CholeskyDowndateOptions::default().min_diag_abs(1e-12);

    assert_zero_allocations("cholesky_rank1_update_and_downdate_with_scratch", || {
        for _ in 0..3 {
            // Real f64, Lower
            chol_real_lo
                .rank1_update_with_scratch(
                    VectorView::from_slice(&v_real),
                    1.5,
                    MemStack::new(&mut buf_real),
                )
                .unwrap();
            chol_real_lo
                .rank1_downdate_with_options_and_scratch(
                    VectorView::from_slice(&v_real),
                    1.5,
                    down_opts,
                    MemStack::new(&mut buf_real),
                )
                .unwrap();

            // Real f64, Upper
            chol_real_up
                .rank1_update_with_scratch(
                    VectorView::from_slice(&v_real),
                    1.5,
                    MemStack::new(&mut buf_real),
                )
                .unwrap();
            chol_real_up
                .rank1_downdate_with_scratch(
                    VectorView::from_slice(&v_real),
                    1.5,
                    MemStack::new(&mut buf_real),
                )
                .unwrap();

            // Complex64, Lower
            chol_cplx_lo
                .rank1_update_with_scratch(
                    VectorView::from_slice(&v_cplx),
                    1.5,
                    MemStack::new(&mut buf_cplx),
                )
                .unwrap();
            chol_cplx_lo
                .rank1_downdate_with_options_and_scratch(
                    VectorView::from_slice(&v_cplx),
                    1.5,
                    down_opts,
                    MemStack::new(&mut buf_cplx),
                )
                .unwrap();

            // Complex64, Upper
            chol_cplx_up
                .rank1_update_with_scratch(
                    VectorView::from_slice(&v_cplx),
                    1.5,
                    MemStack::new(&mut buf_cplx),
                )
                .unwrap();
            chol_cplx_up
                .rank1_downdate_with_scratch(
                    VectorView::from_slice(&v_cplx),
                    1.5,
                    MemStack::new(&mut buf_cplx),
                )
                .unwrap();
        }
    });

    // Verify round-trip accuracy of factors after update + downdate.
    for j in 0..n_chol {
        for i in j..n_chol {
            assert!(
                (chol_real_lo.factors()[(i, j)] - orig_real_lo.factors()[(i, j)]).abs() < 1e-11,
                "real lower round-trip drift at ({i}, {j})"
            );
            assert!(
                (chol_cplx_lo.factors()[(i, j)] - orig_cplx_lo.factors()[(i, j)]).abs() < 1e-11,
                "complex lower round-trip drift at ({i}, {j})"
            );
        }

        for i in 0..=j {
            assert!(
                (chol_real_up.factors()[(i, j)] - orig_real_up.factors()[(i, j)]).abs() < 1e-11,
                "real upper round-trip drift at ({i}, {j})"
            );
            assert!(
                (chol_cplx_up.factors()[(i, j)] - orig_cplx_up.factors()[(i, j)]).abs() < 1e-11,
                "complex upper round-trip drift at ({i}, {j})"
            );
        }
    }

    // -------------------------------------------------------------------------
    // 2. ComplexSymmetricLdltWorkspace::factor + solve_in_place on Complex64
    //    (both 1x1-pivot and 2x2-pivot zero-diagonal complex-symmetric systems,
    //    across same-size and smaller-size matrices).
    // -------------------------------------------------------------------------
    let n_big = 32usize;
    let n_small = 16usize;
    let nrhs = 3usize;

    let make_csym = |n: usize, zero_diag: bool| -> Mat<Complex<f64>> {
        let mut mat = Mat::zeros(n, n);
        for i in 0..n {
            if !zero_diag {
                mat[(i, i)] = Complex::from_cartesian(
                    4.0 + 0.1 * (i as f64),
                    if i % 2 == 0 { 1.5 } else { -1.2 },
                );
            }

            for j in (i + 1)..n {
                let val = if j == i + 1 {
                    Complex::from_cartesian(1.4 + 0.05 * (i as f64), 0.7 - 0.03 * (j as f64))
                } else {
                    Complex::from_cartesian(
                        (((i * 7 + j * 11) % 13) as f64 - 6.0) * 0.03,
                        (((i * 5 + j * 3) % 11) as f64 - 5.0) * 0.03,
                    )
                };
                // Complex-symmetric (A = Aᵀ, NO conjugation!).
                mat[(i, j)] = val;
                mat[(j, i)] = val;
            }
        }
        mat
    };

    let csym_big = make_csym(n_big, false);
    let csym_small = make_csym(n_small, false);
    let csym_bk = make_csym(n_big, true);

    let csym_req = ComplexSymmetricLdlt::<f64>::factor_scratch_req(n_big, exec).or(
        ComplexSymmetricLdlt::<f64>::solve_scratch_req_for(n_big, nrhs, exec),
    );
    let mut csym_buf = MemBuffer::new(csym_req);

    let mut csym_ws = assert_zero_allocations("complex_symmetric_ldlt_empty_workspace", || {
        ComplexSymmetricLdltWorkspace::<f64>::new()
    });

    // Cold warmup at maximum dimension populates internal buffers.
    csym_ws
        .factor(
            csym_big.view(),
            Side::Lower,
            (exec, MemStack::new(&mut csym_buf)),
        )
        .unwrap();

    let rhs_big_orig = Mat::from_fn(n_big, nrhs, |r, c| {
        Complex::from_cartesian((r + c + 1) as f64 * 0.25, -0.5 * (r as f64) + (c as f64))
    });
    let rhs_small_orig = Mat::from_fn(n_small, nrhs, |r, c| {
        Complex::from_cartesian((r + 2 * c + 1) as f64 * 0.3, 0.4 * (r as f64))
    });
    let rhs_vec_orig: Vec<Complex<f64>> = (0..n_big)
        .map(|r| Complex::from_cartesian((r + 1) as f64 * 0.2, -0.3 * (r as f64)))
        .collect();

    let mut rhs_big = rhs_big_orig.clone();
    let mut rhs_small = rhs_small_orig.clone();
    let mut rhs_vec = rhs_vec_orig.clone();

    assert_zero_allocations("warm_complex_symmetric_ldlt_factor_and_solve", || {
        for _ in 0..3 {
            // Standard complex-symmetric matrix (Lower, n_big).
            let fac = csym_ws
                .factor(
                    csym_big.view(),
                    Side::Lower,
                    (exec, MemStack::new(&mut csym_buf)),
                )
                .unwrap();

            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                rhs_big.view_mut().copy_from(rhs_big_orig.view()).unwrap();
                fac.solve_in_place(rhs_big.view_mut(), mode, exec, MemStack::new(&mut csym_buf))
                    .unwrap();

                rhs_vec.copy_from_slice(&rhs_vec_orig);
                fac.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut rhs_vec),
                    mode,
                    exec,
                    MemStack::new(&mut csym_buf),
                )
                .unwrap();
            }

            // Smaller size (Upper, n_small).
            let fac_small = csym_ws
                .factor(
                    csym_small.view(),
                    Side::Upper,
                    (exec, MemStack::new(&mut csym_buf)),
                )
                .unwrap();
            rhs_small
                .view_mut()
                .copy_from(rhs_small_orig.view())
                .unwrap();
            fac_small
                .solve_in_place(
                    rhs_small.view_mut(),
                    ConjTrans::NoTrans,
                    exec,
                    MemStack::new(&mut csym_buf),
                )
                .unwrap();

            // Zero-diagonal complex-symmetric matrix exercising 2x2 Rook pivots (Lower, n_big).
            let fac_bk = csym_ws
                .factor(
                    csym_bk.view(),
                    Side::Lower,
                    (exec, MemStack::new(&mut csym_buf)),
                )
                .unwrap();
            assert!(fac_bk.num_2x2_pivots() > 0);
            assert!(fac_bk.determinant().is_finite());

            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                rhs_big.view_mut().copy_from(rhs_big_orig.view()).unwrap();
                fac_bk
                    .solve_in_place(rhs_big.view_mut(), mode, exec, MemStack::new(&mut csym_buf))
                    .unwrap();
            }
        }
    });

    // Verify last solve (`Aᴴ X = B` for `csym_bk`) accuracy.
    let mut max_err = 0.0_f64;
    for col in 0..nrhs {
        for r in 0..n_big {
            let mut acc = Complex::from_cartesian(0.0, 0.0);
            for c in 0..n_big {
                acc += csym_bk[(c, r)].conj() * rhs_big[(c, col)];
            }
            let diff = (acc - rhs_big_orig[(r, col)]).abs();
            if diff > max_err {
                max_err = diff;
            }
        }
    }
    assert!(
        max_err < 1e-11,
        "ComplexSymmetricLdlt ConjTrans residual too high: {max_err:e}"
    );
}
