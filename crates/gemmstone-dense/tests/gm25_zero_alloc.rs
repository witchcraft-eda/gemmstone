//! GM25 counting-allocator tests verifying `alloc_count == 0` in warm loops across all new
//! Level-3 spectral, SVD, COD, HQRRP, Modified Cholesky SE99, and Blocked Rook LDL^H workspaces.

use gemmstone_dense::{
    BlockedLdlt, BlockedLdltWorkspace, CodWorkspace, CompleteOrthogonalDecomp, Complex, Executor,
    HermitianEigen, HermitianEigenAlgorithm, HermitianEigenWorkspace, Hqrrp, HqrrpOptions,
    HqrrpWorkspace, Mat, MemBuffer, MemStack, ModifiedCholesky, ModifiedCholeskyOptions,
    ModifiedCholeskyWorkspace, Schur, SchurAlgorithm, SchurWorkspace, Side, Svd, SvdAlgorithm,
    SvdJob, SvdWorkspace,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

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
}

fn assert_zero_alloc<F: FnOnce()>(label: &str, f: F) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        count, 0,
        "{label}: expected 0 heap allocations, got {count}"
    );
}

#[test]
fn gm25_all_new_workspaces_and_into_solvers_zero_heap_allocations() {
    let n = 72;

    // Build deterministic test matrices outside tracking.
    let mut s = 12345_u64;
    let mut next = || -> f64 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        2.0 * (((z >> 11) as f64) / ((1u64 << 53) as f64)) - 1.0
    };

    let a_real = Mat::from_fn(n, n, |_, _| next());
    let a_sym = Mat::from_fn(n, n, |r, c| 0.5 * (a_real[(r, c)] + a_real[(c, r)]));
    let a_complex = Mat::from_fn(n, n, |_, _| Complex::from_cartesian(next(), next()));
    let a_herm = Mat::from_fn(n, n, |r, c| {
        if r == c {
            Complex::from_cartesian(a_complex[(r, r)].re, 0.0)
        } else {
            Complex::from_cartesian(
                0.5 * (a_complex[(r, c)].re + a_complex[(c, r)].re),
                0.5 * (a_complex[(r, c)].im - a_complex[(c, r)].im),
            )
        }
    });

    // Rank-deficient 48x64 matrix (rank 24) for COD.
    let u_cod = Mat::from_fn(48, 24, |_, _| next());
    let v_cod = Mat::from_fn(24, 64, |_, _| next());
    let a_cod = Mat::from_fn(48, 64, |r, c| {
        (0..24).map(|p| u_cod[(r, p)] * v_cod[(p, c)]).sum::<f64>()
    });
    let rhs_cod = Mat::from_fn(48, 4, |_, _| next());
    let mut sol_cod = Mat::zeros(64, 4);

    let rhs_n = Mat::from_fn(n, 4, |_, _| next());
    let mut sol_n = Mat::zeros(n, 4);
    let mut rhs_work_r = rhs_n.clone();
    let rhs_c = Mat::from_fn(n, 4, |_, _| Complex::from_cartesian(next(), next()));
    let mut rhs_work_c = rhs_c.clone();

    let hq_opts = HqrrpOptions::default();
    let se99_opts = ModifiedCholeskyOptions::default();

    let req = Svd::<f64>::compute_scratch_req_with_algorithm(
        n,
        n,
        SvdJob::Thin,
        SvdAlgorithm::DivideAndConquer,
        Executor::Seq,
    )
    .or(Svd::<f64>::solve_scratch_req(n, n, 4, Executor::Seq))
    .or(HermitianEigen::<f64>::compute_scratch_req_with_algorithm(
        n,
        HermitianEigenAlgorithm::DivideAndConquer,
        Executor::Seq,
    ))
    .or(Schur::<f64>::compute_scratch_req_with_algorithm(
        n,
        SchurAlgorithm::BlockedAed,
        Executor::Seq,
    ))
    .or(CompleteOrthogonalDecomp::<f64>::factor_scratch_req(
        48,
        64,
        Executor::Seq,
    ))
    .or(CompleteOrthogonalDecomp::<f64>::solve_scratch_req(
        48,
        64,
        4,
        Executor::Seq,
    ))
    .or(Hqrrp::<f64>::factor_scratch_req(
        n,
        n,
        hq_opts,
        Executor::Seq,
    ))
    .or(ModifiedCholesky::<f64>::factor_scratch_req(
        n,
        se99_opts,
        Executor::Seq,
    ))
    .or(ModifiedCholesky::<f64>::solve_scratch_req_for(
        n,
        4,
        Executor::Seq,
    ))
    .or(BlockedLdlt::<f64>::factor_scratch_req(n, Executor::Seq))
    .or(BlockedLdlt::<f64>::solve_scratch_req_for(
        n,
        4,
        Executor::Seq,
    ))
    .or(BlockedLdlt::<Complex<f64>>::factor_scratch_req(
        n,
        Executor::Seq,
    ))
    .or(BlockedLdlt::<Complex<f64>>::solve_scratch_req_for(
        n,
        4,
        Executor::Seq,
    ));
    let mut scratch = MemBuffer::new(req);

    // Cold warmup of every workspace.
    let mut svd_ws = SvdWorkspace::<f64>::new();
    let mut eig_ws = HermitianEigenWorkspace::<f64>::new();
    let mut schur_ws = SchurWorkspace::<f64>::new();
    let mut cod_ws = CodWorkspace::<f64>::new();
    let mut hq_ws = HqrrpWorkspace::<f64>::new();
    let mut se99_ws = ModifiedCholeskyWorkspace::<f64>::new();
    let mut ldlt_r_ws = BlockedLdltWorkspace::<f64>::new();
    let mut ldlt_c_ws = BlockedLdltWorkspace::<Complex<f64>>::new();

    {
        let f = svd_ws
            .compute_with_algorithm(
                a_real.view(),
                SvdJob::Thin,
                SvdAlgorithm::DivideAndConquer,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        f.solve_min_norm_into(
            rhs_n.view(),
            sol_n.view_mut(),
            None,
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    }
    eig_ws
        .compute_with_algorithm(
            a_sym.view(),
            Side::Lower,
            HermitianEigenAlgorithm::DivideAndConquer,
            (Executor::Seq, MemStack::new(&mut scratch)),
        )
        .unwrap();
    schur_ws
        .compute_with_algorithm(
            a_real.view(),
            SchurAlgorithm::BlockedAed,
            (Executor::Seq, MemStack::new(&mut scratch)),
        )
        .unwrap();
    {
        let cod = cod_ws
            .factor(
                a_cod.view(),
                None,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        cod.solve_min_norm_into(
            rhs_cod.view(),
            sol_cod.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    }
    hq_ws
        .factor_with_options(
            a_real.view(),
            hq_opts,
            (Executor::Seq, MemStack::new(&mut scratch)),
        )
        .unwrap();
    {
        let se = se99_ws
            .factor_with_options(
                a_sym.view(),
                Side::Lower,
                se99_opts,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        se.solve_in_place(
            rhs_work_r.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    }
    {
        let ld = ldlt_r_ws
            .factor(
                a_sym.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        ld.solve_in_place(
            rhs_work_r.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    }
    {
        let ldc = ldlt_c_ws
            .factor(
                a_herm.view(),
                Side::Lower,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        ldc.solve_in_place(
            rhs_work_c.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    }

    // Strict zero-allocation verification on warm loop calls!
    assert_zero_alloc("warm_bdcsvd_and_blas3_solve_min_norm_into", || {
        let f = svd_ws
            .compute_with_algorithm(
                a_real.view(),
                SvdJob::Thin,
                SvdAlgorithm::DivideAndConquer,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        f.solve_min_norm_into(
            rhs_n.view(),
            sol_n.view_mut(),
            None,
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    });

    assert_zero_alloc("warm_hermitian_dsyevd", || {
        eig_ws
            .compute_with_algorithm(
                a_sym.view(),
                Side::Upper,
                HermitianEigenAlgorithm::DivideAndConquer,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
    });

    assert_zero_alloc("warm_schur_blocked_aed", || {
        schur_ws
            .compute_with_algorithm(
                a_real.view(),
                SchurAlgorithm::BlockedAed,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
    });

    assert_zero_alloc("warm_cod_factor_and_solve_min_norm_into", || {
        let cod = cod_ws
            .factor(
                a_cod.view(),
                None,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        cod.solve_min_norm_into(
            rhs_cod.view(),
            sol_cod.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    });

    assert_zero_alloc("warm_hqrrp", || {
        hq_ws
            .factor_with_options(
                a_real.view(),
                hq_opts,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
    });

    assert_zero_alloc("warm_se99_factor_and_solve", || {
        let se = se99_ws
            .factor_with_options(
                a_sym.view(),
                Side::Upper,
                se99_opts,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        se.solve_in_place(
            rhs_work_r.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    });

    assert_zero_alloc("warm_blocked_rook_ldlt_real_and_complex", || {
        let ld = ldlt_r_ws
            .factor(
                a_sym.view(),
                Side::Upper,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        ld.solve_in_place(
            rhs_work_r.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();

        let ldc = ldlt_c_ws
            .factor(
                a_herm.view(),
                Side::Upper,
                (Executor::Seq, MemStack::new(&mut scratch)),
            )
            .unwrap();
        ldc.solve_in_place(
            rhs_work_c.view_mut(),
            Executor::Seq,
            MemStack::new(&mut scratch),
        )
        .unwrap();
    });
}
