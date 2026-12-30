//! Integration and zero-allocation tests for `GM26` randomized sketch-and-precondition tall-skinny
//! least-squares solvers (`BlendenpikSolver`, `LsrnSolver`, `SketchPreconditioner`,
//! `SketchLsWorkspace`) across `SRHT`, `DCT`, `CountSketch`, and `Gaussian` sketches.

use gemmstone_core::{Complex64, Executor, VectorView, VectorViewMut};
use gemmstone_lowrank::{
    BlendenpikSolver, DeterministicRng, KrylovLsMethod, LsrnSolver, SketchKind, SketchLsOptions,
    SketchLsWorkspace, SketchPreconditioner,
};
use gemmstone_matrix::Mat;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

struct Counter;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: Mutex<()> = Mutex::new(());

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

/// Build an ill-conditioned tall-skinny matrix `A` (`m × n`, `cond(A) ≈ cond`) with coherent
/// column scaling where unpreconditioned LSQR would take hundreds/thousands of iterations.
fn build_ill_conditioned_tall_skinny(
    m: usize,
    n: usize,
    cond: f64,
    seed: u64,
) -> (Mat<f64>, Vec<f64>) {
    let mut rng = DeterministicRng::new(seed);
    let mut a = Mat::<f64>::zeros(m, n);

    for j in 0..n {
        let log_s = -(j as f64) / ((n.saturating_sub(1).max(1)) as f64) * cond.ln();
        let col_scale = log_s.exp();

        for i in 0..m {
            let base = rng.next_normal_f64();
            // Mix in mild coherence across rows so sketching must handle non-uniform leverage.
            let spike = if i % n == j && i < 8 * n { 4.0 } else { 0.0 };
            a[(i, j)] = (base + spike) * col_scale;
        }
    }

    // Incompatible least-squares RHS b = A x_true + orthogonal-ish noise.
    let x_true: Vec<f64> = (0..n).map(|j| ((j as f64) * 0.43).sin() + 0.5).collect();
    let mut b = vec![0.0_f64; m];

    for j in 0..n {
        let xj = x_true[j];

        for i in 0..m {
            b[i] += a[(i, j)] * xj;
        }
    }

    for bi in &mut b {
        *bi += 0.05 * rng.next_normal_f64();
    }

    (a, b)
}

#[test]
fn blendenpik_and_lsrn_converge_under_25_iters_to_1e_12_across_all_sketches() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = 4096usize;
    let n = 40usize;
    let (a, b) = build_ill_conditioned_tall_skinny(m, n, 1e6, 0xBEEF_2626);

    for (label, sketch, method) in [
        (
            "Blendenpik SRHT + LSMR",
            SketchKind::Srht,
            KrylovLsMethod::Lsmr,
        ),
        (
            "Blendenpik DCT + LSQR",
            SketchKind::Dct,
            KrylovLsMethod::Lsqr,
        ),
        (
            "Blendenpik CountSketch + LSMR",
            SketchKind::CountSketch,
            KrylovLsMethod::Lsmr,
        ),
        (
            "Blendenpik Gaussian + LSMR",
            SketchKind::Gaussian,
            KrylovLsMethod::Lsmr,
        ),
    ] {
        let opts = SketchLsOptions::<f64>::blendenpik()
            .with_sketch(sketch)
            .with_krylov(method)
            .with_tol(1e-13);

        let (_x, rep) =
            BlendenpikSolver::solve(a.view(), VectorView::from_slice(&b), opts, Executor::Seq)
                .unwrap();

        assert!(
            rep.outcome.is_converged(),
            "{label} did not converge: {rep:?}"
        );
        assert!(
            rep.outcome.iterations < 25,
            "{label} took {} iterations (expected < 25)",
            rep.outcome.iterations
        );
        assert!(
            rep.normal_eq_rel_residual <= 1e-12,
            "{label} normal-equation residual {:e} > 1e-12",
            rep.normal_eq_rel_residual
        );
    }

    // LSRN (Gaussian + SVD preconditioner).
    let lsrn_opts = SketchLsOptions::<f64>::lsrn().with_tol(1e-13);
    let (_x_lsrn, rep_lsrn) = LsrnSolver::solve(
        a.view(),
        VectorView::from_slice(&b),
        lsrn_opts,
        Executor::Seq,
    )
    .unwrap();
    assert!(rep_lsrn.outcome.is_converged());
    assert!(rep_lsrn.used_svd_precond);
    assert!(rep_lsrn.outcome.iterations < 25);
    assert!(rep_lsrn.normal_eq_rel_residual <= 1e-12);
}

#[test]
fn conditioning_guard_triggers_svd_fallback_on_rank_deficient_system_and_zero_alloc_warm_solve() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = 1024usize;
    let n = 24usize;
    let (mut a, b) = build_ill_conditioned_tall_skinny(m, n, 1e3, 0xCAFE_2626);

    // Make last 4 columns exact linear combinations of earlier columns (rank-deficient!).
    for i in 0..m {
        for j in (n - 4)..n {
            a[(i, j)] = 0.5 * a[(i, j - 4)] - 0.25 * a[(i, j - 8)];
        }
    }

    let opts = SketchLsOptions::<f64>::blendenpik()
        .with_sketch(SketchKind::Srht)
        .with_tol(1e-12);
    let (_x, rep) =
        BlendenpikSolver::solve(a.view(), VectorView::from_slice(&b), opts, Executor::Seq).unwrap();
    assert!(
        rep.used_svd_precond,
        "Expected conditioning guard to engage SVD fallback"
    );
    assert_eq!(rep.numerical_rank, n - 4);
    assert!(rep.outcome.is_converged());
    assert!(rep.normal_eq_rel_residual <= 1e-11);

    // Complex64 smoke test.
    let mut ac = Mat::<Complex64>::zeros(512, 16);
    let mut rng = DeterministicRng::new(77);

    for j in 0..16 {
        for i in 0..512 {
            ac[(i, j)] = rng.next_gaussian::<Complex64>();
        }
    }

    let bc: Vec<Complex64> = (0..512).map(|_| rng.next_gaussian::<Complex64>()).collect();
    let (_xc, rep_c) = BlendenpikSolver::solve(
        ac.view(),
        VectorView::from_slice(&bc),
        SketchLsOptions::<f64>::blendenpik()
            .with_sketch(SketchKind::Dct)
            .with_tol(1e-12),
        Executor::Seq,
    )
    .unwrap();
    assert!(rep_c.outcome.is_converged());
    assert!(rep_c.normal_eq_rel_residual <= 1e-11);

    // Zero-allocation warm solve with precomputed SketchPreconditioner + prepared SketchLsWorkspace.
    let (a_full, b_full) = build_ill_conditioned_tall_skinny(1024, 24, 1e5, 0x1234);
    let warm_opts = SketchLsOptions::<f64>::blendenpik()
        .with_sketch(SketchKind::CountSketch)
        .with_tol(1e-12);
    let precond =
        SketchPreconditioner::build_blendenpik(a_full.view(), warm_opts, Executor::Seq).unwrap();
    let mut ws = SketchLsWorkspace::<f64>::new();
    ws.prepare(1024, 24, Executor::Seq);
    let mut x_out = vec![0.0_f64; 24];

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let warm_rep = precond
        .solve_into(
            a_full.view(),
            VectorView::from_slice(&b_full),
            VectorViewMut::from_slice(&mut x_out),
            warm_opts,
            Executor::Seq,
            &mut ws,
        )
        .unwrap();
    TRACK.store(false, SeqCst);
    let allocs = ALLOCATIONS.load(SeqCst);

    assert_eq!(
        allocs, 0,
        "Expected 0 heap allocations on warm SketchPreconditioner::solve_into, got {allocs}"
    );
    assert!(warm_rep.outcome.is_converged());
    assert!(warm_rep.normal_eq_rel_residual <= 1e-11);
}
