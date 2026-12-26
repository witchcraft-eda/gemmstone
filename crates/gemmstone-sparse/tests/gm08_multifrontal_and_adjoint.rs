//! Sprint GM08 Track A verification:
//! - First-class `i64` & `u64` `SparseIndex` support + negative `i64` rejection
//! - `FrontMemoryTelemetry` & `MemoryBudget` on `SymbolicLu`, `SymbolicCholesky`, `SymbolicSparseQr`
//! - Task-DAG parallel multifrontal `SparseCholesky`, `SparseLdlt`, `SparseLu`, and `SparseQr`
//! - Exhaustive zero-overhead `NoTrans` / `Trans` / `ConjTrans` adjoint solves across all 5 solvers

use cauldrun_scheduler::ThreadPool;
use gemmstone_sparse::memory::{FrontMemoryTelemetry, MemoryBudget};
use gemmstone_sparse::{
    Accum, BatchRefactorTape, CholeskyOptions, Complex, CompressedMat, CompressedPattern,
    CompressedView, ConjTrans, Coo, DEFAULT_TAPE_MIN_PIVOT, Executor, KernelScalar, LuOptions,
    Magnitude, Major, MatrixView, MemBuffer, MemStack, NumericLuOptions, Ordering, RefactorStatus,
    SolveError, SparseCholesky, SparseIndex, SparseLdlt, SparseLu, SparseQr, SparseQrOptions,
    SparseQrWorkspace, StackReq, StagedLuWorkspace, StructureError, SymbolicCholesky, SymbolicLu,
    SymbolicLuOptions, SymbolicSparseQr, VectorView, VectorViewMut, spmv,
};
use std::time::Instant;

fn c64(re: f64, im: f64) -> Complex<f64> {
    Complex::from_cartesian(re, im)
}

/// Build an `nx × ny × nz` 3D 7-point Laplacian (SPD, strongly diagonally dominant if `diag_shift > 0`,
/// with optional small skew-symmetric convection `convection` to make `A` unsymmetric for LU).
fn build_3d_grid<I: SparseIndex>(
    nx: usize,
    ny: usize,
    nz: usize,
    diag_shift: f64,
    convection: f64,
) -> CompressedMat<f64, I> {
    let n = nx * ny * nz;
    let mut coo = Coo::<f64, I>::with_capacity(n, n, 7 * n);
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                let mut diag = diag_shift;

                if x > 0 {
                    coo.push(u, idx(x - 1, y, z), -1.0 - convection);
                    diag += 1.0;
                }
                if x + 1 < nx {
                    coo.push(u, idx(x + 1, y, z), -1.0 + convection);
                    diag += 1.0;
                }
                if y > 0 {
                    coo.push(u, idx(x, y - 1, z), -1.0 - 0.5 * convection);
                    diag += 1.0;
                }
                if y + 1 < ny {
                    coo.push(u, idx(x, y + 1, z), -1.0 + 0.5 * convection);
                    diag += 1.0;
                }
                if z > 0 {
                    coo.push(u, idx(x, y, z - 1), -1.0);
                    diag += 1.0;
                }
                if z + 1 < nz {
                    coo.push(u, idx(x, y, z + 1), -1.0);
                    diag += 1.0;
                }

                coo.push(u, u, diag);
            }
        }
    }

    coo.compile_csc().unwrap().0
}

/// Build an explicit `op(A)` CSC matrix (`NoTrans`, `Trans`, or `ConjTrans`) for reference solves.
fn explicit_op_csc<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    mode: ConjTrans,
) -> CompressedMat<T, I> {
    let (m, n) = a.shape();
    let (out_m, out_n) = match mode {
        ConjTrans::NoTrans => (m, n),
        ConjTrans::Trans | ConjTrans::ConjTrans => (n, m),
    };
    let mut coo = Coo::<T, I>::with_capacity(out_m, out_n, a.nnz());

    for (r, c, &v) in a.iter() {
        match mode {
            ConjTrans::NoTrans => {
                coo.push(r, c, v);
            }
            ConjTrans::Trans => {
                coo.push(c, r, v);
            }
            ConjTrans::ConjTrans => {
                coo.push(c, r, v.conj());
            }
        }
    }

    coo.compile_csc().unwrap().0
}

fn rel_residual<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    mode: ConjTrans,
    x: &[T],
    b: &[T],
) -> f64
where
    T::Real: Into<f64>,
{
    let n = b.len();
    let mut ax = vec![T::ZERO; n];
    spmv(
        a,
        mode,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let mut r_norm = 0.0_f64;
    let mut b_norm = 0.0_f64;

    for i in 0..n {
        let diff: f64 = (ax[i] - b[i]).abs().into();
        let bi: f64 = b[i].abs().into();
        r_norm = r_norm.hypot(diff);
        b_norm = b_norm.hypot(bi);
    }

    r_norm / b_norm.max(1e-30)
}

fn max_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn max_diff_c64(a: &[Complex<f64>], b: &[Complex<f64>]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

// ============================================================================
// 1. First-class `i64` & `u64` `SparseIndex` support & negative `i64` safety
// ============================================================================

#[test]
fn i64_and_u64_sparse_index_full_solver_parity() {
    let n = 36usize;

    // Build real SPD + slightly unsymmetric matrices with `usize`, `i64`, and `u64` indices.
    let mut coo_spd_usize = Coo::<f64, usize>::new(n, n);
    let mut coo_spd_i64 = Coo::<f64, i64>::new(n, n);
    let mut coo_spd_u64 = Coo::<f64, u64>::new(n, n);

    let mut coo_lu_i64 = Coo::<f64, i64>::new(n, n);
    let mut coo_lu_u64 = Coo::<f64, u64>::new(n, n);
    let mut coo_c64_u64 = Coo::<Complex<f64>, u64>::new(n, n);
    let mut coo_qr_i64 = Coo::<f64, i64>::new(2 * n, n);
    let mut coo_qr_u64 = Coo::<f64, u64>::new(2 * n, n);

    for i in 0..n {
        let diag = 6.0 + (i % 5) as f64;
        coo_spd_usize.push(i, i, diag);
        coo_spd_i64.push(i, i, diag);
        coo_spd_u64.push(i, i, diag);

        coo_lu_i64.push(i, i, diag);
        coo_lu_u64.push(i, i, diag);
        coo_c64_u64.push(i, i, c64(diag, 0.75 * ((i % 3) as f64 - 1.0)));

        coo_qr_i64.push(i, i, diag);
        coo_qr_u64.push(i, i, diag);
        coo_qr_i64.push(n + i, i, 1.5);
        coo_qr_u64.push(n + i, i, 1.5);

        if i + 1 < n {
            coo_spd_usize.push(i, i + 1, -1.0);
            coo_spd_usize.push(i + 1, i, -1.0);
            coo_spd_i64.push(i, i + 1, -1.0);
            coo_spd_i64.push(i + 1, i, -1.0);
            coo_spd_u64.push(i, i + 1, -1.0);
            coo_spd_u64.push(i + 1, i, -1.0);

            coo_lu_i64.push(i, i + 1, -1.3);
            coo_lu_i64.push(i + 1, i, -0.7);
            coo_lu_u64.push(i, i + 1, -1.3);
            coo_lu_u64.push(i + 1, i, -0.7);

            coo_c64_u64.push(i, i + 1, c64(-0.9, 0.4));
            coo_c64_u64.push(i + 1, i, c64(-0.5, -0.6));

            coo_qr_i64.push(n + i, i + 1, -0.4);
            coo_qr_u64.push(n + i, i + 1, -0.4);
        }

        if i + 6 < n {
            coo_spd_usize.push(i, i + 6, -0.5);
            coo_spd_usize.push(i + 6, i, -0.5);
            coo_spd_i64.push(i, i + 6, -0.5);
            coo_spd_i64.push(i + 6, i, -0.5);
            coo_spd_u64.push(i, i + 6, -0.5);
            coo_spd_u64.push(i + 6, i, -0.5);

            coo_lu_i64.push(i, i + 6, -0.6);
            coo_lu_i64.push(i + 6, i, -0.2);
            coo_lu_u64.push(i, i + 6, -0.6);
            coo_lu_u64.push(i + 6, i, -0.2);
            coo_c64_u64.push(i, i + 6, c64(-0.3, 0.25));
            coo_c64_u64.push(i + 6, i, c64(-0.2, 0.15));
        }
    }

    let spd_usize = coo_spd_usize.compile_csc().unwrap().0;
    let spd_i64 = coo_spd_i64.compile_csc().unwrap().0;
    let spd_u64 = coo_spd_u64.compile_csc().unwrap().0;
    let lu_i64 = coo_lu_i64.compile_csc().unwrap().0;
    let lu_u64 = coo_lu_u64.compile_csc().unwrap().0;
    let c64_u64 = coo_c64_u64.compile_csc().unwrap().0;
    let qr_i64 = coo_qr_i64.compile_csc().unwrap().0;
    let qr_u64 = coo_qr_u64.compile_csc().unwrap().0;

    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 1.0).collect();
    let rhs_c: Vec<Complex<f64>> = (0..n)
        .map(|i| c64(((i as f64) * 0.3).cos(), ((i as f64) * 0.5).sin()))
        .collect();

    // Cholesky parity: usize vs i64 vs u64
    let chol_ref = SparseCholesky::new(spd_usize.as_view()).unwrap();
    let chol_i64 = SparseCholesky::new(spd_i64.as_view()).unwrap();
    let chol_u64 = SparseCholesky::new(spd_u64.as_view()).unwrap();

    let x_ref = chol_ref.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let x_i64 = chol_i64.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let x_u64 = chol_u64.solve_vec(VectorView::from_slice(&rhs)).unwrap();

    assert!(max_diff_f64(x_ref.as_slice(), x_i64.as_slice()) < 1e-13);
    assert!(max_diff_f64(x_ref.as_slice(), x_u64.as_slice()) < 1e-13);

    // LDLT parity: i64 & u64
    let ldlt_i64 = SparseLdlt::new(spd_i64.as_view()).unwrap();
    let ldlt_u64 = SparseLdlt::new(spd_u64.as_view()).unwrap();
    let xl_i64 = ldlt_i64.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let xl_u64 = ldlt_u64.solve_vec(VectorView::from_slice(&rhs)).unwrap();

    assert!(max_diff_f64(x_ref.as_slice(), xl_i64.as_slice()) < 1e-13);
    assert!(max_diff_f64(x_ref.as_slice(), xl_u64.as_slice()) < 1e-13);

    // LU parity: real i64/u64 + complex u64
    let f_lu_i64 = SparseLu::new(lu_i64.as_view()).unwrap();
    let f_lu_u64 = SparseLu::new(lu_u64.as_view()).unwrap();
    let x_lu_i64 = f_lu_i64.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let x_lu_u64 = f_lu_u64.solve_vec(VectorView::from_slice(&rhs)).unwrap();

    assert!(max_diff_f64(x_lu_i64.as_slice(), x_lu_u64.as_slice()) < 1e-13);
    assert!(
        rel_residual(
            lu_i64.as_view(),
            ConjTrans::NoTrans,
            x_lu_i64.as_slice(),
            &rhs
        ) < 1e-13
    );

    let f_c64_u64 = SparseLu::new(c64_u64.as_view()).unwrap();
    let x_c64_u64 = f_c64_u64.solve_vec(VectorView::from_slice(&rhs_c)).unwrap();
    assert!(
        rel_residual(
            c64_u64.as_view(),
            ConjTrans::NoTrans,
            x_c64_u64.as_slice(),
            &rhs_c
        ) < 1e-13
    );

    // SparseQR parity: i64 vs u64
    let qr_rhs: Vec<f64> = (0..2 * n).map(|i| ((i as f64) * 0.21).cos()).collect();
    let f_qr_i64 = SparseQr::factor(qr_i64.as_view()).unwrap();
    let f_qr_u64 = SparseQr::factor(qr_u64.as_view()).unwrap();
    let x_qr_i64 = f_qr_i64.solve(&qr_rhs).unwrap();
    let x_qr_u64 = f_qr_u64.solve(&qr_rhs).unwrap();

    assert!(max_diff_f64(&x_qr_i64, &x_qr_u64) < 1e-13);
}

#[test]
fn negative_i64_indices_and_pointers_return_clean_structure_error() {
    // Negative first pointer
    let err = CompressedPattern::<i64>::new(Major::Col, 2, 2, vec![-1, 0, 1], vec![0]);
    assert_eq!(err.unwrap_err(), StructureError::IndexOverflow);

    // Negative interior pointer
    let err = CompressedPattern::<i64>::new(Major::Col, 2, 2, vec![0, -1, 1], vec![0]);
    assert_eq!(err.unwrap_err(), StructureError::IndexOverflow);

    // Negative final pointer
    let err = CompressedPattern::<i64>::new(Major::Row, 2, 2, vec![0, 1, -5], vec![0]);
    assert_eq!(err.unwrap_err(), StructureError::IndexOverflow);

    // Negative minor index
    let err = CompressedPattern::<i64>::new(Major::Col, 2, 2, vec![0, 1, 1], vec![-1]);
    assert_eq!(err.unwrap_err(), StructureError::IndexOverflow);

    // Negative i64::MIN minor index via CompressedMat::new
    let err = CompressedMat::<f64, i64>::new(
        Major::Col,
        3,
        3,
        vec![0, 1, 1, 1],
        vec![i64::MIN],
        vec![1.0],
    );
    assert_eq!(err.unwrap_err(), StructureError::IndexOverflow);

    // Non-monotonic positive i64 pointers still report NonMonotonicPointers
    let err = CompressedPattern::<i64>::new(Major::Col, 2, 2, vec![0, 2, 1], vec![0, 1]);
    assert_eq!(
        err.unwrap_err(),
        StructureError::NonMonotonicPointers {
            lane: 1,
            prev: 2,
            next: 1,
        }
    );

    // Verify `try_to_usize` contract directly
    assert_eq!((-1_i64).try_to_usize(), None);
    assert_eq!(i64::MIN.try_to_usize(), None);
    assert_eq!(0_i64.try_to_usize(), Some(0));
    assert_eq!(42_i64.try_to_usize(), Some(42));
    assert_eq!(42_u64.try_to_usize(), Some(42));

    #[cfg(feature = "serde")]
    {
        let bad_coo_json = r#"{"nrows":2,"ncols":2,"rows":[-1],"cols":[0],"vals":[1.0]}"#;
        let parsed: Result<Coo<f64, i64>, _> = serde_json::from_str(bad_coo_json);
        assert!(
            parsed.is_err(),
            "negative i64 COO row must fail deserialization"
        );

        let bad_pat_json = r#"{"major":"Col","nrows":2,"ncols":2,"ptrs":[0,1,1],"indices":[-2]}"#;
        let parsed_pat: Result<CompressedPattern<i64>, _> = serde_json::from_str(bad_pat_json);
        assert!(
            parsed_pat.is_err(),
            "negative i64 pattern index must fail deserialization"
        );
    }
}

#[test]
fn large_100k_node_i64_symbolic_and_telemetry_validation() {
    // 100,000-node sparse 5-point-like banded chain/ring graph with `i64` indices.
    let n = 100_000usize;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(3 * n);
    ptrs.push(0_i64);

    for col in 0..n {
        if col > 0 {
            indices.push((col - 1) as i64);
        }

        indices.push(col as i64);

        if col + 1 < n {
            indices.push((col + 1) as i64);
        }

        ptrs.push(indices.len() as i64);
    }

    let pattern = CompressedPattern::<i64>::new(Major::Col, n, n, ptrs, indices).unwrap();
    assert_eq!(pattern.nrows(), n);

    let sym_chol = SymbolicCholesky::analyze(
        &pattern,
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let tel_chol = sym_chol.memory_telemetry::<f64>();
    assert!(tel_chol.estimated_factor_bytes > 0);
    assert!(tel_chol.estimated_total_bytes >= tel_chol.estimated_factor_bytes);
    assert!(
        sym_chol
            .check_memory_budget::<f64>(MemoryBudget::unlimited())
            .is_ok()
    );

    let sym_lu = SymbolicLu::with_options(
        &pattern,
        SymbolicLuOptions {
            ordering: Ordering::Natural,
            use_btf: false,
        },
    )
    .unwrap();
    let tel_lu = sym_lu.memory_telemetry::<f64>();
    assert!(tel_lu.estimated_factor_bytes > 0);
    assert!(tel_lu.peak_front_bytes > 0);
    assert!(
        sym_lu
            .check_memory_budget::<f64>(MemoryBudget::with_max_total_bytes(
                MemoryBudget::unlimited(),
                tel_lu.estimated_total_bytes
            ))
            .is_ok()
    );
}

// ============================================================================
// 2. Front-buffer memory telemetry & `MemoryBudget` enforcement
// ============================================================================

fn assert_budget_checks<F>(tel: FrontMemoryTelemetry, check_fn: F)
where
    F: Fn(MemoryBudget) -> Result<FrontMemoryTelemetry, SolveError>,
{
    assert!(tel.estimated_factor_bytes > 0);
    assert!(tel.peak_front_bytes > 0);
    assert!(tel.peak_scratch_bytes > 0);
    assert_eq!(
        tel.estimated_total_bytes,
        tel.estimated_factor_bytes + tel.peak_scratch_bytes
    );
    assert!(tel.max_front_dim > 0);

    // Unlimited and exact limits succeed.
    assert!(!tel.exceeds_budget(MemoryBudget::unlimited()));
    assert_eq!(check_fn(MemoryBudget::unlimited()).unwrap(), tel);

    let exact_budget = MemoryBudget::unlimited()
        .with_max_factor_bytes(tel.estimated_factor_bytes)
        .with_max_front_bytes(tel.peak_front_bytes)
        .with_max_total_bytes(tel.estimated_total_bytes);
    assert!(!tel.exceeds_budget(exact_budget));
    assert_eq!(check_fn(exact_budget).unwrap(), tel);

    // Tight factor budget fails with exact required vs available bytes.
    let tight_factor =
        MemoryBudget::unlimited().with_max_factor_bytes(tel.estimated_factor_bytes - 1);
    assert!(tel.exceeds_budget(tight_factor));
    assert_eq!(
        check_fn(tight_factor).unwrap_err(),
        SolveError::InsufficientScratch {
            required_bytes: tel.estimated_factor_bytes,
            available_bytes: tel.estimated_factor_bytes - 1,
        }
    );

    // Tight front budget fails with exact required vs available bytes.
    let tight_front = MemoryBudget::unlimited().with_max_front_bytes(tel.peak_front_bytes - 1);
    assert!(tel.exceeds_budget(tight_front));
    assert_eq!(
        check_fn(tight_front).unwrap_err(),
        SolveError::InsufficientScratch {
            required_bytes: tel.peak_front_bytes,
            available_bytes: tel.peak_front_bytes - 1,
        }
    );

    // Tight total budget fails with exact required vs available bytes.
    let tight_total = MemoryBudget::unlimited().with_max_total_bytes(tel.estimated_total_bytes - 1);
    assert!(tel.exceeds_budget(tight_total));
    assert_eq!(
        check_fn(tight_total).unwrap_err(),
        SolveError::InsufficientScratch {
            required_bytes: tel.estimated_total_bytes,
            available_bytes: tel.estimated_total_bytes - 1,
        }
    );
}

#[test]
fn memory_telemetry_and_budget_enforcement_all_symbolic_solvers() {
    let mat = build_3d_grid::<usize>(6, 6, 6, 1.0, 0.0);

    // 1. SymbolicCholesky (supernodal & simplicial)
    let sym_chol_sn = SymbolicCholesky::analyze_with_supernodal(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::NestedDissection,
        },
        Some(true),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let tel_chol_f64 = sym_chol_sn.memory_telemetry::<f64>();
    let tel_chol_c64 = sym_chol_sn.memory_telemetry::<Complex<f64>>();
    assert!(tel_chol_sn_valid(&tel_chol_f64));
    assert!(tel_chol_c64.estimated_factor_bytes > tel_chol_f64.estimated_factor_bytes);
    assert!(tel_chol_c64.peak_front_bytes > tel_chol_f64.peak_front_bytes);
    assert_budget_checks(tel_chol_f64, |b| sym_chol_sn.check_memory_budget::<f64>(b));

    let sym_chol_simp = sym_chol_sn.with_supernodal(false);
    let tel_simp = sym_chol_simp.memory_telemetry::<f64>();
    assert_budget_checks(tel_simp, |b| sym_chol_simp.check_memory_budget::<f64>(b));

    // 2. SymbolicLu
    let sym_lu = SymbolicLu::with_options(
        mat.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::NestedDissection,
            use_btf: false,
        },
    )
    .unwrap();
    let tel_lu_f64 = sym_lu.memory_telemetry::<f64>();
    let tel_lu_c64 = sym_lu.memory_telemetry::<Complex<f64>>();
    assert!(tel_lu_c64.estimated_factor_bytes > tel_lu_f64.estimated_factor_bytes);
    assert!(tel_lu_c64.peak_front_bytes > tel_lu_f64.peak_front_bytes);
    assert_budget_checks(tel_lu_f64, |b| sym_lu.check_memory_budget::<f64>(b));

    // 3. SymbolicSparseQr
    let sym_qr = SymbolicSparseQr::analyze(mat.pattern()).unwrap();
    let tel_qr_f64 = sym_qr.memory_telemetry::<f64>();
    let tel_qr_c64 = sym_qr.memory_telemetry::<Complex<f64>>();
    assert!(tel_qr_f64.num_supernodes == sym_qr.num_fronts());
    assert!(tel_qr_c64.estimated_factor_bytes > tel_qr_f64.estimated_factor_bytes);
    assert!(tel_qr_c64.peak_front_bytes > tel_qr_f64.peak_front_bytes);
    assert_budget_checks(tel_qr_f64, |b| sym_qr.check_memory_budget::<f64>(b));
}

fn tel_chol_sn_valid(t: &FrontMemoryTelemetry) -> bool {
    t.num_supernodes > 0 && t.max_front_dim > 0 && t.peak_front_bytes > 0
}

// ============================================================================
// 3. Task-DAG parallel multifrontal Cholesky, LDLT, LU, and QR on 3D 16x16x16
// ============================================================================

#[test]
fn parallel_multifrontal_3d_laplacian_cholesky_ldlt_lu_parity() {
    let pool = ThreadPool::new(4);
    let par_exec = Executor::from_backend(&pool);

    // 16 × 16 × 16 = 4,096-node 3D 7-point Laplacian (single connected non-BTF block).
    let mat_spd = build_3d_grid::<usize>(16, 16, 16, 0.5, 0.0);
    let mat_unsym = build_3d_grid::<usize>(16, 16, 16, 0.5, 0.15);
    let n = mat_spd.nrows();
    assert_eq!(n, 4096);

    let rhs: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.13).sin() + 0.5 * ((i as f64) * 0.07).cos())
        .collect();

    // --- 3A. SparseCholesky (depth-6 supernodal etree task-DAG) ---
    let sym_chol = SymbolicCholesky::analyze(
        mat_spd.pattern(),
        CholeskyOptions {
            ordering: Ordering::NestedDissection,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    let mut buf_seq = MemBuffer::new(sym_chol.factor_scratch_req::<f64>(Executor::Seq));
    let mut buf_par = MemBuffer::new(sym_chol.factor_scratch_req::<f64>(par_exec));

    let t0 = Instant::now();
    let chol_seq =
        SparseCholesky::factor(mat_spd.as_view(), &sym_chol, Executor::Seq, &mut buf_seq).unwrap();
    let dt_chol_seq = t0.elapsed();

    let t1 = Instant::now();
    let chol_par =
        SparseCholesky::factor(mat_spd.as_view(), &sym_chol, par_exec, &mut buf_par).unwrap();
    let dt_chol_par = t1.elapsed();

    let x_chol_seq = chol_seq.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let x_chol_par = chol_par.solve_vec(VectorView::from_slice(&rhs)).unwrap();

    assert!(
        rel_residual(
            mat_spd.as_view(),
            ConjTrans::NoTrans,
            x_chol_par.as_slice(),
            &rhs
        ) < 1e-12
    );
    assert!(max_diff_f64(x_chol_seq.as_slice(), x_chol_par.as_slice()) < 1e-12);

    // --- 3B. SparseLdlt (depth-6 supernodal etree task-DAG) ---
    let t_ldlt_0 = Instant::now();
    let ldlt_seq =
        SparseLdlt::factor(mat_spd.as_view(), &sym_chol, Executor::Seq, &mut buf_seq).unwrap();
    let dt_ldlt_seq = t_ldlt_0.elapsed();

    let t_ldlt_1 = Instant::now();
    let ldlt_par =
        SparseLdlt::factor(mat_spd.as_view(), &sym_chol, par_exec, &mut buf_par).unwrap();
    let dt_ldlt_par = t_ldlt_1.elapsed();

    let x_ldlt_seq = ldlt_seq.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let x_ldlt_par = ldlt_par.solve_vec(VectorView::from_slice(&rhs)).unwrap();

    assert!(max_diff_f64(x_ldlt_seq.as_slice(), x_ldlt_par.as_slice()) < 1e-12);
    assert!(max_diff_f64(x_chol_seq.as_slice(), x_ldlt_par.as_slice()) < 1e-12);

    // --- 3C. SparseLu (single-block intra-block elimination-tree task-DAG) ---
    let sym_lu = SymbolicLu::with_options(
        mat_unsym.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::NestedDissection,
            use_btf: true,
        },
    )
    .unwrap();
    assert_eq!(
        sym_lu.num_blocks(),
        1,
        "3D grid is a single irreducible BTF block"
    );
    assert!(
        sym_lu.has_etree_parallelism(),
        "3D 16x16x16 single block must build an intra-block LuEtreeParallelPlan"
    );

    let mut lu_buf_seq = MemBuffer::new(sym_lu.factor_scratch_req::<f64>(Executor::Seq));
    let mut lu_buf_par = MemBuffer::new(sym_lu.factor_scratch_req::<f64>(par_exec));

    let t_lu_0 = Instant::now();
    let lu_seq = SparseLu::factor(
        mat_unsym.as_view(),
        &sym_lu,
        NumericLuOptions::default(),
        Executor::Seq,
        &mut lu_buf_seq,
    )
    .unwrap();
    let dt_lu_seq = t_lu_0.elapsed();

    let t_lu_1 = Instant::now();
    let lu_par = SparseLu::factor(
        mat_unsym.as_view(),
        &sym_lu,
        NumericLuOptions::default(),
        par_exec,
        &mut lu_buf_par,
    )
    .unwrap();
    let dt_lu_par = t_lu_1.elapsed();

    let x_lu_seq = lu_seq.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let x_lu_par = lu_par.solve_vec(VectorView::from_slice(&rhs)).unwrap();

    assert!(
        rel_residual(
            mat_unsym.as_view(),
            ConjTrans::NoTrans,
            x_lu_par.as_slice(),
            &rhs
        ) < 1e-12
    );
    assert!(max_diff_f64(x_lu_seq.as_slice(), x_lu_par.as_slice()) < 1e-11);

    // Also test zero-allocation parallel refactor on perturbed values!
    let mut mat_perturbed = mat_unsym.clone();
    for i in 0..n {
        if let Some(d) = mat_perturbed.get_mut(i, i) {
            *d += 0.25;
        }
    }

    let t_ref_seq = Instant::now();
    let lu_seq_ref = lu_seq
        .refactor(
            mat_perturbed.as_view(),
            Executor::Seq,
            MemStack::new(&mut lu_buf_seq),
        )
        .unwrap();
    let dt_ref_seq = t_ref_seq.elapsed();
    assert_eq!(lu_seq_ref.status(), Some(RefactorStatus::Reused));

    let t_ref_par = Instant::now();
    let lu_refactored = lu_par
        .refactor(
            mat_perturbed.as_view(),
            par_exec,
            MemStack::new(&mut lu_buf_par),
        )
        .unwrap();
    let dt_ref_par = t_ref_par.elapsed();
    assert_eq!(lu_refactored.status(), Some(RefactorStatus::Reused));

    let x_refac = lu_refactored
        .solve_vec(VectorView::from_slice(&rhs))
        .unwrap();
    assert!(
        rel_residual(
            mat_perturbed.as_view(),
            ConjTrans::NoTrans,
            x_refac.as_slice(),
            &rhs
        ) < 1e-12
    );

    eprintln!(
        "3D 16x16x16 (n=4096) timings: chol seq={dt_chol_seq:?} par={dt_chol_par:?} | \
         ldlt seq={dt_ldlt_seq:?} par={dt_ldlt_par:?} | \
         lu seq={dt_lu_seq:?} par={dt_lu_par:?} | \
         lu_refac seq={dt_ref_seq:?} par={dt_ref_par:?}"
    );

    // --- 3D. Complex single-block 3D grid with `i64` indices in parallel SparseLu ---
    let base_8 = build_3d_grid::<i64>(8, 8, 8, 1.0, 0.15);
    let n8 = base_8.nrows();
    let mut vals_c8 = Vec::with_capacity(base_8.nnz());
    for (r, c, &v) in base_8.iter() {
        vals_c8.push(if r == c {
            c64(v, 0.45)
        } else {
            c64(v, 0.05 * ((r + c) % 3) as f64)
        });
    }
    let mat_c8 = CompressedMat::from_pattern_and_values(base_8.pattern().clone(), vals_c8).unwrap();
    let sym_c8 = SymbolicLu::with_options(
        mat_c8.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::NestedDissection,
            use_btf: false,
        },
    )
    .unwrap();
    assert!(sym_c8.has_etree_parallelism());

    let mut c_buf_seq = MemBuffer::new(sym_c8.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    let mut c_buf_par = MemBuffer::new(sym_c8.factor_scratch_req::<Complex<f64>>(par_exec));
    let c_lu_seq = SparseLu::factor(
        mat_c8.as_view(),
        &sym_c8,
        NumericLuOptions::default(),
        Executor::Seq,
        &mut c_buf_seq,
    )
    .unwrap();
    let c_lu_par = SparseLu::factor(
        mat_c8.as_view(),
        &sym_c8,
        NumericLuOptions::default(),
        par_exec,
        &mut c_buf_par,
    )
    .unwrap();
    let rhs_c8: Vec<Complex<f64>> = (0..n8)
        .map(|i| c64(((i as f64) * 0.21).cos(), ((i as f64) * 0.37).sin()))
        .collect();
    let xc_seq = c_lu_seq.solve_vec(VectorView::from_slice(&rhs_c8)).unwrap();
    let xc_par = c_lu_par.solve_vec(VectorView::from_slice(&rhs_c8)).unwrap();
    assert!(max_diff_c64(xc_seq.as_slice(), xc_par.as_slice()) < 1e-11);
    assert!(
        rel_residual(
            mat_c8.as_view(),
            ConjTrans::NoTrans,
            xc_par.as_slice(),
            &rhs_c8
        ) < 1e-12
    );
}

#[test]
fn sparse_lu_parallel_etree_clean_fallback_on_indefinite_zero_diagonal_block() {
    let pool = ThreadPool::new(4);
    let par_exec = Executor::from_backend(&pool);

    // 8 × 8 × 8 = 512-node 3D grid with zero diagonals swapped across separator rows to force
    // pivoting fallback from restricted interior subtrees to sequential full pivoting!
    let base = build_3d_grid::<usize>(8, 8, 8, 1.0, 0.1);
    let n = base.nrows();

    // Create an invertible row-permuted version where rows `0` and `n - 1` are swapped
    // (making diagonal entry (0, 0) zero so interior subtree pivoting cannot pivot cleanly).
    let mut perm_rows: Vec<usize> = (0..n).collect();
    perm_rows.swap(0, n - 1);
    perm_rows.swap(10, n - 2);

    let mut coo = Coo::<f64, usize>::with_capacity(n, n, base.nnz());

    for (r, c, &v) in base.iter() {
        coo.push(perm_rows[r], c, v);
    }

    let mat = coo.compile_csc().unwrap().0;
    let sym = SymbolicLu::with_options(
        mat.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::NestedDissection,
            use_btf: false,
        },
    )
    .unwrap();

    let mut buf_par = MemBuffer::new(sym.factor_scratch_req::<f64>(par_exec));
    let lu_par = SparseLu::factor(
        mat.as_view(),
        &sym,
        NumericLuOptions::default(),
        par_exec,
        &mut buf_par,
    )
    .unwrap();

    let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).cos()).collect();
    let x = lu_par.solve_vec(VectorView::from_slice(&rhs)).unwrap();
    let res = rel_residual(mat.as_view(), ConjTrans::NoTrans, x.as_slice(), &rhs);
    assert!(
        res < 1e-12,
        "fallback to full pivoting must preserve O(n eps) backward stability, got res={res:e}"
    );
}

#[test]
fn parallel_multifrontal_sparse_qr_real_and_complex_parity() {
    let pool = ThreadPool::new(4);
    let par_exec = Executor::from_backend(&pool);

    // Construct an overdetermined 2D-grid-coupled least-squares matrix (`2n × n`, `n = 16 × 16 = 256`)
    // whose column elimination tree exposes independent parallel front subtrees!
    let nx = 16usize;
    let ny = 16usize;
    let n = nx * ny;
    let m = 2 * n;
    let idx = |x: usize, y: usize| y * nx + x;

    let mut coo_r = Coo::<f64, usize>::new(m, n);
    let mut coo_c = Coo::<Complex<f64>, u64>::new(m, n);

    for y in 0..ny {
        for x in 0..nx {
            let u = idx(x, y);
            coo_r.push(u, u, 4.0);
            coo_c.push(u, u, c64(4.0, 0.5));

            if x + 1 < nx {
                coo_r.push(u, idx(x + 1, y), -0.8);
                coo_c.push(u, idx(x + 1, y), c64(-0.8, 0.25));
            }
            if y + 1 < ny {
                coo_r.push(u, idx(x, y + 1), -0.7);
                coo_c.push(u, idx(x, y + 1), c64(-0.7, -0.3));
            }

            // Second overdetermined observation block coupling adjacent nodes
            coo_r.push(n + u, u, 1.5);
            coo_c.push(n + u, u, c64(1.5, -0.4));
            if x > 0 {
                coo_r.push(n + u, idx(x - 1, y), 0.35);
                coo_c.push(n + u, idx(x - 1, y), c64(0.35, 0.15));
            }
        }
    }

    let mat_r = coo_r.compile_csc().unwrap().0;
    let mat_c = coo_c.compile_csc().unwrap().0;

    let sym_r = SymbolicSparseQr::analyze(mat_r.pattern()).unwrap();
    assert!(
        sym_r.has_parallel_fronts(),
        "2D 16x16 overdetermined grid must expose parallel QR front subtrees"
    );

    let qr_seq = SparseQr::factor_with_symbolic(mat_r.as_view(), &sym_r).unwrap();
    let qr_par = SparseQr::factor_with_symbolic_executor(
        mat_r.as_view(),
        &sym_r,
        SparseQrOptions::default(),
        par_exec,
    )
    .unwrap();

    assert_eq!(qr_seq.rank(), n);
    assert_eq!(qr_par.rank(), n);
    assert_eq!(qr_seq.r_nnz(), qr_par.r_nnz());

    // Exact consistency check on least-squares solution & residual norm
    let rhs_r: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.17).sin()).collect();
    let mut x_seq = vec![0.0; n];
    let mut x_par = vec![0.0; n];
    let res_seq = qr_seq.solve_into(&rhs_r, &mut x_seq).unwrap();
    let res_par = qr_par.solve_into(&rhs_r, &mut x_par).unwrap();

    assert!(max_diff_f64(&x_seq, &x_par) < 1e-13);
    assert!((res_seq - res_par).abs() < 1e-13);

    // Normal-equations optimality check: `A^T (A x - b) == 0` to machine precision!
    let mut ax_minus_b = vec![0.0; m];
    spmv(
        mat_r.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_par),
        VectorViewMut::from_slice(&mut ax_minus_b),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    for i in 0..m {
        ax_minus_b[i] -= rhs_r[i];
    }
    let mut grad = vec![0.0; n];
    spmv(
        mat_r.as_view(),
        ConjTrans::Trans,
        VectorView::from_slice(&ax_minus_b),
        VectorViewMut::from_slice(&mut grad),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let grad_inf = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        grad_inf < 1e-12,
        "normal-equation optimality error={grad_inf:e}"
    );

    // Verify `R^T R == P^T A^T A P` (equivalent to exact `Q^T Q = I` orthogonality!)
    let r_par = qr_par.r_factor();
    let col_perm = qr_par.col_perm();
    let probe: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.31).sin() + 0.25).collect();
    let mut r_probe = vec![0.0; n];
    spmv(
        r_par.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&probe),
        VectorViewMut::from_slice(&mut r_probe),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let mut rtr_probe = vec![0.0; n];
    spmv(
        r_par.as_view(),
        ConjTrans::Trans,
        VectorView::from_slice(&r_probe),
        VectorViewMut::from_slice(&mut rtr_probe),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let mut p_probe = vec![0.0; n];
    for (ord_c, &orig_c) in col_perm.iter().enumerate() {
        p_probe[orig_c] = probe[ord_c];
    }
    let mut a_p_probe = vec![0.0; m];
    spmv(
        mat_r.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&p_probe),
        VectorViewMut::from_slice(&mut a_p_probe),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let mut ata_p_probe = vec![0.0; n];
    spmv(
        mat_r.as_view(),
        ConjTrans::Trans,
        VectorView::from_slice(&a_p_probe),
        VectorViewMut::from_slice(&mut ata_p_probe),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let pt_ata_p_probe: Vec<f64> = col_perm.iter().map(|&orig_c| ata_p_probe[orig_c]).collect();
    assert!(
        max_diff_f64(&rtr_probe, &pt_ata_p_probe) < 1e-11,
        "R^T R must equal P^T A^T A P (verifying Q^T Q = I)"
    );

    // Also test workspace parallel executor!
    let mut ws = SparseQrWorkspace::<f64>::new();
    let qr_ws_par = ws.factor_with_executor(mat_r.as_view(), par_exec).unwrap();
    let x_ws = qr_ws_par.solve(&rhs_r).unwrap();
    assert!(max_diff_f64(&x_seq, &x_ws) < 1e-13);

    // Complex parallel QR parity (`Complex<f64>` with `u64` indices)
    let qr_c_seq = SparseQr::factor(mat_c.as_view()).unwrap();
    let qr_c_par = SparseQr::factor_with_executor(mat_c.as_view(), par_exec).unwrap();
    let rhs_c: Vec<Complex<f64>> = (0..m)
        .map(|i| c64(((i as f64) * 0.23).cos(), ((i as f64) * 0.31).sin()))
        .collect();
    let x_c_seq = qr_c_seq.solve(&rhs_c).unwrap();
    let x_c_par = qr_c_par.solve(&rhs_c).unwrap();
    assert!(max_diff_c64(&x_c_seq, &x_c_par) < 1e-13);
}

// ============================================================================
// 4. Exhaustive Zero-Overhead Transpose / Adjoint Solves Across All 5 Solvers
// ============================================================================

#[test]
fn adjoint_and_transpose_solves_sparse_lu_and_staged_lu_real_and_complex() {
    let n = 18usize;

    // Non-symmetric real matrix with multi-block coupling + unsymmetric entries.
    let mut coo_r = Coo::<f64, usize>::new(n, n);
    let mut coo_c = Coo::<Complex<f64>, usize>::new(n, n);

    for i in 0..n {
        let d = 5.0 + 0.3 * (i as f64);
        coo_r.push(i, i, d);
        coo_c.push(i, i, c64(d, 1.2 - 0.1 * (i as f64)));

        if i + 1 < n {
            coo_r.push(i, i + 1, -1.4);
            coo_r.push(i + 1, i, 0.7);
            coo_c.push(i, i + 1, c64(-1.4, 0.85));
            coo_c.push(i + 1, i, c64(0.7, -0.45));
        }

        if i + 3 < n {
            coo_r.push(i, i + 3, 0.55);
            coo_r.push(i + 3, i, -0.9);
            coo_c.push(i, i + 3, c64(0.55, -0.6));
            coo_c.push(i + 3, i, c64(-0.9, 0.35));
        }
    }

    let a_r = coo_r.compile_csc().unwrap().0;
    let a_c = coo_c.compile_csc().unwrap().0;

    let b_r: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41 + 0.2).sin()).collect();
    let b_c: Vec<Complex<f64>> = (0..n)
        .map(|i| c64(((i as f64) * 0.33).cos(), ((i as f64) * 0.57).sin()))
        .collect();

    // --- 4A. SparseLu (real & complex) ---
    let lu_r = SparseLu::new(a_r.as_view()).unwrap();
    let lu_c = SparseLu::new(a_c.as_view()).unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        // Real reference vs reused factor
        let op_r = explicit_op_csc(a_r.as_view(), mode);
        let x_ref_r = SparseLu::new(op_r.as_view())
            .unwrap()
            .solve_vec(VectorView::from_slice(&b_r))
            .unwrap();

        let x_vec = lu_r
            .solve_vec_trans(mode, VectorView::from_slice(&b_r))
            .unwrap();
        assert!(max_diff_f64(x_ref_r.as_slice(), x_vec.as_slice()) < 1e-13);

        let mut x_into = vec![0.0; n];
        lu_r.solve_trans_into(mode, &b_r, &mut x_into).unwrap();
        assert!(max_diff_f64(x_ref_r.as_slice(), &x_into) < 1e-13);

        // Zero-alloc fixed-stack in-place slice solve
        let mut x_in_place = b_r.clone();
        let mut stack_buf =
            MemBuffer::new(lu_r.symbolic().solve_scratch_req::<f64>(1, Executor::Seq));
        lu_r.solve_slice_trans_in_place(
            &mut x_in_place,
            mode,
            Executor::Seq,
            MemStack::new(&mut stack_buf),
        )
        .unwrap();
        assert!(max_diff_f64(x_ref_r.as_slice(), &x_in_place) < 1e-13);

        // Complex reference vs reused factor
        let op_c = explicit_op_csc(a_c.as_view(), mode);
        let x_ref_c = SparseLu::new(op_c.as_view())
            .unwrap()
            .solve_vec(VectorView::from_slice(&b_c))
            .unwrap();

        let x_vec_c = lu_c
            .solve_vec_trans(mode, VectorView::from_slice(&b_c))
            .unwrap();
        assert!(max_diff_c64(x_ref_c.as_slice(), x_vec_c.as_slice()) < 1e-13);

        let mut x_in_place_c = b_c.clone();
        let mut stack_buf_c = MemBuffer::new(
            lu_c.symbolic()
                .solve_scratch_req::<Complex<f64>>(1, Executor::Seq),
        );
        lu_c.solve_slice_trans_in_place(
            &mut x_in_place_c,
            mode,
            Executor::Seq,
            MemStack::new(&mut stack_buf_c),
        )
        .unwrap();
        assert!(max_diff_c64(x_ref_c.as_slice(), &x_in_place_c) < 1e-13);
    }

    // Verify `solve_vec_conj_trans` explicitly matches `ConjTrans::ConjTrans` and differs from `Trans`!
    let x_t = lu_c
        .solve_vec_trans(ConjTrans::Trans, VectorView::from_slice(&b_c))
        .unwrap();
    let x_h = lu_c
        .solve_vec_conj_trans(VectorView::from_slice(&b_c))
        .unwrap();
    assert!(
        max_diff_c64(x_t.as_slice(), x_h.as_slice()) > 1e-2,
        "complex non-Hermitian Trans and ConjTrans solutions must be distinct"
    );

    // --- 4B. StagedSparseLu (real & complex, static + mutable Schur complement) ---
    let mut mutable_mask = vec![false; n];
    for slot in mutable_mask.iter_mut().skip(n - 6) {
        *slot = true;
    }

    let mut staged_ws_r =
        StagedLuWorkspace::<f64>::analyze(a_r.pattern(), &mutable_mask, LuOptions::default())
            .unwrap();
    let mut staged_buf_r = MemBuffer::new(StackReq::EMPTY);
    let staged_r = staged_ws_r
        .factor(a_r.as_view(), (Executor::Seq, &mut staged_buf_r))
        .unwrap();

    let mut staged_ws_c = StagedLuWorkspace::<Complex<f64>>::analyze(
        a_c.pattern(),
        &mutable_mask,
        LuOptions::default(),
    )
    .unwrap();
    let mut staged_buf_c = MemBuffer::new(StackReq::EMPTY);
    let staged_c = staged_ws_c
        .factor(a_c.as_view(), (Executor::Seq, &mut staged_buf_c))
        .unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let op_r = explicit_op_csc(a_r.as_view(), mode);
        let x_ref_r = SparseLu::new(op_r.as_view())
            .unwrap()
            .solve_vec(VectorView::from_slice(&b_r))
            .unwrap();

        let x_st_r = staged_r
            .solve_vec_trans(mode, VectorView::from_slice(&b_r))
            .unwrap();
        assert!(max_diff_f64(x_ref_r.as_slice(), x_st_r.as_slice()) < 1e-13);

        let mut x_into_r = vec![0.0; n];
        staged_r
            .solve_trans_into(mode, &b_r, &mut x_into_r)
            .unwrap();
        assert!(max_diff_f64(x_ref_r.as_slice(), &x_into_r) < 1e-13);

        let op_c = explicit_op_csc(a_c.as_view(), mode);
        let x_ref_c = SparseLu::new(op_c.as_view())
            .unwrap()
            .solve_vec(VectorView::from_slice(&b_c))
            .unwrap();

        let x_st_c = staged_c
            .solve_vec_trans(mode, VectorView::from_slice(&b_c))
            .unwrap();
        assert!(max_diff_c64(x_ref_c.as_slice(), x_st_c.as_slice()) < 1e-13);

        let mut x_slice_c = b_c.clone();
        let mut s_buf = MemBuffer::new(staged_c.solve_scratch_req(Executor::Seq));
        staged_c
            .solve_slice_trans_in_place(
                &mut x_slice_c,
                mode,
                Executor::Seq,
                MemStack::new(&mut s_buf),
            )
            .unwrap();
        assert!(max_diff_c64(x_ref_c.as_slice(), &x_slice_c) < 1e-13);
    }
}

#[test]
fn adjoint_and_transpose_solves_batch_refactor_tape_real_and_complex_soa() {
    let n = 14usize;
    // Batch size 25 exercises SOA_TILE_WIDE (16) + SOA_TILE (8) + scalar strided tail (1)!
    let batch_size = 25usize;
    let stride = 28usize;

    // Build a nominal non-symmetric sparse pattern (including off-diagonal coupling & fill-in).
    let mut coo_nom = Coo::<f64, usize>::new(n, n);

    for i in 0..n {
        coo_nom.push(i, i, 6.0 + 0.2 * (i as f64));
        if i + 1 < n {
            coo_nom.push(i, i + 1, -1.3);
            coo_nom.push(i + 1, i, 0.8);
        }
        if i + 3 < n {
            coo_nom.push(i, i + 3, 0.6);
            coo_nom.push(i + 3, i, -0.95);
        }
    }

    let nom_mat = coo_nom.compile_csc().unwrap().0;
    let tape = BatchRefactorTape::compile_from_sparse(nom_mat.as_view()).unwrap();
    let pat_slots = tape.map_pattern_slots(nom_mat.pattern()).unwrap();

    // --- 4C.1 Real f64 SoA batch ---
    let mut lane_mats_r: Vec<CompressedMat<f64, usize>> = Vec::with_capacity(batch_size);
    let mut slots_r = vec![0.0_f64; tape.num_slots() * stride];

    for lane in 0..batch_size {
        let mut mat = nom_mat.clone();
        let scale = 1.0 + 0.05 * (lane as f64);

        for (k, v) in mat.values_mut().iter_mut().enumerate() {
            *v *= scale + 0.01 * ((k % 7) as f64);
        }

        tape.scatter_compressed_lane(&pat_slots, mat.values(), &mut slots_r, lane, stride)
            .unwrap();
        lane_mats_r.push(mat);
    }

    let mut ok_lanes = vec![false; batch_size];
    let ok_count = tape
        .factor_soa(
            &mut slots_r,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_lanes,
        )
        .unwrap();
    assert_eq!(ok_count, batch_size);

    let mut rhs_orig_r = vec![0.0_f64; n * stride];
    for r in 0..n {
        for lane in 0..batch_size {
            rhs_orig_r[r * stride + lane] = ((r * 3 + lane) as f64 * 0.29).sin() + 0.5;
        }
    }

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut rhs_piv = vec![0.0_f64; n * stride];
        let mut sol_orig = vec![0.0_f64; n * stride];

        tape.permute_rhs_soa_trans(mode, &rhs_orig_r, &mut rhs_piv, batch_size, stride)
            .unwrap();
        let solved = tape
            .solve_pivoted_soa_trans(
                mode,
                &slots_r,
                &mut rhs_piv,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_lanes,
            )
            .unwrap();
        assert_eq!(solved, batch_size);
        tape.unpermute_sol_soa_trans(mode, &rhs_piv, &mut sol_orig, batch_size, stride)
            .unwrap();

        for lane in 0..batch_size {
            let b_lane: Vec<f64> = (0..n).map(|r| rhs_orig_r[r * stride + lane]).collect();
            let x_lane: Vec<f64> = (0..n).map(|r| sol_orig[r * stride + lane]).collect();
            let res = rel_residual(lane_mats_r[lane].as_view(), mode, &x_lane, &b_lane);
            assert!(
                res < 1e-13,
                "real BatchRefactorTape mode={mode:?} lane={lane} residual={res:e}"
            );
        }
    }

    // Single-lane convenience solve_single_trans check on lane 0
    let mut single_slots = vec![0.0_f64; tape.num_slots()];
    tape.scatter_compressed_lane(&pat_slots, lane_mats_r[0].values(), &mut single_slots, 0, 1)
        .unwrap();
    assert!(
        tape.factor_single(&mut single_slots, DEFAULT_TAPE_MIN_PIVOT)
            .unwrap()
    );
    let b0: Vec<f64> = (0..n).map(|r| rhs_orig_r[r * stride]).collect();
    let mut x0 = vec![0.0_f64; n];
    assert!(
        tape.solve_single_trans(
            ConjTrans::Trans,
            &single_slots,
            &b0,
            &mut x0,
            DEFAULT_TAPE_MIN_PIVOT
        )
        .unwrap()
    );
    assert!(rel_residual(lane_mats_r[0].as_view(), ConjTrans::Trans, &x0, &b0) < 1e-13);

    // --- 4C.2 Complex planar-SoA batch (NoTrans, Trans, AND ConjTrans!) ---
    let mut lane_mats_c: Vec<CompressedMat<Complex<f64>, usize>> = Vec::with_capacity(batch_size);
    let mut slots_re = vec![0.0_f64; tape.num_slots() * stride];
    let mut slots_im = vec![0.0_f64; tape.num_slots() * stride];

    for lane in 0..batch_size {
        let mut vals_c = Vec::with_capacity(nom_mat.nnz());
        let freq = 0.4 + 0.08 * (lane as f64);

        for (k, &vr) in nom_mat.values().iter().enumerate() {
            let vi = freq * (if k % 2 == 0 { 0.7 } else { -0.9 }) * (1.0 + 0.05 * (k % 5) as f64);
            vals_c.push(c64(vr * (1.0 + 0.03 * lane as f64), vi));
        }

        let mat_c =
            CompressedMat::from_pattern_and_values(nom_mat.pattern().clone(), vals_c).unwrap();
        tape.scatter_compressed_lane_complex(
            &pat_slots,
            mat_c.values(),
            &mut slots_re,
            &mut slots_im,
            lane,
            stride,
        )
        .unwrap();
        lane_mats_c.push(mat_c);
    }

    let ok_c = tape
        .factor_soa_complex(
            &mut slots_re,
            &mut slots_im,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_lanes,
        )
        .unwrap();
    assert_eq!(ok_c, batch_size);

    let mut rhs_orig_re = vec![0.0_f64; n * stride];
    let mut rhs_orig_im = vec![0.0_f64; n * stride];
    for r in 0..n {
        for lane in 0..batch_size {
            rhs_orig_re[r * stride + lane] = ((r * 5 + lane) as f64 * 0.23).cos();
            rhs_orig_im[r * stride + lane] = ((r * 7 + lane) as f64 * 0.19).sin();
        }
    }

    let mut sol_trans_lane0 = Vec::new();
    let mut sol_conj_lane0 = Vec::new();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut rhs_piv_re = vec![0.0_f64; n * stride];
        let mut rhs_piv_im = vec![0.0_f64; n * stride];
        let mut sol_orig_re = vec![0.0_f64; n * stride];
        let mut sol_orig_im = vec![0.0_f64; n * stride];

        tape.permute_rhs_soa_complex_trans(
            mode,
            &rhs_orig_re,
            &rhs_orig_im,
            &mut rhs_piv_re,
            &mut rhs_piv_im,
            batch_size,
            stride,
        )
        .unwrap();

        let solved = tape
            .solve_pivoted_soa_complex_trans(
                mode,
                &slots_re,
                &slots_im,
                &mut rhs_piv_re,
                &mut rhs_piv_im,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_lanes,
            )
            .unwrap();
        assert_eq!(solved, batch_size);

        tape.unpermute_sol_soa_complex_trans(
            mode,
            &rhs_piv_re,
            &rhs_piv_im,
            &mut sol_orig_re,
            &mut sol_orig_im,
            batch_size,
            stride,
        )
        .unwrap();

        for lane in 0..batch_size {
            let b_lane: Vec<Complex<f64>> = (0..n)
                .map(|r| {
                    c64(
                        rhs_orig_re[r * stride + lane],
                        rhs_orig_im[r * stride + lane],
                    )
                })
                .collect();
            let x_lane: Vec<Complex<f64>> = (0..n)
                .map(|r| {
                    c64(
                        sol_orig_re[r * stride + lane],
                        sol_orig_im[r * stride + lane],
                    )
                })
                .collect();

            let res = rel_residual(lane_mats_c[lane].as_view(), mode, &x_lane, &b_lane);
            assert!(
                res < 1e-13,
                "complex BatchRefactorTape mode={mode:?} lane={lane} residual={res:e}"
            );

            if lane == 0 && mode == ConjTrans::Trans {
                sol_trans_lane0 = x_lane;
            } else if lane == 0 && mode == ConjTrans::ConjTrans {
                sol_conj_lane0 = x_lane;
            }
        }
    }

    assert!(
        max_diff_c64(&sol_trans_lane0, &sol_conj_lane0) > 1e-2,
        "complex Trans and ConjTrans taped solutions must differ on non-real factors"
    );
}

#[test]
fn adjoint_and_transpose_solves_cholesky_and_ldlt_real_and_complex_hermitian() {
    let n = 24usize;

    // 1. Complex Hermitian Positive-Definite matrix (`A = Aᴴ != Aᵀ` because off-diagonals have nonzero imag!)
    let mut coo_hpd = Coo::<Complex<f64>, usize>::new(n, n);
    // 2. Complex Hermitian Indefinite matrix with zero-diagonal saddle-point / 2x2 Bunch-Kaufman blocks!
    let mut coo_hindef = Coo::<Complex<f64>, usize>::new(n, n);

    for i in 0..n {
        coo_hpd.push(i, i, c64(8.0 + 0.1 * (i as f64), 0.0));

        // Indefinite diagonal: positive, negative, and explicit 0.0 pivots triggering 2x2 BK!
        let d_indef = if i % 6 == 2 {
            0.0
        } else if i % 2 == 0 {
            5.0
        } else {
            -4.5
        };
        coo_hindef.push(i, i, c64(d_indef, 0.0));

        if i + 1 < n {
            let off = c64(-1.1, 0.85);
            coo_hpd.push(i, i + 1, off);
            coo_hpd.push(i + 1, i, off.conj());

            let off_indef = c64(1.3, -0.95);
            coo_hindef.push(i, i + 1, off_indef);
            coo_hindef.push(i + 1, i, off_indef.conj());
        }

        if i + 4 < n {
            let off = c64(0.45, -0.7);
            coo_hpd.push(i, i + 4, off);
            coo_hpd.push(i + 4, i, off.conj());

            coo_hindef.push(i, i + 4, off);
            coo_hindef.push(i + 4, i, off.conj());
        }
    }

    let hpd = coo_hpd.compile_csc().unwrap().0;
    let hindef = coo_hindef.compile_csc().unwrap().0;

    let rhs_c: Vec<Complex<f64>> = (0..n)
        .map(|i| c64(((i as f64) * 0.43).sin(), ((i as f64) * 0.27).cos()))
        .collect();
    let rhs_mat_data: Vec<Complex<f64>> = (0..(2 * n))
        .map(|i| c64(((i as f64) * 0.19).cos(), ((i as f64) * 0.37).sin()))
        .collect();
    let rhs_mat = MatrixView::from_col_major(&rhs_mat_data, n, 2).unwrap();

    // Test BOTH simplicial AND supernodal SparseCholesky!
    for force_supernodal in [false, true] {
        let sym = SymbolicCholesky::analyze_with_supernodal(
            hpd.pattern(),
            CholeskyOptions::default(),
            Some(force_supernodal),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<Complex<f64>>(Executor::Seq));
        let chol = SparseCholesky::factor(hpd.as_view(), &sym, Executor::Seq, &mut fbuf).unwrap();

        let mut x_trans_saved = Vec::new();
        let mut x_conj_saved = Vec::new();

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let op_hpd = explicit_op_csc(hpd.as_view(), mode);
            let lu_ref = SparseLu::new(op_hpd.as_view()).unwrap();
            let x_ref = lu_ref.solve_vec(VectorView::from_slice(&rhs_c)).unwrap();

            let x_v = chol
                .solve_vec_trans(mode, VectorView::from_slice(&rhs_c))
                .unwrap();
            assert!(
                max_diff_c64(x_ref.as_slice(), x_v.as_slice()) < 1e-13,
                "SparseCholesky(supernodal={force_supernodal}) mode={mode:?} mismatch"
            );

            // Zero-alloc fixed-stack in-place slice solve
            let mut x_slice = rhs_c.clone();
            let mut sbuf = MemBuffer::new(sym.solve_scratch_req::<Complex<f64>>(1, Executor::Seq));
            chol.solve_slice_trans_in_place(
                &mut x_slice,
                mode,
                Executor::Seq,
                MemStack::new(&mut sbuf),
            )
            .unwrap();
            assert!(max_diff_c64(x_ref.as_slice(), &x_slice) < 1e-13);

            // Multi-RHS block solve_trans / solve_conj_trans
            let x_blk = if mode == ConjTrans::ConjTrans {
                chol.solve_conj_trans(rhs_mat).unwrap()
            } else {
                chol.solve_trans(mode, rhs_mat).unwrap()
            };
            let x_blk_ref = lu_ref.solve(rhs_mat).unwrap();
            for col in 0..2 {
                for row in 0..n {
                    assert!(
                        (x_blk[(row, col)] - x_blk_ref[(row, col)]).abs() < 1e-13,
                        "multi-RHS mismatch supernodal={force_supernodal} mode={mode:?}"
                    );
                }
            }

            if mode == ConjTrans::Trans {
                x_trans_saved = x_slice;
            } else if mode == ConjTrans::ConjTrans {
                x_conj_saved = x_slice;
            }
        }

        // Critical check: for complex Hermitian `A = Aᴴ != Aᵀ`, `Trans` (`Aᵀ = conj(A)`)
        // MUST give a different answer from `ConjTrans` (`Aᴴ = A`)!
        assert!(
            max_diff_c64(&x_trans_saved, &x_conj_saved) > 1e-2,
            "complex Hermitian Trans must solve conj(A) x = b, distinct from Aᴴ x = b"
        );
    }

    // Test SparseLdlt on BOTH complex Hermitian PD (supernodal) AND complex Hermitian indefinite (2x2 BK)!
    let ldlt_indef = SparseLdlt::new(hindef.as_view()).unwrap();
    let mut x_t_indef = Vec::new();
    let mut x_h_indef = Vec::new();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let op_h = explicit_op_csc(hindef.as_view(), mode);
        let x_ref = SparseLu::new(op_h.as_view())
            .unwrap()
            .solve_vec(VectorView::from_slice(&rhs_c))
            .unwrap();

        let x_v = ldlt_indef
            .solve_vec_trans(mode, VectorView::from_slice(&rhs_c))
            .unwrap();
        assert!(
            max_diff_c64(x_ref.as_slice(), x_v.as_slice()) < 1e-12,
            "SparseLdlt complex Hermitian indefinite mode={mode:?} mismatch"
        );

        let mut x_slice = rhs_c.clone();
        let mut sbuf = MemBuffer::new(
            ldlt_indef
                .symbolic()
                .solve_scratch_req::<Complex<f64>>(1, Executor::Seq),
        );
        ldlt_indef
            .solve_slice_trans_in_place(&mut x_slice, mode, Executor::Seq, MemStack::new(&mut sbuf))
            .unwrap();
        assert!(max_diff_c64(x_ref.as_slice(), &x_slice) < 1e-12);

        if mode == ConjTrans::Trans {
            x_t_indef = x_slice;
        } else if mode == ConjTrans::ConjTrans {
            x_h_indef = x_slice;
        }
    }

    assert!(
        max_diff_c64(&x_t_indef, &x_h_indef) > 1e-2,
        "complex Hermitian indefinite LDLT Trans and ConjTrans must differ"
    );

    // Real symmetric SPD & indefinite LDLT / Cholesky Trans/ConjTrans verification
    let spd_real = build_3d_grid::<usize>(4, 4, 4, 1.0, 0.0);
    let rhs_real: Vec<f64> = (0..spd_real.nrows())
        .map(|i| ((i as f64) * 0.25).sin() + 1.0)
        .collect();
    let chol_r = SparseCholesky::new(spd_real.as_view()).unwrap();
    let ldlt_r = SparseLdlt::new(spd_real.as_view()).unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let xc = chol_r
            .solve_vec_trans(mode, VectorView::from_slice(&rhs_real))
            .unwrap();
        let xl = ldlt_r
            .solve_vec_trans(mode, VectorView::from_slice(&rhs_real))
            .unwrap();
        assert!(rel_residual(spd_real.as_view(), mode, xc.as_slice(), &rhs_real) < 1e-13);
        assert!(rel_residual(spd_real.as_view(), mode, xl.as_slice(), &rhs_real) < 1e-13);
    }
}
