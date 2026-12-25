//! Tests for first-class compressed sparse matrix operations, parallel CSR SpMV,
//! MC64 weighted analysis without BTF (including retained equilibration scales),
//! `PatternValues` `LinOp` integration, and flat COLAMD `SparseQr`.
use gemmstone_core::{
    Accum, Complex, ConjTrans, Executor, IdentityPreconditioner, Major, MemBuffer, MemStack,
    NumericError, SolveError, StructureError, VectorView, VectorViewMut,
};
use gemmstone_krylov::{Cg, IterativeOptions};
use gemmstone_scheduler::{
    CancelToken, HardwareTopology, JobPriority, SchedulerPolicy, WorkScheduler,
    with_ambient_context,
};
use gemmstone_sparse::{
    CompressedMat, CompressedPattern, Coo, LuOptions, Mat, Ordering, PatternBuilder, SparseLu,
    SparseQr, SymbolicLu, SymbolicLuOptions, spmv, spmv_with_executor,
};
use std::sync::{Arc, atomic::AtomicBool};

#[test]
fn compressed_conversion_lookup_iter_and_algebraic_ops() {
    let mut coo = Coo::<Complex<f64>, u32>::new(4, 3);
    let c = Complex::from_cartesian;
    coo.push(0, 0, c(2.0, 1.0));
    coo.push(0, 2, c(-1.0, 0.5));
    coo.push(2, 1, c(3.0, -2.0));
    coo.push(3, 0, c(0.5, 0.25));
    // Note row 1 is intentionally empty to exercise empty-lane iteration!

    let (csc, _) = coo.compile_csc().unwrap();
    let csr = csc.to_csr().unwrap();
    assert_eq!(csr.major(), Major::Row);
    assert_eq!(csr.to_csc().unwrap(), csc);
    assert_eq!(csc.pattern().to_csr().unwrap(), *csr.pattern());
    assert_eq!(csc.pattern().to_csc().unwrap(), *csc.pattern());

    // Exact lookup and iteration across empty lanes.
    assert_eq!(csc.get(0, 0), Some(&c(2.0, 1.0)));
    assert_eq!(csc.get(1, 0), None);
    assert_eq!(csc.get(9, 0), None);
    assert_eq!(csr.get(2, 1), Some(&c(3.0, -2.0)));
    assert_eq!(csr.get(1, 1), None);

    let csc_entries: Vec<_> = csc.iter().map(|(r, col, &v)| (r, col, v)).collect();
    let mut csr_entries: Vec<_> = csr.iter().map(|(r, col, &v)| (r, col, v)).collect();
    assert_eq!(csc.iter().len(), 4);
    assert_eq!(csr.iter().len(), 4);
    let mut csc_sorted = csc_entries.clone();
    csc_sorted.sort_by_key(|&(r, col, _)| (r, col));
    csr_entries.sort_by_key(|&(r, col, _)| (r, col));
    assert_eq!(csc_sorted, csr_entries);

    // Dense roundtrip via `try_to_dense` and `from_dense` / `from_dense_with_tol`.
    let dense = csc.try_to_dense().unwrap();
    assert_eq!(dense, csr.try_to_dense().unwrap());
    let from_d_csc =
        CompressedMat::<Complex<f64>, u32>::from_dense(dense.view(), Major::Col).unwrap();
    let from_d_csr =
        CompressedMat::<Complex<f64>, u32>::from_dense(dense.view(), Major::Row).unwrap();
    assert_eq!(from_d_csc, csc);
    assert_eq!(from_d_csr, csr);

    let pruned =
        CompressedMat::<Complex<f64>, u32>::from_dense_with_tol(dense.view(), Major::Row, 1.5)
            .unwrap();
    assert_eq!(pruned.nnz(), 2); // (0,0) has |2+i|≈2.236 and (2,1) has |3-2i|≈3.606

    // Overflowing dense conversion returns Err instead of panicking.
    let huge =
        CompressedPattern::<usize>::new(Major::Col, usize::MAX / 2, 4, vec![0, 0, 0, 0, 0], vec![])
            .unwrap();
    let huge_mat = CompressedMat::<f64, usize>::zeros_with_pattern(huge);
    assert!(huge_mat.try_to_dense().is_err());

    // `pattern_and_values_mut`, `get_mut`, `conjugate`, `scale`, `axpy`, `scale_rows_cols`.
    let mut m = csc.clone();
    {
        let (pat, vals) = m.pattern_and_values_mut();
        assert_eq!(pat.nnz(), vals.len());
        vals[0] += c(1.0, 0.0);
    }
    assert_eq!(m.get(0, 0), Some(&c(3.0, 1.0)));
    *m.get_mut(0, 0).unwrap() = c(2.0, 1.0);
    assert_eq!(m, csc);

    let conj_m = m.conjugated();
    assert_eq!(conj_m.get(0, 0), Some(&c(2.0, -1.0)));
    assert_eq!(conj_m.get(2, 1), Some(&c(3.0, 2.0)));

    m.scale(c(2.0, 0.0));
    m.axpy(c(-1.0, 0.0), csc.as_view()).unwrap();
    assert_eq!(m, csc);
    assert_eq!(
        m.axpy(c(1.0, 0.0), csr.as_view()),
        Err(StructureError::WrongMajor {
            expected: Major::Col,
            actual: Major::Row,
        })
    );

    let mut scaled_csc = csc.clone();
    let mut scaled_csr = csr.clone();
    let rs = [2.0_f64, 3.0, 0.5, 4.0];
    let cs = [0.25_f64, 5.0, 2.0];
    scaled_csc.scale_rows_cols(&rs, &cs).unwrap();
    scaled_csr.scale_rows_cols(&rs, &cs).unwrap();
    assert_eq!(
        scaled_csc.try_to_dense().unwrap(),
        scaled_csr.try_to_dense().unwrap()
    );
    assert_eq!(scaled_csc.get(2, 1), Some(&c(3.0 * 2.5, -2.0 * 2.5)));
}

#[test]
fn add_diag_try_add_and_spgemm_match_dense_across_all_orientations() {
    let mut coo_a = Coo::<f64, u32>::new(4, 4);
    coo_a.push(0, 1, 2.0);
    coo_a.push(1, 0, -1.0);
    coo_a.push(1, 1, 3.0);
    coo_a.push(2, 3, 4.0);
    coo_a.push(3, 2, -2.0);
    let (a_csc, _) = coo_a.clone().compile_csc().unwrap();
    let (a_csr, _) = coo_a.compile_csr().unwrap();

    // `add_diag` inserts missing diagonals (0,0), (2,2), (3,3) and adds to existing (1,1).
    let shifted_csc = a_csc.add_diag(5.0).unwrap();
    let shifted_csr = a_csr.add_diag(5.0).unwrap();
    assert_eq!(shifted_csc.get(0, 0), Some(&5.0));
    assert_eq!(shifted_csc.get(1, 1), Some(&8.0));
    assert_eq!(shifted_csc.get(2, 2), Some(&5.0));
    assert_eq!(shifted_csc.get(3, 3), Some(&5.0));
    assert_eq!(shifted_csc.to_dense(), shifted_csr.to_dense());

    // `try_add` across different patterns and mixed orientations (CSC + CSR).
    let mut coo_b = Coo::<f64, u32>::new(4, 4);
    coo_b.push(0, 0, 1.5);
    coo_b.push(0, 1, -4.0);
    coo_b.push(3, 3, 7.0);
    let (b_csr, _) = coo_b.compile_csr().unwrap();
    let sum = a_csc.try_add(2.0, b_csr.as_view(), -3.0).unwrap();
    let a_d = a_csc.to_dense();
    let b_d = b_csr.to_dense();
    let sum_d = sum.to_dense();
    for i in 0..4 {
        for j in 0..4 {
            let expected = 2.0 * a_d[(i, j)] - 3.0 * b_d[(i, j)];
            assert!((sum_d[(i, j)] - expected).abs() < 1e-14);
        }
    }

    // Same-pattern `try_add` shares pattern Arc.
    let same = a_csc.try_add(1.0, a_csc.as_view(), 2.0).unwrap();
    assert_eq!(same.pattern(), a_csc.pattern());
    assert_eq!(same.get(1, 1), Some(&9.0));

    // Rectangular SpGEMM `C = A(4x3) * B(3x5)` across all 4 orientation combinations.
    let mut ca = Coo::<Complex<f64>, u32>::new(4, 3);
    let c = Complex::from_cartesian;
    ca.push(0, 0, c(1.0, 2.0));
    ca.push(0, 2, c(-1.0, 0.5));
    ca.push(1, 1, c(3.0, -1.0));
    ca.push(2, 0, c(0.5, 0.5));
    ca.push(2, 1, c(2.0, 0.0));
    ca.push(3, 2, c(4.0, -3.0));
    let (ma_csc, _) = ca.clone().compile_csc().unwrap();
    let (ma_csr, _) = ca.compile_csr().unwrap();

    let mut cb = Coo::<Complex<f64>, u32>::new(3, 5);
    cb.push(0, 1, c(2.0, -1.0));
    cb.push(0, 4, c(1.0, 1.0));
    cb.push(1, 0, c(-0.5, 2.0));
    cb.push(1, 4, c(3.0, 0.0));
    cb.push(2, 1, c(1.5, 0.5));
    cb.push(2, 3, c(-2.0, 1.0));
    let (mb_csc, _) = cb.clone().compile_csc().unwrap();
    let (mb_csr, _) = cb.compile_csr().unwrap();

    let da = ma_csc.to_dense();
    let db = mb_csc.to_dense();
    let mut expected = Mat::<Complex<f64>>::zeros(4, 5);
    for i in 0..4 {
        for j in 0..5 {
            let mut s = Complex::from_cartesian(0.0, 0.0);
            for k in 0..3 {
                s += da[(i, k)] * db[(k, j)];
            }
            expected[(i, j)] = s;
        }
    }

    for (lhs, rhs) in [
        (ma_csc.as_view(), mb_csc.as_view()),
        (ma_csc.as_view(), mb_csr.as_view()),
        (ma_csr.as_view(), mb_csc.as_view()),
        (ma_csr.as_view(), mb_csr.as_view()),
    ] {
        let prod = lhs.try_mul(rhs).unwrap();
        assert_eq!(prod.major(), lhs.major());
        let got = prod.to_dense();
        for i in 0..4 {
            for j in 0..5 {
                let diff = got[(i, j)] - expected[(i, j)];
                assert!(diff.re.hypot(diff.im) < 1e-13, "({i},{j})");
            }
        }
    }
}

#[test]
fn pattern_values_implements_linop_for_krylov() {
    let mut pb = PatternBuilder::<u32>::new(3, 3);
    let d0 = pb.push(0, 0);
    let d1 = pb.push(1, 1);
    let d2 = pb.push(2, 2);
    let o01 = pb.push(0, 1);
    let o10 = pb.push(1, 0);
    let o12 = pb.push(1, 2);
    let o21 = pb.push(2, 1);
    let (pat, map) = pb.compile_csr().unwrap();

    let mut pv = pat.filled(0.0_f64);
    for slot in [d0, d1, d2] {
        pv.try_stamp(map.slot(slot), 4.0).unwrap();
    }
    for slot in [o01, o10, o12, o21] {
        pv.try_stamp(map.slot(slot), -1.0).unwrap();
    }
    assert_eq!(pv.get(1, 1), Some(&4.0));

    let id = IdentityPreconditioner::new(3);
    let x = Cg::solve(
        &pv,
        &id,
        VectorView::from_slice(&[3.0, 2.0, 3.0]),
        IterativeOptions::default().with_rtol(1e-13),
    )
    .unwrap();
    for i in 0..3 {
        assert!((x[i] - 1.0).abs() < 1e-12);
    }
}

#[test]
fn parallel_csr_spmv_matches_serial_bit_identically_and_honors_cancellation() {
    // 64x64 2D 5-point stencil -> 4,096 rows, ~20,224 nonzeros (>= PARALLEL_SPMV_MIN_NNZ).
    let side = 64usize;
    let n = side * side;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);
    for y in 0..side {
        for x in 0..side {
            let u = y * side + x;
            coo.push(u, u, 4.1 + (u % 7) as f64 * 0.1);
            if x > 0 {
                coo.push(u, u - 1, -1.0);
            }
            if x + 1 < side {
                coo.push(u, u + 1, -0.95);
            }
            if y > 0 {
                coo.push(u, u - side, -1.05);
            }
            if y + 1 < side {
                coo.push(u, u + side, -0.9);
            }
        }
    }
    let (csr, _) = coo.compile_csr().unwrap();
    let x_in: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.037).sin()).collect();

    let mut y_seq = vec![0.5_f64; n];
    let mut y_par = vec![0.5_f64; n];

    spmv(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_in),
        VectorViewMut::from_slice(&mut y_seq),
        Accum::Add,
        1.75,
    )
    .unwrap();

    let mut policy = SchedulerPolicy::from_hardware(HardwareTopology::detect());
    policy.fast_lanes = 4;
    let sched = WorkScheduler::with_policy(policy);
    spmv_with_executor(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_in),
        VectorViewMut::from_slice(&mut y_par),
        Accum::Add,
        1.75,
        sched.fast_executor(),
    )
    .unwrap();
    assert_eq!(
        y_seq, y_par,
        "parallel CSR SpMV must be bit-identical to serial"
    );

    // Pre-cancelled token must abort with SolveError::Cancelled.
    let cancel_flag = Arc::new(AtomicBool::new(true));
    let err = with_ambient_context(
        JobPriority::Interactive,
        CancelToken::flag(cancel_flag),
        || {
            spmv_with_executor(
                csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_in),
                VectorViewMut::from_slice(&mut y_par),
                Accum::Replace,
                1.0,
                sched.fast_executor(),
            )
        },
    )
    .unwrap_err();
    assert_eq!(err, SolveError::Cancelled);
}

#[test]
fn symbolic_lu_analyze_matrix_runs_mc64_and_retains_scales_even_without_btf() {
    // 4x4 matrix with tiny 1e-12 diagonals and strong O(1..1e4) off-diagonal cyclic permutation.
    let mut coo = Coo::<f64, u32>::new(4, 4);
    coo.push(0, 0, 1e-12);
    coo.push(1, 1, 1e-12);
    coo.push(2, 2, 1e-12);
    coo.push(3, 3, 1e-12);
    coo.push(0, 1, 1e4);
    coo.push(1, 2, 2e2);
    coo.push(2, 3, 5e1);
    coo.push(3, 0, 3e3);
    let (mat, _) = coo.compile_csc().unwrap();

    // Structural analysis has no equilibration scales.
    let sym_struct = SymbolicLu::new(mat.pattern()).unwrap();
    assert!(sym_struct.row_equilibration().is_none());
    assert!(sym_struct.col_equilibration().is_none());

    for use_btf in [false, true] {
        let opts = SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf,
        };
        let sym = SymbolicLu::from_matrix_with_options(mat.as_view(), opts).unwrap();
        assert_eq!(sym.structural_rank(), 4);

        let r_eq = sym.row_equilibration().expect("MC64 row scales retained");
        let c_eq = sym.col_equilibration().expect("MC64 col scales retained");
        assert_eq!(r_eq.len(), 4);
        assert_eq!(c_eq.len(), 4);
        assert!(r_eq.iter().all(|&s| s.is_finite() && s > 0.0));
        assert!(c_eq.iter().all(|&s| s.is_finite() && s > 0.0));

        // Verify MC64 scaling inequality: |r_i * A_{ij} * c_j| <= 1 + 1e-10 for all entries.
        for (i, j, &val) in mat.iter() {
            let scaled = (r_eq[i] * val * c_eq[j]).abs();
            assert!(
                scaled <= 1.0 + 1e-10,
                "use_btf={use_btf}: entry ({i},{j}) scaled={scaled}"
            );
        }

        // Verify `row_perm` / `col_perm` placed the heavy off-diagonal entries onto the diagonal
        // even when `use_btf == false`!
        for k in 0..4 {
            let orig_r = sym.row_perm()[k];
            let orig_c = sym.col_perm()[k] as usize;
            let diag_val = mat.get(orig_r, orig_c).copied().unwrap_or(0.0).abs();
            assert!(
                diag_val >= 10.0,
                "use_btf={use_btf}: expected heavy MC64 pivot at ({orig_r},{orig_c}), got {diag_val:e}"
            );
        }

        // Factor and solve accurately using this symbolic plan.
        let mut buf = MemBuffer::new(
            sym.factor_scratch_req::<f64>(Executor::Seq)
                .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
        );
        let lu = SparseLu::factor(
            mat.as_view(),
            &sym,
            LuOptions::default().numeric,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let rhs = [1.0, 2.0, 3.0, 4.0];
        let mut sol = rhs;
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut sol),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let mut ax = [0.0; 4];
        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&sol),
            VectorViewMut::from_slice(&mut ax),
            Accum::Replace,
            1.0,
        )
        .unwrap();
        for i in 0..4 {
            assert!((ax[i] - rhs[i]).abs() < 1e-12);
        }
    }

    // Structurally rank-deficient matrix reports accurate `structural_rank < n` even with `use_btf: false`.
    let mut rank_def = Coo::<f64, u32>::new(3, 3);
    rank_def.push(0, 0, 2.0);
    rank_def.push(1, 0, 1.0);
    rank_def.push(1, 1, 3.0);
    // Column 2 is completely empty -> structural_rank == 2!
    let (rd_mat, _) = rank_def.compile_csc().unwrap();
    let sym_rd = SymbolicLu::from_matrix_with_options(
        rd_mat.as_view(),
        SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: false,
        },
    )
    .unwrap();
    assert_eq!(sym_rd.structural_rank(), 2);
}

#[test]
fn sparse_qr_overdetermined_satisfies_normal_equations() {
    let mut coo = Coo::<f64, u32>::new(8, 4);
    for i in 0..4 {
        coo.push(i, i, 2.5 + i as f64);
        if i + 1 < 4 {
            coo.push(i, i + 1, -0.75);
        }
    }
    coo.push(4, 0, 1.0);
    coo.push(4, 2, -0.5);
    coo.push(5, 1, 0.8);
    coo.push(5, 3, 1.2);
    coo.push(6, 0, -0.4);
    coo.push(6, 3, 0.9);
    // Row 7 left empty on purpose to verify untouched-row residual handling.
    let (mat, _) = coo.compile_csc().unwrap();
    let qr = SparseQr::new(mat.as_view()).unwrap();
    let rhs = [1.0, -2.0, 3.5, 0.5, 4.0, -1.5, 2.25, 3.0];
    let mut x = [0.0; 4];
    let res_norm = qr.solve_into(&rhs, &mut x).unwrap();

    // Verify `r = A x - rhs` has `||r||_2 == res_norm` and `A^T r == 0` (normal equations).
    let mut r = rhs;
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -1.0,
    )
    .unwrap();
    let direct_norm: f64 = r.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((res_norm - direct_norm).abs() < 1e-13);

    let mut atr = [0.0; 4];
    spmv(
        mat.as_view(),
        ConjTrans::Trans,
        VectorView::from_slice(&r),
        VectorViewMut::from_slice(&mut atr),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    for (j, &v) in atr.iter().enumerate() {
        assert!(v.abs() < 1e-12, "normal equation residual j={j}: {v:e}");
    }

    // Wide matrix returns DimensionMismatch; non-finite returns NonFinite.
    let mut wide = Coo::<f64, u32>::new(2, 3);
    wide.push(0, 0, 1.0);
    let (wmat, _) = wide.compile_csc().unwrap();
    assert!(matches!(
        SparseQr::new(wmat.as_view()),
        Err(SolveError::DimensionMismatch { .. })
    ));
    let mut nan_coo = Coo::<f64, u32>::new(2, 1);
    nan_coo.push(0, 0, f64::NAN);
    let (nmat, _) = nan_coo.compile_csc().unwrap();
    assert!(matches!(
        SparseQr::new(nmat.as_view()),
        Err(SolveError::Numeric(NumericError::NonFinite))
    ));
}

#[test]
fn generic_ic0_and_configurable_amg_preconditioners() {
    use gemmstone_core::Preconditioner;
    use gemmstone_sparse::{
        AmgOptions, AmgPreconditioner, Ic0Options, Ic0Preconditioner, Ic0Workspace,
        equilibrate_spd_fp32,
    };

    // 1. Generic IC(0) on Complex<f64> HPD system across full CSC, full CSR, lower-only, upper-only.
    let n = 6usize;
    let c = Complex::from_cartesian;
    let mut coo_full = Coo::<Complex<f64>, u32>::new(n, n);
    let mut coo_lo = Coo::<Complex<f64>, u32>::new(n, n);
    let mut coo_hi = Coo::<Complex<f64>, u32>::new(n, n);
    for i in 0..n {
        let d = c(5.0 + i as f64, 0.0);
        coo_full.push(i, i, d);
        coo_lo.push(i, i, d);
        coo_hi.push(i, i, d);
        if i + 1 < n {
            let off = c(-0.8, 0.4);
            coo_full.push(i, i + 1, off);
            coo_full.push(i + 1, i, c(off.re, -off.im));
            coo_hi.push(i, i + 1, off);
            coo_lo.push(i + 1, i, c(off.re, -off.im));
        }
    }
    let (full_csc, _) = coo_full.clone().compile_csc().unwrap();
    let (full_csr, _) = coo_full.compile_csr().unwrap();
    let (lo_csc, _) = coo_lo.clone().compile_csc().unwrap();
    let (lo_csr, _) = coo_lo.compile_csr().unwrap();
    let (hi_csc, _) = coo_hi.clone().compile_csc().unwrap();
    let (hi_csr, _) = coo_hi.compile_csr().unwrap();

    let rhs_c: Vec<Complex<f64>> = (0..n)
        .map(|i| c(1.0 + 0.2 * i as f64, -0.5 + 0.1 * i as f64))
        .collect();
    let mut ref_z = vec![c(0.0, 0.0); n];
    let ic0_ref = Ic0Preconditioner::factor(full_csr.as_view()).unwrap();
    ic0_ref.try_apply(&rhs_c, &mut ref_z).unwrap();

    for view in [
        full_csc.as_view(),
        lo_csc.as_view(),
        lo_csr.as_view(),
        hi_csc.as_view(),
        hi_csr.as_view(),
    ] {
        let ic0 = Ic0Preconditioner::factor(view).unwrap();
        let mut z = vec![c(0.0, 0.0); n];
        ic0.try_apply(&rhs_c, &mut z).unwrap();
        for i in 0..n {
            let diff = z[i] - ref_z[i];
            assert!(diff.re.hypot(diff.im) < 1e-13, "i={i}");
        }
    }

    // Tridiagonal HPD has zero fill-in, so IC(0) is exact and CG converges in 1 iteration!
    let x_ic0 = Cg::solve(
        &full_csr,
        &ic0_ref,
        VectorView::from_slice(&rhs_c),
        IterativeOptions::default().with_rtol(1e-13),
    )
    .unwrap();
    for i in 0..n {
        let diff = x_ic0[i] - ref_z[i];
        assert!(diff.re.hypot(diff.im) < 1e-12);
    }

    // `Ic0Workspace` reuses pattern and updates values cleanly; strict NPD option fails on indefinite.
    let mut ws = Ic0Workspace::<f64, u32>::new();
    let mut coo_spd = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_spd.push(i, i, 4.0);
        if i + 1 < 3 {
            coo_spd.push(i, i + 1, -1.0);
            coo_spd.push(i + 1, i, -1.0);
        }
    }
    let (mut spd, _) = coo_spd.compile_csc().unwrap();
    ws.factor(spd.as_view()).unwrap();
    assert!(ws.current().is_some());
    spd.values_mut()[0] = 6.0;
    let updated = ws.factor(spd.as_view()).unwrap();
    let mut z3 = [0.0_f64; 3];
    updated.try_apply(&[6.0, 0.0, 0.0], &mut z3).unwrap();
    assert!(z3[0] > 0.0 && z3[0].is_finite());

    let mut coo_indef = Coo::<f64, u32>::new(2, 2);
    coo_indef.push(0, 0, -2.0);
    coo_indef.push(1, 1, 2.0);
    let (indef, _) = coo_indef.compile_csr().unwrap();
    let strict = Ic0Options::default()
        .with_max_shift_attempts(0)
        .with_fallback_to_diagonal(false);
    assert_eq!(
        Ic0Preconditioner::factor_with_options(indef.as_view(), strict).unwrap_err(),
        SolveError::not_positive_definite(0)
    );

    // 2. Configurable `AmgPreconditioner` option validation and pure variational Galerkin solve.
    assert!(matches!(
        AmgOptions::default().with_coarse_scale(0.0).validate(),
        Err(SolveError::InvalidOption {
            name: "coarse_scale",
            ..
        })
    ));
    assert!(matches!(
        AmgOptions::default()
            .with_strength_threshold(1.5)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "strength_threshold",
            ..
        })
    ));
    assert_eq!(AmgOptions::default().coarse_scale, 1.0);

    // 20x20 2D Laplacian equilibrated into FP32 CSR -> multi-level variational AMG + FlexibleCg.
    let side = 20usize;
    let m = side * side;
    let mut grid = Coo::<f64, u32>::new(m, m);
    for y in 0..side {
        for x in 0..side {
            let u = y * side + x;
            let mut d = if x == 0 && y == 0 { 1.0 } else { 1e-3 };
            if x > 0 {
                grid.push(u, u - 1, -1.0);
                d += 1.0;
            }
            if x + 1 < side {
                grid.push(u, u + 1, -1.0);
                d += 1.0;
            }
            if y > 0 {
                grid.push(u, u - side, -1.0);
                d += 1.0;
            }
            if y + 1 < side {
                grid.push(u, u + side, -1.0);
                d += 1.0;
            }
            grid.push(u, u, d);
        }
    }
    let (grid_csr, _) = grid.compile_csr().unwrap();
    let (csr32, inv_sqrt) = equilibrate_spd_fp32(grid_csr.as_view()).unwrap();
    let amg_opts = AmgOptions::default()
        .with_max_coarse_size(32)
        .with_pre_post_sweeps(2);
    let amg = AmgPreconditioner::build_with_options(csr32.as_view(), amg_opts).unwrap();
    assert!(amg.num_levels() >= 2);

    let mp = gemmstone_krylov::MixedPrecisionPreconditioner::with_diagonal_scaling(amg, inv_sqrt)
        .unwrap();
    let rhs_g: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.11).sin()).collect();
    let mut x_g = vec![0.0_f64; m];
    let mut mem = MemBuffer::new(gemmstone_krylov::FlexibleCg::scratch_req(
        &grid_csr,
        &mp,
        Executor::Seq,
    ));
    let out = gemmstone_krylov::FlexibleCg::solve_in_place(
        &grid_csr,
        &mp,
        VectorView::from_slice(&rhs_g),
        VectorViewMut::from_slice(&mut x_g),
        IterativeOptions::default()
            .with_max_iterations(100)
            .with_rtol(1e-12),
        Executor::Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();
    assert!(
        out.is_converged(),
        "variational AMG + FlexibleCg failed: {out:?}"
    );
    let _ = Preconditioner::<f64>::dim(&mp);
}

#[test]
fn pattern_slots_gather_stamp_and_snapshot_restore() {
    use gemmstone_sparse::PatternSlots;

    // Assemble a 3x3 pattern with duplicate coordinates mapped to distinct external source slots.
    let mut pb = PatternBuilder::<u32>::new(3, 3);
    pb.push(0, 0); // src_slot 10
    pb.push(0, 0); // src_slot 11 (duplicate)
    pb.push(0, 2); // src_slot 12
    pb.push(1, 1); // src_slot 13
    pb.push(2, 0); // src_slot 14
    pb.push(2, 2); // src_slot 15
    pb.push(2, 2); // src_slot 16 (duplicate)
    let (pat, map) = pb.compile_csc().unwrap();

    let src_slots = [10, 11, 12, 13, 14, 15, 16];
    let slots = PatternSlots::from_stamp_map(&pat, &map, &src_slots).unwrap();
    assert_eq!(slots.nnz(), 5);
    assert_eq!(slots.min_source_len(), 17);

    let mut external = vec![0.0_f64; 17];
    external[10] = 2.0;
    external[11] = 3.5; // sum at (0,0) = 5.5
    external[12] = -1.0;
    external[13] = 4.0;
    external[14] = 0.25;
    external[15] = 6.0;
    external[16] = 1.5; // sum at (2,2) = 7.5

    let mut mat = CompressedMat::<f64, u32>::zeros_with_pattern(pat.clone());
    slots.gather_into_mat(&external, &mut mat).unwrap();
    assert_eq!(mat.get(0, 0), Some(&5.5));
    assert_eq!(mat.get(0, 2), Some(&-1.0));
    assert_eq!(mat.get(1, 1), Some(&4.0));
    assert_eq!(mat.get(2, 0), Some(&0.25));
    assert_eq!(mat.get(2, 2), Some(&7.5));

    // Snapshot & restore on CompressedMat and PatternValues.
    let mut snap = Vec::new();
    mat.snapshot_into(&mut snap);
    assert_eq!(snap, mat.snapshot());
    slots.stamp_into_mat(&external, &mut mat).unwrap();
    assert_eq!(mat.get(0, 0), Some(&11.0));
    assert_eq!(mat.get(2, 2), Some(&15.0));
    mat.restore_from(&snap).unwrap();
    assert_eq!(mat.get(0, 0), Some(&5.5));
    assert_eq!(mat.get(2, 2), Some(&7.5));

    let mut pv = pat.filled(0.0_f64);
    slots.gather_into_values(&external, &mut pv).unwrap();
    let pv_snap = pv.snapshot();
    pv.fill_zero();
    assert_eq!(pv.get(0, 0), Some(&0.0));
    pv.restore_from(&pv_snap).unwrap();
    assert_eq!(pv.get(0, 0), Some(&5.5));

    // Short source slice and length mismatch on restore are cleanly rejected.
    assert!(matches!(
        slots.gather_into_mat(&external[..16], &mut mat),
        Err(StructureError::IndexOutOfBounds { .. })
    ));
    assert!(matches!(
        mat.restore_from(&snap[..2]),
        Err(StructureError::PointerValueMismatch { .. })
    ));
}

#[test]
fn symbolic_lu_unmatched_indices_and_native_csr_sparse_lu() {
    use gemmstone_sparse::{RefactorStatus, SparseLuWorkspace};

    // 1. Rank-deficient matrix: row 2 and column 1 are empty -> exact unmatched indices.
    let mut rd = Coo::<f64, u32>::new(4, 4);
    rd.push(0, 0, 2.0);
    rd.push(1, 2, 3.0);
    rd.push(3, 3, 4.0);
    rd.push(0, 3, 0.5);
    let (rd_csc, _) = rd.clone().compile_csc().unwrap();
    let (rd_csr, _) = rd.compile_csr().unwrap();

    for pat in [rd_csc.pattern(), rd_csr.pattern()] {
        let sym = SymbolicLu::new(pat).unwrap();
        assert_eq!(sym.structural_rank(), 3);
        assert_eq!(sym.unmatched_rows(), &[2]);
        assert_eq!(sym.unmatched_cols(), &[1]);
        assert_eq!(sym.unmatched_indices(), (&[2usize][..], &[1usize][..]));
    }
    for use_btf in [false, true] {
        let sym_m = SymbolicLu::from_matrix_with_options(
            rd_csr.as_view(),
            SymbolicLuOptions {
                ordering: Ordering::Amd,
                use_btf,
            },
        )
        .unwrap();
        assert_eq!(sym_m.structural_rank(), 3);
        assert_eq!(sym_m.unmatched_rows(), &[2]);
        assert_eq!(sym_m.unmatched_cols(), &[1]);
    }

    // 2. Native CSR SparseLu & SparseLuWorkspace matches CSC across factor, refactor, and refine.
    let n = 10usize;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for i in 0..n {
        coo.push(i, i, 5.0 + 0.3 * i as f64);
        if i + 1 < n {
            coo.push(i, i + 1, -1.2);
            coo.push(i + 1, i, -0.7);
        }
        if i + 3 < n {
            coo.push(i, i + 3, 0.4);
        }
    }
    let (csc, _) = coo.clone().compile_csc().unwrap();
    let (mut csr, _) = coo.compile_csr().unwrap();

    let lu_csc = SparseLu::new(csc.as_view()).unwrap();
    let lu_csr = SparseLu::new(csr.as_view()).unwrap();
    assert_eq!(lu_csr.symbolic().pattern().major(), Major::Row);

    let rhs: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.5).collect();
    let mut x_csc = vec![0.0; n];
    let mut x_csr = vec![0.0; n];
    lu_csc.solve_into(&rhs, &mut x_csc).unwrap();
    lu_csr.solve_into(&rhs, &mut x_csr).unwrap();
    for i in 0..n {
        assert!((x_csc[i] - x_csr[i]).abs() < 1e-13);
    }

    // Value-aware CSR workspace + fast zero-alloc refactor + refine_in_place.
    let mut ws =
        SparseLuWorkspace::<f64, u32>::analyze_matrix(csr.as_view(), LuOptions::default()).unwrap();
    let mut buf = MemBuffer::new(
        ws.factor_scratch_req(Executor::Seq)
            .or(ws.symbolic().solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    ws.factor(csr.as_view(), &mut buf).unwrap();
    // Perturb values in CSR and confirm fast pattern-reusing refactor succeeds.
    for v in csr.values_mut().iter_mut() {
        *v *= 1.05;
    }
    let fac = ws.factor(csr.as_view(), &mut buf).unwrap();
    assert_eq!(fac.status(), Some(RefactorStatus::Reused));
    let mut sol = rhs.clone();
    fac.solve_slice_in_place(&mut sol, Executor::Seq, &mut buf)
        .unwrap();
    let rep = fac
        .refine_in_place(
            csr.as_view(),
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut sol),
            3,
            Executor::Seq,
            &mut buf,
        )
        .unwrap();
    assert!(rep.final_backward_error < 1e-14);

    // Passing CSC to a CSR-analyzed workspace still reports WrongMajor.
    assert!(matches!(
        ws.factor(csc.as_view(), &mut buf),
        Err(SolveError::Structure(StructureError::WrongMajor {
            expected: Major::Row,
            actual: Major::Col,
        }))
    ));
}

#[test]
fn sparse_lu_real_factors_solve_complex_rhs_and_reset_pivots_from() {
    use gemmstone_core::MatrixViewMut;
    use gemmstone_sparse::{RefactorStatus, SparseLuWorkspace};

    let n = 18usize;
    let mut coo = Coo::<f64, u32>::new(n, n);
    for blk in 0..2 {
        let base = blk * 8;
        for i in 0..8 {
            let r = base + i;
            coo.push(r, r, 4.0 + 0.2 * i as f64);
            if i + 1 < 8 {
                coo.push(r, r + 1, -0.9);
                coo.push(r + 1, r, -0.6);
            }
        }
    }
    // Singletons + inter-block coupling to exercise full BTF path.
    coo.push(16, 16, 3.5);
    coo.push(17, 17, 2.5);
    coo.push(2, 10, -0.3);
    coo.push(4, 16, 0.2);
    coo.push(12, 17, -0.4);
    let (mut mat, _) = coo.compile_csc().unwrap();

    let lu = SparseLu::new(mat.as_view()).unwrap();
    let c = Complex::from_cartesian;

    // Test both single-RHS and batched multi-RHS (nrhs = 20) across NoTrans, Trans, ConjTrans.
    for nrhs in [1usize, 20usize] {
        let mut buf = MemBuffer::new(lu.solve_complex_scratch_req(nrhs, Executor::Seq));
        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut x_true = vec![c(0.0, 0.0); n * nrhs];
            for i in 0..n {
                for j in 0..nrhs {
                    x_true[i * nrhs + j] = c(
                        ((i * 5 + j * 3) % 19) as f64 - 9.0,
                        ((i * 7 + j * 11) % 17) as f64 - 8.0,
                    );
                }
            }
            // Compute B = op(A) * X_true column by column via spmv_real_complex.
            let mut b_data = vec![c(0.0, 0.0); n * nrhs];
            for j in 0..nrhs {
                let x_col: Vec<Complex<f64>> = (0..n).map(|i| x_true[i * nrhs + j]).collect();
                let mut b_col = vec![c(0.0, 0.0); n];
                gemmstone_sparse::spmv_real_complex(
                    mat.as_view(),
                    mode,
                    VectorView::from_slice(&x_col),
                    VectorViewMut::from_slice(&mut b_col),
                    Accum::Replace,
                    c(1.0, 0.0),
                )
                .unwrap();
                for i in 0..n {
                    b_data[i * nrhs + j] = b_col[i];
                }
            }
            let mut rhs_work = b_data.clone();
            lu.solve_complex_in_place(
                MatrixViewMut::from_row_major(&mut rhs_work, n, nrhs).unwrap(),
                mode,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            for i in 0..n {
                for j in 0..nrhs {
                    let diff = rhs_work[i * nrhs + j] - x_true[i * nrhs + j];
                    assert!(
                        diff.re.hypot(diff.im) < 1e-12,
                        "nrhs={nrhs} mode={mode:?} ({i},{j}) err={:e}",
                        diff.re.hypot(diff.im)
                    );
                }
            }
        }
    }

    // Verify `solve_complex_slice_in_place` convenience too.
    let mut b_vec: Vec<Complex<f64>> = (0..n).map(|i| c(1.0 + i as f64, -0.5 * i as f64)).collect();
    let b_orig = b_vec.clone();
    let mut vbuf = MemBuffer::new(lu.solve_complex_scratch_req(1, Executor::Seq));
    lu.solve_complex_slice_in_place(&mut b_vec, ConjTrans::NoTrans, Executor::Seq, &mut vbuf)
        .unwrap();
    let mut ax = vec![c(0.0, 0.0); n];
    gemmstone_sparse::spmv_real_complex(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&b_vec),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        c(1.0, 0.0),
    )
    .unwrap();
    for i in 0..n {
        let diff = ax[i] - b_orig[i];
        assert!(diff.re.hypot(diff.im) < 1e-12);
    }

    // Test `SparseLuWorkspace::reset_pivots_from` across forked workspaces + warm reuse.
    let mut ws_base = SparseLuWorkspace::<f64, u32>::analyze(mat.pattern()).unwrap();
    let mut fbuf = MemBuffer::new(ws_base.factor_scratch_req(Executor::Seq));
    let base_factor = ws_base.factor(mat.as_view(), &mut fbuf).unwrap().clone();

    let mut ws_lane = ws_base.fork::<f64>();
    assert!(ws_lane.current().is_none());
    ws_lane.reset_pivots_from(&base_factor).unwrap();
    assert!(ws_lane.current().is_some());

    // Perturb values slightly: lane workspace immediately hits `RefactorStatus::Reused`!
    for v in mat.values_mut().iter_mut() {
        *v *= 1.02;
    }
    let refactored = ws_lane.factor(mat.as_view(), &mut fbuf).unwrap();
    assert_eq!(refactored.status(), Some(RefactorStatus::Reused));

    // Warm reset back to `base_factor` reuses buffers cleanly.
    ws_lane.reset_pivots_from(&base_factor).unwrap();

    // Foreign symbolic plan is rejected with `SymbolicMismatch`.
    let other_lu = SparseLu::new(mat.as_view()).unwrap();
    assert_eq!(
        ws_lane.reset_pivots_from(&other_lu),
        Err(SolveError::SymbolicMismatch)
    );
}

#[test]
fn pinned_pivot_prefix_and_staged_static_mutable_sparse_lu() {
    use gemmstone_core::{DirectWorkspace, Factorization, MatrixViewMut, StackReq};
    use gemmstone_sparse::{RefactorStatus, StagedLuWorkspace};

    // 1. Pinned pivot prefix: 6x6 system with two 0-diagonal saddle constraints (0, 4) & (4, 0)
    //    and (1, 5) & (5, 1) pinned at the front.
    let mut saddle = Coo::<f64, u32>::new(6, 6);
    // Constraint 1: x_0 = v_0 (row 4 has +1 at col 0, row 0 has +1 at col 4)
    saddle.push(4, 0, 1.0);
    saddle.push(0, 4, 1.0);
    // Constraint 2: x_1 = v_1 (row 5 has +1 at col 1, row 1 has +1 at col 5)
    saddle.push(5, 1, 1.0);
    saddle.push(1, 5, 1.0);
    // Resistive interior network on nodes 0..4
    for i in 0..4 {
        saddle.push(i, i, 3.0 + 0.5 * i as f64);
        if i + 1 < 4 {
            saddle.push(i, i + 1, -1.0);
            saddle.push(i + 1, i, -1.0);
        }
    }
    let (s_csc, _) = saddle.clone().compile_csc().unwrap();
    let (s_csr, _) = saddle.compile_csr().unwrap();
    let pinned = [(4, 0), (0, 4), (5, 1), (1, 5)];

    for mat in [&s_csc, &s_csr] {
        let sym =
            SymbolicLu::with_pinned_pivots(mat.pattern(), &pinned, SymbolicLuOptions::default())
                .unwrap();
        assert_eq!(sym.pinned_prefix_len(), 4);
        assert_eq!(&sym.row_perm()[..4], &[4, 0, 5, 1]);
        assert_eq!(&sym.col_perm()[..4], &[0, 4, 1, 5]);
        let mut buf = MemBuffer::new(
            sym.factor_scratch_req::<f64>(Executor::Seq)
                .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
        );
        let lu = SparseLu::factor(
            mat.as_view(),
            &sym,
            LuOptions::default().numeric,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let rhs = [0.5, -0.25, 1.0, 2.0, 3.3, 1.8];
        let mut x = [0.0; 6];
        lu.solve_into(&rhs, &mut x).unwrap();
        assert!((x[0] - 3.3).abs() < 1e-13);
        assert!((x[1] - 1.8).abs() < 1e-13);
    }

    // Invalid pinned pivot (structurally absent) returns InvalidOption.
    assert!(matches!(
        SymbolicLu::with_pinned_pivots(s_csc.pattern(), &[(4, 5)], SymbolicLuOptions::default()),
        Err(SolveError::InvalidOption {
            name: "pinned_pivots",
            ..
        })
    ));

    // 2. Staged static/mutable sparse LU: 24-node passive static chain (with pinned source at
    //    indices 0, 1) coupled to 6 mutable nonlinear nodes (indices 18..24).
    let n = 24usize;
    let mutable_mask: Vec<bool> = (0..n).map(|i| i >= 18).collect();
    let mut coo = Coo::<f64, u32>::new(n, n);
    // Static pinned constraint between 0 and 1
    coo.push(0, 1, 1.0);
    coo.push(1, 0, 1.0);
    coo.push(0, 0, 2.0);
    // Static chain 2..18 coupled to node 0 and boundary mutable nodes 18, 19
    for i in 2..18 {
        coo.push(i, i, 4.5 + 0.1 * i as f64);
        if i > 2 {
            coo.push(i, i - 1, -1.1);
            coo.push(i - 1, i, -0.9);
        } else {
            coo.push(2, 0, -0.5);
            coo.push(0, 2, -0.5);
        }
    }
    // Coupling between static (16, 17) and mutable (18, 19)
    coo.push(16, 18, -0.8);
    coo.push(18, 16, -0.6);
    coo.push(17, 19, -0.7);
    coo.push(19, 17, -0.5);
    // Mutable submatrix 18..24
    for i in 18..24 {
        coo.push(i, i, 5.0 + 0.25 * (i - 18) as f64);
        if i + 1 < 24 {
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -0.85);
        }
    }
    let (mut mat_csc, _) = coo.clone().compile_csc().unwrap();
    let (mat_csr, _) = coo.compile_csr().unwrap();

    // Test both CSC and CSR inputs with pinned static pivots.
    for mat_init in [&mat_csc, &mat_csr] {
        let mut ws = StagedLuWorkspace::<f64, u32>::analyze_with_pinned(
            mat_init.pattern(),
            &mutable_mask,
            &[(0, 1), (1, 0)],
            LuOptions::default(),
        )
        .unwrap();
        assert_eq!(ws.plan().static_dim(), 18);
        assert_eq!(ws.plan().mutable_dim(), 6);
        assert_eq!(ws.plan().active_coupling_cols(), 2);
        assert!(!ws.is_static_valid());

        let mut buf = MemBuffer::new(StackReq::EMPTY);
        // `factor_mutable` before `factor_static` returns `InvalidFactorization`.
        assert_eq!(
            ws.factor_mutable(mat_init.as_view(), &mut buf).unwrap_err(),
            SolveError::InvalidFactorization
        );

        ws.factor_full(mat_init.as_view(), &mut buf).unwrap();
        assert!(ws.is_static_valid());
        let fac = ws.current().unwrap();

        // Compare StagedSparseLu against full SparseLu across NoTrans, Trans, ConjTrans & 3 RHS.
        let full_lu = SparseLu::new(mat_init.as_view()).unwrap();
        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut rhs_staged: Vec<f64> = (0..n * 3)
                .map(|k| ((k * 13 + 7) % 29) as f64 * 0.25 - 3.0)
                .collect();
            let mut rhs_full = rhs_staged.clone();
            let mut fbuf = MemBuffer::new(full_lu.solve_scratch_req(3, Executor::Seq));
            full_lu
                .solve_in_place(
                    MatrixViewMut::from_row_major(&mut rhs_full, n, 3).unwrap(),
                    mode,
                    Executor::Seq,
                    &mut fbuf,
                )
                .unwrap();
            fac.solve_in_place(
                MatrixViewMut::from_row_major(&mut rhs_staged, n, 3).unwrap(),
                mode,
                Executor::Seq,
                &mut buf,
            )
            .unwrap();
            for k in 0..n * 3 {
                assert!(
                    (rhs_staged[k] - rhs_full[k]).abs() < 1e-11,
                    "mode={mode:?} k={k}: staged={} full={}",
                    rhs_staged[k],
                    rhs_full[k]
                );
            }
        }
    }

    // Mutate ONLY entries inside A_MM across 5 simulated Newton iterations and verify
    // `factor_mutable` hits `RefactorStatus::Reused` and matches fresh full LU!
    let mut ws = StagedLuWorkspace::<f64, u32>::analyze(
        mat_csc.pattern(),
        &mutable_mask,
        LuOptions::default(),
    )
    .unwrap();
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    ws.factor_full(mat_csc.as_view(), &mut buf).unwrap();

    for iter in 1..=5 {
        for i in 18..24 {
            *mat_csc.get_mut(i, i).unwrap() = 5.0 + 0.5 * iter as f64 + 0.2 * (i - 18) as f64;
        }
        let fac = ws.factor_mutable(mat_csc.as_view(), &mut buf).unwrap();
        assert_eq!(fac.schur_status(), Some(RefactorStatus::Reused));

        let rhs: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).cos()).collect();
        let mut x_staged = vec![0.0; n];
        let mut x_full = vec![0.0; n];
        fac.solve_into(&rhs, &mut x_staged).unwrap();
        SparseLu::new(mat_csc.as_view())
            .unwrap()
            .solve_into(&rhs, &mut x_full)
            .unwrap();
        for i in 0..n {
            assert!((x_staged[i] - x_full[i]).abs() < 1e-11, "iter={iter} i={i}");
        }
    }

    // `invalidate_static` + `DirectWorkspace::into_solver` works seamlessly!
    ws.invalidate_static();
    assert!(!ws.is_static_valid());
    let mut solver = ws.into_solver(Executor::Seq);
    let rhs: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    let mut x = vec![0.0; n];
    solver
        .factor_and_solve_into(mat_csc.as_view(), &rhs, &mut x)
        .unwrap();
    let mut ax = vec![0.0; n];
    spmv(
        mat_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    for i in 0..n {
        assert!((ax[i] - rhs[i]).abs() < 1e-11);
    }

    // Complex<f64> staged LU with ConjTrans verification.
    let c = Complex::from_cartesian;
    let mut ccoo = Coo::<Complex<f64>, u32>::new(6, 6);
    for i in 0..6 {
        ccoo.push(i, i, c(4.0 + i as f64, 0.5 + 0.1 * i as f64));
        if i + 1 < 6 {
            ccoo.push(i, i + 1, c(-0.7, 0.3));
            ccoo.push(i + 1, i, c(-0.5, -0.4));
        }
    }
    let (cmat, _) = ccoo.compile_csc().unwrap();
    let mut cws = StagedLuWorkspace::<Complex<f64>, u32>::analyze(
        cmat.pattern(),
        &[false, false, false, true, true, true],
        LuOptions::default(),
    )
    .unwrap();
    let mut cbuf = MemBuffer::new(StackReq::EMPTY);
    let cfac = cws.factor(cmat.as_view(), &mut cbuf).unwrap();
    let mut crhs = vec![
        c(1.0, 0.5),
        c(-2.0, 1.0),
        c(0.5, -1.5),
        c(3.0, 0.25),
        c(-1.0, 2.0),
        c(0.75, -0.5),
    ];
    let crhs_orig = crhs.clone();
    cfac.solve_vec_in_place(
        VectorViewMut::from_slice(&mut crhs),
        ConjTrans::ConjTrans,
        Executor::Seq,
        &mut cbuf,
    )
    .unwrap();
    let mut cahx = vec![c(0.0, 0.0); 6];
    spmv(
        cmat.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&crhs),
        VectorViewMut::from_slice(&mut cahx),
        Accum::Replace,
        c(1.0, 0.0),
    )
    .unwrap();
    for i in 0..6 {
        let diff = cahx[i] - crhs_orig[i];
        assert!(diff.re.hypot(diff.im) < 1e-12);
    }
}

#[test]
fn compressed_mat_and_view_display_format_header_and_truncate_large_nnz() {
    let mut coo = Coo::<f64, u32>::new(3, 3);
    coo.push(0, 0, 2.0);
    coo.push(2, 1, -4.5);
    let (csc, _) = coo.compile_csc().unwrap();

    let s = format!("{csc}");
    assert!(s.contains("CompressedMat(3x3, CSC, nnz=2"));
    assert!(s.contains("(0, 0)=2"));
    assert!(s.contains("(2, 1)=-4.5"));
    assert_eq!(s, format!("{}", csc.as_view()));

    let mut big = Coo::<f64, u32>::new(20, 20);
    for i in 0..20 {
        big.push(i, i, (i + 1) as f64);
    }
    let (csr, _) = big.compile_csr().unwrap();
    let big_s = format!("{csr}");
    assert!(big_s.contains("CompressedMat(20x20, CSR, nnz=20"));
    assert!(big_s.contains("... (4 more)"));
}
