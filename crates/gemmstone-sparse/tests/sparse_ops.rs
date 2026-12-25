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
