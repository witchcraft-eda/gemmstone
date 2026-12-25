//! Tests for 2x2 Bunch–Kaufman pivoting in `SparseLdlt`, `Ordering::NestedDissection`,
//! and generic real/complex reusable `SparseQr<T>`.

use gemmstone_core::{
    Accum, Complex32, Complex64, ConjTrans, Magnitude, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    CholeskyOptions, Coo, NumericLuOptions, Ordering, SolveError, SparseCholesky, SparseLdlt,
    SparseLu, SparseQr, SparseQrWorkspace, SymbolicCholesky, SymbolicLu, SymbolicLuOptions,
    SymbolicSparseQr, nested_dissection_order, spmv,
};

#[test]
fn sparse_ldlt_2x2_pivots_solve_zero_diagonal_and_indefinite_kkt_real_and_complex() {
    // 1. Pure zero-diagonal 2x2 permutation matrix [[0, 1], [1, 0]] (inertia: 1 pos, 1 neg, 0 zero).
    let mut coo2 = Coo::<f64>::new(2, 2);
    coo2.push(0, 1, 1.0);
    coo2.push(1, 0, 1.0);
    let (m2, _) = coo2.compile_csc().unwrap();
    let ldlt2 = SparseLdlt::new(m2.as_view()).unwrap();
    assert!(ldlt2.has_2x2_pivots());
    assert_eq!(ldlt2.num_2x2_pivots(), 1);
    assert_eq!(ldlt2.inertia(), (1, 1, 0));
    assert!(!ldlt2.is_positive_definite());

    let x2 = ldlt2
        .solve_vec(VectorView::from_slice(&[3.0, -5.0]))
        .unwrap();
    assert!((x2[0] - (-5.0)).abs() < 1e-13);
    assert!((x2[1] - 3.0).abs() < 1e-13);

    // 2. Indefinite KKT system [[H, B^T], [B, 0]] where a primal subblock (0, 1) has zero
    //    diagonal and couples only to dual rows (6, 7), strictly requiring 2x2 pivots!
    let n_p = 6usize;
    let n_d = 4usize;
    let n = n_p + n_d;
    let mut coo = Coo::<f64>::new(n, n);
    // H block: zero primal block on (0, 1), mixed signs on (2..6).
    coo.push(2, 2, -3.0);
    coo.push(3, 3, 2.0);
    coo.push(4, 4, 4.0);
    coo.push(5, 5, 1.5);
    for (i, j, v) in [(2, 3, 2.0), (3, 4, 1.2), (4, 5, -0.8), (0, 1, 0.5)] {
        coo.push(i, j, v);
        coo.push(j, i, v);
    }
    // B coupling block (zero dual diagonal!).
    for (d_row, p_col, v) in [
        (6, 0, 1.0),
        (6, 1, -0.5),
        (7, 1, 1.5),
        (7, 0, 0.25),
        (8, 2, -1.0),
        (8, 3, 2.0),
        (9, 4, 1.0),
        (9, 5, -1.0),
    ] {
        coo.push(d_row, p_col, v);
        coo.push(p_col, d_row, v);
    }
    let (kkt, _) = coo.compile_csc().unwrap();
    let ldlt = SparseLdlt::new(kkt.as_view()).unwrap();
    assert!(ldlt.has_2x2_pivots());
    assert!(ldlt.num_2x2_pivots() >= 1);
    let (pos, neg, zero) = ldlt.inertia();
    assert_eq!(pos + neg + zero, n);
    assert_eq!(zero, 0);

    let x_true: Vec<f64> = (0..n).map(|i| (i as f64 * 0.6).cos() + 0.25).collect();
    let mut b = vec![0.0; n];
    spmv(
        kkt.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let x_sol = ldlt.solve_vec(VectorView::from_slice(&b)).unwrap();
    for i in 0..n {
        assert!((x_sol[i] - x_true[i]).abs() < 1e-11, "mismatch at {i}");
    }

    // 3. Complex Hermitian zero-diagonal indefinite system.
    let mut cooc = Coo::<Complex64>::new(4, 4);
    let e01 = Complex64::new(0.5, 1.25);
    let e12 = Complex64::new(-0.75, 0.4);
    let e23 = Complex64::new(1.1, -0.6);
    cooc.push(0, 1, e01);
    cooc.push(1, 0, e01.conj());
    cooc.push(1, 2, e12);
    cooc.push(2, 1, e12.conj());
    cooc.push(2, 3, e23);
    cooc.push(3, 2, e23.conj());
    cooc.push(2, 2, Complex64::new(-1.5, 0.0));
    let (mc, _) = cooc.compile_csc().unwrap();

    let ldlt_c = SparseLdlt::new(mc.as_view()).unwrap();
    assert!(ldlt_c.has_2x2_pivots());
    assert_eq!(ldlt_c.inertia(), (2, 2, 0));

    let xc_true = vec![
        Complex64::new(1.0, -0.5),
        Complex64::new(-2.0, 0.75),
        Complex64::new(0.5, 1.25),
        Complex64::new(3.0, -1.0),
    ];
    let mut bc = vec![Complex64::new(0.0, 0.0); 4];
    spmv(
        mc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&xc_true),
        VectorViewMut::from_slice(&mut bc),
        Accum::Replace,
        Complex64::new(1.0, 0.0),
    )
    .unwrap();
    let xc_sol = ldlt_c.solve_vec(VectorView::from_slice(&bc)).unwrap();
    for i in 0..4 {
        assert!((xc_sol[i] - xc_true[i]).abs() < 1e-12, "complex i={i}");
    }

    // 4. Truly singular zero-row matrix still returns Singular.
    let mut sing = Coo::<f64>::new(3, 3);
    sing.push(0, 1, 1.0);
    sing.push(1, 0, 1.0);
    let (ms, _) = sing.compile_csc().unwrap();
    assert!(matches!(
        SparseLdlt::new(ms.as_view()),
        Err(SolveError::Numeric(
            gemmstone_core::NumericError::Singular { .. }
        ))
    ));
}

#[test]
fn nested_dissection_reduces_grid_fill_and_works_in_cholesky_and_lu() {
    // 24x24 2D 5-point Laplacian grid (576 vertices).
    let side = 24usize;
    let n = side * side;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, 5 * n);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            coo.push(u, u, 4.5);
            if c + 1 < side {
                coo.push(u, u + 1, -1.0);
                coo.push(u + 1, u, -1.0);
            }
            if r + 1 < side {
                coo.push(u, u + side, -1.0);
                coo.push(u + side, u, -1.0);
            }
        }
    }
    let (grid, _) = coo.compile_csc().unwrap();

    let perm = nested_dissection_order(grid.pattern()).unwrap();
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &p in &perm {
        assert!(!seen[p]);
        seen[p] = true;
    }

    let sym_nat = SymbolicCholesky::analyze(
        grid.pattern(),
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        gemmstone_core::Executor::Seq,
        gemmstone_core::MemStack::new(&mut []),
    )
    .unwrap();
    let sym_nd = SymbolicCholesky::analyze(
        grid.pattern(),
        CholeskyOptions {
            ordering: Ordering::NestedDissection,
        },
        gemmstone_core::Executor::Seq,
        gemmstone_core::MemStack::new(&mut []),
    )
    .unwrap();

    assert_eq!(sym_nd.ordering(), Ordering::NestedDissection);
    assert!(
        sym_nd.l_nnz() < sym_nat.l_nnz(),
        "ND l_nnz ({}) should beat Natural ({})",
        sym_nd.l_nnz(),
        sym_nat.l_nnz()
    );

    // Solve with both SparseCholesky and SparseLu under Ordering::NestedDissection.
    let x_true: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13).sin() + 1.0).collect();
    let mut b = vec![0.0; n];
    spmv(
        grid.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let chol = SparseCholesky::factor(
        grid.as_view(),
        &sym_nd,
        gemmstone_core::Executor::Seq,
        &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
    )
    .unwrap();
    let x_chol = chol.solve_vec(VectorView::from_slice(&b)).unwrap();

    let sym_lu_nd = SymbolicLu::from_matrix_with_options(
        grid.as_view(),
        SymbolicLuOptions {
            ordering: Ordering::NestedDissection,
            use_btf: false,
        },
    )
    .unwrap();
    let lu = SparseLu::factor(
        grid.as_view(),
        &sym_lu_nd,
        NumericLuOptions::default(),
        gemmstone_core::Executor::Seq,
        &mut gemmstone_core::MemBuffer::new(gemmstone_core::StackReq::EMPTY),
    )
    .unwrap();
    let x_lu = lu.solve_vec(VectorView::from_slice(&b)).unwrap();

    for i in 0..n {
        assert!((x_chol[i] - x_true[i]).abs() < 1e-11);
        assert!((x_lu[i] - x_true[i]).abs() < 1e-11);
    }
}

#[test]
fn generic_sparse_qr_handles_f32_complex_and_reusable_symbolic_workspace() {
    let m = 18usize;
    let n = 8usize;

    // 1. Complex64 overdetermined least-squares + reusable SymbolicSparseQr + SparseQrWorkspace.
    let mut coo = Coo::<Complex64, u32>::new(m, n);
    for i in 0..n {
        coo.push(i, i, Complex64::new(3.0, 0.5));
        if i + 1 < n {
            coo.push(i, i + 1, Complex64::new(-0.4, 0.7));
        }
        coo.push(n + i, i, Complex64::new(1.0, -0.3));
        coo.push(n + i, (i + 3) % n, Complex64::new(0.25, 0.6));
    }
    coo.push(m - 2, 0, Complex64::new(0.8, -0.2));
    coo.push(m - 1, n - 1, Complex64::new(-0.5, 0.9));
    let (mut mat, _) = coo.compile_csc().unwrap();

    let sym = SymbolicSparseQr::analyze(mat.pattern()).unwrap();
    let mut ws = SparseQrWorkspace::<Complex64>::new();
    let qr1 = ws.factor_with_symbolic(mat.as_view(), &sym).unwrap();

    let b: Vec<Complex64> = (0..m)
        .map(|i| Complex64::new((i as f64 * 0.4).sin(), (i as f64 * 0.3).cos()))
        .collect();
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    let res_norm = qr1.solve_into(&b, &mut x).unwrap();

    // Check normal equations A^H (b - A x) == 0 and residual norm agreement.
    let mut ax = vec![Complex64::new(0.0, 0.0); m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        Complex64::new(1.0, 0.0),
    )
    .unwrap();
    let r: Vec<Complex64> = b.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
    let true_r_norm = r.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
    assert!((true_r_norm - res_norm).abs() < 1e-11);

    let mut ah_r = vec![Complex64::new(0.0, 0.0); n];
    spmv(
        mat.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&r),
        VectorViewMut::from_slice(&mut ah_r),
        Accum::Replace,
        Complex64::new(1.0, 0.0),
    )
    .unwrap();
    let normal_err = ah_r.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
    assert!(normal_err < 1e-11, "complex QR normal err={normal_err:e}");

    // Update values in place and refactor via the same symbolic plan & workspace.
    for v in mat.values_mut() {
        *v *= Complex64::new(1.5, -0.25);
    }
    let qr2 = ws.factor_with_symbolic(mat.as_view(), &sym).unwrap();
    let mut x2 = vec![Complex64::new(0.0, 0.0); n];
    let res_norm2 = qr2.solve_into(&b, &mut x2).unwrap();
    assert!((res_norm2 - res_norm).abs() < 1e-11);

    // 2. f32 and Complex32 smoke tests.
    let mut coo32 = Coo::<f32>::new(4, 2);
    for (r, c, v) in [
        (0, 0, 2.0_f32),
        (1, 1, 3.0),
        (2, 0, 1.0),
        (2, 1, 1.0),
        (3, 0, -1.0),
    ] {
        coo32.push(r, c, v);
    }
    let (m32, _) = coo32.compile_csc().unwrap();
    let qr32 = SparseQr::<f32>::new(m32.as_view()).unwrap();
    let mut x32 = [0.0_f32; 2];
    let r32 = qr32.solve_into(&[2.0, 3.0, 2.0, -1.0], &mut x32).unwrap();
    assert!(r32 < 1e-5);
    assert!((x32[0] - 1.0).abs() < 1e-5 && (x32[1] - 1.0).abs() < 1e-5);

    let mut cooc32 = Coo::<Complex32>::new(3, 2);
    cooc32.push(0, 0, Complex32::new(2.0, 1.0));
    cooc32.push(1, 1, Complex32::new(1.0, -2.0));
    cooc32.push(2, 0, Complex32::new(1.0, 0.0));
    cooc32.push(2, 1, Complex32::new(0.0, 1.0));
    let (mc32, _) = cooc32.compile_csc().unwrap();
    let qrc32 = SparseQr::<Complex32>::new(mc32.as_view()).unwrap();
    let mut xc32 = [Complex32::new(0.0, 0.0); 2];
    let rc32 = qrc32
        .solve_into(
            &[
                Complex32::new(2.0, 1.0),
                Complex32::new(1.0, -2.0),
                Complex32::new(1.0, 1.0),
            ],
            &mut xc32,
        )
        .unwrap();
    assert!(rc32 < 1e-5);
    assert!((xc32[0] - Complex32::new(1.0, 0.0)).abs() < 1e-5);
    assert!((xc32[1] - Complex32::new(1.0, 0.0)).abs() < 1e-5);
}
