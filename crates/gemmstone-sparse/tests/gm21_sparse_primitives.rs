//! Integration accuracy tests for GM21 sparse primitives + GM20 SPX/Woodbury features:
//! 1. Zero-alloc Ruiz l_inf equilibration, MC64 max-product matching, and StaticPivotScaling.
//! 2. Sparse-RHS elimination-tree / DAG reach triangular and LU solves (real & complex, normal & adjoint).
//! 3. Dulmage-Mendelsohn BTF and subtree-dirty partial LU refactorization.
//! 4. FP32-factor / FP64-IR mixed-precision sparse LU preconditioner and C_c-split operator hook.
//! 5. Unpivoted complex-symmetric LL^T and inverse-free singularity-safe Woodbury updates.

use gemmstone_core::{
    Accum, Complex, ConjTrans, Diag, Executor, LinOp, Magnitude, MatrixView, MatrixViewMut,
    MemBuffer, MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_dense::{Mat, Svd, SvdJob};
use gemmstone_krylov::{GcroDr, GcroDrOptions, Gmres, IterativeOptions};
use gemmstone_sparse::{
    CompressedMat, CompressedView, Coo, DirtyRefactorWorkspace, Mc64Work, MixedPrecisionLuOptions,
    MixedPrecisionLuPrecond, NumericLuOptions, Ordering, RefactorStatus, RuizWork,
    SparseComplexSymmetricLlt, SparseLu, SparseRhsWorkspace, SplitOperator, SplitOperatorPrecond,
    StaticPivotScaling, SymbolicComplexSymmetric, SymbolicLu, SymbolicLuOptions, WoodburySolver,
    btf_decompose, compute_inverse_free_perturbation, equilibrate_ruiz, mc64_matching,
    solve_sparse_rhs_lower, solve_sparse_rhs_lu, solve_sparse_rhs_upper, spmv_with_executor,
};

fn factor_lu_with_opts<T: gemmstone_core::KernelScalar>(
    mat: CompressedView<'_, T, usize>,
    ordering: Ordering,
    use_btf: bool,
) -> SparseLu<T, usize> {
    let sym = SymbolicLu::with_options(&mat.to_pattern(), SymbolicLuOptions { ordering, use_btf })
        .expect("symbolic LU");
    let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(Executor::Seq));
    SparseLu::factor(
        mat,
        &sym,
        NumericLuOptions::default(),
        Executor::Seq,
        &mut buf,
    )
    .expect("numeric LU")
}

fn compressed_to_dense_f64(mat: CompressedView<'_, f64, usize>) -> Mat<f64> {
    let mut dense = Mat::<f64>::zeros(mat.nrows(), mat.ncols());

    for (r, c, &v) in mat.iter() {
        dense[(r, c)] += v;
    }

    dense
}

fn dense_cond_f64(mat: &Mat<f64>) -> f64 {
    let svd = Svd::new(mat.view(), SvdJob::Thin).expect("dense SVD");
    let sv = svd.singular_values();
    sv[0] / sv[sv.len() - 1]
}

fn rel_residual_f64(
    mat: CompressedView<'_, f64, usize>,
    trans: ConjTrans,
    x: &[f64],
    b: &[f64],
) -> f64 {
    let n = mat.nrows();
    let mut ax = vec![0.0_f64; n];
    spmv_with_executor(
        mat,
        trans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
        Executor::Seq,
    )
    .expect("spmv");

    let mut diff_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..n {
        let d = ax[i] - b[i];
        diff_sq += d * d;
        b_sq += b[i] * b[i];
    }

    diff_sq.sqrt() / b_sq.sqrt().max(1e-30)
}

fn rel_residual_c64(
    mat: CompressedView<'_, Complex<f64>, usize>,
    trans: ConjTrans,
    x: &[Complex<f64>],
    b: &[Complex<f64>],
) -> f64 {
    let n = mat.nrows();
    let mut ax = vec![Complex::ZERO; n];
    spmv_with_executor(
        mat,
        trans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        Complex::ONE,
        Executor::Seq,
    )
    .expect("spmv complex");

    let mut diff_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..n {
        let d = ax[i] - b[i];
        diff_sq += d.abs_sq();
        b_sq += b[i].abs_sq();
    }

    diff_sq.sqrt() / b_sq.sqrt().max(1e-30)
}

// ============================================================================
// Deliverable 1: Ruiz l_inf equilibration, MC64 matching & StaticPivotScaling
// ============================================================================

#[test]
fn ruiz_mc64_and_static_pivot_ill_conditioned_circuit_f64() {
    let n = 32usize;
    let mut coo = Coo::<f64, usize>::new(n, n);
    let mut row_scale_true = vec![0.0_f64; n];
    let mut col_scale_true = vec![0.0_f64; n];

    for i in 0..n {
        let exp_r = -12.0 + 18.0 * (i as f64) / ((n - 1) as f64);
        let exp_c = -6.0 + 12.0 * (((i * 7 + 3) % n) as f64) / ((n - 1) as f64);
        row_scale_true[i] = 10.0_f64.powf(exp_r);
        col_scale_true[i] = 10.0_f64.powf(exp_c);
    }

    for (j, &c_scale) in col_scale_true.iter().enumerate() {
        let r_main = (j + 3) % n;
        let val_main = (4.5 + 0.1 * (j as f64)) * row_scale_true[r_main] * c_scale;
        coo.push(r_main, j, val_main);

        let r_prev = (j + 2) % n;
        let val_prev = -0.75 * row_scale_true[r_prev] * c_scale;
        coo.push(r_prev, j, val_prev);

        let r_next = (j + 4) % n;
        let val_next = -0.65 * row_scale_true[r_next] * c_scale;
        coo.push(r_next, j, val_next);

        let r_far = (j + 11) % n;
        let val_far = 0.25 * row_scale_true[r_far] * c_scale;
        coo.push(r_far, j, val_far);
    }

    let (mat, _) = coo.compile_csc().expect("CSC assembly");
    let kappa_orig = dense_cond_f64(&compressed_to_dense_f64(mat.as_view()));
    assert!(
        kappa_orig > 1e11,
        "expected severely ill-conditioned matrix (kappa >= 1e11), got {kappa_orig:.3e}"
    );

    let mut ruiz_work = RuizWork::<f64>::with_capacity(n, n);
    let ruiz_rep = equilibrate_ruiz(mat.as_view(), 80, 1e-12, &mut ruiz_work).expect("Ruiz");

    assert!(ruiz_rep.converged, "Ruiz should converge: {ruiz_rep:?}");
    assert!(ruiz_rep.max_row_err < 1e-11);
    assert!(ruiz_rep.max_col_err < 1e-11);

    let mut mc64_work = Mc64Work::<f64>::with_capacity(n, mat.nnz());
    let m = mc64_matching(mat.pattern(), mat.values(), &mut mc64_work).expect("MC64");

    assert!(m.is_full_rank());
    assert_eq!(m.structural_rank, n);

    for (orig_r, col, &val) in mat.as_view().iter() {
        let dual_scaled = m.u[orig_r].exp() * val.abs() * m.v[col].exp();
        let direct_scaled = m.row_scale[orig_r] * val.abs() * m.col_scale[col];

        assert!(
            (dual_scaled - direct_scaled).abs() <= 1e-10 * direct_scaled.max(1.0),
            "exp(u_i) |a_ij| exp(v_j) mismatch: {dual_scaled} vs {direct_scaled}"
        );
        assert!(
            direct_scaled <= 1.0 + 1e-11,
            "MC64 off-diagonal bound violated: {direct_scaled}"
        );

        if m.row_perm[col] == orig_r {
            assert!(
                (direct_scaled - 1.0).abs() <= 1e-11,
                "MC64 matched diagonal should have unit magnitude, got {direct_scaled}"
            );
        }
    }

    let scaling =
        StaticPivotScaling::<f64>::compute(mat.as_view(), 40, 1e-10).expect("StaticPivot");
    let scaled_mat = scaling
        .apply_to_matrix(mat.as_view())
        .expect("apply scaling");
    let kappa_scaled = dense_cond_f64(&compressed_to_dense_f64(scaled_mat.as_view()));

    assert!(
        kappa_orig / kappa_scaled >= 1e4,
        "expected >= 1e4x condition-number reduction: orig={kappa_orig:.3e}, scaled={kappa_scaled:.3e}"
    );

    let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.03 * ((i * 5 + 1) as f64)).collect();
    let mut b = vec![0.0_f64; n];
    spmv_with_executor(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
        Executor::Seq,
    )
    .expect("rhs");

    let lu = SparseLu::new(scaled_mat.as_view()).expect("LU of scaled matrix");
    let mut work_vec = b.clone();
    let mut perm_buf = vec![0.0_f64; n];

    scaling
        .scale_rhs_in_place(&mut work_vec, &mut perm_buf)
        .expect("scale rhs");
    let mut y = vec![0.0_f64; n];
    lu.solve_into(&work_vec, &mut y).expect("solve scaled");
    scaling
        .unscale_solution_in_place(&mut y)
        .expect("unscale solution");

    let res_norm = rel_residual_f64(mat.as_view(), ConjTrans::NoTrans, &y, &b);
    assert!(
        res_norm <= 1e-13,
        "expected <= 1e-13 relative residual after unscaling, got {res_norm:.3e}"
    );

    let mut b_t = vec![0.0_f64; n];
    spmv_with_executor(
        mat.as_view(),
        ConjTrans::Trans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b_t),
        Accum::Replace,
        1.0,
        Executor::Seq,
    )
    .expect("rhs trans");

    let mut work_t = b_t.clone();
    scaling
        .scale_rhs_trans_in_place(&mut work_t)
        .expect("scale rhs trans");
    let mut y_t = vec![0.0_f64; n];
    lu.solve_trans_into(ConjTrans::Trans, &work_t, &mut y_t)
        .expect("solve scaled trans");
    scaling
        .unscale_solution_trans_in_place(&mut y_t, &mut perm_buf)
        .expect("unscale solution trans");

    let res_t = rel_residual_f64(mat.as_view(), ConjTrans::Trans, &y_t, &b_t);
    assert!(
        res_t <= 1e-13,
        "expected <= 1e-13 transpose residual after unscaling, got {res_t:.3e}"
    );
}

#[test]
fn scaling_complex64_roundtrip() {
    let n = 16usize;
    let mut coo = Coo::<Complex<f64>, usize>::new(n, n);

    for j in 0..n {
        let s_r = 10.0_f64.powf(-8.0 + 12.0 * (j as f64) / ((n - 1) as f64));
        let r0 = (j + 1) % n;
        let r1 = (j + 2) % n;
        coo.push(r0, j, Complex::from_cartesian(3.0 * s_r, 1.5 * s_r));
        coo.push(r1, j, Complex::from_cartesian(-0.4 * s_r, 0.3 * s_r));
    }

    let (mat, _) = coo.compile_csc().expect("CSC");
    let scaling = StaticPivotScaling::<f64>::compute(mat.as_view(), 40, 1e-10).expect("scaling");
    let scaled = scaling.apply_to_matrix(mat.as_view()).expect("apply");
    let lu = SparseLu::new(scaled.as_view()).expect("LU");

    let x_true: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::from_cartesian(1.0 + 0.1 * i as f64, -0.5 + 0.05 * i as f64))
        .collect();
    let mut b = vec![Complex::ZERO; n];
    spmv_with_executor(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        Complex::ONE,
        Executor::Seq,
    )
    .expect("spmv");

    let mut rhs = b.clone();
    let mut tmp = vec![Complex::ZERO; n];
    scaling
        .scale_rhs_in_place(&mut rhs, &mut tmp)
        .expect("scale");
    let mut sol = vec![Complex::ZERO; n];
    lu.solve_into(&rhs, &mut sol).expect("solve");
    scaling
        .unscale_solution_in_place(&mut sol)
        .expect("unscale");

    let res = rel_residual_c64(mat.as_view(), ConjTrans::NoTrans, &sol, &b);
    assert!(res <= 1e-13, "complex scaling residual {res:.3e}");
}

// ============================================================================
// Deliverable 2: Sparse-RHS Elimination-Tree / DAG Reach Solve
// ============================================================================

#[test]
fn sparse_rhs_triangular_and_lu_parity_real_and_complex() {
    let n = 48usize;
    let mut coo_l = Coo::<f64, usize>::new(n, n);
    let mut coo_u = Coo::<f64, usize>::new(n, n);
    let mut coo_a = Coo::<f64, usize>::new(n, n);

    for i in 0..n {
        coo_l.push(i, i, 2.5 + 0.02 * (i as f64));
        coo_u.push(i, i, 3.0 + 0.03 * (i as f64));
        coo_a.push(i, i, 6.0 + 0.05 * (i as f64));

        if i + 1 < n && i % 16 != 15 {
            coo_l.push(i + 1, i, -0.45);
            coo_u.push(i, i + 1, 0.35);
            coo_a.push(i + 1, i, -0.8);
            coo_a.push(i, i + 1, -0.6);
        }

        if i + 4 < n && (i / 16) == ((i + 4) / 16) {
            coo_l.push(i + 4, i, 0.2);
            coo_u.push(i, i + 4, -0.25);
            coo_a.push(i + 4, i, 0.3);
            coo_a.push(i, i + 4, -0.2);
        }
    }

    coo_a.push(2, 18, 0.7);
    coo_a.push(19, 34, -0.5);

    let (l_mat, _) = coo_l.compile_csc().expect("L");
    let (u_mat, _) = coo_u.compile_csc().expect("U");
    let (a_mat, _) = coo_a.compile_csc().expect("A");

    let rhs_idx = [3usize, 21, 40];
    let rhs_val = [1.5_f64, -2.25, 0.75];
    let mut b_dense = vec![0.0_f64; n];
    for (&i, &v) in rhs_idx.iter().zip(rhs_val.iter()) {
        b_dense[i] = v;
    }

    let mut work = SparseRhsWorkspace::<f64>::with_capacity(n);

    for &trans in &[ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let res_l = solve_sparse_rhs_lower(
            l_mat.as_view(),
            Diag::NonUnit,
            trans,
            &rhs_idx,
            &rhs_val,
            &mut work,
        )
        .expect("sparse lower");
        let mut x_l = vec![0.0_f64; n];
        res_l.scatter_into_dense(&mut x_l).expect("scatter L");
        let err_l = rel_residual_f64(l_mat.as_view(), trans, &x_l, &b_dense);
        assert!(err_l < 1e-13, "lower {trans:?} residual {err_l:.3e}");

        let res_u = solve_sparse_rhs_upper(
            u_mat.as_view(),
            Diag::NonUnit,
            trans,
            &rhs_idx,
            &rhs_val,
            &mut work,
        )
        .expect("sparse upper");
        let mut x_u = vec![0.0_f64; n];
        res_u.scatter_into_dense(&mut x_u).expect("scatter U");
        let err_u = rel_residual_f64(u_mat.as_view(), trans, &x_u, &b_dense);
        assert!(err_u < 1e-13, "upper {trans:?} residual {err_u:.3e}");
    }

    let lu_btf = factor_lu_with_opts(a_mat.as_view(), Ordering::Amd, true);
    assert!(lu_btf.symbolic().num_blocks() >= 3);

    for &trans in &[ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let sparse_sol =
            solve_sparse_rhs_lu(&lu_btf, trans, &rhs_idx, &rhs_val, &mut work).expect("sparse LU");
        let mut x_sparse = vec![0.0_f64; n];
        sparse_sol
            .scatter_into_dense(&mut x_sparse)
            .expect("scatter LU");

        let mut x_full = vec![0.0_f64; n];
        lu_btf
            .solve_trans_into(trans, &b_dense, &mut x_full)
            .expect("full LU");

        let diff = x_sparse
            .iter()
            .zip(x_full.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let norm = x_full.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            diff / norm < 1e-13,
            "real LU {trans:?} parity failed: rel diff = {:.3e}",
            diff / norm
        );
    }

    let mut coo_ac = Coo::<Complex<f64>, usize>::new(n, n);
    let mut coo_lc = Coo::<Complex<f64>, usize>::new(n, n);

    for i in 0..n {
        let d = Complex::from_cartesian(5.0 + 0.04 * i as f64, 1.2 + 0.02 * i as f64);
        coo_ac.push(i, i, d);
        coo_lc.push(i, i, d);

        if i + 1 < n && i % 16 != 15 {
            let sub = Complex::from_cartesian(-0.5, 0.35);
            let sup = Complex::from_cartesian(-0.4, -0.25);
            coo_ac.push(i + 1, i, sub);
            coo_ac.push(i, i + 1, sup);
            coo_lc.push(i + 1, i, sub);
        }
    }

    coo_ac.push(1, 17, Complex::from_cartesian(0.3, -0.4));
    coo_ac.push(20, 35, Complex::from_cartesian(-0.2, 0.5));

    let (ac_mat, _) = coo_ac.compile_csc().expect("AC");
    let (lc_mat, _) = coo_lc.compile_csc().expect("LC");
    let lu_c = factor_lu_with_opts(ac_mat.as_view(), Ordering::Amd, true);

    let rhs_c_val = [
        Complex::from_cartesian(1.2, -0.7),
        Complex::from_cartesian(-0.5, 2.1),
        Complex::from_cartesian(0.8, 0.4),
    ];
    let mut bc_dense = vec![Complex::ZERO; n];
    for (&i, &v) in rhs_idx.iter().zip(rhs_c_val.iter()) {
        bc_dense[i] = v;
    }

    let mut work_c = SparseRhsWorkspace::<Complex<f64>>::with_capacity(n);

    for &trans in &[ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let res_lc = solve_sparse_rhs_lower(
            lc_mat.as_view(),
            Diag::NonUnit,
            trans,
            &rhs_idx,
            &rhs_c_val,
            &mut work_c,
        )
        .expect("complex lower");
        let mut x_lc = vec![Complex::ZERO; n];
        res_lc.scatter_into_dense(&mut x_lc).expect("scatter LC");
        let err_lc = rel_residual_c64(lc_mat.as_view(), trans, &x_lc, &bc_dense);
        assert!(err_lc < 1e-13, "complex lower {trans:?} err {err_lc:.3e}");

        let sol_c = solve_sparse_rhs_lu(&lu_c, trans, &rhs_idx, &rhs_c_val, &mut work_c)
            .expect("complex sparse LU");
        let mut x_sc = vec![Complex::ZERO; n];
        sol_c.scatter_into_dense(&mut x_sc).expect("scatter LU C");

        let mut x_fc = vec![Complex::ZERO; n];
        lu_c.solve_trans_into(trans, &bc_dense, &mut x_fc)
            .expect("full LU C");

        let diff = x_sc
            .iter()
            .zip(x_fc.iter())
            .map(|(&a, &b)| (a - b).abs_sq())
            .sum::<f64>()
            .sqrt();
        let norm = x_fc.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();
        assert!(
            diff / norm < 1e-13,
            "complex LU {trans:?} parity failed: rel diff = {:.3e}",
            diff / norm
        );
    }
}

#[test]
fn sparse_rhs_reach_sublinear_on_large_circuit() {
    let n = 600usize;
    let mut coo_l = Coo::<f64, usize>::new(n, n);
    let mut coo_a = Coo::<f64, usize>::new(n, n);

    for i in 0..n {
        coo_l.push(i, i, 4.0);
        coo_a.push(i, i, 8.0);

        if i + 1 < n && (i + 1) % 20 != 0 {
            coo_l.push(i + 1, i, -0.5);
            coo_a.push(i + 1, i, -1.0);
            coo_a.push(i, i + 1, -0.9);
        }
    }

    let (l_mat, _) = coo_l.compile_csc().expect("L");
    let (a_mat, _) = coo_a.compile_csc().expect("A");
    let lu = factor_lu_with_opts(a_mat.as_view(), Ordering::Amd, true);

    let rhs_idx = [585usize, 592];
    let rhs_val = [2.0_f64, -1.5];
    let mut b_dense = vec![0.0_f64; n];
    for (&i, &v) in rhs_idx.iter().zip(rhs_val.iter()) {
        b_dense[i] = v;
    }

    let mut work = SparseRhsWorkspace::<f64>::with_capacity(n);

    let res_l = solve_sparse_rhs_lower(
        l_mat.as_view(),
        Diag::NonUnit,
        ConjTrans::NoTrans,
        &rhs_idx,
        &rhs_val,
        &mut work,
    )
    .expect("large lower");
    assert!(
        res_l.visited_cols <= 20,
        "expected visited_cols << n (600), got {}",
        res_l.visited_cols
    );

    let mut x_l = vec![0.0_f64; n];
    res_l.scatter_into_dense(&mut x_l).expect("scatter");
    assert!(rel_residual_f64(l_mat.as_view(), ConjTrans::NoTrans, &x_l, &b_dense) < 1e-13);

    let res_lu = solve_sparse_rhs_lu(&lu, ConjTrans::NoTrans, &rhs_idx, &rhs_val, &mut work)
        .expect("large LU");
    assert!(
        res_lu.visited_cols <= 40,
        "expected LU visited_cols << n (600), got {}",
        res_lu.visited_cols
    );

    let mut x_lu = vec![0.0_f64; n];
    res_lu.scatter_into_dense(&mut x_lu).expect("scatter LU");
    assert!(rel_residual_f64(a_mat.as_view(), ConjTrans::NoTrans, &x_lu, &b_dense) < 1e-13);
}

// ============================================================================
// Deliverable 3: Dulmage-Mendelsohn BTF & Subtree-Dirty Partial Refactorization
// ============================================================================

#[test]
fn btf_decompose_reducible_circuit_blocks() {
    let n = 24usize;
    let mut coo = Coo::<f64, usize>::new(n, n);
    let perm = |i: usize| (i * 5 + 7) % n;

    for blk in 0..4 {
        let base = blk * 6;
        for k in 0..6 {
            let r = base + k;
            let c1 = base + ((k + 1) % 6);
            coo.push(perm(r), r, 4.0);
            coo.push(perm(r), c1, -1.0);
        }
    }

    coo.push(perm(1), 7, 0.5);
    coo.push(perm(8), 14, -0.4);
    coo.push(perm(15), 20, 0.3);

    let (mat, _) = coo.compile_csc().expect("CSC");
    let btf = btf_decompose(mat.pattern()).expect("BTF");

    assert_eq!(btf.structural_rank, n);
    assert_eq!(btf.num_blocks(), 4);

    let mut block_of = vec![0usize; n];
    let offsets = &btf.block_offsets;
    for b in 0..btf.num_blocks() {
        block_of[offsets[b]..offsets[b + 1]].fill(b);
    }

    let mut inv_row = vec![0usize; n];
    let mut inv_col = vec![0usize; n];
    for (p, &r) in btf.row_perm.iter().enumerate() {
        inv_row[r] = p;
    }
    for (p, &c) in btf.col_perm.iter().enumerate() {
        inv_col[c] = p;
    }

    let mut diag_present = vec![false; n];
    for (orig_r, orig_c, _) in mat.as_view().iter() {
        let pr = inv_row[orig_r];
        let pc = inv_col[orig_c];
        assert!(
            block_of[pr] <= block_of[pc],
            "entry below diagonal block: block({pr})={} > block({pc})={}",
            block_of[pr],
            block_of[pc]
        );
        if pr == pc {
            diag_present[pr] = true;
        }
    }

    assert!(
        diag_present.iter().all(|&d| d),
        "diagonal must be zero-free"
    );
}

#[test]
fn dirty_subtree_partial_refactor_parity_bit_exact_and_skip_rate() {
    let sub_n = 25usize;
    let num_subs = 16usize;
    let n = sub_n * num_subs; // 400

    let build_circuit = |perturb: bool, unstable_pivot: bool| -> CompressedMat<f64, usize> {
        let mut coo = Coo::<f64, usize>::new(n, n);

        for s in 0..num_subs {
            let base = s * sub_n;
            for gy in 0..5 {
                for gx in 0..5 {
                    let local = gy * 5 + gx;
                    let idx = base + local;
                    let mut diag = 10.0 + 0.01 * (idx as f64);

                    if perturb && s == 0 && local < 20 {
                        diag += 2.75 + 0.1 * (local as f64);
                    }

                    if unstable_pivot && idx == 0 {
                        diag = 1e-14;
                    }

                    coo.push(idx, idx, diag);

                    if gx + 1 < 5 {
                        let nb = base + gy * 5 + (gx + 1);
                        let mut g = -1.2;
                        if perturb && s == 0 && local < 20 {
                            g = -1.55;
                        }
                        coo.push(idx, nb, g);
                        coo.push(nb, idx, g * 0.95);
                    }

                    if gy + 1 < 5 {
                        let nb = base + (gy + 1) * 5 + gx;
                        coo.push(idx, nb, -1.1);
                        coo.push(nb, idx, -1.05);
                    }
                }
            }

            let hub = base + 24;
            let next_hub = ((s + 1) % num_subs) * sub_n + 24;
            coo.push(hub, next_hub, -0.4);
            coo.push(next_hub, hub, -0.35);
        }

        coo.compile_csc().expect("CSC circuit").0
    };

    let mat0 = build_circuit(false, false);
    let mat1 = build_circuit(true, false);

    let mut lu_partial = factor_lu_with_opts(mat0.as_view(), Ordering::Amd, false);
    let lu_full = factor_lu_with_opts(mat1.as_view(), Ordering::Amd, false);

    // 5% of columns (20 leaf columns in subcircuit 0).
    let dirty_cols: Vec<usize> = (0..20).collect();

    let mut dirty_work = DirtyRefactorWorkspace::<f64>::new();
    let ancestors = lu_partial
        .dirty_ancestors(&dirty_cols, &mut dirty_work)
        .expect("dirty_ancestors");
    let mut is_dirty_col = vec![false; n];
    for &c in &ancestors {
        is_dirty_col[c] = true;
    }

    let snapshots_before: Vec<_> = (0..n)
        .filter(|&c| !is_dirty_col[c])
        .map(|c| (c, lu_partial.factor_column_snapshot(c).expect("snapshot")))
        .collect();

    let mut scratch = MemBuffer::new(
        lu_partial
            .symbolic()
            .factor_scratch_req::<f64>(Executor::Seq),
    );
    let report = lu_partial
        .refactor_dirty_columns(
            mat1.as_view(),
            &dirty_cols,
            &mut dirty_work,
            Executor::Seq,
            &mut scratch,
        )
        .expect("dirty refactor");

    assert_eq!(report.status, RefactorStatus::Reused);
    assert_eq!(report.total_cols, n);
    assert_eq!(report.refactored_cols, ancestors.len());
    assert!(
        report.skipped_cols * 100 >= 60 * report.total_cols,
        "expected >= 60% columns skipped, got {}/{} ({:.1}%)",
        report.skipped_cols,
        report.total_cols,
        100.0 * report.skipped_cols as f64 / report.total_cols as f64
    );

    for (col, (u_before, diag_before, l_before)) in snapshots_before {
        let (u_after, diag_after, l_after) = lu_partial
            .factor_column_snapshot(col)
            .expect("snapshot after");
        assert_eq!(
            diag_before.to_bits(),
            diag_after.to_bits(),
            "diag changed on untouched col {col}"
        );
        assert_eq!(u_before.len(), u_after.len());
        assert_eq!(l_before.len(), l_after.len());
        for (a, b) in u_before.iter().zip(u_after.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "U changed on untouched col {col}");
        }
        for (a, b) in l_before.iter().zip(l_after.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "L changed on untouched col {col}");
        }
    }

    let rhs: Vec<f64> = (0..n).map(|i| ((i * 13 + 5) as f64).sin()).collect();
    let mut x_partial = vec![0.0_f64; n];
    let mut x_full = vec![0.0_f64; n];
    lu_partial
        .solve_into(&rhs, &mut x_partial)
        .expect("solve partial");
    lu_full.solve_into(&rhs, &mut x_full).expect("solve full");

    let diff = x_partial
        .iter()
        .zip(x_full.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let norm = x_full.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        diff / norm < 1e-13,
        "partial vs full parity failed: rel diff = {:.3e}",
        diff / norm
    );

    let mat_unstable = build_circuit(true, true);
    let rep_unstable = lu_partial
        .refactor_dirty_columns(
            mat_unstable.as_view(),
            &[0usize],
            &mut dirty_work,
            Executor::Seq,
            &mut scratch,
        )
        .expect("unstable pivot fallback");
    assert_eq!(rep_unstable.status, RefactorStatus::Repivoted);

    let mut x_u = vec![0.0_f64; n];
    lu_partial
        .solve_into(&rhs, &mut x_u)
        .expect("solve repivoted");
    assert!(rel_residual_f64(mat_unstable.as_view(), ConjTrans::NoTrans, &x_u, &rhs) < 1e-13);
}

// ============================================================================
// Deliverable 4: MixedPrecisionLuPrecond (FP32/FP64) & SplitOperatorPrecond
// ============================================================================

struct DenseCouplingOp {
    mat: Mat<f64>,
}

impl LinOp<f64> for DenseCouplingOp {
    fn nrows(&self) -> usize {
        self.mat.nrows()
    }

    fn ncols(&self) -> usize {
        self.mat.ncols()
    }

    fn apply(
        &self,
        x: VectorView<'_, f64>,
        mut y: VectorViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.mat.nrows();

        for i in 0..n {
            let mut sum = 0.0_f64;
            for j in 0..n {
                sum += self.mat[(i, j)] * x[j];
            }
            let scaled = alpha * sum;
            y[i] = match accum {
                Accum::Replace => scaled,
                Accum::Add => y[i] + scaled,
            };
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        _trans: ConjTrans,
        x: VectorView<'_, f64>,
        y: VectorViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply(x, y, accum, alpha, exec, stack)
    }

    fn apply_block(
        &self,
        _trans: ConjTrans,
        x: MatrixView<'_, f64>,
        mut y: MatrixViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.mat.nrows();
        let nrhs = x.ncols();

        for col in 0..nrhs {
            for i in 0..n {
                let mut sum = 0.0_f64;
                for j in 0..n {
                    sum += self.mat[(i, j)] * x[(j, col)];
                }
                let scaled = alpha * sum;
                y[(i, col)] = match accum {
                    Accum::Replace => scaled,
                    Accum::Add => y[(i, col)] + scaled,
                };
            }
        }

        Ok(())
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }
}

#[test]
fn mixed_precision_fp32_lu_ir_and_split_operator_coupled_rc() {
    let n = 128usize;
    let h = 1e-9_f64;
    let mut coo_m = Coo::<f64, usize>::new(n, n);
    let mut coo_c = Coo::<f64, usize>::new(n, n);
    let mut dense_c = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        let g_self = 1e-2 + 5e-4 * ((i % 7) as f64);
        let c_gnd = 2e-12 * (1.0 + 0.1 * ((i % 5) as f64));
        let mut diag_m = g_self + c_gnd / h;

        if i + 1 < n {
            let g_nb = 2.5e-3;
            diag_m += g_nb;
            coo_m.push(i, i + 1, -g_nb);
            coo_m.push(i + 1, i, -g_nb);
        }

        if i + 8 < n {
            let g_far = 1.0e-3;
            diag_m += g_far;
            coo_m.push(i, i + 8, -g_far);
            coo_m.push(i + 8, i, -g_far);
        }

        coo_m.push(i, i, diag_m);

        for &stride in &[3usize, 11, 29] {
            if i + stride < n {
                let c_coup = 1.2e-13 / h;
                coo_c.push(i, i, c_coup);
                coo_c.push(i + stride, i + stride, c_coup);
                coo_c.push(i, i + stride, -c_coup);
                coo_c.push(i + stride, i, -c_coup);

                dense_c[(i, i)] += c_coup;
                dense_c[(i + stride, i + stride)] += c_coup;
                dense_c[(i, i + stride)] -= c_coup;
                dense_c[(i + stride, i)] -= c_coup;
            }
        }
    }

    let (m_mat, _) = coo_m.compile_csc().expect("M");
    let (c_mat, _) = coo_c.compile_csc().expect("C_c");
    let rhs: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 7 + 1) as f64).cos()).collect();

    // 4a. MixedPrecisionLuPrecond standalone iterative refinement on M x = b.
    let precond = MixedPrecisionLuPrecond::<f64, usize>::factor_with_options(
        m_mat.as_view(),
        MixedPrecisionLuOptions::default(),
        Executor::Seq,
    )
    .expect("FP32 LU precond");

    let mut x_ir = vec![0.0_f64; n];
    let mut ir_buf = MemBuffer::new(precond.solve_ir_scratch_req(Executor::Seq));
    let ir_rep = precond
        .solve_ir_in_place(
            m_mat.as_view(),
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_ir),
            12,
            1e-14,
            Executor::Seq,
            &mut ir_buf,
        )
        .expect("FP32/FP64 IR");

    assert!(ir_rep.converged, "IR did not converge: {ir_rep:?}");
    assert!(
        ir_rep.backward_error <= 1e-13,
        "expected <= 1e-13 f64 backward error, got {:.3e}",
        ir_rep.backward_error
    );

    // 4b. SplitOperatorPrecond (FP32 LU on M only) + GcroDr solving (M + C_c) x = b with sparse C_c.
    let split_op_sparse =
        SplitOperator::new(m_mat.as_view(), c_mat.as_view()).expect("SplitOp sparse");
    let split_pre_fp32 = SplitOperatorPrecond::from_fp32_lu(
        m_mat.as_view(),
        MixedPrecisionLuOptions::default(),
        Executor::Seq,
    )
    .expect("split fp32");

    let gcrodr_opts = GcroDrOptions::<f64>::default()
        .with_rtol(1e-14)
        .with_atol(1e-15)
        .with_max_iterations(80)
        .with_subspace_dim(30)
        .with_recycle_dim(8);
    let mut gcrodr = GcroDr::<f64>::new(gcrodr_opts);
    let mut x_split = vec![0.0_f64; n];
    let mut g_buf = MemBuffer::new(gcrodr.solve_same_operator_scratch_req(
        &split_op_sparse,
        &split_pre_fp32,
        Executor::Seq,
    ));

    let outcome = split_pre_fp32
        .solve_gcrodr_in_place(
            m_mat.as_view(),
            c_mat.as_view(),
            &mut gcrodr,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_split),
            false,
            Executor::Seq,
            &mut g_buf,
        )
        .expect("GcroDr split solve");
    assert!(outcome.is_converged(), "GcroDr failed: {outcome:?}");

    let mut ax = vec![0.0_f64; n];
    let mut op_buf = MemBuffer::new(split_op_sparse.apply_scratch_req(Executor::Seq));
    split_op_sparse
        .apply(
            VectorView::from_slice(&x_split),
            VectorViewMut::from_slice(&mut ax),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut op_buf),
        )
        .expect("split apply");

    let err = ax
        .iter()
        .zip(rhs.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        / rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(err <= 1e-13, "split operator f64 residual {err:.3e}");

    // 4c. Dense C_c coupling operator with FP64 SplitOperatorPrecond + GMRES.
    let dense_op = DenseCouplingOp { mat: dense_c };
    let split_op_dense = SplitOperator::new(m_mat.as_view(), &dense_op).expect("SplitOp dense");
    let split_pre_fp64 = SplitOperatorPrecond::from_fp64_lu(m_mat.as_view()).expect("split fp64");

    let gmres_opts = IterativeOptions::<f64>::default()
        .with_rtol(1e-14)
        .with_atol(1e-15)
        .with_max_iterations(80)
        .with_restart(30);
    let mut x_dense = vec![0.0_f64; n];
    let mut gm_buf = MemBuffer::new(Gmres::scratch_req(
        &split_op_dense,
        &split_pre_fp64,
        30,
        Executor::Seq,
    ));

    let out_gm = split_pre_fp64
        .solve_gmres_in_place(
            m_mat.as_view(),
            dense_op,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_dense),
            gmres_opts,
            Executor::Seq,
            &mut gm_buf,
        )
        .expect("GMRES dense split solve");
    assert!(out_gm.is_converged(), "GMRES failed: {out_gm:?}");

    let diff = x_dense
        .iter()
        .zip(x_split.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt()
        / x_split.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(diff <= 1e-12, "dense vs sparse split mismatch {diff:.3e}");
}

// ============================================================================
// Deliverable 5: Unpivoted Complex-Symmetric LL^T & Singularity-Safe Woodbury
// ============================================================================

#[test]
fn complex_symmetric_llt_frequency_sweep_shared_symbolic() {
    let grid = 10usize;
    let n = grid * grid; // 100

    let build_a = |omega: f64| -> CompressedMat<Complex<f64>, usize> {
        let mut coo = Coo::<Complex<f64>, usize>::new(n, n);

        for iy in 0..grid {
            for ix in 0..grid {
                let r = iy * grid + ix;
                let g_diag = 4.5 + 0.02 * (r as f64);
                let c_diag = 1.5e-6 * (1.0 + 0.05 * ((r % 7) as f64));
                coo.push(r, r, Complex::from_cartesian(g_diag, omega * c_diag));

                if ix + 1 < grid {
                    let nb = r + 1;
                    let val = Complex::from_cartesian(-0.8, -omega * 2.5e-7);
                    coo.push(r, nb, val);
                    coo.push(nb, r, val);
                }

                if iy + 1 < grid {
                    let nb = r + grid;
                    let val = Complex::from_cartesian(-0.7, omega * 1.5e-7);
                    coo.push(r, nb, val);
                    coo.push(nb, r, val);
                }
            }
        }

        coo.compile_csc().expect("CSC complex symmetric").0
    };

    let a0 = build_a(0.0);
    let symbolic = SymbolicComplexSymmetric::new(a0.pattern()).expect("shared symbolic");
    let mut factor_buf = MemBuffer::new(
        SparseComplexSymmetricLlt::<f64, usize>::factor_scratch_req(&symbolic),
    );
    let mut solve_buf = MemBuffer::new(SparseComplexSymmetricLlt::<f64, usize>::solve_scratch_req(
        &symbolic, 1,
    ));

    let mut llt = SparseComplexSymmetricLlt::<f64, usize>::factor(
        a0.as_view(),
        &symbolic,
        Executor::Seq,
        &mut factor_buf,
    )
    .expect("initial LL^T");

    let rhs: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::from_cartesian(((i + 1) as f64).sin(), ((i * 3 + 2) as f64).cos()))
        .collect();

    let omegas = [0.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7];

    for &omega in &omegas {
        let a_w = build_a(omega);
        llt.refactor(a_w.as_view(), &symbolic, Executor::Seq, &mut factor_buf)
            .expect("LL^T refactor across frequency");

        for &mode in &[ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut x = rhs.clone();
            llt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                mode,
                Executor::Seq,
                &mut solve_buf,
            )
            .expect("LL^T solve");

            let res = rel_residual_c64(a_w.as_view(), mode, &x, &rhs);
            assert!(
                res < 1e-13,
                "LL^T omega={omega:.1e} mode={mode:?} residual={res:.3e}"
            );
        }
    }

    let a_hi = build_a(1e6);
    llt.refactor(a_hi.as_view(), &symbolic, Executor::Seq, &mut factor_buf)
        .expect("refactor hi");
    let lu = SparseLu::new(a_hi.as_view()).expect("SparseLu ref");

    let mut x_llt = rhs.clone();
    llt.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x_llt),
        ConjTrans::NoTrans,
        Executor::Seq,
        &mut solve_buf,
    )
    .expect("LL^T solve");
    let mut x_lu = vec![Complex::ZERO; n];
    lu.solve_into(&rhs, &mut x_lu).expect("LU solve");

    let diff = x_llt
        .iter()
        .zip(x_lu.iter())
        .map(|(&a, &b)| (a - b).abs_sq())
        .sum::<f64>()
        .sqrt()
        / x_lu.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();
    assert!(diff < 1e-13, "LL^T vs SparseLu diff {diff:.3e}");
}

#[test]
fn woodbury_inverse_free_singular_delta_and_freq_sweep() {
    let n = 36usize;
    let k = 6usize;

    let mut coo = Coo::<Complex<f64>, usize>::new(n, n);
    for i in 0..n {
        coo.push(i, i, Complex::from_cartesian(6.0 + 0.05 * i as f64, 0.5));
        if i + 1 < n {
            let v = Complex::from_cartesian(-0.9, 0.1);
            coo.push(i, i + 1, v);
            coo.push(i + 1, i, v);
        }
    }
    let (a_base, _) = coo.compile_csc().expect("base CSC");
    let llt_base =
        SparseComplexSymmetricLlt::<f64, usize>::new(a_base.as_view()).expect("base LL^T");

    let mut u_mat = Mat::<Complex<f64>>::zeros(n, k);
    let mut v_mat = Mat::<Complex<f64>>::zeros(n, k);
    for col in 0..k {
        let i0 = (col * 5) % n;
        let i1 = (col * 5 + 3) % n;
        u_mat[(i0, col)] = Complex::from_cartesian(1.0, 0.0);
        u_mat[(i1, col)] = Complex::from_cartesian(-1.0, 0.0);
        v_mat[(i0, col)] = Complex::from_cartesian(1.0, 0.0);
        v_mat[(i1, col)] = Complex::from_cartesian(-1.0, 0.0);
    }

    // Case 1: Pure Delta C at omega = 0 => Delta = 0 (maximally singular).
    let delta_zero = Mat::<Complex<f64>>::zeros(k, k);
    let mut wb = WoodburySolver::new(
        llt_base,
        u_mat.view(),
        delta_zero.view(),
        v_mat.view(),
        Executor::Seq,
    )
    .expect("Woodbury with singular zero Delta");

    let m_zero = wb.perturbation_operator().expect("M for zero Delta");
    assert_eq!(m_zero.norm_frobenius(), 0.0);

    let rhs_mat = Mat::try_from_fn(n, 2, |i, c| {
        Complex::from_cartesian((i + 1) as f64 * 0.1, -(c as f64 + 0.5))
    })
    .expect("rhs");

    let sol_zero = wb.solve(rhs_mat.view()).expect("solve with zero Delta");
    let sol_base = wb.base().solve(rhs_mat.view()).expect("base solve");
    for c in 0..2 {
        for i in 0..n {
            assert!((sol_zero[(i, c)] - sol_base[(i, c)]).abs() < 1e-13);
        }
    }

    // Case 2: Rank-deficient singular Delta (rank 2 out of 6).
    let mut delta_sing = Mat::<Complex<f64>>::zeros(k, k);
    delta_sing[(0, 0)] = Complex::from_cartesian(0.0, 3.5);
    delta_sing[(0, 2)] = Complex::from_cartesian(0.0, -1.2);
    delta_sing[(2, 0)] = Complex::from_cartesian(0.0, -1.2);
    delta_sing[(2, 2)] = Complex::from_cartesian(0.0, 2.8);

    let mut upd_buf = MemBuffer::new(wb.update_perturbation_scratch_req());
    wb.update_perturbation_in_place(delta_sing.view(), MemStack::new(&mut upd_buf))
        .expect("singularity-safe update");

    let k_mat = wb.transfer_matrix().expect("transfer matrix K");
    let m_op = wb.perturbation_operator().expect("M op");
    let m_standalone =
        compute_inverse_free_perturbation(delta_sing.view(), k_mat).expect("standalone M");

    for j in 0..k {
        for i in 0..k {
            assert!((m_op[(i, j)] - m_standalone[(i, j)]).abs() < 1e-14);
        }
    }

    for j in 0..k {
        for i in 0..k {
            let mut lhs = m_op[(i, j)];
            for l in 0..k {
                let mut dk_il = Complex::<f64>::ZERO;
                for t in 0..k {
                    dk_il += delta_sing[(i, t)] * k_mat[(t, l)];
                }
                lhs += dk_il * m_op[(l, j)];
            }
            assert!(
                (lhs - delta_sing[(i, j)]).abs() < 1e-13,
                "(I + Delta K) M != Delta at ({i},{j})"
            );
        }
    }

    let sol_sing = wb
        .solve(rhs_mat.view())
        .expect("Woodbury solve singular Delta");

    for col in 0..2 {
        let mut x_col = vec![Complex::ZERO; n];
        for i in 0..n {
            x_col[i] = sol_sing[(i, col)];
        }

        let mut ax = vec![Complex::ZERO; n];
        spmv_with_executor(
            a_base.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_col),
            VectorViewMut::from_slice(&mut ax),
            Accum::Replace,
            Complex::ONE,
            Executor::Seq,
        )
        .expect("base spmv");

        let mut vh_x = vec![Complex::<f64>::ZERO; k];
        for r in 0..k {
            for i in 0..n {
                vh_x[r] += v_mat[(i, r)].conj() * x_col[i];
            }
        }
        let mut d_vh_x = vec![Complex::<f64>::ZERO; k];
        for r in 0..k {
            for c in 0..k {
                d_vh_x[r] += delta_sing[(r, c)] * vh_x[c];
            }
        }
        for i in 0..n {
            for r in 0..k {
                ax[i] += u_mat[(i, r)] * d_vh_x[r];
            }
        }

        let mut err_sq = 0.0_f64;
        let mut rhs_sq = 0.0_f64;
        for i in 0..n {
            err_sq += (ax[i] - rhs_mat[(i, col)]).abs_sq();
            rhs_sq += rhs_mat[(i, col)].abs_sq();
        }
        let rel = err_sq.sqrt() / rhs_sq.sqrt();
        assert!(
            rel < 1e-13,
            "Woodbury singular Delta col {col} residual {rel:.3e}"
        );
    }
}

#[test]
fn sparse_rhs_and_dirty_workspaces_handle_distinct_factorizations_sharing_symbolic_lu() {
    // Arrange: one shared `SymbolicLu` (single block) with a sparse backbone plus a dense last
    // row (mimicking a supply/tail hub node in an MNA matrix). In `mat_a` diagonal entries
    // dominate so no row swaps occur; in `mat_b` the dense hub row is dominant in column 0 so
    // partial pivoting swaps it to step 0, producing a strictly different pivot permutation AND
    // dramatically different L/U fill-in.
    let n = 10usize;
    let mut coo_pat = Coo::<Complex<f64>, usize>::new(n, n);

    for i in 0..n {
        coo_pat.push(i, i, Complex::ONE);

        if i + 1 < n {
            coo_pat.push(i + 1, i, Complex::ONE);
            coo_pat.push(i, i + 1, Complex::ONE);
        }

        // Dense hub row `n - 1` and dense hub column `n - 1`.
        if i + 1 < n {
            coo_pat.push(n - 1, i, Complex::ONE);
            coo_pat.push(i, n - 1, Complex::ONE);
        }
    }

    let (pat_mat, _) = coo_pat.compile_csc().expect("pattern CSC");
    let pattern = pat_mat.pattern().clone();
    let sym = SymbolicLu::with_options(
        &pattern,
        SymbolicLuOptions {
            ordering: Ordering::Natural,
            use_btf: false,
        },
    )
    .expect("shared symbolic LU");

    let build_mat = |hub_pivots_first: bool| -> CompressedMat<Complex<f64>, usize> {
        let mut vals = vec![Complex::ZERO; pattern.nnz()];

        for col in 0..n {
            for off in pattern.lane_range(col) {
                let row = pattern.indices()[off];
                vals[off] = if row == col {
                    if hub_pivots_first && col == 0 {
                        Complex::from_cartesian(1e-4, 2e-4)
                    } else {
                        Complex::from_cartesian(10.0 + 0.3 * col as f64, 0.4)
                    }
                } else if row == n - 1 {
                    if hub_pivots_first && col == 0 {
                        Complex::from_cartesian(2.0, 25.0)
                    } else {
                        Complex::from_cartesian(-0.35, 0.65 + 0.05 * col as f64)
                    }
                } else if col == n - 1 {
                    Complex::from_cartesian(0.45, -0.55 - 0.04 * row as f64)
                } else if row > col {
                    Complex::from_cartesian(-0.7, 0.25)
                } else {
                    Complex::from_cartesian(-0.5, -0.3)
                };
            }
        }

        CompressedMat::from_pattern_and_values(pattern.clone(), vals).expect("mat")
    };

    let mat_a = build_mat(false);
    let mat_b = build_mat(true);
    let opts = NumericLuOptions {
        pivot_tolerance: 0.5,
        ..NumericLuOptions::default()
    };

    let mut scratch = MemBuffer::new(sym.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    let lu_a = SparseLu::factor(mat_a.as_view(), &sym, opts, Executor::Seq, &mut scratch)
        .expect("factor A");
    let lu_b = SparseLu::factor(mat_b.as_view(), &sym, opts, Executor::Seq, &mut scratch)
        .expect("factor B");

    assert_ne!(
        lu_a.l_nnz() + lu_a.u_nnz(),
        lu_b.l_nnz() + lu_b.u_nnz(),
        "test setup must trigger distinct pivot fill patterns between lu_a and lu_b"
    );

    let rhs_idx = [1usize, 5];
    let rhs_val = [
        Complex::from_cartesian(1.5, -0.8),
        Complex::from_cartesian(-0.4, 2.2),
    ];
    let mut b_dense = vec![Complex::ZERO; n];

    for (&i, &v) in rhs_idx.iter().zip(rhs_val.iter()) {
        b_dense[i] = v;
    }

    // Act & Assert: reuse ONE `SparseRhsWorkspace` across `lu_a -> lu_b -> lu_a` for all transposes.
    let mut rhs_ws = SparseRhsWorkspace::<Complex<f64>>::with_capacity(n);

    for &(lu, label) in &[(&lu_a, "A1"), (&lu_b, "B"), (&lu_a, "A2")] {
        for &trans in &[ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let sparse = solve_sparse_rhs_lu(lu, trans, &rhs_idx, &rhs_val, &mut rhs_ws)
                .expect("sparse RHS solve");
            let mut x_sparse = vec![Complex::ZERO; n];
            sparse.scatter_into_dense(&mut x_sparse).expect("scatter");

            let mut x_dense = vec![Complex::ZERO; n];
            lu.solve_trans_into(trans, &b_dense, &mut x_dense)
                .expect("dense LU solve");

            let diff = x_sparse
                .iter()
                .zip(x_dense.iter())
                .map(|(&x, &y)| (x - y).abs_sq())
                .sum::<f64>()
                .sqrt();
            let norm = x_dense.iter().map(|v| v.abs_sq()).sum::<f64>().sqrt();

            assert!(
                diff / norm.max(1e-30) < 1e-13,
                "shared SymbolicLu {label} {trans:?} stale cache mismatch: rel_err={:.3e}",
                diff / norm.max(1e-30)
            );
        }
    }

    // Act & Assert: reuse ONE `DirtyRefactorWorkspace` across distinct `lu_a` and `lu_b` sharing `sym`.
    let mut dirty_ws = DirtyRefactorWorkspace::<Complex<f64>>::new();
    let mut lu_a_mut = lu_a;
    let mut lu_b_mut = lu_b;

    let mut mat_a_mod = mat_a.clone();
    let mut mat_b_mod = mat_b.clone();
    mat_a_mod.values_mut()[pattern.lane_range(3).start] += Complex::from_cartesian(0.7, -0.3);
    mat_b_mod.values_mut()[pattern.lane_range(3).start] += Complex::from_cartesian(-0.4, 0.9);

    let mut dirty_scratch = MemBuffer::new(
        sym.factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym.refactor_scratch_req::<Complex<f64>>(Executor::Seq)),
    );

    lu_a_mut
        .refactor_dirty_columns(
            mat_a_mod.as_view(),
            &[3],
            &mut dirty_ws,
            Executor::Seq,
            &mut dirty_scratch,
        )
        .expect("dirty refactor A");
    lu_b_mut
        .refactor_dirty_columns(
            mat_b_mod.as_view(),
            &[3],
            &mut dirty_ws,
            Executor::Seq,
            &mut dirty_scratch,
        )
        .expect("dirty refactor B");

    let mut x_a = vec![Complex::ZERO; n];
    lu_a_mut.solve_into(&b_dense, &mut x_a).expect("solve A");
    assert!(
        rel_residual_c64(mat_a_mod.as_view(), ConjTrans::NoTrans, &x_a, &b_dense) < 1e-13,
        "dirty refactor A residual too large"
    );

    let mut x_b = vec![Complex::ZERO; n];
    lu_b_mut.solve_into(&b_dense, &mut x_b).expect("solve B");
    assert!(
        rel_residual_c64(mat_b_mod.as_view(), ConjTrans::NoTrans, &x_b, &b_dense) < 1e-13,
        "dirty refactor B residual too large"
    );
}
