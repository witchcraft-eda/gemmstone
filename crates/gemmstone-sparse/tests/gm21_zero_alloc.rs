//! Dedicated counting-allocator zero-warm-loop-allocation test covering ALL GM21 + GM20 sparse
//! warm loops:
//! - `equilibrate_ruiz`, `mc64_matching`, `StaticPivotScaling`
//! - `solve_sparse_rhs_lower`, `solve_sparse_rhs_upper`, `solve_sparse_rhs_lu` (NoTrans & Trans)
//! - `SparseLu::refactor_dirty_columns`
//! - `MixedPrecisionLuPrecond` (`refactor`, `apply`, `solve_ir_in_place`) + `SplitOperatorPrecond` + `GcroDr`
//! - `SparseComplexSymmetricLlt` (`refactor`, `solve_vec_in_place`)
//! - `WoodburySolver` (`update_perturbation_in_place`, `perturbation_operator_into`, `solve_in_place`)
#![cfg(not(miri))]

use gemmstone_core::{
    Complex, ConjTrans, Diag, Executor, MemBuffer, MemStack, Preconditioner, VectorView,
    VectorViewMut,
};
use gemmstone_dense::Mat;
use gemmstone_krylov::{GcroDr, GcroDrOptions};
use gemmstone_sparse::{
    Coo, DirtyRefactorWorkspace, Mc64Work, MixedPrecisionLuOptions, MixedPrecisionLuPrecond,
    NumericLuOptions, Ordering, RuizWork, SparseComplexSymmetricLlt, SparseLu, SparseRhsWorkspace,
    SplitOperator, SplitOperatorPrecond, StaticPivotScaling, SymbolicComplexSymmetric, SymbolicLu,
    SymbolicLuOptions, WoodburySolver, equilibrate_ruiz, mc64_matching, solve_sparse_rhs_lower,
    solve_sparse_rhs_lu, solve_sparse_rhs_upper,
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

fn measure_allocs<F: FnOnce()>(label: &str, f: F) {
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    f();
    TRACK.store(false, SeqCst);
    let count = ALLOCATIONS.load(SeqCst);
    assert_eq!(
        count, 0,
        "{label}: expected 0 warm-loop heap allocations, observed {count}"
    );
}

#[test]
fn gm21_sparse_all_warm_loops_zero_heap_allocations() {
    let n = 48usize;

    let mut coo_a = Coo::<f64, usize>::new(n, n);
    let mut coo_l = Coo::<f64, usize>::new(n, n);
    let mut coo_u = Coo::<f64, usize>::new(n, n);
    let mut coo_c = Coo::<f64, usize>::new(n, n);

    for i in 0..n {
        let diag = 8.0 + 0.05 * (i as f64);
        coo_a.push(i, i, diag);
        coo_l.push(i, i, diag);
        coo_u.push(i, i, diag);

        if i + 1 < n {
            coo_a.push(i, i + 1, -1.1);
            coo_a.push(i + 1, i, -0.9);
            coo_l.push(i + 1, i, -0.5);
            coo_u.push(i, i + 1, -0.5);
        }

        if i + 6 < n {
            coo_a.push(i, i + 6, -0.4);
            coo_a.push(i + 6, i, -0.3);
            coo_c.push(i, i, 0.25);
            coo_c.push(i + 6, i + 6, 0.25);
            coo_c.push(i, i + 6, -0.25);
            coo_c.push(i + 6, i, -0.25);
        }
    }

    let (a_mat, _) = coo_a.compile_csc().expect("A");
    let (l_mat, _) = coo_l.compile_csc().expect("L");
    let (u_mat, _) = coo_u.compile_csc().expect("U");
    let (c_mat, _) = coo_c.compile_csc().expect("C_c");

    // ------------------------------------------------------------------------
    // 1. Ruiz equilibration, MC64 matching, and StaticPivotScaling
    // ------------------------------------------------------------------------
    let mut ruiz_work = RuizWork::<f64>::with_capacity(n, n);
    let mut mc64_work = Mc64Work::<f64>::with_capacity(n, a_mat.nnz());
    let mut scaling = StaticPivotScaling::<f64>::with_capacity(n);
    let mut scaled_vals = a_mat.values().to_vec();
    let mut rhs_buf = vec![1.0_f64; n];
    let mut perm_buf = vec![0.0_f64; n];

    equilibrate_ruiz(a_mat.as_view(), 30, 1e-10, &mut ruiz_work).expect("ruiz warm");
    mc64_matching(a_mat.pattern(), a_mat.values(), &mut mc64_work).expect("mc64 warm");
    scaling
        .compute_with_work(a_mat.as_view(), 20, 1e-10, &mut mc64_work, &mut ruiz_work)
        .expect("static pivot warm");

    measure_allocs("equilibrate_ruiz", || {
        let rep = equilibrate_ruiz(a_mat.as_view(), 30, 1e-10, &mut ruiz_work).expect("ruiz");
        assert!(rep.converged);
    });

    measure_allocs("mc64_matching", || {
        let m = mc64_matching(a_mat.pattern(), a_mat.values(), &mut mc64_work).expect("mc64");
        assert!(m.is_full_rank());
    });

    measure_allocs("StaticPivotScaling compute + apply + scale/unscale", || {
        scaling
            .compute_with_work(a_mat.as_view(), 20, 1e-10, &mut mc64_work, &mut ruiz_work)
            .expect("compute");
        scaled_vals.copy_from_slice(a_mat.values());
        scaling
            .apply_to_values_in_place(a_mat.pattern(), &mut scaled_vals)
            .expect("apply vals");
        scaling
            .scale_rhs_in_place(&mut rhs_buf, &mut perm_buf)
            .expect("scale rhs");
        scaling
            .unscale_solution_in_place(&mut rhs_buf)
            .expect("unscale");
    });

    // ------------------------------------------------------------------------
    // 2. Sparse-RHS elimination-tree / DAG reach solves (NoTrans & Trans)
    // ------------------------------------------------------------------------
    let sym = SymbolicLu::with_options(
        a_mat.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: false,
        },
    )
    .expect("sym");
    let mut factor_buf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let mut lu = SparseLu::factor(
        a_mat.as_view(),
        &sym,
        NumericLuOptions::default(),
        Executor::Seq,
        &mut factor_buf,
    )
    .expect("LU");

    let mut rhs_work = SparseRhsWorkspace::<f64>::with_capacity(n);
    rhs_work
        .prepare_triangular_transpose(l_mat.pattern())
        .expect("prep L^T");
    rhs_work.prepare_lu(&lu, true).expect("prep LU^T");

    let rhs_idx = [2usize, 15, 31];
    let rhs_val = [1.0_f64, -2.0, 0.5];

    let _ = solve_sparse_rhs_lower(
        l_mat.as_view(),
        Diag::NonUnit,
        ConjTrans::NoTrans,
        &rhs_idx,
        &rhs_val,
        &mut rhs_work,
    )
    .expect("warm L");
    let _ = solve_sparse_rhs_lower(
        l_mat.as_view(),
        Diag::NonUnit,
        ConjTrans::Trans,
        &rhs_idx,
        &rhs_val,
        &mut rhs_work,
    )
    .expect("warm L^T");

    measure_allocs("solve_sparse_rhs_lower (NoTrans & Trans)", || {
        let _ = solve_sparse_rhs_lower(
            l_mat.as_view(),
            Diag::NonUnit,
            ConjTrans::NoTrans,
            &rhs_idx,
            &rhs_val,
            &mut rhs_work,
        )
        .expect("L");
        let _ = solve_sparse_rhs_lower(
            l_mat.as_view(),
            Diag::NonUnit,
            ConjTrans::Trans,
            &rhs_idx,
            &rhs_val,
            &mut rhs_work,
        )
        .expect("L^T");
    });

    rhs_work
        .prepare_triangular_transpose(u_mat.pattern())
        .expect("prep U^T");

    measure_allocs("solve_sparse_rhs_upper (NoTrans & Trans)", || {
        let _ = solve_sparse_rhs_upper(
            u_mat.as_view(),
            Diag::NonUnit,
            ConjTrans::NoTrans,
            &rhs_idx,
            &rhs_val,
            &mut rhs_work,
        )
        .expect("U");
        let _ = solve_sparse_rhs_upper(
            u_mat.as_view(),
            Diag::NonUnit,
            ConjTrans::Trans,
            &rhs_idx,
            &rhs_val,
            &mut rhs_work,
        )
        .expect("U^T");
    });

    measure_allocs("solve_sparse_rhs_lu (NoTrans & Trans)", || {
        let _ = solve_sparse_rhs_lu(&lu, ConjTrans::NoTrans, &rhs_idx, &rhs_val, &mut rhs_work)
            .expect("LU");
        let _ = solve_sparse_rhs_lu(&lu, ConjTrans::Trans, &rhs_idx, &rhs_val, &mut rhs_work)
            .expect("LU^T");
    });

    // ------------------------------------------------------------------------
    // 3. Subtree-dirty partial refactorization
    // ------------------------------------------------------------------------
    let mut dirty_work = DirtyRefactorWorkspace::<f64>::new();
    let dirty_cols = [0usize, 1, 2];

    let _ = lu
        .refactor_dirty_columns(
            a_mat.as_view(),
            &dirty_cols,
            &mut dirty_work,
            Executor::Seq,
            &mut factor_buf,
        )
        .expect("warm dirty");

    measure_allocs("refactor_dirty_columns", || {
        let rep = lu
            .refactor_dirty_columns(
                a_mat.as_view(),
                &dirty_cols,
                &mut dirty_work,
                Executor::Seq,
                &mut factor_buf,
            )
            .expect("dirty");
        assert!(rep.skipped_cols > 0);
    });

    // ------------------------------------------------------------------------
    // 4. MixedPrecisionLuPrecond + SplitOperatorPrecond + GcroDr
    // ------------------------------------------------------------------------
    let mut mixed_pre = MixedPrecisionLuPrecond::<f64, usize>::factor_with_options(
        a_mat.as_view(),
        MixedPrecisionLuOptions::default(),
        Executor::Seq,
    )
    .expect("mixed precond");
    let mut ir_buf = MemBuffer::new(mixed_pre.solve_ir_scratch_req(Executor::Seq));
    let mut apply_buf = MemBuffer::new(mixed_pre.apply_scratch_req(Executor::Seq));
    let b_vec: Vec<f64> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
    let mut x_vec = vec![0.0_f64; n];

    mixed_pre
        .refactor(a_mat.as_view(), Executor::Seq)
        .expect("warm mixed refactor");
    let _ = mixed_pre
        .solve_ir_in_place(
            a_mat.as_view(),
            VectorView::from_slice(&b_vec),
            VectorViewMut::from_slice(&mut x_vec),
            8,
            1e-13,
            Executor::Seq,
            &mut ir_buf,
        )
        .expect("warm IR");

    measure_allocs(
        "MixedPrecisionLuPrecond refactor + apply + solve_ir",
        || {
            mixed_pre
                .refactor(a_mat.as_view(), Executor::Seq)
                .expect("refactor");
            mixed_pre
                .apply(
                    VectorView::from_slice(&b_vec),
                    VectorViewMut::from_slice(&mut x_vec),
                    Executor::Seq,
                    MemStack::new(&mut apply_buf),
                )
                .expect("apply");
            let rep = mixed_pre
                .solve_ir_in_place(
                    a_mat.as_view(),
                    VectorView::from_slice(&b_vec),
                    VectorViewMut::from_slice(&mut x_vec),
                    8,
                    1e-13,
                    Executor::Seq,
                    &mut ir_buf,
                )
                .expect("IR");
            assert!(rep.converged);
        },
    );

    let split_op = SplitOperator::new(a_mat.as_view(), c_mat.as_view()).expect("split op");
    let split_pre = SplitOperatorPrecond::from_fp32_lu(
        a_mat.as_view(),
        MixedPrecisionLuOptions::default(),
        Executor::Seq,
    )
    .expect("split pre");
    let g_opts = GcroDrOptions::<f64>::default()
        .with_rtol(1e-13)
        .with_atol(1e-14)
        .with_max_iterations(40)
        .with_subspace_dim(20)
        .with_recycle_dim(6);
    let mut gcrodr = GcroDr::<f64>::new(g_opts);
    let mut g_buf = MemBuffer::new(gcrodr.solve_same_operator_scratch_req(
        &split_op,
        &split_pre,
        Executor::Seq,
    ));

    x_vec.fill(0.0);
    let _ = split_pre
        .solve_gcrodr_in_place(
            a_mat.as_view(),
            c_mat.as_view(),
            &mut gcrodr,
            VectorView::from_slice(&b_vec),
            VectorViewMut::from_slice(&mut x_vec),
            false,
            Executor::Seq,
            &mut g_buf,
        )
        .expect("warm split GcroDr");

    measure_allocs(
        "SplitOperatorPrecond + GcroDr same-operator warm solve",
        || {
            x_vec.fill(0.0);
            let out = split_pre
                .solve_gcrodr_in_place(
                    a_mat.as_view(),
                    c_mat.as_view(),
                    &mut gcrodr,
                    VectorView::from_slice(&b_vec),
                    VectorViewMut::from_slice(&mut x_vec),
                    true,
                    Executor::Seq,
                    &mut g_buf,
                )
                .expect("warm gcrodr");
            assert!(out.is_converged());
        },
    );

    // ------------------------------------------------------------------------
    // 5. SparseComplexSymmetricLlt + WoodburySolver singularity-safe updates
    // ------------------------------------------------------------------------
    let mut coo_z = Coo::<Complex<f64>, usize>::new(n, n);
    for i in 0..n {
        coo_z.push(i, i, Complex::from_cartesian(6.0, 2.0));
        if i + 1 < n {
            let v = Complex::from_cartesian(-0.8, 0.2);
            coo_z.push(i, i + 1, v);
            coo_z.push(i + 1, i, v);
        }
    }
    let (z_mat, _) = coo_z.compile_csc().expect("Z");
    let sym_z = SymbolicComplexSymmetric::new(z_mat.pattern()).expect("sym Z");
    let mut z_fac_buf = MemBuffer::new(
        SparseComplexSymmetricLlt::<f64, usize>::factor_scratch_req(&sym_z),
    );
    let mut z_sol_buf = MemBuffer::new(SparseComplexSymmetricLlt::<f64, usize>::solve_scratch_req(
        &sym_z, 1,
    ));
    let mut llt = SparseComplexSymmetricLlt::<f64, usize>::factor(
        z_mat.as_view(),
        &sym_z,
        Executor::Seq,
        &mut z_fac_buf,
    )
    .expect("LL^T");
    let mut z_rhs = vec![Complex::from_cartesian(1.0, -0.5); n];

    measure_allocs(
        "SparseComplexSymmetricLlt refactor + solve_vec_in_place",
        || {
            llt.refactor(z_mat.as_view(), &sym_z, Executor::Seq, &mut z_fac_buf)
                .expect("refactor");
            llt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut z_rhs),
                ConjTrans::NoTrans,
                Executor::Seq,
                &mut z_sol_buf,
            )
            .expect("solve");
        },
    );

    let k = 4usize;
    let mut u_m = Mat::<Complex<f64>>::zeros(n, k);
    for col in 0..k {
        u_m[(col * 4, col)] = Complex::ONE;
        u_m[(col * 4 + 2, col)] = -Complex::<f64>::ONE;
    }
    let mut delta = Mat::<Complex<f64>>::zeros(k, k);
    delta[(0, 0)] = Complex::from_cartesian(0.0, 1.5);
    delta[(2, 2)] = Complex::from_cartesian(0.0, 2.5);

    let mut wb = WoodburySolver::new(llt, u_m.view(), delta.view(), u_m.view(), Executor::Seq)
        .expect("Woodbury");
    let mut wb_upd_buf = MemBuffer::new(wb.update_perturbation_scratch_req());
    let mut wb_sol_buf = MemBuffer::new(wb.solve_scratch_req(1, Executor::Seq));
    let mut m_out = Mat::<Complex<f64>>::zeros(k, k);
    let mut wb_rhs = Mat::<Complex<f64>>::try_from_fn(n, 1, |i, _| {
        Complex::from_cartesian((i + 1) as f64, -0.25)
    })
    .expect("wb rhs");

    measure_allocs(
        "WoodburySolver update_perturbation + perturbation_operator_into + solve_in_place",
        || {
            wb.update_perturbation_in_place(delta.view(), MemStack::new(&mut wb_upd_buf))
                .expect("update delta");
            wb.perturbation_operator_into(m_out.view_mut())
                .expect("perturbation_operator_into");
            wb.solve_in_place(
                wb_rhs.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                &mut wb_sol_buf,
            )
            .expect("wb solve");
        },
    );
}
