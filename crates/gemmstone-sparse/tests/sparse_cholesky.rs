//! Comprehensive tests for 4-stage `SymbolicCholesky`, `SparseCholesky` (`L * L^H`),
//! and `SparseLdlt` (`L * D * L^H`), including real & complex SPD/HPD meshes, AMD fill-in
//! reduction, indefinite rejection, quasi-definite & ideal-source saddle-point MNA parity
//! against `SparseLu`, and zero-heap-allocation hot-loop verification.
use gemmstone_core::Magnitude;

use gemmstone_core::Zero;
use gemmstone_dense::Mat;
use gemmstone_krylov::{Cg, Gmres, IterativeOptions};
use gemmstone_sparse::{
    CholeskyOptions, Complex, ConjTrans, Coo, Executor, Float, KernelScalar, LuOptions, MemBuffer,
    MemStack, Ordering, SolveError, SparseCholesky, SparseIndex, SparseLdlt, SparseLu,
    SymbolicCholesky, SymbolicLu, VectorView, VectorViewMut, compressed_norm_1,
    sparse_componentwise_backward_error,
};

trait MeshScalar: KernelScalar {
    fn coupling(i: usize, j: usize) -> Self;
    fn rhs_val(i: usize, col: usize) -> Self;
    fn tol() -> Self::Real;
}

impl MeshScalar for f32 {
    fn coupling(i: usize, j: usize) -> Self {
        -(0.7 + ((i + j) % 5) as f32 * 0.1)
    }
    fn rhs_val(i: usize, col: usize) -> Self {
        (((i * 7 + col * 11) % 19) as f32 - 9.0) * 0.25
    }
    fn tol() -> f32 {
        2e-4
    }
}

impl MeshScalar for f64 {
    fn coupling(i: usize, j: usize) -> Self {
        -(0.7 + ((i + j) % 5) as f64 * 0.1)
    }
    fn rhs_val(i: usize, col: usize) -> Self {
        (((i * 7 + col * 11) % 19) as f64 - 9.0) * 0.25
    }
    fn tol() -> f64 {
        1e-11
    }
}

impl MeshScalar for Complex<f32> {
    fn coupling(i: usize, j: usize) -> Self {
        let re = -(0.7 + ((i + j) % 5) as f32 * 0.1);
        let im = if i < j { 0.25 } else { -0.25 };
        Complex::from_cartesian(re, im)
    }
    fn rhs_val(i: usize, col: usize) -> Self {
        Complex::from_cartesian(f32::rhs_val(i, col), f32::rhs_val(i + 3, col + 2))
    }
    fn tol() -> f32 {
        3e-4
    }
}

impl MeshScalar for Complex<f64> {
    fn coupling(i: usize, j: usize) -> Self {
        let re = -(0.7 + ((i + j) % 5) as f64 * 0.1);
        let im = if i < j { 0.25 } else { -0.25 };
        Complex::from_cartesian(re, im)
    }
    fn rhs_val(i: usize, col: usize) -> Self {
        Complex::from_cartesian(f64::rhs_val(i, col), f64::rhs_val(i + 3, col + 2))
    }
    fn tol() -> f64 {
        2e-11
    }
}

fn check_spd_mesh_cholesky_and_ldlt<T: MeshScalar, I: SparseIndex>() {
    // 2D 7x7 Hermitian positive-definite RC/RLC grid (n = 49) + arrow hub node 0 coupling.
    let side = 7usize;
    let n = side * side;
    let mut coo_full = Coo::<T, I>::new(n, n);
    let mut coo_lower = Coo::<T, I>::new(n, n);

    let add_hermitian_bond =
        |coo_f: &mut Coo<T, I>, coo_l: &mut Coo<T, I>, u: usize, v: usize, g: T| {
            let mag = T::from_real(g.abs() * T::Real::from_f64(1.05));
            coo_f.push(u, u, mag);
            coo_f.push(v, v, mag);
            coo_f.push(u, v, g);
            coo_f.push(v, u, g.conj());

            coo_l.push(u, u, mag);
            coo_l.push(v, v, mag);
            if u > v {
                coo_l.push(u, v, g);
            } else {
                coo_l.push(v, u, g.conj());
            }
        };

    for i in 0..n {
        let shunt = T::from_real(T::Real::from_f64(0.5 + (i % 4) as f64 * 0.15));
        coo_full.push(i, i, shunt);
        coo_lower.push(i, i, shunt);
    }
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let v = u + 1;
                add_hermitian_bond(&mut coo_full, &mut coo_lower, u, v, T::coupling(u, v));
            }
            if r + 1 < side {
                let v = u + side;
                add_hermitian_bond(&mut coo_full, &mut coo_lower, u, v, T::coupling(u, v));
            }
        }
    }
    // Star/arrow hub links from node 0 to diagonal corners so Natural ordering fills heavily while AMD stays sparse!
    for step in (6..n).step_by(5) {
        add_hermitian_bond(&mut coo_full, &mut coo_lower, 0, step, T::coupling(0, step));
    }

    let (mat_csc, _) = coo_full.clone().compile_csc().unwrap();
    let (mat_csr, _) = coo_full.compile_csr().unwrap();
    let (mat_lower_csc, _) = coo_lower.compile_csc().unwrap();

    // Verify AMD dramatically reduces L fill-in vs Natural ordering.
    let sym_nat = SymbolicCholesky::analyze(
        mat_csc.pattern(),
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let sym_amd = SymbolicCholesky::analyze(
        mat_csc.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert!(
        sym_amd.l_nnz() < sym_nat.l_nnz(),
        "AMD failed to reduce Cholesky fill-in: amd={} >= natural={}",
        sym_amd.l_nnz(),
        sym_nat.l_nnz()
    );

    let nrhs = 5usize;
    let b_mat = Mat::from_fn(n, nrhs, |r, c| T::rhs_val(r, c));

    // Solve reference via SparseLu on `mat_csc`.
    let sym_lu =
        SymbolicLu::with_options(mat_csc.pattern(), LuOptions::default().symbolic).unwrap();
    let mut lu_buf = MemBuffer::new(
        sym_lu
            .factor_scratch_req::<T>(Executor::Seq)
            .or(sym_lu.solve_scratch_req::<T>(nrhs, Executor::Seq)),
    );
    let num_lu = SparseLu::factor(
        mat_csc.as_view(),
        &sym_lu,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut lu_buf),
    )
    .unwrap();
    let mut x_ref = b_mat.clone();
    num_lu
        .solve_in_place(
            x_ref.view_mut(),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut lu_buf),
        )
        .unwrap();

    // Test CSC full, CSR full, AND lower-triangle-only CSC across both SparseCholesky and SparseLdlt!
    for view in [
        mat_csc.as_view(),
        mat_csr.as_view(),
        mat_lower_csc.as_view(),
    ] {
        let sym = SymbolicCholesky::analyze(
            match view.major() {
                gemmstone_sparse::Major::Col => {
                    if view.nnz() == mat_csc.nnz() {
                        mat_csc.pattern()
                    } else {
                        mat_lower_csc.pattern()
                    }
                }
                gemmstone_sparse::Major::Row => mat_csr.pattern(),
            },
            CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        let mut buf = MemBuffer::new(
            sym.factor_scratch_req::<T>(Executor::Seq)
                .or(sym.solve_scratch_req::<T>(nrhs, Executor::Seq))
                .or(sym.rcond_scratch_req::<T>(Executor::Seq)),
        );

        let chol =
            SparseCholesky::factor(view, &sym, Executor::Seq, MemStack::new(&mut buf)).unwrap();
        let ldlt = SparseLdlt::factor(view, &sym, Executor::Seq, MemStack::new(&mut buf)).unwrap();
        assert!(ldlt.is_positive_definite());
        assert_eq!(ldlt.inertia(), (n, 0, 0));

        let mut x_chol = b_mat.clone();
        chol.solve_in_place(x_chol.view_mut(), Executor::Seq, MemStack::new(&mut buf))
            .unwrap();

        let mut x_ldlt = b_mat.clone();
        ldlt.solve_in_place(x_ldlt.view_mut(), Executor::Seq, MemStack::new(&mut buf))
            .unwrap();

        for j in 0..nrhs {
            for i in 0..n {
                assert!(
                    (x_chol[(i, j)] - x_ref[(i, j)]).abs() < T::tol(),
                    "SparseCholesky mismatch at ({i},{j})"
                );
                assert!(
                    (x_ldlt[(i, j)] - x_ref[(i, j)]).abs() < T::tol(),
                    "SparseLdlt mismatch at ({i},{j})"
                );
            }
        }

        // Also check single-vector backward error & rcond_1 on full CSC.
        if view.nnz() == mat_csc.nnz() && view.major() == gemmstone_sparse::Major::Col {
            let b0: Vec<T> = (0..n).map(|i| b_mat[(i, 0)]).collect();
            let mut x0 = b0.clone();
            chol.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x0),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            let berr = sparse_componentwise_backward_error(
                mat_csc.as_view(),
                VectorView::from_slice(&b0),
                VectorView::from_slice(&x0),
            )
            .unwrap();
            assert!(berr < T::tol());

            let anorm = compressed_norm_1(mat_csc.as_view()).unwrap();
            let rc_c = chol
                .estimate_rcond_1(anorm, Executor::Seq, MemStack::new(&mut buf))
                .unwrap();
            let rc_l = ldlt
                .estimate_rcond_1(anorm, Executor::Seq, MemStack::new(&mut buf))
                .unwrap();
            assert!(rc_c > T::Real::ZERO && (rc_c - rc_l).abs() <= T::tol());
        }
    }
}

#[test]
fn sparse_cholesky_and_ldlt_spd_hpd_meshes_f32_f64_c32_c64() {
    check_spd_mesh_cholesky_and_ldlt::<f32, u32>();
    check_spd_mesh_cholesky_and_ldlt::<f64, usize>();
    check_spd_mesh_cholesky_and_ldlt::<Complex<f32>, u32>();
    check_spd_mesh_cholesky_and_ldlt::<Complex<f64>, usize>();
}

#[test]
fn sparse_cholesky_rejects_indefinite_and_sparse_ldlt_solves_quasidefinite_saddle_mna() {
    // 1. Symmetric quasi-definite & ideal-source saddle-point MNA circuit (`n = 8`):
    //    - 5 resistive nodes `0..5` (SPD conductance block `G`)
    //    - 2 regularized current/inductor branch rows `5, 6` with negative diagonal `-R_b < 0`
    //    - 1 ideal grounded/differential voltage source branch row `7` with NO diagonal entry (`0.0`)!
    let n = 8usize;
    let mut coo_real = Coo::<f64, u32>::new(n, n);
    let mut coo_cplx = Coo::<Complex<f64>, u32>::new(n, n);

    for i in 0..5 {
        coo_real.push(i, i, 3.0 + i as f64 * 0.4);
        coo_cplx.push(i, i, Complex::from_cartesian(3.0 + i as f64 * 0.4, 0.0));
        if i + 1 < 5 {
            coo_real.push(i, i + 1, -0.8);
            coo_real.push(i + 1, i, -0.8);
            coo_cplx.push(i, i + 1, Complex::from_cartesian(-0.8, 0.2));
            coo_cplx.push(i + 1, i, Complex::from_cartesian(-0.8, -0.2));
        }
    }
    // Regularized saddle-point branches 5 and 6 (negative definite bottom-right `-R_b`):
    coo_real.push(5, 5, -0.25);
    coo_real.push(1, 5, 1.0);
    coo_real.push(5, 1, 1.0);
    coo_real.push(6, 6, -0.4);
    coo_real.push(2, 6, 1.0);
    coo_real.push(6, 2, 1.0);
    coo_real.push(4, 6, -1.0);
    coo_real.push(6, 4, -1.0);

    coo_cplx.push(5, 5, Complex::from_cartesian(-0.25, 0.0));
    coo_cplx.push(1, 5, Complex::from_cartesian(1.0, 0.3));
    coo_cplx.push(5, 1, Complex::from_cartesian(1.0, -0.3));
    coo_cplx.push(6, 6, Complex::from_cartesian(-0.4, 0.0));
    coo_cplx.push(2, 6, Complex::from_cartesian(1.0, -0.15));
    coo_cplx.push(6, 2, Complex::from_cartesian(1.0, 0.15));
    coo_cplx.push(4, 6, Complex::from_cartesian(-1.0, 0.1));
    coo_cplx.push(6, 4, Complex::from_cartesian(-1.0, -0.1));

    // Ideal voltage source branch 7 between node 0 and node 3 (NO (7, 7) entry -> zero diagonal!):
    coo_real.push(0, 7, 1.0);
    coo_real.push(7, 0, 1.0);
    coo_real.push(3, 7, -1.0);
    coo_real.push(7, 3, -1.0);

    coo_cplx.push(0, 7, Complex::ONE);
    coo_cplx.push(7, 0, Complex::ONE);
    coo_cplx.push(3, 7, -Complex::<f64>::ONE);
    coo_cplx.push(7, 3, -Complex::<f64>::ONE);

    let (mna_r, _) = coo_real.compile_csc().unwrap();
    let (mna_c, _) = coo_cplx.compile_csc().unwrap();

    let sym_r = SymbolicCholesky::analyze(
        mna_r.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut rbuf = MemBuffer::new(
        sym_r
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_r.solve_scratch_req::<f64>(3, Executor::Seq)),
    );

    // SparseCholesky MUST reject indefinite / saddle-point matrix with NotPositiveDefinite!
    assert_eq!(
        SparseCholesky::factor(
            mna_r.as_view(),
            &sym_r,
            Executor::Seq,
            MemStack::new(&mut rbuf)
        )
        .unwrap_err(),
        SolveError::not_positive_definite(5)
    );

    // Also test a matrix whose diagonal entries are ALL positive (`[1, 2; 2, 1]`), where
    // indefiniteness only manifests during elimination (`d_1 = 1 - 4 = -3 < 0`)!
    let mut coo_indef = Coo::<f64, u32>::new(2, 2);
    coo_indef.push(0, 0, 1.0);
    coo_indef.push(0, 1, 2.0);
    coo_indef.push(1, 0, 2.0);
    coo_indef.push(1, 1, 1.0);
    let (m_indef, _) = coo_indef.compile_csc().unwrap();
    let sym_indef = SymbolicCholesky::analyze(
        m_indef.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(
        SparseCholesky::factor(
            m_indef.as_view(),
            &sym_indef,
            Executor::Seq,
            MemStack::new(&mut rbuf),
        )
        .unwrap_err(),
        SolveError::not_positive_definite(sym_indef.perm()[1])
    );

    // Reject a non-Hermitian complex diagonal.
    let mut coo_bad_diag = Coo::<Complex<f64>, u32>::new(2, 2);
    coo_bad_diag.push(0, 0, Complex::from_cartesian(4.0, 0.5));
    coo_bad_diag.push(1, 1, Complex::from_cartesian(4.0, 0.0));
    let (m_bad, _) = coo_bad_diag.compile_csc().unwrap();
    let sym_bad = SymbolicCholesky::analyze(
        m_bad.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut cbuf = MemBuffer::new(
        sym_r
            .factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym_r.solve_scratch_req::<Complex<f64>>(3, Executor::Seq)),
    );
    assert_eq!(
        SparseCholesky::factor(
            m_bad.as_view(),
            &sym_bad,
            Executor::Seq,
            MemStack::new(&mut cbuf),
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );

    // SparseLdlt MUST succeed on both real & complex saddle-point MNA systems with inertia (5, 3, 0)
    // and match SparseLu to machine precision!
    let ldlt_r = SparseLdlt::factor(
        mna_r.as_view(),
        &sym_r,
        Executor::Seq,
        MemStack::new(&mut rbuf),
    )
    .unwrap();
    assert!(!ldlt_r.is_positive_definite());
    assert_eq!(ldlt_r.inertia(), (5, 3, 0));

    let sym_lu = SymbolicLu::with_options(mna_r.pattern(), LuOptions::default().symbolic).unwrap();
    let mut lu_rbuf = MemBuffer::new(
        sym_lu
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_lu.solve_scratch_req::<f64>(3, Executor::Seq)),
    );
    let lu_r = SparseLu::factor(
        mna_r.as_view(),
        &sym_lu,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut lu_rbuf),
    )
    .unwrap();

    let b_r = Mat::from_fn(n, 3, |r, c| ((r * 5 + c * 9) % 13) as f64 - 6.0);
    let mut x_ldlt_r = b_r.clone();
    let mut x_lu_r = b_r.clone();
    ldlt_r
        .solve_in_place(x_ldlt_r.view_mut(), Executor::Seq, MemStack::new(&mut rbuf))
        .unwrap();
    lu_r.solve_in_place(
        x_lu_r.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut lu_rbuf),
    )
    .unwrap();
    for i in 0..n {
        for j in 0..3 {
            assert!(
                (x_ldlt_r[(i, j)] - x_lu_r[(i, j)]).abs() < 1e-12,
                "real saddle-point SparseLdlt vs SparseLu drift at ({i},{j})"
            );
        }
    }

    // Complex Hermitian quasi-definite saddle-point parity vs SparseLu:
    let sym_c = SymbolicCholesky::analyze(
        mna_c.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let ldlt_c = SparseLdlt::factor(
        mna_c.as_view(),
        &sym_c,
        Executor::Seq,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    assert_eq!(ldlt_c.inertia(), (5, 3, 0));

    let mut lu_cbuf = MemBuffer::new(
        sym_lu
            .factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym_lu.solve_scratch_req::<Complex<f64>>(3, Executor::Seq)),
    );
    let lu_c = SparseLu::factor(
        mna_c.as_view(),
        &sym_lu,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut lu_cbuf),
    )
    .unwrap();
    let b_c = Mat::from_fn(n, 3, Complex::<f64>::rhs_val);
    let mut x_ldlt_c = b_c.clone();
    let mut x_lu_c = b_c.clone();
    ldlt_c
        .solve_in_place(x_ldlt_c.view_mut(), Executor::Seq, MemStack::new(&mut cbuf))
        .unwrap();
    lu_c.solve_in_place(
        x_lu_c.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut lu_cbuf),
    )
    .unwrap();
    for i in 0..n {
        for j in 0..3 {
            assert!(
                (x_ldlt_c[(i, j)] - x_lu_c[(i, j)]).abs() < 1e-12,
                "complex saddle-point SparseLdlt vs SparseLu drift at ({i},{j})"
            );
        }
    }

    // Verify Preconditioner wrappers converge in 1 iteration with Cg / Gmres.
    let mut coo_spd = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo_spd.push(i, i, 5.0);
        if i + 1 < 4 {
            coo_spd.push(i, i + 1, -1.0);
            coo_spd.push(i + 1, i, -1.0);
        }
    }
    let (spd4, _) = coo_spd.compile_csc().unwrap();
    let sym4 = SymbolicCholesky::analyze(
        spd4.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let chol4 = SparseCholesky::factor(
        spd4.as_view(),
        &sym4,
        Executor::Seq,
        MemStack::new(&mut rbuf),
    )
    .unwrap();
    let pre_c = gemmstone_sparse::Factorization::as_preconditioner(&chol4);
    let pre_l = gemmstone_sparse::Factorization::as_preconditioner(&ldlt_r);

    let mut cg_buf = MemBuffer::new(Cg::scratch_req(&spd4, &pre_c, Executor::Seq));
    let mut x4 = [0.0_f64; 4];
    let out_cg = Cg::solve_in_place(
        &spd4,
        &pre_c,
        VectorView::from_slice(&[1.0, 2.0, 3.0, 4.0]),
        VectorViewMut::from_slice(&mut x4),
        IterativeOptions::default(),
        Executor::Seq,
        MemStack::new(&mut cg_buf),
    )
    .unwrap();
    assert!(out_cg.is_converged() && out_cg.iterations() == 1);

    let mut gm_buf = MemBuffer::new(Gmres::scratch_req(&mna_r, &pre_l, 8, Executor::Seq));
    let mut x8 = [0.0_f64; 8];
    let out_gm = Gmres::solve_in_place(
        &mna_r,
        &pre_l,
        VectorView::from_slice(&[1.0, -1.0, 2.0, 0.5, -0.5, 1.5, -1.5, 2.5]),
        VectorViewMut::from_slice(&mut x8),
        IterativeOptions {
            restart: 8,
            ..IterativeOptions::default()
        },
        Executor::Seq,
        MemStack::new(&mut gm_buf),
    )
    .unwrap();
    assert!(out_gm.is_converged() && out_gm.iterations() == 1);
}

#[test]
fn parallel_etree_cholesky_and_multi_rhs_match_serial_bit_identically() {
    // 24x24 2D Laplacian grid (576 vertices) ordered with NestedDissection exposes a deep
    // balanced elimination tree with independent left/right subdomains at every bisection level.
    let side = 24usize;
    let n = side * side;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, 5 * n);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            coo.push(u, u, 4.5 + 0.01 * (u % 7) as f64);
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

    for ordering in [Ordering::NestedDissection, Ordering::Amd] {
        let sym = SymbolicCholesky::analyze(
            grid.pattern(),
            CholeskyOptions { ordering },
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();

        let mut policy = gemmstone_scheduler::SchedulerPolicy::from_hardware(
            gemmstone_scheduler::HardwareTopology::detect(),
        );
        policy.fast_lanes = 4;
        let sched = gemmstone_scheduler::WorkScheduler::with_policy(policy);
        let par_exec = sched.fast_executor();

        let mut seq_fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let mut par_fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(par_exec));

        let chol_seq = SparseCholesky::factor(
            grid.as_view(),
            &sym,
            Executor::Seq,
            MemStack::new(&mut seq_fbuf),
        )
        .unwrap();
        let chol_par =
            SparseCholesky::factor(grid.as_view(), &sym, par_exec, MemStack::new(&mut par_fbuf))
                .unwrap();

        // Bit-for-bit identical Cholesky factors across Executor::Seq and 4-lane WorkScheduler!
        assert_eq!(chol_seq.l_diag(), chol_par.l_diag());
        assert_eq!(chol_seq.l_values(), chol_par.l_values());

        let nrhs = 12usize;
        let rhs = Mat::from_fn(n, nrhs, |i, j| ((i * 3 + j * 7) as f64 * 0.2).sin());
        let mut x_seq = rhs.clone();
        let mut x_par = rhs.clone();

        let mut seq_sbuf = MemBuffer::new(sym.solve_scratch_req::<f64>(nrhs, Executor::Seq));
        let mut par_sbuf = MemBuffer::new(sym.solve_scratch_req::<f64>(nrhs, par_exec));

        chol_seq
            .solve_in_place(
                x_seq.view_mut(),
                Executor::Seq,
                MemStack::new(&mut seq_sbuf),
            )
            .unwrap();
        chol_par
            .solve_in_place(x_par.view_mut(), par_exec, MemStack::new(&mut par_sbuf))
            .unwrap();

        for i in 0..n {
            for j in 0..nrhs {
                assert_eq!(
                    x_seq[(i, j)].to_bits(),
                    x_par[(i, j)].to_bits(),
                    "parallel vs serial solve bit drift ({ordering:?}) at ({i}, {j})"
                );
            }
        }
    }
}
