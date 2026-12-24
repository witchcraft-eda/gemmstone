//! Comprehensive tests for unsymmetric `Ilu0Preconditioner` (with pattern-locked `refactor`)
//! and Saad dual-threshold `IlutPreconditioner` across real and complex `KernelScalar`s (`f32`, `f64`,
//! `Complex<f32>`, `Complex<f64>`) with `Gmres`, `Fgmres`, and `BiCgStab`.
use gemmstone_core::Zero;
use gemmstone_krylov::{BiCgStab, Fgmres, Gmres, IterativeOptions};
use gemmstone_sparse::{
    Complex, Coo, Executor, IdentityPreconditioner, Ilu0Preconditioner, IlutOptions,
    IlutPreconditioner, KernelScalar, LinOp, MemBuffer, MemStack, Preconditioner, SolveError,
    SparseIndex, StackReq, VectorView, VectorViewMut, sparse_componentwise_backward_error,
};

trait IluTestScalar: KernelScalar {
    fn diag_val(i: usize) -> Self;
    fn west_val() -> Self;
    fn east_val() -> Self;
    fn south_val() -> Self;
    fn north_val() -> Self;
    fn rhs_val(i: usize) -> Self;
    fn rtol() -> Self::Real;
    fn berr_tol() -> Self::Real;
}

impl IluTestScalar for f32 {
    fn diag_val(i: usize) -> Self {
        4.2 + (i % 3) as f32 * 0.1
    }
    fn west_val() -> Self {
        -1.35 // strong unsymmetric advection / transconductance drift
    }
    fn east_val() -> Self {
        -0.65
    }
    fn south_val() -> Self {
        -1.25
    }
    fn north_val() -> Self {
        -0.75
    }
    fn rhs_val(i: usize) -> Self {
        (((i * 11 + 3) % 17) as f32 - 8.0) * 0.3
    }
    fn rtol() -> f32 {
        1e-5
    }
    fn berr_tol() -> f32 {
        1e-4
    }
}

impl IluTestScalar for f64 {
    fn diag_val(i: usize) -> Self {
        4.2 + (i % 3) as f64 * 0.1
    }
    fn west_val() -> Self {
        -1.35
    }
    fn east_val() -> Self {
        -0.65
    }
    fn south_val() -> Self {
        -1.25
    }
    fn north_val() -> Self {
        -0.75
    }
    fn rhs_val(i: usize) -> Self {
        (((i * 11 + 3) % 17) as f64 - 8.0) * 0.3
    }
    fn rtol() -> f64 {
        1e-11
    }
    fn berr_tol() -> f64 {
        1e-10
    }
}

impl IluTestScalar for Complex<f32> {
    fn diag_val(i: usize) -> Self {
        Complex::from_cartesian(4.3 + (i % 3) as f32 * 0.1, 0.8)
    }
    fn west_val() -> Self {
        Complex::from_cartesian(-1.35, 0.25)
    }
    fn east_val() -> Self {
        Complex::from_cartesian(-0.65, -0.15)
    }
    fn south_val() -> Self {
        Complex::from_cartesian(-1.25, -0.2)
    }
    fn north_val() -> Self {
        Complex::from_cartesian(-0.75, 0.1)
    }
    fn rhs_val(i: usize) -> Self {
        Complex::from_cartesian(f32::rhs_val(i), f32::rhs_val(i + 5))
    }
    fn rtol() -> f32 {
        2e-5
    }
    fn berr_tol() -> f32 {
        2e-4
    }
}

impl IluTestScalar for Complex<f64> {
    fn diag_val(i: usize) -> Self {
        Complex::from_cartesian(4.3 + (i % 3) as f64 * 0.1, 0.8)
    }
    fn west_val() -> Self {
        Complex::from_cartesian(-1.35, 0.25)
    }
    fn east_val() -> Self {
        Complex::from_cartesian(-0.65, -0.15)
    }
    fn south_val() -> Self {
        Complex::from_cartesian(-1.25, -0.2)
    }
    fn north_val() -> Self {
        Complex::from_cartesian(-0.75, 0.1)
    }
    fn rhs_val(i: usize) -> Self {
        Complex::from_cartesian(f64::rhs_val(i), f64::rhs_val(i + 5))
    }
    fn rtol() -> f64 {
        1e-11
    }
    fn berr_tol() -> f64 {
        1e-10
    }
}

fn check_ilu0_and_ilut_with_krylov<T: IluTestScalar, I: SparseIndex>() {
    // Unsymmetric 8x8 2D convection-diffusion / active transconductance mesh (n = 64).
    let side = 8usize;
    let n = side * side;
    let mut coo = Coo::<T, I>::new(n, n);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            coo.push(u, u, T::diag_val(u));
            if c > 0 {
                coo.push(u, u - 1, T::west_val());
            }
            if c + 1 < side {
                coo.push(u, u + 1, T::east_val());
            }
            if r > 0 {
                coo.push(u, u - side, T::south_val());
            }
            if r + 1 < side {
                coo.push(u, u + side, T::north_val());
            }
        }
    }

    let (mat_csc, _) = coo.clone().compile_csc().unwrap();
    let (mat_csr, _) = coo.compile_csr().unwrap();
    let b: Vec<T> = (0..n).map(T::rhs_val).collect();

    let opts_krylov = IterativeOptions {
        max_iterations: 200,
        rtol: T::rtol(),
        atol: T::Real::ZERO,
        restart: 20,
    };

    // Baseline unpreconditioned GMRES iteration count.
    let id = IdentityPreconditioner::new(n);
    let mut kbuf = MemBuffer::new(
        Gmres::scratch_req(&mat_csr, &id, opts_krylov.restart, Executor::Seq)
            .or(Fgmres::scratch_req::<T>(
                n,
                opts_krylov.restart,
                mat_csr.apply_scratch_req(Executor::Seq),
                StackReq::EMPTY,
            ))
            .or(BiCgStab::scratch_req(&mat_csr, &id, Executor::Seq)),
    );
    let mut x_unpre = vec![T::ZERO; n];
    let out_unpre = Gmres::solve_in_place(
        &mat_csr,
        &id,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_unpre),
        opts_krylov,
        Executor::Seq,
        MemStack::new(&mut kbuf).into(),
    )
    .unwrap();
    assert!(out_unpre.is_converged());

    // Test Ilu0 and Ilut built from BOTH CSC and CSR views across Gmres, Fgmres, and BiCgStab!
    for view in [mat_csc.as_view(), mat_csr.as_view()] {
        let ilu0 = Ilu0Preconditioner::factor(view).unwrap();
        assert_eq!(ilu0.dim(), n);

        let ilut = IlutPreconditioner::factor(
            view,
            IlutOptions {
                drop_tol: 1e-4,
                max_fill_per_row: 12,
                diag_shift: 0.0,
            },
        )
        .unwrap();
        assert_eq!(ilut.dim(), n);
        assert!(ilut.nnz() >= ilu0.nnz());

        // 1. GMRES with ILU(0) and ILUT
        let mut x_g0 = vec![T::ZERO; n];
        let out_g0 = Gmres::solve_in_place(
            &view,
            &ilu0,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_g0),
            opts_krylov,
            Executor::Seq,
            MemStack::new(&mut kbuf).into(),
        )
        .unwrap();
        assert!(out_g0.is_converged());
        assert!(
            out_g0.iterations() < out_unpre.iterations(),
            "ILU(0) failed to accelerate GMRES: {} >= {}",
            out_g0.iterations(),
            out_unpre.iterations()
        );

        let mut x_gt = vec![T::ZERO; n];
        let out_gt = Gmres::solve_in_place(
            &view,
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_gt),
            opts_krylov,
            Executor::Seq,
            MemStack::new(&mut kbuf).into(),
        )
        .unwrap();
        assert!(out_gt.is_converged());
        assert!(
            out_gt.iterations() <= out_g0.iterations(),
            "ILUT(12, 1e-4) did not match/beat ILU(0): {} > {}",
            out_gt.iterations(),
            out_g0.iterations()
        );

        // 2. FGMRES with ILU(0) and ILUT
        let mut x_f0 = vec![T::ZERO; n];
        let out_f0 = Fgmres::solve_in_place(
            &view,
            &ilu0,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_f0),
            opts_krylov,
            Executor::Seq,
            MemStack::new(&mut kbuf).into(),
        )
        .unwrap();
        assert!(out_f0.is_converged());

        let mut x_ft = vec![T::ZERO; n];
        let out_ft = Fgmres::solve_in_place(
            &view,
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_ft),
            opts_krylov,
            Executor::Seq,
            MemStack::new(&mut kbuf).into(),
        )
        .unwrap();
        assert!(out_ft.is_converged());

        // 3. BiCGSTAB with ILU(0) and ILUT
        let mut x_b0 = vec![T::ZERO; n];
        let out_b0 = BiCgStab::solve_in_place(
            &view,
            &ilu0,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_b0),
            opts_krylov,
            Executor::Seq,
            MemStack::new(&mut kbuf).into(),
        )
        .unwrap();
        assert!(out_b0.is_converged());

        let mut x_bt = vec![T::ZERO; n];
        let out_bt = BiCgStab::solve_in_place(
            &view,
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_bt),
            opts_krylov,
            Executor::Seq,
            MemStack::new(&mut kbuf).into(),
        )
        .unwrap();
        assert!(out_bt.is_converged());

        for sol in [&x_g0, &x_gt, &x_f0, &x_ft, &x_b0, &x_bt] {
            let berr = sparse_componentwise_backward_error(
                view,
                VectorView::from_slice(&b),
                VectorView::from_slice(sol),
            )
            .unwrap();
            assert!(berr < T::berr_tol(), "backward error {berr:?}");
        }
    }
}

#[test]
fn ilu0_and_ilut_accelerate_gmres_fgmres_and_bicgstab_real_and_complex() {
    check_ilu0_and_ilut_with_krylov::<f32, u32>();
    check_ilu0_and_ilut_with_krylov::<f64, usize>();
    check_ilu0_and_ilut_with_krylov::<Complex<f32>, u32>();
    check_ilu0_and_ilut_with_krylov::<Complex<f64>, usize>();
}

#[test]
fn ilu0_pattern_locked_refactor_and_ilut_diag_shift_and_exact_limit() {
    // 1. Zero-diagonal unsymmetric MNA-like matrix where row 0 has NO (0, 0) entry!
    //    `[[0, 1, 0], [-2, 4, -1], [0, -1, 3]]`:
    //    Without diag_shift, pivot 0 is 0.0 -> Singular; with diag_shift = 0.1, both Ilu0 and Ilut
    //    stabilize pivot 0 and precondition GMRES to machine precision!
    let mut coo_z = Coo::<Complex<f64>, u32>::new(3, 3);
    coo_z.push(0, 1, Complex::from_cartesian(1.0, 0.2));
    coo_z.push(1, 0, Complex::from_cartesian(-2.0, 0.1));
    coo_z.push(1, 1, Complex::from_cartesian(4.0, -0.5));
    coo_z.push(1, 2, Complex::from_cartesian(-1.0, 0.0));
    coo_z.push(2, 1, Complex::from_cartesian(-1.0, 0.3));
    coo_z.push(2, 2, Complex::from_cartesian(3.0, 0.4));
    let (mat_z, _) = coo_z.compile_csc().unwrap();

    assert_eq!(
        Ilu0Preconditioner::factor(mat_z.as_view()).unwrap_err(),
        SolveError::singular(0)
    );
    assert_eq!(
        IlutPreconditioner::factor(mat_z.as_view(), IlutOptions::default()).unwrap_err(),
        SolveError::singular(0)
    );

    let ilu0_s = Ilu0Preconditioner::factor_with_diag_shift(mat_z.as_view(), 0.1).unwrap();
    let ilut_s = IlutPreconditioner::factor(
        mat_z.as_view(),
        IlutOptions {
            drop_tol: 1e-4,
            max_fill_per_row: 5,
            diag_shift: 0.1,
        },
    )
    .unwrap();

    let bz = [
        Complex::from_cartesian(1.0, -0.5),
        Complex::from_cartesian(2.0, 1.0),
        Complex::from_cartesian(-1.5, 0.25),
    ];
    let opts = IterativeOptions {
        max_iterations: 30,
        rtol: 1e-12,
        atol: 0.0,
        restart: 10,
    };
    let mut gbuf = MemBuffer::new(Gmres::scratch_req(&mat_z, &ilu0_s, 10, Executor::Seq));
    for pre in [&ilu0_s as &dyn Preconditioner<Complex<f64>>, &ilut_s] {
        let mut xz = [Complex::ZERO; 3];
        let out = Gmres::solve_in_place(
            &mat_z,
            pre,
            VectorView::from_slice(&bz),
            VectorViewMut::from_slice(&mut xz),
            opts,
            Executor::Seq,
            MemStack::new(&mut gbuf).into(),
        )
        .unwrap();
        assert!(out.is_converged() && out.iterations() <= 4);
    }

    // 2. Full-fill ILUT (`drop_tol = 0.0, max_fill_per_row = n`) equals exact LU -> 1 GMRES iteration!
    let n = 10usize;
    let mut coo_f = Coo::<f64, u32>::new(n, n);
    let mut handles = Vec::new();
    for i in 0..n {
        handles.push(coo_f.push(i, i, 5.0));
        if i + 1 < n {
            coo_f.push(i, i + 1, -1.5);
            coo_f.push(i + 1, i, -1.2);
        }
        if i + 3 < n {
            coo_f.push(i, i + 3, 0.6);
            coo_f.push(i + 3, i, -0.8);
        }
    }
    let (mut mat_f, map_f) = coo_f.compile_csc().unwrap();
    let slots: Vec<_> = handles.into_iter().map(|h| map_f.slot(h)).collect();

    let ilut_exact = IlutPreconditioner::factor(
        mat_f.as_view(),
        IlutOptions {
            drop_tol: 0.0,
            max_fill_per_row: n,
            diag_shift: 0.0,
        },
    )
    .unwrap();
    let bf: Vec<f64> = (0..n).map(|i| (i + 1) as f64).collect();
    let mut xf = vec![0.0_f64; n];
    let mut fbuf = MemBuffer::new(
        Gmres::scratch_req(&mat_f, &ilut_exact, 10, Executor::Seq)
            .or(Ilu0Preconditioner::<f64, u32>::refactor_scratch_req(n)),
    );
    let out_exact = Gmres::solve_in_place(
        &mat_f,
        &ilut_exact,
        VectorView::from_slice(&bf),
        VectorViewMut::from_slice(&mut xf),
        opts,
        Executor::Seq,
        MemStack::new(&mut fbuf).into(),
    )
    .unwrap();
    assert!(out_exact.is_converged() && out_exact.iterations() == 1);

    // 3. Pattern-locked `Ilu0Preconditioner::refactor` tracks matrix updates identically to fresh `factor`.
    let mut ilu0_mut = Ilu0Preconditioner::factor(mat_f.as_view())
        .unwrap()
        .into_workspace();
    for (idx, &slot) in slots.iter().enumerate() {
        mat_f.stamp(slot, 1.5 + idx as f64 * 0.2);
    }
    let ilu0_mut = ilu0_mut
        .factor(mat_f.as_view(), MemStack::new(&mut fbuf))
        .unwrap();
    let ilu0_fresh = Ilu0Preconditioner::factor(mat_f.as_view()).unwrap();

    let mut z_refac = vec![0.0_f64; n];
    let mut z_fresh = vec![0.0_f64; n];
    ilu0_mut
        .apply(
            VectorView::from_slice(&bf),
            VectorViewMut::from_slice(&mut z_refac),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    ilu0_fresh
        .apply(
            VectorView::from_slice(&bf),
            VectorViewMut::from_slice(&mut z_fresh),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
    for i in 0..n {
        assert_eq!(z_refac[i].to_bits(), z_fresh[i].to_bits());
    }
}

#[test]
fn ilut_factor_into_state_and_symbolic_lu_memstack_scratch() {
    use gemmstone_sparse::{LuOptions, Ordering, SymbolicLu};

    let mut ws = gemmstone_sparse::IlutWorkspace::<f64, u32>::new();
    let mut z = [0.; 3];
    let mut coo_good = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_good.push(i, i, 4.0);
        if i + 1 < 3 {
            coo_good.push(i, i + 1, -1.0);
            coo_good.push(i + 1, i, -1.0);
        }
    }
    let (mat_good, _) = coo_good.compile_csc().unwrap();
    let mut sbuf = MemBuffer::new(IlutPreconditioner::<f64, u32>::factor_scratch_req(3));
    let ilut = ws
        .factor(
            mat_good.as_view(),
            IlutOptions::default(),
            MemStack::new(&mut sbuf),
        )
        .unwrap();

    ilut.apply(
        VectorView::from_slice(&[1.0; 3]),
        VectorViewMut::from_slice(&mut z),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    // Failed factor_into invalidates previous factors until a subsequent valid factor_into.
    let (mat_zero, _) = Coo::<f64, u32>::new(3, 3).compile_csc().unwrap();
    assert_eq!(
        ws.factor(
            mat_zero.as_view(),
            IlutOptions::default(),
            MemStack::new(&mut sbuf)
        )
        .map(|_| ()),
        Err(SolveError::singular(0))
    );
    ws.factor(
        mat_good.as_view(),
        IlutOptions::default(),
        MemStack::new(&mut sbuf),
    )
    .unwrap();

    // SymbolicLu::analyze with MemStack scratch vs empty legacy fallback produces identical plans.
    let dim = 16usize;
    let mut coo_lu = Coo::<f64, u32>::new(dim, dim);
    for i in 0..dim {
        coo_lu.push(i, i, 5.0);
        if i + 1 < dim {
            coo_lu.push(i, i + 1, -1.0);
            coo_lu.push(i + 1, i, -1.2);
        }
        if i + 4 < dim {
            coo_lu.push(i, i + 4, -0.5);
            coo_lu.push(i + 4, i, -0.4);
        }
    }
    let (mat_lu, _) = coo_lu.compile_csc().unwrap();
    let req = SymbolicLu::<u32>::analyze_scratch_req(dim, Executor::Seq);
    assert!(req.size_bytes() > 0);
    let mut abuf = MemBuffer::new(req);
    for ordering in [Ordering::Natural, Ordering::Amd, Ordering::Colamd] {
        let opts = LuOptions::new(ordering, true);
        let s1 = SymbolicLu::analyze(
            mat_lu.pattern(),
            opts.symbolic,
            Executor::Seq,
            MemStack::new(&mut abuf),
        )
        .unwrap();
        let s2 = SymbolicLu::with_options(mat_lu.pattern(), opts.symbolic).unwrap();
        assert_eq!(s1.row_perm(), s2.row_perm());
        assert_eq!(s1.col_perm(), s2.col_perm());
        assert_eq!(s1.block_offsets(), s2.block_offsets());
        assert_eq!(s1.num_supernodes(), s2.num_supernodes());
    }
}
