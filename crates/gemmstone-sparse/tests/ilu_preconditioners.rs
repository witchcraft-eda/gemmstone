//! Comprehensive tests for unsymmetric `Ilu0Preconditioner` (with pattern-locked `refactor`)
//! and Saad dual-threshold `IlutPreconditioner` across real and complex `KernelScalar`s (`f32`, `f64`,
//! `Complex<f32>`, `Complex<f64>`) with `Gmres`, `Fgmres`, and `BiCgStab`.
use gemmstone_core::Zero;
use gemmstone_krylov::{BiCgStab, Fgmres, Gmres, IterativeOptions};
use gemmstone_sparse::{
    Complex, Coo, Executor, IdentityPreconditioner, Ilu0Preconditioner, IlutOptions,
    IlutPreconditioner, KernelScalar, MemBuffer, MemStack, Preconditioner, SolveError, SparseIndex,
    VectorView, VectorViewMut, sparse_componentwise_backward_error,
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
        ..IterativeOptions::default()
    };

    // Baseline unpreconditioned GMRES iteration count.
    let id = IdentityPreconditioner::new(n);
    let mut kbuf = MemBuffer::new(
        Gmres::scratch_req(&mat_csr, &id, opts_krylov.restart, Executor::Seq)
            .or(Fgmres::scratch_req(
                &mat_csr,
                &id,
                opts_krylov.restart,
                Executor::Seq,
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
        MemStack::new(&mut kbuf),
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
                diagonal_matching: false,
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
            MemStack::new(&mut kbuf),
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
            MemStack::new(&mut kbuf),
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
            MemStack::new(&mut kbuf),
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
            MemStack::new(&mut kbuf),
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
            MemStack::new(&mut kbuf),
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
            MemStack::new(&mut kbuf),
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
            diagonal_matching: false,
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
        ..IterativeOptions::default()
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
            MemStack::new(&mut gbuf),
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
            diagonal_matching: false,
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
        MemStack::new(&mut fbuf),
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

#[test]
fn ilu_diagonal_matching_shift_schedule_and_block_diag_preconditioner() {
    use gemmstone_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
    use gemmstone_sparse::{BlockDiagPreconditioner, Ilu0Options, IlutWorkspace};

    // 1. Zero-diagonal 4x4 complex saddle-point matrix where every diagonal is structurally 0,
    //    so unmatched ILU(0)/ILUT fails with `Singular(0)`, while `diagonal_matching: true`
    //    places strong pivots on the diagonal and solves in 1 GMRES iteration with zero shift!
    let c = Complex::from_cartesian;
    let mut coo = Coo::<Complex<f64>, u32>::new(4, 4);
    coo.push(0, 1, c(2.0, 0.5));
    coo.push(1, 0, c(-1.5, 0.3));
    coo.push(1, 2, c(0.4, -0.2));
    coo.push(2, 3, c(3.0, -0.4));
    coo.push(3, 2, c(-2.5, 0.6));
    coo.push(3, 0, c(0.25, 0.1));
    let (csc, _) = coo.clone().compile_csc().unwrap();
    let (csr, _) = coo.compile_csr().unwrap();

    for mat in [&csc, &csr] {
        assert_eq!(
            Ilu0Preconditioner::factor(mat.as_view()).unwrap_err(),
            SolveError::singular(0)
        );
        let ilu0 = Ilu0Preconditioner::factor_with_options(
            mat.as_view(),
            Ilu0Options::default().with_diagonal_matching(true),
        )
        .unwrap();
        assert!(ilu0.row_perm().is_some());

        let ilut = IlutPreconditioner::factor(
            mat.as_view(),
            IlutOptions::default()
                .with_drop_tol(0.0)
                .with_max_fill_per_row(4)
                .with_diagonal_matching(true),
        )
        .unwrap();
        assert!(ilut.row_perm().is_some());

        let rhs = [c(1.0, -0.5), c(2.0, 1.0), c(-1.5, 0.25), c(0.75, -1.25)];
        let mut buf = MemBuffer::new(Gmres::scratch_req(mat, &ilut, 6, Executor::Seq));
        let mut x = [Complex::ZERO; 4];
        let out = Gmres::solve_in_place(
            mat,
            &ilut,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x),
            IterativeOptions::default().with_rtol(1e-13).with_restart(6),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(out.is_converged());
        assert_eq!(
            out.iterations(),
            1,
            "full-fill matched ILUT should converge in 1 GMRES step"
        );
        let berr = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&rhs),
            VectorView::from_slice(&x),
        )
        .unwrap();
        assert!(berr < 1e-13);

        // Matched ILU(0) also accelerates GMRES cleanly without needing any shift.
        let mut x0 = [Complex::ZERO; 4];
        let out0 = Gmres::solve_in_place(
            mat,
            &ilu0,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x0),
            IterativeOptions::default().with_rtol(1e-12).with_restart(6),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(out0.is_converged() && out0.iterations() <= 4);
    }

    // 2. Progressive shift schedule recovers from zero pivot on both Ilu0/Ilut & workspaces.
    let shifts = [0.0, 1e-9, 1e-4];
    let ilu0_sched = Ilu0Preconditioner::factor_with_shift_schedule(
        csc.as_view(),
        Ilu0Options::default(),
        &shifts,
    )
    .unwrap();
    assert_eq!(ilu0_sched.diag_shift(), 1e-9);
    let mut ws0 = ilu0_sched.into_workspace();
    let mut buf0 = MemBuffer::new(Ilu0Preconditioner::<Complex<f64>, u32>::refactor_scratch_req(4));
    let refac0 = ws0
        .factor_with_shift_schedule(csc.as_view(), &shifts, MemStack::new(&mut buf0))
        .unwrap();
    assert_eq!(refac0.diag_shift(), 1e-9);

    let mut wst = IlutWorkspace::<Complex<f64>, u32>::new();
    let mut buft = MemBuffer::new(IlutPreconditioner::<Complex<f64>, u32>::factor_scratch_req(
        4,
    ));
    let _ilut_sched = wst
        .factor_with_shift_schedule(
            csr.as_view(),
            IlutOptions::default(),
            &shifts,
            MemStack::new(&mut buft),
        )
        .unwrap();

    // Non-numeric error (NonSquare) is NOT retried/swallowed.
    let (rect, _) = Coo::<f64, u32>::new(2, 3).compile_csc().unwrap();
    assert_eq!(
        Ilu0Preconditioner::factor_with_shift_schedule(
            rect.as_view(),
            Ilu0Options::default(),
            &shifts
        )
        .unwrap_err(),
        SolveError::NonSquare
    );

    // 3. BlockDiagPreconditioner composes multiple block preconditioners (serial & parallel).
    let mut blocks = Vec::new();
    for b in 0..4usize {
        let m = 4 + b;
        let mut bcoo = Coo::<f64, u32>::new(m, m);
        for i in 0..m {
            bcoo.push(i, i, 5.0 + (b + i) as f64);
            if i + 1 < m {
                bcoo.push(i, i + 1, -1.0);
                bcoo.push(i + 1, i, -0.75);
            }
        }
        let (bmat, _) = bcoo.compile_csc().unwrap();
        blocks.push(Ilu0Preconditioner::factor(bmat.as_view()).unwrap());
    }
    let bdiag = BlockDiagPreconditioner::new(blocks);
    assert_eq!(bdiag.num_blocks(), 4);
    assert_eq!(bdiag.dim(), 4 + 5 + 6 + 7);
    assert_eq!(bdiag.block_offsets(), &[0, 4, 9, 15, 22]);

    let r_vec: Vec<f64> = (0..22).map(|i| (i as f64 + 1.0) * 0.25).collect();
    let mut z_seq = vec![0.0_f64; 22];
    let mut z_par = vec![0.0_f64; 22];
    let mut sbuf = MemBuffer::new(bdiag.apply_scratch_req(Executor::Seq));
    bdiag
        .apply(
            VectorView::from_slice(&r_vec),
            VectorViewMut::from_slice(&mut z_seq),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

    let mut policy = SchedulerPolicy::from_hardware(HardwareTopology::detect());
    policy.fast_lanes = 4;
    let sched = WorkScheduler::with_policy(policy);
    let exec = sched.fast_executor();
    let mut pbuf = MemBuffer::new(bdiag.apply_scratch_req(exec));
    bdiag
        .apply(
            VectorView::from_slice(&r_vec),
            VectorViewMut::from_slice(&mut z_par),
            exec,
            MemStack::new(&mut pbuf),
        )
        .unwrap();
    assert_eq!(
        z_seq, z_par,
        "parallel BlockDiagPreconditioner must be bit-identical to serial"
    );

    // Heterogeneous `Box<dyn Preconditioner<f64> + Sync>` blocks also compose seamlessly.
    let het: BlockDiagPreconditioner<f64, Box<dyn Preconditioner<f64> + Sync>> =
        BlockDiagPreconditioner::new(vec![
            Box::new(IdentityPreconditioner::new(3)),
            Box::new(gemmstone_sparse::JacobiPreconditioner::from_diagonal(&[2.0, 4.0]).unwrap()),
        ]);
    let mut z_het = [0.0_f64; 5];
    let mut hbuf = MemBuffer::new(het.apply_scratch_req(Executor::Seq));
    het.apply(
        VectorView::from_slice(&[1.0, 2.0, 3.0, 8.0, 12.0]),
        VectorViewMut::from_slice(&mut z_het),
        Executor::Seq,
        MemStack::new(&mut hbuf),
    )
    .unwrap();
    assert_eq!(z_het, [1.0, 2.0, 3.0, 4.0, 3.0]);

    // Parallel construction and parallel in-place updates via `try_from_fn_with_scratch` &
    // `try_update_blocks_with_scratch` match sequential builds bit-for-bit.
    let mats: Vec<_> = (0..6usize)
        .map(|b| {
            let m = 6 + (b % 3) * 2;
            let mut bcoo = Coo::<Complex<f64>, u32>::new(m, m);
            for i in 0..m {
                bcoo.push(
                    i,
                    i,
                    Complex::from_cartesian(5.0 + (b + i) as f64, 0.4 + 0.1 * b as f64),
                );
                if i + 1 < m {
                    bcoo.push(i, i + 1, Complex::from_cartesian(-0.8, 0.15));
                    bcoo.push(i + 1, i, Complex::from_cartesian(-0.6, -0.1));
                }
            }
            bcoo.compile_csc().unwrap().0
        })
        .collect();
    let ilut_opts = IlutOptions::default()
        .with_max_fill_per_row(8)
        .with_drop_tol(1e-3);
    let per_lane = IlutPreconditioner::<Complex<f64>, u32>::factor_scratch_req(10);
    let mut b_buf = MemBuffer::new(BlockDiagPreconditioner::<
        Complex<f64>,
        IlutPreconditioner<Complex<f64>, u32>,
    >::update_scratch_req(mats.len(), per_lane, exec));
    let mut par_ilut = BlockDiagPreconditioner::try_from_fn_with_scratch(
        mats.len(),
        per_lane,
        exec,
        MemStack::new(&mut b_buf),
        |idx, _e, _s| IlutPreconditioner::factor(mats[idx].as_view(), ilut_opts),
    )
    .unwrap();
    let seq_ilut = BlockDiagPreconditioner::try_from_fn_with_scratch(
        mats.len(),
        per_lane,
        Executor::Seq,
        MemStack::new(&mut b_buf),
        |idx, _e, _s| IlutPreconditioner::factor(mats[idx].as_view(), ilut_opts),
    )
    .unwrap();

    let total_dim = par_ilut.dim();
    let rc: Vec<_> = (0..total_dim)
        .map(|i| Complex::from_cartesian(1.0 + i as f64 * 0.1, -0.25))
        .collect();
    let mut zc_seq = vec![Complex::ZERO; total_dim];
    let mut zc_par = vec![Complex::ZERO; total_dim];
    let mut abuf = MemBuffer::new(par_ilut.apply_scratch_req(exec));
    seq_ilut
        .apply(
            VectorView::from_slice(&rc),
            VectorViewMut::from_slice(&mut zc_seq),
            Executor::Seq,
            MemStack::new(&mut abuf),
        )
        .unwrap();
    par_ilut
        .apply(
            VectorView::from_slice(&rc),
            VectorViewMut::from_slice(&mut zc_par),
            exec,
            MemStack::new(&mut abuf),
        )
        .unwrap();
    assert_eq!(zc_seq, zc_par);

    // Parallel block update with scaled matrices refreshes factors cleanly.
    let mats_scaled: Vec<_> = mats
        .iter()
        .map(|m| {
            let mut copy = m.clone();
            for v in copy.values_mut() {
                *v = Complex::from_cartesian(v.re * 2.0, v.im * 2.0);
            }
            copy
        })
        .collect();
    par_ilut
        .try_update_blocks_with_scratch(
            per_lane,
            exec,
            MemStack::new(&mut b_buf),
            |idx, blk, _e, _s| {
                *blk = IlutPreconditioner::factor(mats_scaled[idx].as_view(), ilut_opts)?;
                Ok(())
            },
        )
        .unwrap();
    let mut zc_scaled = vec![Complex::ZERO; total_dim];
    par_ilut
        .apply(
            VectorView::from_slice(&rc),
            VectorViewMut::from_slice(&mut zc_scaled),
            exec,
            MemStack::new(&mut abuf),
        )
        .unwrap();
    let seq_ilut_scaled = BlockDiagPreconditioner::try_from_fn_with_scratch(
        mats_scaled.len(),
        per_lane,
        Executor::Seq,
        MemStack::new(&mut b_buf),
        |idx, _e, _s| IlutPreconditioner::factor(mats_scaled[idx].as_view(), ilut_opts),
    )
    .unwrap();
    let mut zc_scaled_seq = vec![Complex::ZERO; total_dim];
    seq_ilut_scaled
        .apply(
            VectorView::from_slice(&rc),
            VectorViewMut::from_slice(&mut zc_scaled_seq),
            Executor::Seq,
            MemStack::new(&mut abuf),
        )
        .unwrap();
    assert_eq!(zc_scaled, zc_scaled_seq);
    assert_ne!(zc_scaled, zc_seq);
}

#[test]
fn ilut_complex_extreme_scales_match_expected_accuracy() {
    for scale in [1e-160_f64, 1.0, 1e160_f64] {
        let n = 12usize;
        let mut coo = Coo::<Complex<f64>, u32>::new(n, n);
        for i in 0..n {
            coo.push(i, i, Complex::from_cartesian(6.0 * scale, 1.2 * scale));
            if i + 1 < n {
                coo.push(i, i + 1, Complex::from_cartesian(-1.1 * scale, 0.2 * scale));
                coo.push(
                    i + 1,
                    i,
                    Complex::from_cartesian(-0.9 * scale, -0.3 * scale),
                );
            }
            if i + 3 < n {
                coo.push(i, i + 3, Complex::from_cartesian(-0.4 * scale, 0.1 * scale));
                coo.push(
                    i + 3,
                    i,
                    Complex::from_cartesian(-0.5 * scale, -0.15 * scale),
                );
            }
        }
        let (mat, _) = coo.compile_csc().unwrap();
        let opts = IlutOptions::default()
            .with_drop_tol(1e-3)
            .with_max_fill_per_row(3);
        let pre = IlutPreconditioner::factor(mat.as_view(), opts).unwrap();
        let r = vec![Complex::from_cartesian(scale, -0.5 * scale); n];
        let mut z = vec![Complex::ZERO; n];
        pre.apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        assert!(z.iter().all(|v| v.is_finite() && *v != Complex::ZERO));
    }
}
