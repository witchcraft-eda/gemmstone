//! Dedicated EDA Newton-Raphson nonlinear circuit integration test verifying
//! **zero heap allocations** across the entire device-stamping + `refactor` + `solve_in_place` loop.
//!
//! Circuit (4 MNA unknowns: v1, v2, v3, i_vs):
//! - Ideal DC voltage source `Vs = 5.0 V` connected between node 0 (`v1`) and ground
//! - Series resistor `R1 = 1 kOhm` between node 0 (`v1`) and node 1 (`v2`)
//! - Shockley diode `D1` (`Is = 1e-12 A`, `Vt = 0.02585 V`) from node 1 (`v2`) to node 2 (`v3`)
//! - Load resistor `R2 = 2 kOhm` from node 2 (`v3`) to ground
//! - Parallel diode `D2` (`Is = 2e-12 A`, `Vt = 0.02585 V`) from node 2 (`v3`) to ground
use gemmstone_krylov::{
    BiCgStab, Cg, Fgmres, FlexibleCg, Gmres, IterativeOptions, Minres, MixedPrecisionPreconditioner,
};
use gemmstone_sparse::{
    CholeskyOptions, Complex, ConjTrans, Coo, Executor, IdentityPreconditioner, Ilu0Preconditioner,
    IlutOptions, IlutPreconditioner, JacobiPreconditioner, LuOptions, MatrixViewMut, MemBuffer,
    MemStack, RefactorStatus, SparseCholesky, SparseLdlt, SparseLu, SymbolicCholesky, SymbolicLu,
    VectorView, VectorViewMut, amd_order, colamd_order, compressed_norm_1,
};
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

fn diode_iv_g(vd: f64, is: f64, vt: f64) -> (f64, f64) {
    // Clamp exponent for Newton safety while keeping smooth exact Shockley physics around operating point.
    let arg = (vd / vt).clamp(-40.0, 40.0);
    let e = arg.exp();
    let id = is * (e - 1.0);
    let gd = (is / vt) * e + 1e-12; // Gmin = 1e-12 S
    (id, gd)
}

#[test]
fn eda_newton_raphson_diode_circuit_zero_heap_allocations() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    check_repeated_solve();

    check_amg_allocations(16);
    check_amg_allocations(1024);

    let mut band = gemmstone_sparse::BandLuWorkspace::default();
    let off_diagonal = [-1.; 63];
    band.tridiagonal(&off_diagonal, &[4.; 64], &off_diagonal)
        .unwrap();
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for diagonal in [3., 4., 5.] {
        let mut rhs = [1.; 64];
        band.tridiagonal(&off_diagonal, &[diagonal; 64], &off_diagonal)
            .unwrap()
            .solve_in_place(&mut rhs)
            .unwrap();
        assert!(rhs[0] > 0.);
    }
    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "warmed band refactor and solve"
    );

    let vs = 5.0_f64;
    let g1 = 1.0 / 1_000.0; // R1 = 1 kOhm
    let g2 = 1.0 / 2_000.0; // R2 = 2 kOhm
    let is1 = 1e-12;
    let is2 = 2e-12;
    let vt = 0.02585;

    // Stage 0: Assemble topology ONCE via Coo::compile_csc and cache StampSlots.
    let mut coo = Coo::<f64, u32>::new(4, 4);
    // R1 between node 0 and node 1
    let r1_00 = coo.push(0, 0, g1);
    let r1_01 = coo.push(0, 1, -g1);
    let r1_10 = coo.push(1, 0, -g1);
    let r1_11 = coo.push(1, 1, g1);
    // D1 between node 1 and node 2
    let d1_11 = coo.push(1, 1, 1e-3);
    let d1_12 = coo.push(1, 2, -1e-3);
    let d1_21 = coo.push(2, 1, -1e-3);
    let d1_22 = coo.push(2, 2, 1e-3);
    // R2 + D2 between node 2 and ground
    let r2_22 = coo.push(2, 2, g2);
    let d2_22 = coo.push(2, 2, 1e-3);
    // Ideal voltage source Vs between node 0 and ground (branch current = unknown 3)
    let vs_03 = coo.push(0, 3, 1.0);
    let vs_30 = coo.push(3, 0, 1.0);

    let (mut jac, stamp_map) = coo.compile_csc().unwrap();
    let s_r1_00 = stamp_map.slot(r1_00);
    let s_r1_01 = stamp_map.slot(r1_01);
    let s_r1_10 = stamp_map.slot(r1_10);
    let s_r1_11 = stamp_map.slot(r1_11);
    let s_d1_11 = stamp_map.slot(d1_11);
    let s_d1_12 = stamp_map.slot(d1_12);
    let s_d1_21 = stamp_map.slot(d1_21);
    let s_d1_22 = stamp_map.slot(d1_22);
    let s_r2_22 = stamp_map.slot(r2_22);
    let s_d2_22 = stamp_map.slot(d2_22);
    let s_vs_03 = stamp_map.slot(vs_03);
    let s_vs_30 = stamp_map.slot(vs_30);

    // Stage 1 + Stage 2: Symbolic analysis + initial factorization + reusable MemBuffer.
    let opts = LuOptions::default();
    let sym = SymbolicLu::with_options(jac.pattern(), opts.symbolic).unwrap();
    let req = sym
        .refactor_scratch_req::<f64>(Executor::Seq)
        .or(sym.solve_scratch_req::<f64>(1, Executor::Seq));
    let mut mem = MemBuffer::new(req);
    let mut lu = SparseLu::factor(
        jac.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut mem),
    )
    .unwrap();

    // Initial guess near conducting region (v1 = 5V, v2 = 1.2V, v3 = 0.6V, i_vs = -3.8mA).
    let mut x = [5.0_f64, 1.2, 0.6, -0.0038];

    // Enter zero-allocation Newton-Raphson hot loop!
    let mut reused_count = 0usize;
    let mut converged = false;

    let mut spd = Coo::<f64>::new(2, 2);
    spd.push(0, 0, 4.);
    spd.push(1, 1, 3.);
    spd.push(1, 0, -1.);
    spd.push(0, 1, -1.);
    let (spd, _) = spd.compile_csc().unwrap();
    let mut pcg = gemmstone_sparse::MixedPcg::prepare(
        spd.as_view(),
        gemmstone_sparse::MixedPcgPreconditioner::Jacobi,
    )
    .unwrap();
    let mut pcg_x = [0.; 2];
    let mut run_pcg = |b: &[f64]| {
        pcg_x.fill(0.);
        pcg.solve(
            VectorView::from_slice(b),
            VectorViewMut::from_slice(&mut pcg_x),
            IterativeOptions::default(),
        )
        .unwrap()
        .ensure_converged()
        .unwrap();
    };
    run_pcg(&[1., 2.]);
    let mut coo = Coo::<f64, u32>::new(2, 2);
    for (r, c, v) in [(0, 0, 3.), (0, 1, 1.), (1, 0, 1.), (1, 1, 2.)] {
        coo.push(r, c, v);
    }
    let (system, _) = coo.compile_csc().unwrap();
    let mut plan = gemmstone_sparse::SparseLuWorkspace::analyze(system.pattern()).unwrap();
    let mut plan_buf = MemBuffer::new(plan.factor_scratch_req(Executor::Seq));
    plan.factor(system.as_view(), &mut plan_buf).unwrap();

    // Pre-warm direct PatternSlots workspace (unique 1-to-1 slots, zero intermediate copy).
    let slot_perm: Vec<usize> = (0..system.nnz()).rev().collect();
    let slot_map =
        gemmstone_sparse::PatternSlots::from_primary_slots(system.pattern(), slot_perm).unwrap();
    let mut slot_arena = vec![0.0_f64; system.nnz()];
    for (k, &src) in slot_map.primary_slots().iter().enumerate() {
        slot_arena[src] = system.values()[k];
    }
    let mut slot_plan = gemmstone_sparse::SparseLuWorkspace::analyze(system.pattern()).unwrap();
    let mut slot_buf = MemBuffer::new(slot_plan.factor_scratch_req(Executor::Seq));
    slot_plan
        .factor_slots(&slot_arena, &slot_map, &mut slot_buf)
        .unwrap();

    let mut solve_buf = MemBuffer::new(plan.symbolic().solve_scratch_req::<f64>(1, Executor::Seq));
    let mut solution = [4., 3.];
    let g = system.pattern().bind(system.values().to_vec()).unwrap();
    let c = system.pattern().filled(0.0);
    let mut y = system.pattern().filled(0.);
    let mut kron = gemmstone_sparse::KronWorkspace::analyze(system.pattern(), &[0]).unwrap();
    kron.condense(g.as_view()).unwrap();
    TRACK.store(true, SeqCst);
    let factor = plan.factor(system.as_view(), &mut plan_buf).unwrap();
    assert_eq!(factor.status(), Some(RefactorStatus::Reused));
    factor
        .solve_slice_in_place(&mut solution, Executor::Seq, MemStack::new(&mut solve_buf))
        .unwrap();
    assert_eq!(solution, [1., 1.]);

    let slot_factor = slot_plan
        .factor_slots(&slot_arena, &slot_map, &mut slot_buf)
        .unwrap();
    assert_eq!(slot_factor.status(), Some(RefactorStatus::Reused));
    solution = [4., 3.];
    slot_factor
        .solve_slice_in_place(&mut solution, Executor::Seq, MemStack::new(&mut solve_buf))
        .unwrap();
    assert_eq!(solution, [1., 1.]);
    y.zip_linear(&g, 1., &c, 2.).unwrap();
    let mut reduced = kron.condense(y.as_view()).unwrap();
    let mut load = [0.];
    reduced.reduce_rhs(&[4., 3.], &mut load).unwrap();
    let port = load[0] / reduced.schur()[(0, 0)];
    reduced.recover(&[4., 3.], &[port], &mut solution).unwrap();
    assert_eq!(solution, [1., 1.]);
    run_pcg(&[2., 1.]);
    for _iter in 0..30 {
        let (v1, v2, v3, i_vs) = (x[0], x[1], x[2], x[3]);
        let (id1, gd1) = diode_iv_g(v2 - v3, is1, vt);
        let (id2, gd2) = diode_iv_g(v3, is2, vt);

        // KCL residuals f(x):
        // Node 0: g1*(v1 - v2) + i_vs = 0
        // Node 1: g1*(v2 - v1) + id1 = 0
        // Node 2: -id1 + g2*v3 + id2 = 0
        // Vsrc:   v1 - vs = 0
        let f0 = g1 * (v1 - v2) + i_vs;
        let f1 = g1 * (v2 - v1) + id1;
        let f2 = -id1 + g2 * v3 + id2;
        let f3 = v1 - vs;

        let max_f = f0.abs().max(f1.abs()).max(f2.abs()).max(f3.abs());
        if max_f < 1e-13 {
            converged = true;
            break;
        }

        // Stamp Jacobian J(x) into pattern-locked CSC values (zero allocation!).
        jac.fill_zero();
        jac.stamp(s_r1_00, g1);
        jac.stamp(s_r1_01, -g1);
        jac.stamp(s_r1_10, -g1);
        jac.stamp(s_r1_11, g1);
        jac.stamp(s_d1_11, gd1);
        jac.stamp(s_d1_12, -gd1);
        jac.stamp(s_d1_21, -gd1);
        jac.stamp(s_d1_22, gd1);
        jac.stamp(s_r2_22, g2);
        jac.stamp(s_d2_22, gd2);
        jac.stamp(s_vs_03, 1.0);
        jac.stamp(s_vs_30, 1.0);

        // Stage 3: Fast pattern-reusing refactor.
        lu = lu
            .refactor(jac.as_view(), Executor::Seq, MemStack::new(&mut mem))
            .unwrap();
        if lu.status() == Some(RefactorStatus::Reused) {
            reused_count += 1;
        }

        // Stage 4: Solve J * dx = -f(x) in place.
        let mut rhs = [-f0, -f1, -f2, -f3];
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();

        // Damped voltage step to keep diode exponential well-behaved during early iterations.
        let max_dv = rhs[1].abs().max(rhs[2].abs());
        let damp = if max_dv > 0.2 { 0.2 / max_dv } else { 1.0 };
        for i in 0..4 {
            x[i] += damp * rhs[i];
        }
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "Newton hot loop allocated on heap!"
    );
    assert!(converged, "Newton-Raphson did not converge: x={x:?}");
    assert!(
        reused_count > 0,
        "expected fast pattern reuse during Newton loop"
    );

    // Verify physical operating point: v1 == 5V, two silicon diodes in series -> v2 ~ 1.13V, v3 ~ 0.55V.
    assert!((x[0] - 5.0).abs() < 1e-12);
    assert!(x[1] > 1.0 && x[1] < 1.3, "unexpected v2={}", x[1]);
    assert!(x[2] > 0.45 && x[2] < 0.7, "unexpected v3={}", x[2]);
    let (id1, _) = diode_iv_g(x[1] - x[2], is1, vt);
    let (id2, _) = diode_iv_g(x[2], is2, vt);
    assert!((g1 * (x[0] - x[1]) - id1).abs() < 1e-12);
    assert!((id1 - (g2 * x[2] + id2)).abs() < 1e-12);
    assert!((x[3] + id1).abs() < 1e-12);

    // Also verify zero heap allocations for sparse refine_in_place + Krylov solvers (Cg, Gmres, BiCgStab).
    let mut spd_coo = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        spd_coo.push(i, i, 4.0);
        if i + 1 < 4 {
            spd_coo.push(i, i + 1, -1.0);
            spd_coo.push(i + 1, i, -1.0);
        }
    }
    let (spd, _) = spd_coo.compile_csc().unwrap();
    let id = IdentityPreconditioner::new(4);
    let opts_it = IterativeOptions {
        max_iterations: 50,
        rtol: 1e-12,
        atol: 0.0,
        restart: 4,
        ..IterativeOptions::default()
    };
    let mp_id = MixedPrecisionPreconditioner::new(IdentityPreconditioner::new(4));
    let mut kbuf = MemBuffer::new(
        lu.refine_scratch_req(Executor::Seq)
            .or(lu.rcond_scratch_req(Executor::Seq))
            .or(Cg::scratch_req(&spd, &id, Executor::Seq))
            .or(FlexibleCg::scratch_req(&spd, &mp_id, Executor::Seq))
            .or(Gmres::scratch_req(
                &spd,
                &id,
                opts_it.restart,
                Executor::Seq,
            ))
            .or(BiCgStab::scratch_req(&spd, &id, Executor::Seq)),
    );
    let b_spd = [3.0_f64, 2.0, 2.0, 3.0];
    let mut x_cg = [0.0_f64; 4];
    let mut x_fcg = [0.0_f64; 4];
    let mut x_gm = [0.0_f64; 4];
    let mut x_bc = [0.0_f64; 4];
    let mut x_ref = [1.0_f64, 1.0, 1.0, 1.0];

    TRACK.store(true, SeqCst);
    let jac_norm = compressed_norm_1(jac.as_view()).unwrap();
    let jac_rcond = lu
        .estimate_rcond_1(jac_norm, Executor::Seq, MemStack::new(&mut kbuf))
        .unwrap();
    let _ = lu
        .refine_in_place(
            jac.as_view(),
            VectorView::from_slice(&b_spd),
            VectorViewMut::from_slice(&mut x_ref),
            2,
            Executor::Seq,
            MemStack::new(&mut kbuf),
        )
        .unwrap();
    let oc = Cg::solve_in_place(
        &spd,
        &id,
        VectorView::from_slice(&b_spd),
        VectorViewMut::from_slice(&mut x_cg),
        opts_it,
        Executor::Seq,
        MemStack::new(&mut kbuf),
    )
    .unwrap();
    let ofcg = FlexibleCg::solve_in_place(
        &spd,
        &mp_id,
        VectorView::from_slice(&b_spd),
        VectorViewMut::from_slice(&mut x_fcg),
        opts_it,
        Executor::Seq,
        MemStack::new(&mut kbuf),
    )
    .unwrap();
    let og = Gmres::solve_in_place(
        &spd,
        &id,
        VectorView::from_slice(&b_spd),
        VectorViewMut::from_slice(&mut x_gm),
        opts_it,
        Executor::Seq,
        MemStack::new(&mut kbuf),
    )
    .unwrap();
    let ob = BiCgStab::solve_in_place(
        &spd,
        &id,
        VectorView::from_slice(&b_spd),
        VectorViewMut::from_slice(&mut x_bc),
        opts_it,
        Executor::Seq,
        MemStack::new(&mut kbuf),
    )
    .unwrap();
    TRACK.store(false, SeqCst);

    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
    assert!(jac_rcond > 0.0 && jac_rcond <= 1.0);
    assert!(oc.is_converged() && ofcg.is_converged() && og.is_converged() && ob.is_converged());

    // Verify zero heap allocations across SparseCholesky and SparseLdlt stamping + refactor + multi-RHS solve!
    let cn = 20usize;
    let mut coo_mesh = Coo::<f64, u32>::new(cn, cn);
    let mut diag_handles = Vec::with_capacity(cn);
    for i in 0..cn {
        diag_handles.push(coo_mesh.push(i, i, 4.0));
        if i + 1 < cn {
            coo_mesh.push(i, i + 1, -1.0);
            coo_mesh.push(i + 1, i, -1.0);
        }
        if i + 4 < cn {
            coo_mesh.push(i, i + 4, -0.25);
            coo_mesh.push(i + 4, i, -0.25);
        }
    }
    let (mut mesh_mat, mesh_map) = coo_mesh.compile_csc().unwrap();
    let diag_slots: Vec<_> = diag_handles.into_iter().map(|h| mesh_map.slot(h)).collect();

    let sym_chol = SymbolicCholesky::analyze(
        mesh_mat.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut cmem = MemBuffer::new(
        sym_chol
            .refactor_scratch_req::<f64>(Executor::Seq)
            .or(sym_chol.solve_scratch_req::<f64>(4, Executor::Seq))
            .or(sym_chol.rcond_scratch_req::<f64>(Executor::Seq)),
    );
    let mut chol = SparseCholesky::factor(
        mesh_mat.as_view(),
        &sym_chol,
        Executor::Seq,
        MemStack::new(&mut cmem),
    )
    .unwrap();
    let mut ldlt = SparseLdlt::factor(
        mesh_mat.as_view(),
        &sym_chol,
        Executor::Seq,
        MemStack::new(&mut cmem),
    )
    .unwrap();
    let mut rhs_multi = vec![1.0_f64; cn * 4];
    let mut rhs_vec = vec![1.0_f64; cn];

    TRACK.store(true, SeqCst);
    for step in 0..10usize {
        let delta = 0.05 * ((step % 3) as f64 + 1.0);
        for &slot in &diag_slots {
            mesh_mat.stamp(slot, delta);
        }
        chol = chol
            .refactor(mesh_mat.as_view(), Executor::Seq, MemStack::new(&mut cmem))
            .unwrap();
        ldlt = ldlt
            .refactor(mesh_mat.as_view(), Executor::Seq, MemStack::new(&mut cmem))
            .unwrap();

        rhs_multi.fill(1.0);
        chol.solve_in_place(
            MatrixViewMut::from_row_major(&mut rhs_multi, cn, 4).unwrap(),
            Executor::Seq,
            MemStack::new(&mut cmem),
        )
        .unwrap();

        rhs_multi.fill(1.0);
        ldlt.solve_in_place(
            MatrixViewMut::from_row_major(&mut rhs_multi, cn, 4).unwrap(),
            Executor::Seq,
            MemStack::new(&mut cmem),
        )
        .unwrap();

        rhs_vec.fill(2.0);
        chol.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs_vec),
            Executor::Seq,
            MemStack::new(&mut cmem),
        )
        .unwrap();

        rhs_vec.fill(2.0);
        ldlt.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs_vec),
            Executor::Seq,
            MemStack::new(&mut cmem),
        )
        .unwrap();

        let m_norm = compressed_norm_1(mesh_mat.as_view()).unwrap();
        let m_rc = ldlt
            .estimate_rcond_1(m_norm, Executor::Seq, MemStack::new(&mut cmem))
            .unwrap();
        assert!(m_rc > 0.0);
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "SparseCholesky / SparseLdlt refactor+solve hot loop allocated on heap!"
    );

    // Verify zero heap allocations across Ilu0Preconditioner::refactor, warm
    // IlutPreconditioner::factor_into (both CSC and CSR), + Gmres/Fgmres/BiCgStab!
    let mut coo_mesh_csr = Coo::<f64, u32>::new(cn, cn);
    let mut csr_diag_handles = Vec::with_capacity(cn);
    for i in 0..cn {
        csr_diag_handles.push(coo_mesh_csr.push(i, i, 4.0));
        if i + 1 < cn {
            coo_mesh_csr.push(i, i + 1, -1.0);
            coo_mesh_csr.push(i + 1, i, -1.0);
        }
        if i + 4 < cn {
            coo_mesh_csr.push(i, i + 4, -0.25);
            coo_mesh_csr.push(i + 4, i, -0.25);
        }
    }
    let (mut mesh_csr, mesh_csr_map) = coo_mesh_csr.compile_csr().unwrap();
    let csr_diag_slots: Vec<_> = csr_diag_handles
        .into_iter()
        .map(|h| mesh_csr_map.slot(h))
        .collect();

    let ilut_opts = IlutOptions {
        drop_tol: 1e-6,
        max_fill_per_row: cn,
        diag_shift: 0.0,
        diagonal_matching: false,
    };
    let ilu0 = Ilu0Preconditioner::factor(mesh_mat.as_view()).unwrap();
    let mut ilut_csc = gemmstone_sparse::IlutWorkspace::new();
    let mut ilut_csr = gemmstone_sparse::IlutWorkspace::new();
    let mut ilu_mem = MemBuffer::new(
        Ilu0Preconditioner::<f64, u32>::refactor_scratch_req(cn)
            .or(IlutPreconditioner::<f64, u32>::factor_scratch_req(cn))
            .or(Gmres::scratch_req(&mesh_mat, &ilu0, 8, Executor::Seq))
            .or(Fgmres::scratch_req(&mesh_mat, &ilu0, 8, Executor::Seq))
            .or(BiCgStab::scratch_req(&mesh_mat, &ilu0, Executor::Seq)),
    );
    let mut ws = ilu0.into_workspace();
    // Warm up `IlutWorkspace::factor` once so internal L/U capacities settle.
    ilut_csc
        .factor(mesh_mat.as_view(), ilut_opts, MemStack::new(&mut ilu_mem))
        .unwrap();
    ilut_csr
        .factor(mesh_csr.as_view(), ilut_opts, MemStack::new(&mut ilu_mem))
        .unwrap();

    let b_ilu = vec![1.0_f64; cn];
    let mut x_ilu = vec![0.0_f64; cn];
    let opts_ilu = IterativeOptions {
        max_iterations: 40,
        rtol: 1e-11,
        atol: 0.0,
        restart: 8,
        ..IterativeOptions::default()
    };

    TRACK.store(true, SeqCst);
    for step in 0..4usize {
        let delta = 0.03 * (step as f64 + 1.0);
        for &slot in &diag_slots {
            mesh_mat.stamp(slot, delta);
        }
        for &slot in &csr_diag_slots {
            mesh_csr.stamp(slot, delta);
        }
        ws.factor(mesh_mat.as_view(), MemStack::new(&mut ilu_mem))
            .unwrap();
        ilut_csc
            .factor(mesh_mat.as_view(), ilut_opts, MemStack::new(&mut ilu_mem))
            .unwrap();
        ilut_csr
            .factor(mesh_csr.as_view(), ilut_opts, MemStack::new(&mut ilu_mem))
            .unwrap();
    }
    x_ilu.fill(0.0);
    let ilu0 = ws.factor(mesh_mat.as_view(), &mut ilu_mem).unwrap();
    let ilut_csc = ilut_csc
        .factor(mesh_mat.as_view(), ilut_opts, &mut ilu_mem)
        .unwrap();
    let ilut_csr = ilut_csr
        .factor(mesh_csr.as_view(), ilut_opts, &mut ilu_mem)
        .unwrap();
    let o1 = Gmres::solve_in_place(
        &mesh_mat,
        ilu0,
        VectorView::from_slice(&b_ilu),
        VectorViewMut::from_slice(&mut x_ilu),
        opts_ilu,
        Executor::Seq,
        MemStack::new(&mut ilu_mem),
    )
    .unwrap();
    x_ilu.fill(0.0);
    let o2 = Fgmres::solve_in_place(
        &mesh_mat,
        ilut_csc,
        VectorView::from_slice(&b_ilu),
        VectorViewMut::from_slice(&mut x_ilu),
        opts_ilu,
        Executor::Seq,
        MemStack::new(&mut ilu_mem),
    )
    .unwrap();
    x_ilu.fill(0.0);
    let o3 = BiCgStab::solve_in_place(
        &mesh_csr,
        ilut_csr,
        VectorView::from_slice(&b_ilu),
        VectorViewMut::from_slice(&mut x_ilu),
        opts_ilu,
        Executor::Seq,
        MemStack::new(&mut ilu_mem),
    )
    .unwrap();
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "ILU0/ILUT Krylov hot path allocated!"
    );
    assert!(o1.is_converged() && o2.is_converged() && o3.is_converged());

    // Verify zero heap allocations for Minres (both real symmetric indefinite KKT + Jacobi SPD
    // preconditioning, and complex Hermitian indefinite!) and O(1) flat-arena allocation count
    // for supervariable AMD / COLAMD on a 64x64 (4,096-node) 2D mesh!
    let mut coo_kkt = Coo::<f64, u32>::new(3, 3);
    coo_kkt.push(0, 0, 2.0);
    coo_kkt.push(0, 1, 1.0);
    coo_kkt.push(0, 2, 1.0);
    coo_kkt.push(1, 0, 1.0);
    coo_kkt.push(1, 1, 3.0);
    coo_kkt.push(1, 2, -1.0);
    coo_kkt.push(2, 0, 1.0);
    coo_kkt.push(2, 1, -1.0);
    let (kkt_mat, _) = coo_kkt.compile_csc().unwrap();
    let jac_kkt =
        JacobiPreconditioner::from_compressed_with_fallback(kkt_mat.as_view(), 1.0).unwrap();

    let mut coo_cplx_indef = Coo::<Complex<f64>, u32>::new(4, 4);
    coo_cplx_indef.push(0, 0, Complex::from_cartesian(3.0, 0.0));
    coo_cplx_indef.push(1, 1, Complex::from_cartesian(-2.5, 0.0));
    coo_cplx_indef.push(2, 2, Complex::from_cartesian(4.0, 0.0));
    coo_cplx_indef.push(3, 3, Complex::from_cartesian(-1.5, 0.0));
    coo_cplx_indef.push(0, 1, Complex::from_cartesian(0.5, -0.75));
    coo_cplx_indef.push(1, 0, Complex::from_cartesian(0.5, 0.75));
    coo_cplx_indef.push(1, 2, Complex::from_cartesian(-0.4, 0.3));
    coo_cplx_indef.push(2, 1, Complex::from_cartesian(-0.4, -0.3));
    coo_cplx_indef.push(2, 3, Complex::from_cartesian(0.6, 0.2));
    coo_cplx_indef.push(3, 2, Complex::from_cartesian(0.6, -0.2));
    let (cplx_indef, _) = coo_cplx_indef.compile_csr().unwrap();
    let id_cplx = IdentityPreconditioner::new(4);

    let mut minres_mem = MemBuffer::new(
        Minres::scratch_req(&kkt_mat, &jac_kkt, Executor::Seq).or(Minres::scratch_req(
            &cplx_indef,
            &id_cplx,
            Executor::Seq,
        )),
    );
    let b_kkt = [4.0_f64, 3.0, 0.0]; // solution is [1, 1, 1]
    let mut x_kkt = [0.0_f64; 3];
    let b_ci = [
        Complex::from_cartesian(1.0, -0.5),
        Complex::from_cartesian(-2.0, 1.0),
        Complex::from_cartesian(0.5, 0.25),
        Complex::from_cartesian(1.5, -1.0),
    ];
    let mut x_ci = [Complex::from_cartesian(0.0, 0.0); 4];
    let opts_mr = IterativeOptions {
        max_iterations: 40,
        rtol: 1e-12,
        atol: 0.0,
        restart: 10,
        ..IterativeOptions::default()
    };

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let om_real = Minres::solve_in_place(
        &kkt_mat,
        &jac_kkt,
        VectorView::from_slice(&b_kkt),
        VectorViewMut::from_slice(&mut x_kkt),
        opts_mr,
        Executor::Seq,
        MemStack::new(&mut minres_mem),
    )
    .unwrap();
    let om_cplx = Minres::solve_in_place(
        &cplx_indef,
        &id_cplx,
        VectorView::from_slice(&b_ci),
        VectorViewMut::from_slice(&mut x_ci),
        opts_mr,
        Executor::Seq,
        MemStack::new(&mut minres_mem),
    )
    .unwrap();
    TRACK.store(false, SeqCst);

    assert_eq!(ALLOCATIONS.load(SeqCst), 0, "Minres allocated on heap!");
    assert!(om_real.is_converged() && om_cplx.is_converged());
    for xi in x_kkt {
        assert!((xi - 1.0).abs() < 1e-11);
    }

    // Verify SymbolicLu::analyze_matrix eliminates dynamic repivoting (zero allocations in refactor!)
    // on an MNA Gmin circuit where diagonal Gmin fluctuates down to 1e-14 while off-diagonal stamps are 1.0.
    let mut coo_gmin = Coo::<f64, u32>::new(2, 2);
    let g00 = coo_gmin.push(0, 0, 1e-14);
    let g01 = coo_gmin.push(0, 1, 1.0);
    let g10 = coo_gmin.push(1, 0, 1.0);
    let g11 = coo_gmin.push(1, 1, 1e-14);
    let (mut gmin_mat, gmin_map) = coo_gmin.compile_csc().unwrap();
    let (sg00, sg01, sg10, sg11) = (
        gmin_map.slot(g00),
        gmin_map.slot(g01),
        gmin_map.slot(g10),
        gmin_map.slot(g11),
    );
    let sym_gmin = SymbolicLu::from_matrix(gmin_mat.as_view()).unwrap();
    let mut gmin_mem = MemBuffer::new(
        sym_gmin
            .refactor_scratch_req::<f64>(Executor::Seq)
            .or(sym_gmin.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut lu_gmin = SparseLu::factor(
        gmin_mat.as_view(),
        &sym_gmin,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut gmin_mem),
    )
    .unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for &g_leak in &[1e-2_f64, 1e-8, 1e-14, 0.0] {
        gmin_mat.fill_zero();
        gmin_mat.stamp(sg00, g_leak);
        gmin_mat.stamp(sg01, 1.0);
        gmin_mat.stamp(sg10, 1.0);
        gmin_mat.stamp(sg11, g_leak);
        lu_gmin = lu_gmin
            .refactor(
                gmin_mat.as_view(),
                Executor::Seq,
                MemStack::new(&mut gmin_mem),
            )
            .unwrap();
        assert_eq!(lu_gmin.status(), Some(RefactorStatus::Reused));
    }
    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "MC64-ordered refactor allocated on heap!"
    );

    // Verify flat-arena AMD and COLAMD perform O(1) heap allocations (<< 64 flat buffers,
    // down from 16,384+ per-vertex Vec allocations!) on a 64x64 = 4,096-node 2D 5-point mesh.
    let side = 64usize;
    let n_mesh = side * side;
    let mut coo_64 = Coo::<f64, u32>::with_capacity(n_mesh, n_mesh, n_mesh * 5);
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            coo_64.push(u, u, 4.0);
            if c + 1 < side {
                coo_64.push(u, u + 1, -1.0);
                coo_64.push(u + 1, u, -1.0);
            }
            if r + 1 < side {
                coo_64.push(u, u + side, -1.0);
                coo_64.push(u + side, u, -1.0);
            }
        }
    }
    let (mesh_64, _) = coo_64.compile_csc().unwrap();

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    let perm_amd = amd_order(mesh_64.pattern()).unwrap();
    let amd_allocs = ALLOCATIONS.load(SeqCst);
    ALLOCATIONS.store(0, SeqCst);
    let perm_colamd = colamd_order(mesh_64.pattern()).unwrap();
    let colamd_allocs = ALLOCATIONS.load(SeqCst);
    TRACK.store(false, SeqCst);

    assert_eq!(perm_amd.len(), n_mesh);
    assert_eq!(perm_colamd.len(), n_mesh);
    assert!(
        amd_allocs <= 40,
        "expected O(1) flat-arena allocations in amd_order on 4,096-node mesh, got {amd_allocs}"
    );
    assert!(
        colamd_allocs <= 40,
        "expected O(1) flat-arena allocations in colamd_order on 4,096-node mesh, got {colamd_allocs}"
    );
}

// Run under the same test as the other measurements so the global allocator
// never counts a concurrently running test.
fn check_amg_allocations(n: usize) {
    use gemmstone_sparse::{
        AmgPreconditioner, CompressedMat, Ic0Workspace, Major, Preconditioner, SolveError,
    };

    let mut ptr = vec![0u32];
    let mut col = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        for j in i.saturating_sub(1)..=(i + 1).min(n - 1) {
            col.push(j as u32);
            values.push(if i == j { 4.0_f32 } else { -1.0_f32 });
        }
        ptr.push(col.len() as u32);
    }

    let a = CompressedMat::<f32, u32>::new(Major::Row, n, n, ptr, col, values).unwrap();
    let amg = AmgPreconditioner::build(a.as_view()).unwrap();
    if n > 128 {
        assert!(amg.num_levels() > 1);
    }
    let exec = Executor::Seq;
    let req = amg.apply_scratch_req(exec);
    let mut mem = MemBuffer::new(req);
    let rhs: Vec<f32> = (0..n).map(|i| (i % 7) as f32).collect();
    let mut input = vec![f32::NAN; 2 * n];
    for (dst, &x) in input.iter_mut().step_by(2).zip(&rhs) {
        *dst = x;
    }
    let mut output = vec![42.0_f32; 2 * n];
    let mut reference = vec![0.0_f32; n];
    let mut slice_buf = MemBuffer::new(amg.cycle_scratch_req(0, exec));
    let r = VectorView::from_strided(&input, n, 2).unwrap();

    let result = Preconditioner::apply(
        &amg,
        r,
        VectorViewMut::from_strided(&mut output, n, 2).unwrap(),
        exec,
        MemStack::new(&mut []),
    );
    assert!(matches!(
        result,
        Err(SolveError::InsufficientScratch { .. })
    ));
    assert!(output.iter().all(|&x| x == 42.0));

    // Also warm up `Ic0Workspace` once to verify zero-allocation pattern-locked IC(0) refactor.
    let mut ic0_ws = Ic0Workspace::<f32, u32>::new();
    ic0_ws.factor(a.as_view()).unwrap();
    let mut ic0_out = vec![0.0_f32; n];

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..3 {
        amg.apply_slices(&rhs, &mut reference, MemStack::new(&mut slice_buf))
            .unwrap();
        Preconditioner::apply(
            &amg,
            r,
            VectorViewMut::from_strided(&mut output, n, 2).unwrap(),
            exec,
            MemStack::new(&mut mem),
        )
        .unwrap();
        let ic0 = ic0_ws.factor(a.as_view()).unwrap();
        ic0.try_apply(&rhs, &mut ic0_out).unwrap();
    }
    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "AMG V-cycle or IC(0) refactor allocated on heap"
    );
    for (pair, &expected) in output.as_chunks::<2>().0.iter().zip(&reference) {
        assert!(expected.is_finite());
        assert_eq!(*pair, [expected, 42.0]);
    }
    assert!(ic0_out.iter().all(|v| v.is_finite()));
}

fn check_repeated_solve() {
    use gemmstone_sparse::DirectWorkspace;

    let mut a = Coo::<f64, u32>::new(2, 2);
    a.try_push(0, 0, 2.).unwrap();
    a.try_push(1, 1, 4.).unwrap();
    let (a, _) = a.compile_csc().unwrap();
    let mut solver = gemmstone_sparse::SparseLuWorkspace::analyze(a.pattern())
        .unwrap()
        .into_solver(Executor::Seq);
    let mut x = [0.; 2];
    let mut solve = || {
        solver
            .factor_and_solve_into(a.as_view(), &[6., 8.], &mut x)
            .unwrap()
    };
    solve();
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..100 {
        solve();
    }
    TRACK.store(false, SeqCst);
    assert_eq!(ALLOCATIONS.load(SeqCst), 0);
    assert_eq!(x, [3., 2.]);

    // Verify warm `StagedLuWorkspace::factor_mutable` + `solve_slice_in_place` is zero-allocation.
    let mut scoo = Coo::<f64, u32>::new(8, 8);
    for i in 0..8 {
        scoo.try_push(i, i, 4.0 + i as f64 * 0.2).unwrap();
        if i + 1 < 8 {
            scoo.try_push(i, i + 1, -0.8).unwrap();
            scoo.try_push(i + 1, i, -0.6).unwrap();
        }
    }
    let (mut smat, _) = scoo.compile_csc().unwrap();
    let mask = [false, false, false, false, false, true, true, true];
    let mut staged = gemmstone_sparse::StagedLuWorkspace::<f64, u32>::analyze(
        smat.pattern(),
        &mask,
        LuOptions::default(),
    )
    .unwrap();
    let mut sbuf = MemBuffer::new(gemmstone_sparse::StackReq::EMPTY);
    staged.factor_full(smat.as_view(), &mut sbuf).unwrap();
    let req = staged.mutable_factor_scratch_req(Executor::Seq);
    let mut fixed_buf = MemBuffer::new(req);
    // Warm up one mutable refactor + solve.
    {
        let fac = staged
            .factor_mutable(smat.as_view(), MemStack::new(&mut fixed_buf))
            .unwrap();
        let mut rhs = [1.0_f64; 8];
        fac.solve_slice_in_place(&mut rhs, Executor::Seq, MemStack::new(&mut fixed_buf))
            .unwrap();
    }
    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for step in 1..=20 {
        *smat.get_mut(5, 5).unwrap() = 5.0 + 0.05 * step as f64;
        *smat.get_mut(7, 7).unwrap() = 6.0 + 0.05 * step as f64;
        let fac = staged
            .factor_mutable(smat.as_view(), MemStack::new(&mut fixed_buf))
            .unwrap();
        let mut rhs = [1.0_f64; 8];
        fac.solve_slice_in_place(&mut rhs, Executor::Seq, MemStack::new(&mut fixed_buf))
            .unwrap();
    }
    TRACK.store(false, SeqCst);
    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "warm StagedLuWorkspace::factor_mutable + solve allocated on heap"
    );
}

#[test]
fn supernodal_cholesky_ldlt_and_sparse_qr_zero_heap_allocations() {
    use gemmstone_sparse::{SparseQrWorkspace, SymbolicSparseQr};

    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let exec = Executor::Seq;

    // 1. 3D 4x4x4 Laplacian SPD mesh (`n = 64`) that triggers supernodal Cholesky & LDL^T.
    let (nx, ny, nz) = (4usize, 4usize, 4usize);
    let n = nx * ny * nz;
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 7);
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = idx(x, y, z);
                coo.push(r, r, 6.25);
                if x > 0 {
                    coo.push(r, idx(x - 1, y, z), -1.0);
                }
                if x + 1 < nx {
                    coo.push(r, idx(x + 1, y, z), -1.0);
                }
                if y > 0 {
                    coo.push(r, idx(x, y - 1, z), -1.0);
                }
                if y + 1 < ny {
                    coo.push(r, idx(x, y + 1, z), -1.0);
                }
                if z > 0 {
                    coo.push(r, idx(x, y, z - 1), -1.0);
                }
                if z + 1 < nz {
                    coo.push(r, idx(x, y, z + 1), -1.0);
                }
            }
        }
    }
    let (spd_mat, _) = coo.compile_csc().unwrap();
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let sym = SymbolicCholesky::analyze(
        spd_mat.pattern(),
        CholeskyOptions::default(),
        exec,
        MemStack::new(&mut abuf),
    )
    .unwrap();
    assert!(
        sym.uses_supernodal(),
        "expected supernodal dispatch on 4x4x4 3D mesh (avg_w={:.2})",
        sym.avg_supernode_width()
    );

    let req = sym
        .factor_scratch_req::<f64>(exec)
        .or(sym.refactor_scratch_req::<f64>(exec))
        .or(sym.solve_scratch_req::<f64>(1, exec));
    let mut sbuf = MemBuffer::new(req);

    let mut chol =
        SparseCholesky::factor(spd_mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)).unwrap();
    let mut ldlt =
        SparseLdlt::factor(spd_mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)).unwrap();
    assert!(chol.uses_supernodal());
    assert!(ldlt.uses_supernodal());

    // 2. Overdetermined rectangular `30 x 10` matrix for warm `SparseQrWorkspace`.
    let (m_qr, n_qr) = (30usize, 10usize);
    let mut qr_coo = Coo::<f64, u32>::with_capacity(m_qr, n_qr, m_qr * 3);
    for r in 0..m_qr {
        let c0 = r % n_qr;
        let c1 = (r + 3) % n_qr;
        qr_coo.push(r, c0, 3.0 + (r as f64) * 0.1);
        qr_coo.push(r, c1, -0.75);
    }
    let (qr_mat, _) = qr_coo.compile_csc().unwrap();
    let qr_sym = SymbolicSparseQr::analyze(qr_mat.pattern()).unwrap();
    let mut qr_ws = SparseQrWorkspace::<f64>::new();
    qr_ws
        .factor_with_symbolic(qr_mat.as_view(), &qr_sym)
        .unwrap();

    let mut rhs = vec![1.0_f64; n];

    ALLOCATIONS.store(0, SeqCst);
    TRACK.store(true, SeqCst);
    for _ in 0..3 {
        chol = chol
            .refactor(spd_mat.as_view(), exec, MemStack::new(&mut sbuf))
            .unwrap();
        rhs.fill(1.0);
        chol.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            exec,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

        ldlt = ldlt
            .refactor(spd_mat.as_view(), exec, MemStack::new(&mut sbuf))
            .unwrap();
        rhs.fill(1.0);
        ldlt.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            exec,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

        let qr_fac = qr_ws
            .factor_with_symbolic(qr_mat.as_view(), &qr_sym)
            .unwrap();
        assert!(qr_fac.is_full_rank());
    }
    TRACK.store(false, SeqCst);

    assert_eq!(
        ALLOCATIONS.load(SeqCst),
        0,
        "supernodal SparseCholesky/SparseLdlt refactor+solve or warm SparseQrWorkspace allocated on heap"
    );
    assert!(rhs.iter().all(|v| v.is_finite()));
}
