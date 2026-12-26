//! Integration tests for GM08 Track B:
//! - Spectre APS-style dense-row/column Schur separation (`SchurBorderSolver`)
//! - Non-symmetric Petrov–Galerkin Algebraic Multigrid (`NonsymAmgPreconditioner`)
//! - Restricted Additive Schwarz overlapping domain decomposition (`RasPreconditioner`)
#![forbid(unsafe_code)]

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Accum, Arithmetic, Complex, Complex32, Complex64, ConjTrans, Executor, Float,
    IdentityPreconditioner, KernelScalar, Magnitude, MemBuffer, MemStack, Preconditioner,
    TransposeOp, VectorView, VectorViewMut, Zero,
};
use gemmstone_krylov::{Gmres, IterativeOptions};
use gemmstone_matrix::Mat;
use gemmstone_sparse::iterative::nonsym_amg::{
    NonsymAmgCycle, NonsymAmgOptions, NonsymAmgPreconditioner,
};
use gemmstone_sparse::iterative::ras::{RasOptions, RasPreconditioner};
use gemmstone_sparse::schur_border::{SchurBorderOptions, SchurBorderSolver, SymbolicSchurBorder};
use gemmstone_sparse::{
    CompressedMat, CompressedView, Coo, JacobiPreconditioner, LuOptions, NumericLuOptions,
    Ordering, SparseLu, SymbolicLu, spmv,
};

fn rel_residual<T: KernelScalar>(
    mat: CompressedView<'_, T, usize>,
    mode: ConjTrans,
    x: &[T],
    b: &[T],
) -> f64 {
    let mut r = b.to_vec();
    spmv(
        mat,
        mode,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -T::ONE,
    )
    .unwrap();

    let r_norm: f64 = r
        .iter()
        .map(|&v| {
            let a = Magnitude::abs(v).to_f64();
            a * a
        })
        .sum::<f64>()
        .sqrt();
    let b_norm: f64 = b
        .iter()
        .map(|&v| {
            let a = Magnitude::abs(v).to_f64();
            a * a
        })
        .sum::<f64>()
        .sqrt();

    if b_norm == 0.0 {
        r_norm
    } else {
        r_norm / b_norm
    }
}

fn rel_diff<T: KernelScalar>(a: &[T], b: &[T]) -> f64 {
    assert_eq!(a.len(), b.len());

    let diff_sq: f64 = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = Magnitude::abs(x - y).to_f64();
            d * d
        })
        .sum();
    let ref_sq: f64 = b
        .iter()
        .map(|&y| {
            let m = Magnitude::abs(y).to_f64();
            m * m
        })
        .sum();

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

fn scalar_from_ri<T: KernelScalar>(re: f64, im: f64) -> T {
    T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
}

/// Build a synthetic post-layout PDN / coupled-subcircuit hub graph:
/// `num_blocks` sparse local RC/transconductance subcircuits of size `block_size`, all tied to
/// `num_hubs` dense global `VDD`/`VSS`/`CLK`/`VBIAS` hub nodes placed at `hub_nodes`.
fn build_pdn_hub_matrix<T: KernelScalar>(
    num_blocks: usize,
    block_size: usize,
    num_hubs: usize,
    scale_shift: f64,
) -> (CompressedMat<T, usize>, Vec<usize>) {
    let n_interior = num_blocks * block_size;
    let n = n_interior + num_hubs;
    let hub_nodes: Vec<usize> = (n_interior..n).collect();
    let mut coo = Coo::<T, usize>::new(n, n);

    for blk in 0..num_blocks {
        let base = blk * block_size;
        let blk_phase = 0.03 * (blk as f64 + 1.0);

        for local in 0..block_size {
            let u = base + local;
            let diag_re = 6.5 + scale_shift + 0.12 * ((local % 7) as f64) + blk_phase;
            let diag_im = 0.45 + 0.02 * ((local % 5) as f64) + 0.1 * scale_shift;
            coo.push(u, u, scalar_from_ri(diag_re, diag_im));

            if local > 0 {
                coo.push(u, u - 1, scalar_from_ri(-1.25 - 0.05 * scale_shift, 0.18));
            }
            if local + 1 < block_size {
                coo.push(u, u + 1, scalar_from_ri(-0.85 - 0.04 * scale_shift, -0.11));
            }
            // Add sparse local bypass feedback branches inside each subcircuit.
            if local % 5 == 0 && local + 4 < block_size {
                coo.push(u, u + 4, scalar_from_ri(-0.22, 0.07));
                coo.push(u + 4, u, scalar_from_ri(-0.15, -0.05));
            }
        }
    }

    // Global hub rails coupled asymmetrically to every subcircuit node.
    for (h_idx, &hub) in hub_nodes.iter().enumerate() {
        let h_diag_re = 45.0 + 4.0 * (h_idx as f64) + 3.0 * scale_shift;
        let h_diag_im = 2.5 + 0.4 * (h_idx as f64);
        coo.push(hub, hub, scalar_from_ri(h_diag_re, h_diag_im));

        // Cross-couplings among hubs (e.g. decoupling capacitance between VDD/VSS rails).
        for (h2_idx, &hub2) in hub_nodes.iter().enumerate() {
            if h2_idx != h_idx {
                coo.push(
                    hub,
                    hub2,
                    scalar_from_ri(-0.6 - 0.05 * ((h_idx + h2_idx) as f64), 0.12),
                );
            }
        }

        // Dense global fanout/fanin into all subcircuits.
        for u in 0..n_interior {
            let sign = if (u + h_idx) % 2 == 0 { -1.0 } else { 1.0 };
            let g_to_hub = 0.045 * sign * (1.0 + 0.15 * scale_shift + 0.02 * (h_idx as f64));
            let g_from_hub = 0.032 * sign * (1.0 + 0.10 * scale_shift + 0.03 * ((u % 5) as f64));

            coo.push(u, hub, scalar_from_ri(g_to_hub, 0.015 * sign));
            coo.push(hub, u, scalar_from_ri(g_from_hub, -0.011 * sign));
        }
    }

    let (csc, _) = coo.compile_csc().unwrap();
    (csc, hub_nodes)
}

fn check_schur_border_scalar<T: KernelScalar>(solve_tol: f64, refactor_tol: f64) {
    let (mat, expected_hubs) = build_pdn_hub_matrix::<T>(24, 20, 6, 0.0);
    let n = mat.nrows();

    let symbolic =
        SymbolicSchurBorder::analyze(mat.pattern(), SchurBorderOptions::default()).unwrap();
    assert_eq!(symbolic.dim(), n);
    assert_eq!(symbolic.border_nodes(), expected_hubs.as_slice());
    assert_eq!(symbolic.detected_hub_nodes(), expected_hubs.as_slice());
    assert_eq!(symbolic.interior_dim(), n - expected_hubs.len());

    let mut solver = SchurBorderSolver::factor(mat.as_view(), &symbolic, Executor::Seq).unwrap();
    let stats = solver.stats();
    assert_eq!(stats.detected_hub_nodes, expected_hubs);
    assert_eq!(stats.border_dim, expected_hubs.len());
    assert_eq!(
        stats.schur_dense_entries,
        expected_hubs.len() * expected_hubs.len()
    );
    assert_eq!(
        stats.total_factor_entries,
        stats.interior_factor_nnz + stats.schur_dense_entries
    );

    let b: Vec<T> = (0..n)
        .map(|i| {
            let re = (((i * 19 + 7) % 29) as f64 - 14.0) * 0.25;
            let im = (((i * 13 + 3) % 23) as f64 - 11.0) * 0.2;
            scalar_from_ri(re, im)
        })
        .collect();

    // Single-RHS solves: NoTrans, Trans, ConjTrans.
    let x_no = solver.solve(&b).unwrap();
    let x_tr = solver.solve_trans(&b).unwrap();
    let x_ct = solver.solve_conj_trans(&b).unwrap();

    assert!(
        rel_residual(mat.as_view(), ConjTrans::NoTrans, &x_no, &b) < solve_tol,
        "NoTrans residual too large"
    );
    assert!(
        rel_residual(mat.as_view(), ConjTrans::Trans, &x_tr, &b) < solve_tol,
        "Trans residual too large"
    );
    assert!(
        rel_residual(mat.as_view(), ConjTrans::ConjTrans, &x_ct, &b) < solve_tol,
        "ConjTrans residual too large"
    );

    // Multi-RHS in-place solves across all 3 modes.
    let nrhs = 3usize;
    let mut rhs_mat = Mat::<T>::zeros(n, nrhs);
    for col in 0..nrhs {
        for row in 0..n {
            let re = (((row * 17 + col * 31 + 5) % 37) as f64 - 18.0) * 0.15;
            let im = (((row * 11 + col * 23 + 2) % 31) as f64 - 15.0) * 0.12;
            rhs_mat[(row, col)] = scalar_from_ri(re, im);
        }
    }

    let mut scratch = MemBuffer::new(solver.solve_scratch_req(nrhs, Executor::Seq));
    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x_mat = rhs_mat.clone();
        solver
            .solve_in_place(x_mat.view_mut(), mode, Executor::Seq, &mut scratch)
            .unwrap();

        for col in 0..nrhs {
            let x_col: Vec<T> = (0..n).map(|r| x_mat[(r, col)]).collect();
            let b_col: Vec<T> = (0..n).map(|r| rhs_mat[(r, col)]).collect();
            let err = rel_residual(mat.as_view(), mode, &x_col, &b_col);
            assert!(
                err < solve_tol,
                "multi-RHS {mode:?} col {col} residual {err:.3e} >= {solve_tol:.3e}"
            );
        }
    }

    // Refactor with all values changed while keeping the sparsity pattern identical.
    let (mat_updated, _) = build_pdn_hub_matrix::<T>(24, 20, 6, 1.75);
    let _status = solver
        .refactor(mat_updated.as_view(), Executor::Seq)
        .unwrap();
    let fresh = SchurBorderSolver::factor(mat_updated.as_view(), &symbolic, Executor::Seq).unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x_ref = b.clone();
        let mut x_fresh = b.clone();

        solver
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_ref),
                mode,
                Executor::Seq,
                &mut scratch,
            )
            .unwrap();
        fresh
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_fresh),
                mode,
                Executor::Seq,
                &mut scratch,
            )
            .unwrap();

        let diff = rel_diff(&x_ref, &x_fresh);
        assert!(
            diff < refactor_tol,
            "refactor vs fresh mismatch for {mode:?}: {diff:.3e} >= {refactor_tol:.3e}"
        );
        let err = rel_residual(mat_updated.as_view(), mode, &x_ref, &b);
        assert!(
            err < solve_tol,
            "refactored residual for {mode:?}: {err:.3e} >= {solve_tol:.3e}"
        );
    }
}

#[test]
fn schur_border_fill_in_reduction_and_hub_detection() {
    let (mat, expected_hubs) = build_pdn_hub_matrix::<f64>(32, 20, 8, 0.0);
    let n = mat.nrows();
    assert_eq!(n, 648);

    let symbolic =
        SymbolicSchurBorder::analyze(mat.pattern(), SchurBorderOptions::default()).unwrap();
    assert_eq!(symbolic.detected_hub_nodes(), expected_hubs.as_slice());
    assert_eq!(symbolic.border_nodes(), expected_hubs.as_slice());

    let solver = SchurBorderSolver::factor(mat.as_view(), &symbolic, Executor::Seq).unwrap();
    let stats = solver.stats();

    let mut buf = MemBuffer::new(gemmstone_core::StackReq::EMPTY);
    for ordering in [Ordering::Amd, Ordering::Colamd] {
        let opts = LuOptions::new(ordering, true);
        let plain_sym =
            SymbolicLu::analyze(mat.pattern(), opts.symbolic, Executor::Seq, &mut buf).unwrap();
        let plain_lu = SparseLu::factor(
            mat.as_view(),
            &plain_sym,
            NumericLuOptions::default(),
            Executor::Seq,
            &mut buf,
        )
        .unwrap();

        let plain_factor_nnz = plain_lu.l_nnz() + plain_lu.u_nnz() + plain_lu.off_diag_nnz();
        let ratio = plain_factor_nnz as f64 / stats.total_factor_entries as f64;
        assert!(
            ratio >= 3.0,
            "expected >= 3x fill-in reduction vs plain SparseLu({ordering:?}): plain={plain_factor_nnz}, schur={} (ratio={ratio:.2}x)",
            stats.total_factor_entries
        );
    }
}

#[test]
fn schur_border_accuracy_and_refactor_all_scalars() {
    check_schur_border_scalar::<f32>(2e-5, 2e-5);
    check_schur_border_scalar::<f64>(1e-12, 1e-13);
    check_schur_border_scalar::<Complex32>(2e-5, 2e-5);
    check_schur_border_scalar::<Complex64>(1e-12, 1e-13);
}

#[test]
fn schur_border_edge_cases_and_preconditioner() {
    // 1. Empty 0x0 matrix.
    let empty_coo = Coo::<f64, usize>::new(0, 0);
    let (empty_mat, _) = empty_coo.compile_csc().unwrap();
    let empty_sym =
        SymbolicSchurBorder::analyze(empty_mat.pattern(), SchurBorderOptions::default()).unwrap();
    assert_eq!(empty_sym.dim(), 0);
    assert_eq!(empty_sym.interior_dim(), 0);
    assert_eq!(empty_sym.border_dim(), 0);

    let mut empty_solver =
        SchurBorderSolver::factor(empty_mat.as_view(), &empty_sym, Executor::Seq).unwrap();
    assert_eq!(empty_solver.solve(&[]).unwrap(), Vec::<f64>::new());
    empty_solver
        .refactor(empty_mat.as_view(), Executor::Seq)
        .unwrap();

    // 2. Build a small non-symmetric 12x12 tridiagonal+corner matrix.
    let n = 12usize;
    let build_small = |shift: f64| {
        let mut coo = Coo::<Complex64, usize>::new(n, n);
        for i in 0..n {
            coo.push(
                i,
                i,
                Complex::new(5.0 + shift + 0.1 * i as f64, 0.7 + 0.05 * i as f64),
            );
            if i > 0 {
                coo.push(i, i - 1, Complex::new(-1.3, 0.2));
            }
            if i + 1 < n {
                coo.push(i, i + 1, Complex::new(-0.8, -0.15));
            }
        }
        coo.push(0, n - 1, Complex::new(0.4, -0.3));
        coo.push(n - 1, 0, Complex::new(-0.35, 0.25));
        coo.compile_csc().unwrap().0
    };
    let small_mat = build_small(0.0);
    let small_mat2 = build_small(1.2);
    let rhs: Vec<Complex64> = (0..n)
        .map(|i| Complex::new(1.0 + 0.3 * i as f64, -0.5 + 0.2 * i as f64))
        .collect();

    // Case A: border_dim == 0 (pass-through to SparseLu).
    let sym_no_border =
        SymbolicSchurBorder::analyze(small_mat.pattern(), SchurBorderOptions::default()).unwrap();
    assert_eq!(sym_no_border.border_dim(), 0);
    let mut solver_no_border =
        SchurBorderSolver::factor(small_mat.as_view(), &sym_no_border, Executor::Seq).unwrap();
    let x_nb = solver_no_border.solve_conj_trans(&rhs).unwrap();
    assert!(rel_residual(small_mat.as_view(), ConjTrans::ConjTrans, &x_nb, &rhs) < 1e-13);
    solver_no_border
        .refactor(small_mat2.as_view(), Executor::Seq)
        .unwrap();
    let x_nb2 = solver_no_border.solve(&rhs).unwrap();
    assert!(rel_residual(small_mat2.as_view(), ConjTrans::NoTrans, &x_nb2, &rhs) < 1e-13);

    // Case B: interior_dim == 0 (pure dense border LU).
    let opts_all_border = SchurBorderOptions::default()
        .with_explicit_border_nodes((0..n).collect())
        .with_max_border_fraction(1.0);
    let sym_all_border =
        SymbolicSchurBorder::analyze(small_mat.pattern(), opts_all_border).unwrap();
    assert_eq!(sym_all_border.interior_dim(), 0);
    assert_eq!(sym_all_border.border_dim(), n);

    let mut solver_all_border =
        SchurBorderSolver::factor(small_mat.as_view(), &sym_all_border, Executor::Seq).unwrap();
    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x = rhs.clone();
        let mut buf = MemBuffer::new(solver_all_border.solve_scratch_req(1, Executor::Seq));
        solver_all_border
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                mode,
                Executor::Seq,
                &mut buf,
            )
            .unwrap();
        assert!(rel_residual(small_mat.as_view(), mode, &x, &rhs) < 1e-13);
    }
    solver_all_border
        .refactor(small_mat2.as_view(), Executor::Seq)
        .unwrap();
    let x_ab2 = solver_all_border.solve_trans(&rhs).unwrap();
    assert!(rel_residual(small_mat2.as_view(), ConjTrans::Trans, &x_ab2, &rhs) < 1e-13);

    // Case C: explicit border nodes + CSR input + Preconditioner<T> inside GMRES (1 iteration!).
    let csr_mat = small_mat.to_csr().unwrap();
    let opts_explicit = SchurBorderOptions::default().with_explicit_border_nodes(vec![0, n - 1]);
    let sym_csr = SymbolicSchurBorder::analyze(csr_mat.pattern(), opts_explicit).unwrap();
    assert_eq!(sym_csr.border_nodes(), &[0, n - 1]);
    let solver_csr = SchurBorderSolver::factor(csr_mat.as_view(), &sym_csr, Executor::Seq).unwrap();

    let gmres_opts = IterativeOptions {
        max_iterations: 10,
        rtol: 1e-12,
        atol: 0.0,
        restart: 10,
        ..IterativeOptions::default()
    };
    let mut kbuf = MemBuffer::new(Gmres::scratch_req(
        &csr_mat,
        &solver_csr,
        gmres_opts.restart,
        Executor::Seq,
    ));
    let mut x_gmres = vec![Complex64::ZERO; n];
    let outcome = Gmres::solve_in_place(
        &csr_mat,
        &solver_csr,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_gmres),
        gmres_opts,
        Executor::Seq,
        MemStack::new(&mut kbuf),
    )
    .unwrap();
    assert!(outcome.is_converged());
    assert_eq!(outcome.iterations(), 1);
}

/// Build a 2D convection-diffusion matrix `-eps * Delta u + b . grad u = f` on a `side x side`
/// interior grid using upwind finite differences (strongly non-symmetric when `|b| * h >> eps`).
fn build_convection_diffusion_2d<T: KernelScalar>(
    side: usize,
    eps: f64,
    bx: f64,
    by: f64,
    complex_shift_im: f64,
) -> CompressedMat<T, usize> {
    let n = side * side;
    let h = 1.0 / ((side + 1) as f64);
    let diff = eps / (h * h);
    let adv_x = bx / h;
    let adv_y = by / h;

    let mut coo = Coo::<T, usize>::new(n, n);

    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            let diag = 4.0 * diff + adv_x.abs() + adv_y.abs();
            coo.push(u, u, scalar_from_ri(diag, complex_shift_im));

            let west = -diff - adv_x.max(0.0);
            let east = -diff - (-adv_x).max(0.0);
            let south = -diff - adv_y.max(0.0);
            let north = -diff - (-adv_y).max(0.0);

            if c > 0 {
                coo.push(u, u - 1, scalar_from_ri(west, 0.02 * complex_shift_im));
            }
            if c + 1 < side {
                coo.push(u, u + 1, scalar_from_ri(east, -0.015 * complex_shift_im));
            }
            if r > 0 {
                coo.push(u, u - side, scalar_from_ri(south, -0.01 * complex_shift_im));
            }
            if r + 1 < side {
                coo.push(u, u + side, scalar_from_ri(north, 0.01 * complex_shift_im));
            }
        }
    }

    coo.compile_csc().unwrap().0
}

fn solve_gmres<T, P>(
    mat: &CompressedMat<T, usize>,
    precond: &P,
    rhs: &[T],
    rtol: T::Real,
    max_iters: usize,
    restart: usize,
    exec: Executor<'_>,
) -> (Vec<T>, usize)
where
    T: KernelScalar,
    P: Preconditioner<T>,
{
    let opts = IterativeOptions {
        max_iterations: max_iters,
        rtol,
        atol: T::Real::ZERO,
        restart,
        ..IterativeOptions::default()
    };
    let mut buf = MemBuffer::new(Gmres::scratch_req(mat, precond, restart, exec));
    let mut x = vec![T::ZERO; mat.nrows()];

    let outcome = Gmres::solve_in_place(
        mat,
        precond,
        VectorView::from_slice(rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        exec,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(
        outcome.is_converged(),
        "GMRES failed to converge: {outcome:?}"
    );

    (x, outcome.iterations())
}

#[test]
fn nonsym_amg_convection_diffusion_and_wcycle() {
    let side = 24usize;
    let n = side * side;
    assert_eq!(n, 576);

    // Strong advection: Peclet number Pe_h = |b| * h / eps ~ 4.0.
    let mat = build_convection_diffusion_2d::<f64>(side, 0.01, 1.0, 0.65, 0.0);
    let rhs: Vec<f64> = (0..n)
        .map(|i| {
            let x = ((i % side) + 1) as f64 / ((side + 1) as f64);
            let y = ((i / side) + 1) as f64 / ((side + 1) as f64);
            (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).sin()
                + 0.1 * (i % 7) as f64
        })
        .collect();

    let id = IdentityPreconditioner::new(n);
    let (_, iters_unpre) = solve_gmres(&mat, &id, &rhs, 1e-10, 400, 40, Executor::Seq);

    let amg_v = NonsymAmgPreconditioner::setup(mat.as_view(), NonsymAmgOptions::default()).unwrap();
    assert!(amg_v.num_levels() >= 2, "expected multi-level hierarchy");
    let dims = amg_v.level_dims();
    assert_eq!(dims[0], n);
    assert!(dims.windows(2).all(|w| w[0] > w[1]));
    assert!(amg_v.operator_complexity() >= 1.0 && amg_v.operator_complexity() < 5.0);

    let (x_v, iters_v) = solve_gmres(&mat, &amg_v, &rhs, 1e-10, 100, 30, Executor::Seq);
    assert!(
        iters_v < 25,
        "NonsymAmg V-cycle took {iters_v} iterations (expected < 25; unpreconditioned = {iters_unpre})"
    );
    assert!(
        iters_v * 2 < iters_unpre,
        "expected strong speedup over unpreconditioned GMRES: amg={iters_v}, unpre={iters_unpre}"
    );
    assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x_v, &rhs) < 1e-9);

    let amg_w = NonsymAmgPreconditioner::setup(
        mat.as_view(),
        NonsymAmgOptions::default().with_cycle(NonsymAmgCycle::WCycle),
    )
    .unwrap();
    let (x_w, iters_w) = solve_gmres(&mat, &amg_w, &rhs, 1e-10, 100, 30, Executor::Seq);
    assert!(
        iters_w < 25,
        "NonsymAmg W-cycle took {iters_w} iterations (expected < 25)"
    );
    assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x_w, &rhs) < 1e-9);

    // Also verify GMRES solving A^T x = b with NonsymAmg dual V-cycle.
    let op_t = TransposeOp::trans(&mat);
    let pre_t = TransPrecond {
        inner: &amg_v,
        mode: ConjTrans::Trans,
        _marker: core::marker::PhantomData,
    };
    let gmres_opts = IterativeOptions {
        max_iterations: 100,
        rtol: 1e-10,
        atol: 0.0,
        restart: 30,
        ..IterativeOptions::default()
    };
    let mut kbuf = MemBuffer::new(Gmres::scratch_req(&op_t, &pre_t, 30, Executor::Seq));
    let mut x_t = vec![0.0; n];
    let out_t = Gmres::solve_in_place(
        &op_t,
        &pre_t,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_t),
        gmres_opts,
        Executor::Seq,
        MemStack::new(&mut kbuf),
    )
    .unwrap();
    assert!(out_t.is_converged() && out_t.iterations() < 25);
    assert!(rel_residual(mat.as_view(), ConjTrans::Trans, &x_t, &rhs) < 1e-9);
}

#[test]
fn nonsym_amg_complex_non_hermitian_and_dual_parity() {
    let side = 24usize;
    let n = side * side;

    // Complex non-Hermitian shifted convection-Helmholtz / active circuit grid.
    let mat = build_convection_diffusion_2d::<Complex64>(side, 0.02, 0.9, -0.5, 3.5);
    let rhs: Vec<Complex64> = (0..n)
        .map(|i| {
            Complex::new(
                (((i * 11 + 3) % 23) as f64 - 11.0) * 0.2,
                (((i * 17 + 5) % 19) as f64 - 9.0) * 0.15,
            )
        })
        .collect();

    let id = IdentityPreconditioner::new(n);
    let (_, iters_unpre) = solve_gmres(&mat, &id, &rhs, 1e-10, 400, 40, Executor::Seq);

    let amg = NonsymAmgPreconditioner::setup(mat.as_view(), NonsymAmgOptions::default()).unwrap();
    assert!(amg.num_levels() >= 2);

    let (x_c, iters_c) = solve_gmres(&mat, &amg, &rhs, 1e-10, 100, 30, Executor::Seq);
    assert!(
        iters_c < 25,
        "Complex NonsymAmg took {iters_c} iterations (expected < 25; unpre={iters_unpre})"
    );
    assert!(iters_c < iters_unpre);
    assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x_c, &rhs) < 1e-9);

    // Verify exact bilinear transpose <B u, v> = <u, B^T v> and Hermitian adjoint
    // <B u, v>_H = <u, B^H v>_H parity for BOTH V-cycle and W-cycle.
    let u: Vec<Complex64> = (0..n)
        .map(|i| {
            Complex::new(
                ((i * 7 + 1) % 13) as f64 * 0.1 - 0.6,
                ((i * 5) % 11) as f64 * 0.1 - 0.5,
            )
        })
        .collect();
    let v: Vec<Complex64> = (0..n)
        .map(|i| {
            Complex::new(
                ((i * 13 + 2) % 17) as f64 * 0.1 - 0.8,
                ((i * 3 + 4) % 19) as f64 * 0.1 - 0.9,
            )
        })
        .collect();

    for cycle in [NonsymAmgCycle::VCycle, NonsymAmgCycle::WCycle] {
        let pre = NonsymAmgPreconditioner::setup(
            mat.as_view(),
            NonsymAmgOptions::default().with_cycle(cycle),
        )
        .unwrap();
        let mut buf = MemBuffer::new(pre.scratch_req(Executor::Seq));
        let mut bu = vec![Complex64::ZERO; n];
        let mut btv = vec![Complex64::ZERO; n];
        let mut bhv = vec![Complex64::ZERO; n];

        pre.apply_trans(
            ConjTrans::NoTrans,
            VectorView::from_slice(&u),
            VectorViewMut::from_slice(&mut bu),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        pre.apply_trans(
            ConjTrans::Trans,
            VectorView::from_slice(&v),
            VectorViewMut::from_slice(&mut btv),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        pre.apply_trans(
            ConjTrans::ConjTrans,
            VectorView::from_slice(&v),
            VectorViewMut::from_slice(&mut bhv),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        let mut lhs_t = Complex64::ZERO;
        let mut rhs_t = Complex64::ZERO;
        let mut lhs_h = Complex64::ZERO;
        let mut rhs_h = Complex64::ZERO;

        for i in 0..n {
            lhs_t = Arithmetic::mul_add(bu[i], v[i], lhs_t);
            rhs_t = Arithmetic::mul_add(u[i], btv[i], rhs_t);
            lhs_h = Arithmetic::mul_add(bu[i].conj(), v[i], lhs_h);
            rhs_h = Arithmetic::mul_add(u[i].conj(), bhv[i], rhs_h);
        }

        let err_t = Magnitude::abs(lhs_t - rhs_t) / Magnitude::abs(lhs_t).max(1.0);
        let err_h = Magnitude::abs(lhs_h - rhs_h) / Magnitude::abs(lhs_h).max(1.0);
        assert!(
            err_t < 1e-12,
            "Trans dual parity error for {cycle:?}: {err_t:.3e}"
        );
        assert!(
            err_h < 1e-12,
            "ConjTrans dual parity error for {cycle:?}: {err_h:.3e}"
        );
    }

    // Also smoke-test f32 and Complex32 setups + zero-diagonal MNA row fallback.
    let mat_f32 = build_convection_diffusion_2d::<f32>(12, 0.02, 1.0, 0.5, 0.0);
    let amg_f32 =
        NonsymAmgPreconditioner::setup(mat_f32.as_view(), NonsymAmgOptions::default()).unwrap();
    let rhs_f32: Vec<f32> = (0..144).map(|i| (i % 9) as f32 * 0.25 + 0.1).collect();
    let (_, iters_f32) = solve_gmres(&mat_f32, &amg_f32, &rhs_f32, 1e-5, 60, 20, Executor::Seq);
    assert!(iters_f32 < 25);

    let mat_c32 = build_convection_diffusion_2d::<Complex32>(12, 0.02, 0.8, 0.4, 2.0);
    let amg_c32 =
        NonsymAmgPreconditioner::setup(mat_c32.as_view(), NonsymAmgOptions::default()).unwrap();
    let rhs_c32: Vec<Complex32> = (0..144)
        .map(|i| Complex::new((i % 7) as f32 * 0.2, -0.3))
        .collect();
    let (_, iters_c32) = solve_gmres(&mat_c32, &amg_c32, &rhs_c32, 1e-5, 60, 20, Executor::Seq);
    assert!(iters_c32 < 25);

    // Zero-diagonal saddle-point / MNA branch row fallback.
    let mut coo_zero_diag = Coo::<f64, usize>::new(8, 8);
    for i in 0..6 {
        coo_zero_diag.push(i, i, 4.0);
        if i + 1 < 6 {
            coo_zero_diag.push(i, i + 1, -1.0);
            coo_zero_diag.push(i + 1, i, -1.2);
        }
    }
    // Branch rows 6 and 7 have zero diagonal entries (voltage sources).
    coo_zero_diag.push(0, 6, 1.0);
    coo_zero_diag.push(6, 0, 1.0);
    coo_zero_diag.push(5, 7, 1.0);
    coo_zero_diag.push(7, 5, 1.0);
    let (mna_mat, _) = coo_zero_diag.compile_csc().unwrap();
    let mna_amg = NonsymAmgPreconditioner::setup(
        mna_mat.as_view(),
        NonsymAmgOptions::default().with_coarse_threshold(4),
    )
    .unwrap();
    let mut z = vec![0.0; 8];
    let r = vec![1.0; 8];
    let mut sbuf = MemBuffer::new(mna_amg.scratch_req(Executor::Seq));
    mna_amg
        .apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
    assert!(z.iter().all(|v| v.is_finite()));
}

/// Wrapper adapting `Preconditioner::apply_trans(mode)` as a `Preconditioner::apply` for GMRES
/// tests on `TransposeOp(A)`.
struct TransPrecond<'a, T, P> {
    inner: &'a P,
    mode: ConjTrans,
    _marker: core::marker::PhantomData<fn() -> T>,
}

impl<T: KernelScalar, P: Preconditioner<T>> Preconditioner<T> for TransPrecond<'_, T, P> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> gemmstone_core::StackReq {
        self.inner.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        self.inner.apply_trans(self.mode, r, z, exec, stack)
    }
}

#[test]
fn ras_convection_diffusion_overlap_comparison_and_parallel() {
    let side = 24usize;
    let n = side * side;
    assert_eq!(n, 576);

    let mat = build_convection_diffusion_2d::<f64>(side, 0.015, 1.0, 0.6, 0.0);
    let rhs: Vec<f64> = (0..n)
        .map(|i| (((i * 23 + 7) % 31) as f64 - 15.0) * 0.2)
        .collect();

    let id = IdentityPreconditioner::new(n);
    let jacobi = JacobiPreconditioner::from_compressed(mat.as_view()).unwrap();
    let (_, iters_unpre) = solve_gmres(&mat, &id, &rhs, 1e-10, 400, 40, Executor::Seq);
    let (_, iters_jacobi) = solve_gmres(&mat, &jacobi, &rhs, 1e-10, 400, 40, Executor::Seq);

    let ras0 = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(9).with_overlap(0),
        Executor::Seq,
    )
    .unwrap();
    let ras1 = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(9).with_overlap(1),
        Executor::Seq,
    )
    .unwrap();
    let ras2 = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(9).with_overlap(2),
        Executor::Seq,
    )
    .unwrap();

    assert_eq!(ras1.num_subdomains(), 9);
    assert!(ras1.avg_subdomain_size() > ras0.avg_subdomain_size());
    assert!(ras2.avg_subdomain_size() > ras1.avg_subdomain_size());
    assert!(ras2.max_subdomain_size() >= ras1.max_subdomain_size());

    let (x0, iters_ras0) = solve_gmres(&mat, &ras0, &rhs, 1e-10, 200, 30, Executor::Seq);
    let (x1, iters_ras1) = solve_gmres(&mat, &ras1, &rhs, 1e-10, 200, 30, Executor::Seq);
    let (x2, iters_ras2) = solve_gmres(&mat, &ras2, &rhs, 1e-10, 200, 30, Executor::Seq);

    assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x0, &rhs) < 1e-9);
    assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x1, &rhs) < 1e-9);
    assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x2, &rhs) < 1e-9);

    assert!(
        iters_ras1 * 2 < iters_unpre && iters_ras1 * 2 < iters_jacobi,
        "RAS(overlap=1) should strongly beat unpre/Jacobi: ras1={iters_ras1}, jacobi={iters_jacobi}, unpre={iters_unpre}"
    );
    assert!(
        iters_ras1 < iters_ras0,
        "RAS overlap=1 ({iters_ras1}) should converge faster than overlap=0 ({iters_ras0})"
    );
    assert!(
        iters_ras2 <= iters_ras1,
        "RAS overlap=2 ({iters_ras2}) should match or beat overlap=1 ({iters_ras1})"
    );

    // Verify multi-lane parallel setup + apply matches sequential output to machine precision.
    let pool = ThreadPool::new(4);
    let exec_par = pool.executor();
    let ras1_par = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(9).with_overlap(1),
        exec_par,
    )
    .unwrap();

    let mut z_seq = vec![0.0; n];
    let mut z_par = vec![0.0; n];
    let mut buf_seq = MemBuffer::new(ras1.scratch_req(Executor::Seq));
    let mut buf_par = MemBuffer::new(ras1_par.scratch_req(exec_par));

    ras1.apply(
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut z_seq),
        Executor::Seq,
        MemStack::new(&mut buf_seq),
    )
    .unwrap();
    ras1_par
        .apply(
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut z_par),
            exec_par,
            MemStack::new(&mut buf_par),
        )
        .unwrap();

    assert!(
        rel_diff(&z_par, &z_seq) < 1e-13,
        "parallel RAS apply diverged from sequential: {:.3e}",
        rel_diff(&z_par, &z_seq)
    );
}

#[test]
fn ras_complex_and_circuit_modes() {
    let side = 20usize;
    let n = side * side;
    let mat = build_convection_diffusion_2d::<Complex64>(side, 0.02, 0.9, -0.55, 2.8);
    let rhs: Vec<Complex64> = (0..n)
        .map(|i| {
            Complex::new(
                (((i * 17 + 3) % 29) as f64 - 14.0) * 0.2,
                (((i * 13 + 5) % 23) as f64 - 11.0) * 0.15,
            )
        })
        .collect();

    // 1. Single subdomain RAS must act as an exact direct solver in all 3 modes.
    let ras_exact = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(1).with_overlap(0),
        Executor::Seq,
    )
    .unwrap();
    let mut buf = MemBuffer::new(ras_exact.scratch_req(Executor::Seq));

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut z = vec![Complex64::ZERO; n];
        ras_exact
            .apply_trans(
                mode,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
        let err = rel_residual(mat.as_view(), mode, &z, &rhs);
        assert!(
            err < 1e-12,
            "1-subdomain RAS exact {mode:?} error {err:.3e}"
        );
    }

    // 2. Multi-subdomain complex RAS solves NoTrans, Trans, and ConjTrans systems rapidly via GMRES.
    let ras = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(8).with_overlap(2),
        Executor::Seq,
    )
    .unwrap();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let pre = TransPrecond {
            inner: &ras,
            mode,
            _marker: core::marker::PhantomData,
        };
        let opts = IterativeOptions {
            max_iterations: 100,
            rtol: 1e-10,
            atol: 0.0,
            restart: 30,
            ..IterativeOptions::default()
        };
        let mut x = vec![Complex64::ZERO; n];

        let outcome = match mode {
            ConjTrans::NoTrans => {
                let mut kbuf =
                    MemBuffer::new(Gmres::scratch_req(&mat, &pre, opts.restart, Executor::Seq));
                Gmres::solve_in_place(
                    &mat,
                    &pre,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut x),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut kbuf),
                )
                .unwrap()
            }
            ConjTrans::Trans => {
                let op = TransposeOp::trans(&mat);
                let mut kbuf =
                    MemBuffer::new(Gmres::scratch_req(&op, &pre, opts.restart, Executor::Seq));
                Gmres::solve_in_place(
                    &op,
                    &pre,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut x),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut kbuf),
                )
                .unwrap()
            }
            ConjTrans::ConjTrans => {
                let op = TransposeOp::adjoint(&mat);
                let mut kbuf =
                    MemBuffer::new(Gmres::scratch_req(&op, &pre, opts.restart, Executor::Seq));
                Gmres::solve_in_place(
                    &op,
                    &pre,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut x),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut kbuf),
                )
                .unwrap()
            }
        };
        assert!(
            outcome.is_converged(),
            "Complex RAS GMRES {mode:?} failed to converge: {outcome:?}"
        );
        assert!(
            outcome.iterations() < 25,
            "Complex RAS GMRES {mode:?} took {} iterations (expected < 25)",
            outcome.iterations()
        );
        assert!(rel_residual(mat.as_view(), mode, &x, &rhs) < 1e-9);
    }

    // 3. Non-symmetric coupled circuit matrix with RAS (f64 and f32).
    let (ckt_f64, _) = build_pdn_hub_matrix::<f64>(12, 20, 4, 0.0);
    let nc = ckt_f64.nrows();
    let rhs_ckt: Vec<f64> = (0..nc).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect();
    let ras_ckt = RasPreconditioner::setup(
        ckt_f64.as_view(),
        RasOptions::default().with_num_subdomains(6).with_overlap(1),
        Executor::Seq,
    )
    .unwrap();
    let (x_ckt, iters_ckt) =
        solve_gmres(&ckt_f64, &ras_ckt, &rhs_ckt, 1e-10, 100, 30, Executor::Seq);
    assert!(iters_ckt < 20, "Circuit RAS took {iters_ckt} iterations");
    assert!(rel_residual(ckt_f64.as_view(), ConjTrans::NoTrans, &x_ckt, &rhs_ckt) < 1e-9);

    let (ckt_f32, _) = build_pdn_hub_matrix::<f32>(8, 16, 2, 0.0);
    let nc32 = ckt_f32.nrows();
    let rhs_ckt32: Vec<f32> = (0..nc32).map(|i| ((i * 5 + 1) % 13) as f32 - 6.0).collect();
    let ras_ckt32 = RasPreconditioner::setup(
        ckt_f32.as_view(),
        RasOptions::default().with_num_subdomains(4).with_overlap(1),
        Executor::Seq,
    )
    .unwrap();
    let (_, iters_ckt32) = solve_gmres(
        &ckt_f32,
        &ras_ckt32,
        &rhs_ckt32,
        1e-5,
        100,
        30,
        Executor::Seq,
    );
    assert!(
        iters_ckt32 < 20,
        "Circuit f32 RAS took {iters_ckt32} iterations"
    );
}

#[test]
fn error_handling_empty_inputs_and_strided_views() {
    // 1. Empty 0x0 inputs for NonsymAmg and RAS.
    let empty = Coo::<f64, usize>::new(0, 0).compile_csc().unwrap().0;
    let amg0 =
        NonsymAmgPreconditioner::setup(empty.as_view(), NonsymAmgOptions::default()).unwrap();
    assert_eq!(amg0.dim(), 0);
    assert_eq!(amg0.num_levels(), 1);
    assert_eq!(amg0.operator_complexity(), 1.0);

    let ras0 =
        RasPreconditioner::setup(empty.as_view(), RasOptions::default(), Executor::Seq).unwrap();
    assert_eq!(ras0.dim(), 0);
    assert_eq!(ras0.num_subdomains(), 0);
    assert_eq!(ras0.avg_subdomain_size(), 0.0);
    assert_eq!(ras0.max_subdomain_size(), 0);

    // 2. Non-square matrix rejection across all three APIs.
    let rect = Coo::<f64, usize>::new(3, 4).compile_csc().unwrap().0;
    assert_eq!(
        SymbolicSchurBorder::analyze(rect.pattern(), SchurBorderOptions::default()).unwrap_err(),
        gemmstone_core::SolveError::NonSquare
    );
    assert_eq!(
        NonsymAmgPreconditioner::setup(rect.as_view(), NonsymAmgOptions::default()).unwrap_err(),
        gemmstone_core::SolveError::NonSquare
    );
    assert_eq!(
        RasPreconditioner::setup(rect.as_view(), RasOptions::default(), Executor::Seq).unwrap_err(),
        gemmstone_core::SolveError::NonSquare
    );

    // 3. Invalid option rejection.
    assert!(matches!(
        SchurBorderOptions::default()
            .with_max_border_fraction(1.5)
            .validate(),
        Err(gemmstone_core::SolveError::InvalidOption { .. })
    ));
    assert!(matches!(
        NonsymAmgOptions::default()
            .with_strength_threshold(2.0)
            .validate(),
        Err(gemmstone_core::SolveError::InvalidOption { .. })
    ));
    assert!(matches!(
        RasOptions::default().with_num_subdomains(0).validate(),
        Err(gemmstone_core::SolveError::InvalidOption { .. })
    ));

    // 4. Strided vector views with exact-sized MemStack on NonsymAmg and RAS, plus SchurBorder solve_mat.
    let mat = build_convection_diffusion_2d::<f64>(8, 0.05, 0.5, 0.3, 0.0);
    let n = mat.nrows();
    let amg = NonsymAmgPreconditioner::setup(
        mat.as_view(),
        NonsymAmgOptions::default().with_coarse_threshold(12),
    )
    .unwrap();
    let ras = RasPreconditioner::setup(
        mat.as_view(),
        RasOptions::default().with_num_subdomains(4).with_overlap(1),
        Executor::Seq,
    )
    .unwrap();

    // Build a 2-row matrix and borrow row 0 (stride = 2 > 1) as a non-contiguous VectorView.
    let mut r_mat = Mat::<f64>::zeros(2, n);
    let mut z_mat_amg = Mat::<f64>::zeros(2, n);
    let mut z_mat_ras = Mat::<f64>::zeros(2, n);
    for j in 0..n {
        r_mat[(0, j)] = (j as f64 + 1.0) * 0.1;
    }

    let r_strided = r_mat.view().row(0).unwrap();
    let mut buf_amg = MemBuffer::new(amg.scratch_req(Executor::Seq));
    amg.apply(
        r_strided,
        z_mat_amg.view_mut().into_row(0).unwrap(),
        Executor::Seq,
        MemStack::new(&mut buf_amg),
    )
    .unwrap();

    let mut buf_ras = MemBuffer::new(ras.scratch_req(Executor::Seq));
    ras.apply(
        r_strided,
        z_mat_ras.view_mut().into_row(0).unwrap(),
        Executor::Seq,
        MemStack::new(&mut buf_ras),
    )
    .unwrap();

    // Verify strided results match contiguous apply exactly.
    let r_contig: Vec<f64> = (0..n).map(|j| r_mat[(0, j)]).collect();
    let mut z_amg_contig = vec![0.0; n];
    let mut z_ras_contig = vec![0.0; n];
    amg.apply(
        VectorView::from_slice(&r_contig),
        VectorViewMut::from_slice(&mut z_amg_contig),
        Executor::Seq,
        MemStack::new(&mut buf_amg),
    )
    .unwrap();
    ras.apply(
        VectorView::from_slice(&r_contig),
        VectorViewMut::from_slice(&mut z_ras_contig),
        Executor::Seq,
        MemStack::new(&mut buf_ras),
    )
    .unwrap();

    for j in 0..n {
        assert!((z_mat_amg[(0, j)] - z_amg_contig[j]).abs() < 1e-14);
        assert!((z_mat_ras[(0, j)] - z_ras_contig[j]).abs() < 1e-14);
    }

    // Verify SchurBorderSolver::solve_mat + pattern mismatch rejection on refactor.
    let sym = SymbolicSchurBorder::analyze(
        mat.pattern(),
        SchurBorderOptions::default().with_explicit_border_nodes(vec![0, n - 1]),
    )
    .unwrap();
    let mut schur = SchurBorderSolver::factor(mat.as_view(), &sym, Executor::Seq).unwrap();
    let mut rhs_multi = Mat::<f64>::zeros(n, 2);
    for i in 0..n {
        rhs_multi[(i, 0)] = (i + 1) as f64;
        rhs_multi[(i, 1)] = -0.5 * (i as f64);
    }
    let sol_multi = schur
        .solve_mat(ConjTrans::NoTrans, rhs_multi.view())
        .unwrap();
    for col in 0..2 {
        let x_col: Vec<f64> = (0..n).map(|r| sol_multi[(r, col)]).collect();
        let b_col: Vec<f64> = (0..n).map(|r| rhs_multi[(r, col)]).collect();
        assert!(rel_residual(mat.as_view(), ConjTrans::NoTrans, &x_col, &b_col) < 1e-12);
    }

    let other_mat = build_convection_diffusion_2d::<f64>(6, 0.05, 0.5, 0.3, 0.0);
    assert!(matches!(
        schur.refactor(other_mat.as_view(), Executor::Seq),
        Err(gemmstone_core::SolveError::DimensionMismatch { .. })
    ));
}
