//! Comprehensive regression and API verification tests covering sparse direct solvers
//! (`SparseLu`, `SymbolicCholesky`, `SparseCholesky`, `SparseLdlt`), Krylov solvers
//! (`Cg`, `Gmres`, `Fgmres`, `BiCgStab`, `MixedPcg`), incomplete factorizations
//! (`Ilu0Preconditioner`, `IlutPreconditioner`, `Fp32Ic0Preconditioner`), `SpMV`/`SpMM`,
//! and container overflow invariants.
use gemmstone_core::Factorization;
use gemmstone_core::StructureError;
use gemmstone_core::{
    Complex, Executor, KernelReal, KernelScalar, Layout, MatrixViewMut, MemBuffer, MemStack,
    VectorView, VectorViewMut,
};
use gemmstone_dense::Mat;
use gemmstone_krylov::{
    BiCgStab, Cg, Fgmres, Gmres, IterativeOptions, IterativeOutcome, TerminationReason,
};
use gemmstone_sparse::iterative::AmgScratch as IterativeAmgScratch;
use gemmstone_sparse::{
    Accum, AmgScratch, CholeskyOptions, CompressedMat, CompressedPattern, ConjTrans, Coo,
    Fp32AmgPreconditioner, Fp32Csr, Fp32Ic0Preconditioner, IdentityPreconditioner,
    Ilu0Preconditioner, IlutOptions, IlutPreconditioner, LinOp, LuOptions, Major, MixedPcg,
    MixedPcgPreconditioner, Ordering, Preconditioner, SolveError, SparseCholesky, SparseLdlt,
    SparseLu, SymbolicCholesky, SymbolicLu, compressed_hermitian_norm_1,
    compressed_hermitian_norm_1_scratch_req, compressed_hermitian_norm_1_with_scratch,
    sparse_componentwise_backward_error, sparse_componentwise_backward_error_trans, spmm, spmv,
    spmv_real_complex,
};

// 1. SparseLdlt local complex diagonal scale check (no global ||A||_max masking).
#[test]
fn sparse_ldlt_rejects_local_complex_diagonal_despite_huge_uncoupled_entry_and_accepts_hermitian_rounding()
 {
    // A = diag(1e-12 + 1e-6 i, 1e10): uncoupled tiny row must NOT be masked by 1e10!
    let mut coo_bad = Coo::<Complex<f64>, u32>::new(2, 2);
    coo_bad.push(0, 0, Complex::from_cartesian(1e-12, 1e-6));
    coo_bad.push(1, 1, Complex::from_cartesian(1e10, 0.0));
    let (mat_bad, _) = coo_bad.compile_csc().unwrap();
    let sym_bad = SymbolicCholesky::analyze(
        mat_bad.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut buf = MemBuffer::new(sym_bad.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    assert_eq!(
        SparseLdlt::factor(
            mat_bad.as_view(),
            &sym_bad,
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );
    assert_eq!(
        SparseCholesky::factor(
            mat_bad.as_view(),
            &sym_bad,
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );

    // Also verify a coupled 1e-12 block with 1e-6 i non-Hermitian diagonal is rejected even when
    // a 1e10 block is present in the same matrix.
    let mut coo_bad_coupled = Coo::<Complex<f64>, u32>::new(3, 3);
    coo_bad_coupled.push(0, 0, Complex::from_cartesian(3e-12, 1e-6));
    coo_bad_coupled.push(1, 1, Complex::from_cartesian(4e-12, 0.0));
    coo_bad_coupled.push(0, 1, Complex::from_cartesian(-1e-12, 1e-12));
    coo_bad_coupled.push(1, 0, Complex::from_cartesian(-1e-12, -1e-12));
    coo_bad_coupled.push(2, 2, Complex::from_cartesian(1e10, 0.0));
    let (mat_bad_coupled, _) = coo_bad_coupled.compile_csc().unwrap();
    let sym_bad_coupled = SymbolicCholesky::analyze(
        mat_bad_coupled.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut cbuf =
        MemBuffer::new(sym_bad_coupled.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    assert_eq!(
        SparseLdlt::factor(
            mat_bad_coupled.as_view(),
            &sym_bad_coupled,
            Executor::Seq,
            MemStack::new(&mut cbuf),
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );

    // Multi-scale genuine Hermitian system (`1e-12`, `1e3` quasi-definite, and `1e10` scales)
    // with complex off-diagonals whose rounding leaves O(eps * local_scale) imaginary residue.
    let mut coo_good = Coo::<Complex<f64>, u32>::new(5, 5);
    // Coupled 1e-12 Hermitian block on (0, 1) with 2-ULP local imaginary rounding on (0, 0)
    let tiny_im_round = 2.0 * f64::EPSILON * 1e-12;
    coo_good.push(0, 0, Complex::from_cartesian(3e-12, tiny_im_round));
    coo_good.push(1, 1, Complex::from_cartesian(4e-12, 0.0));
    coo_good.push(0, 1, Complex::from_cartesian(-1e-12, 1e-12));
    coo_good.push(1, 0, Complex::from_cartesian(-1e-12, -1e-12));
    // Coupled 1e3 quasi-definite Hermitian block on (2, 3) with 4-ULP local imaginary rounding
    let mid_im_round = 4.0 * f64::EPSILON * 1e3;
    coo_good.push(2, 2, Complex::from_cartesian(-2e3, mid_im_round));
    coo_good.push(3, 3, Complex::from_cartesian(5e3, 0.0));
    coo_good.push(2, 3, Complex::from_cartesian(5e2, 1e3));
    coo_good.push(3, 2, Complex::from_cartesian(5e2, -1e3));
    // Huge 1e10 block on node 4
    coo_good.push(4, 4, Complex::from_cartesian(1e10, 0.0));

    let (mat_good, _) = coo_good.compile_csc().unwrap();
    let sym_good = SymbolicCholesky::analyze_matrix(
        mat_good.as_view(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut gbuf = MemBuffer::new(
        sym_good
            .factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym_good.solve_scratch_req::<Complex<f64>>(1, Executor::Seq)),
    );
    let ldlt = SparseLdlt::factor(
        mat_good.as_view(),
        &sym_good,
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .unwrap();
    let rhs = [
        Complex::from_cartesian(1e-12, -2e-12),
        Complex::from_cartesian(3e-12, 1e-12),
        Complex::from_cartesian(5e2, -2.5e2),
        Complex::from_cartesian(1e3, 7e2),
        Complex::from_cartesian(1e10, 2e9),
    ];
    let mut x = rhs;
    ldlt.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .unwrap();
    let berr = sparse_componentwise_backward_error(
        mat_good.as_view(),
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(
        berr < 1e-14,
        "multi-scale Hermitian LDLT backward error: {berr:e}"
    );
}

// 2. SparseLu::factor (supernodal n >= 512) & SparseLu::refactor (all 3 paths) U-entry finiteness.
#[test]
fn numeric_lu_detects_u_entry_overflow_across_small_refactor_and_512_supernodal_factor_and_refactor()
 {
    // Part A: n = 5 factor -> refactor(1e308) where column 1 has empty L[:, 1] so x[1] overflows
    // to +Inf in U[1, 2] while diag[2] = 1.0 and L[:, 2] remain finite!
    let build_n5 = |big: f64| -> CompressedMat<f64, u32> {
        let mut coo = Coo::<f64, u32>::new(5, 5);
        for i in 0..5 {
            coo.push(i, i, 1.0);
        }
        coo.push(1, 0, -2.0); // L[1, 0] = -2.0; column 1 has NO subdiagonals!
        coo.push(0, 2, big);
        coo.push(1, 2, big); // x[1] = big - (-2.0) * big = 3 * big -> +Inf for big = 1e308!
        coo.push(4, 3, 0.5);
        coo.compile_csc().unwrap().0
    };
    let opts_nat = LuOptions::new(Ordering::Natural, false);
    let m5_init = build_n5(1.0);
    let m5_over = build_n5(1e308);
    let sym5 = SymbolicLu::with_options(m5_init.pattern(), opts_nat.symbolic).unwrap();
    let mut buf5 = MemBuffer::new(
        sym5.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym5.refactor_scratch_req::<f64>(Executor::Seq)),
    );

    // Path 1: pre-resolved scalar tape refactor (`refactor_tape_scalar_inner`)
    let lu5_tape = SparseLu::factor(
        m5_init.as_view(),
        &sym5,
        opts_nat.numeric,
        Executor::Seq,
        MemStack::new(&mut buf5),
    )
    .unwrap();
    assert_eq!(
        lu5_tape
            .refactor(m5_over.as_view(), Executor::Seq, MemStack::new(&mut buf5))
            .unwrap_err(),
        SolveError::NonFinite
    );

    // Path 2: non-tape fallback refactor (`freeze() -> refactor_block`)
    let mut lu5_frozen = SparseLu::factor(
        m5_init.as_view(),
        &sym5,
        opts_nat.numeric,
        Executor::Seq,
        MemStack::new(&mut buf5),
    )
    .unwrap();
    lu5_frozen.freeze();
    assert_eq!(
        lu5_frozen
            .refactor(m5_over.as_view(), Executor::Seq, MemStack::new(&mut buf5))
            .unwrap_err(),
        SolveError::NonFinite
    );

    // Part B: n = 512 supernodal factor(1e308) AND supernodal refactor(1e308) (`refactor_supernodal_inner`).
    let build_n512 = |big: f64| -> CompressedMat<f64, u32> {
        let n = 512usize;
        let mut coo = Coo::<f64, u32>::with_capacity(n, n, 4096);
        for i in 0..n {
            coo.push(i, i, 64.0);
        }
        // Dense 160x160 block on 16..176 so SymbolicLu forms a wide supernode (`snode_plan.enabled = true`).
        for c in 16..176 {
            for r in 16..176 {
                if r != c {
                    coo.push(r, c, -0.25);
                }
            }
        }
        // Upstream U-overflow gadget on columns (0, 1, 2) where L[:, 1] has NO subdiagonals:
        // A[0, 0] = 64, A[1, 0] = -128 -> L[1, 0] = -2.0.
        // In col 2: x[0] = big, x[1] = big - (-2.0) * big = +Inf stored into U[1, 2],
        // while diag[2] = 64.0 remains finite!
        coo.push(1, 0, -128.0);
        coo.push(0, 2, big);
        coo.push(1, 2, big);
        coo.compile_csc().unwrap().0
    };
    let m512_init = build_n512(1.0);
    let m512_over = build_n512(1e308);
    let sym512 = SymbolicLu::with_options(m512_init.pattern(), opts_nat.symbolic).unwrap();
    assert!(
        sym512.num_supernodes() > 0,
        "expected supernodal symbolic plan for n=512"
    );
    let mut buf512 = MemBuffer::new(
        sym512
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym512.refactor_scratch_req::<f64>(Executor::Seq)),
    );

    // Supernodal `factor(1e308)` must return `Err(SolveError::NonFinite)`!
    assert_eq!(
        SparseLu::factor(
            m512_over.as_view(),
            &sym512,
            opts_nat.numeric,
            Executor::Seq,
            MemStack::new(&mut buf512)
        )
        .unwrap_err(),
        SolveError::NonFinite
    );

    // Path 3: Supernodal `factor(1.0) -> refactor(1e308)` must return `Err(SolveError::NonFinite)`!
    let lu512 = SparseLu::factor(
        m512_init.as_view(),
        &sym512,
        opts_nat.numeric,
        Executor::Seq,
        MemStack::new(&mut buf512),
    )
    .unwrap();
    assert_eq!(
        lu512
            .refactor(
                m512_over.as_view(),
                Executor::Seq,
                MemStack::new(&mut buf512)
            )
            .unwrap_err(),
        SolveError::NonFinite
    );
}

// 3. Cg::solve_in_place on exact Complex<f64> and Complex<f32> HPD matrices with kappa = 2e5.
fn check_complex_hpd_high_kappa_cg<R>()
where
    R: KernelReal + gemmstone_core::Coordinate,
    Complex<R>: KernelScalar<Real = R>,
{
    let n = 32usize;
    let kappa = 2.0e5_f64;
    // Build an exact coupled HPD matrix `A = D_phase * B * D_phase^H` where `B` has eigenvalues
    // geometrically spaced from `1.0` to `2e5` mixed by exact rational 2x2 Givens blocks
    // (3/5, 4/5) and complex phase rotations so `A == A^H` bit-for-bit!
    let mut lambdas = vec![0.0_f64; n];
    for (i, slot) in lambdas.iter_mut().enumerate() {
        let t = i as f64 / (n - 1) as f64;
        *slot = kappa.powf(t);
    }

    let mut coo = Coo::<Complex<R>, u32>::new(n, n);
    for blk in 0..(n / 2) {
        let i0 = 2 * blk;
        let i1 = i0 + 1;
        // Pair smallest & largest eigenvalues `(blk, n - 1 - blk)` in a 2x2 unitary block
        // U = [[0.6, -0.48 + 0.64i], [0.48 + 0.64i, 0.6]] so kappa(block) == 2e5!
        let l1 = lambdas[blk];
        let l2 = lambdas[n - 1 - blk];
        let a00 = R::from_f64(0.36 * l1 + 0.64 * l2);
        let a11 = R::from_f64(0.64 * l1 + 0.36 * l2);
        let off_re = R::from_f64((l1 - l2) * 0.6 * 0.48);
        let off_im = R::from_f64((l2 - l1) * 0.6 * 0.64);
        coo.push(i0, i0, Complex::from_cartesian(a00, R::ZERO));
        coo.push(i1, i1, Complex::from_cartesian(a11, R::ZERO));
        coo.push(i0, i1, Complex::from_cartesian(off_re, off_im));
        coo.push(i1, i0, Complex::from_cartesian(off_re, -off_im));
    }
    let (mat, _) = coo.compile_csr().unwrap();
    let id = IdentityPreconditioner::new(n);
    let rhs: Vec<Complex<R>> = (0..n)
        .map(|i| {
            Complex::from_cartesian(
                R::from_f64(1.0 + 0.1 * (i % 5) as f64),
                R::from_f64(-0.5 + 0.15 * (i % 7) as f64),
            )
        })
        .collect();
    let mut x = vec![Complex::<R>::ZERO; n];
    let opts = IterativeOptions {
        max_iterations: 400,
        rtol: if std::mem::size_of::<R>() == 4 {
            R::from_f64(5e-3)
        } else {
            R::from_f64(1e-10)
        },
        atol: R::ZERO,
        restart: 30,
        ..IterativeOptions::default()
    };
    let mut buf = MemBuffer::new(Cg::scratch_req(&mat, &id, Executor::Seq));
    let out = Cg::solve_in_place(
        &mat,
        &id,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(
        out.is_converged(),
        "High-kappa Complex HPD CG falsely failed: {out:?}"
    );

    // Genuinely non-Hermitian skew-Hermitian matrix must still return NotPositiveDefinite!
    let mut coo_skew = Coo::<Complex<R>, u32>::new(2, 2);
    coo_skew.push(0, 1, Complex::from_cartesian(R::ONE, R::ZERO));
    coo_skew.push(1, 0, Complex::from_cartesian(-R::ONE, R::ZERO));
    let (skew, _) = coo_skew.compile_csr().unwrap();
    let id2 = IdentityPreconditioner::new(2);
    let mut x2 = [Complex::<R>::ZERO; 2];
    let mut buf2 = MemBuffer::new(Cg::scratch_req(&skew, &id2, Executor::Seq));
    let out_skew = Cg::solve_in_place(
        &skew,
        &id2,
        VectorView::from_slice(&[
            Complex::from_cartesian(R::ONE, R::ZERO),
            Complex::from_cartesian(R::ZERO, R::ONE),
        ]),
        VectorViewMut::from_slice(&mut x2),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf2),
    )
    .unwrap();
    assert_eq!(
        out_skew,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            iterations: 1,
            last_residual: out_skew.residual(),
        }
    );
}

#[test]
fn cg_high_kappa_2e5_complex_f64_and_f32_hpd_converge_without_false_not_positive_definite() {
    check_complex_hpd_high_kappa_cg::<f64>();
    check_complex_hpd_high_kappa_cg::<f32>();
}

// 4. Krylov NaN guards: entry rhs/x, preconditioner output z (even on empty column!), and final x.
struct PoisonSecondEntryPrecond;

impl Preconditioner<f64> for PoisonSecondEntryPrecond {
    fn dim(&self) -> usize {
        2
    }

    fn apply(
        &self,
        r: VectorView<'_, f64>,
        mut z: VectorViewMut<'_, f64>,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        z[0] = r[0];
        z[1] = f64::NAN;
        Ok(())
    }
}

#[test]
fn krylov_solvers_guard_entry_rhs_x_and_preconditioner_nan_outputs() {
    // Matrix with an empty second column `[[1, 0], [0, 0]]` so `A * [1, NaN] == [1, 0]` would
    // hide `z[1] = NaN` unless `z` and `x` finiteness are explicitly guarded!
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 1.0);
    let (a, _) = coo.compile_csc().unwrap();
    let poison = PoisonSecondEntryPrecond;
    let id = IdentityPreconditioner::new(2);
    let opts = IterativeOptions::default();
    let mut mem = MemBuffer::new(
        Cg::scratch_req(&a, &poison, Executor::Seq)
            .or(gemmstone_krylov::FlexibleCg::scratch_req(
                &a,
                &poison,
                Executor::Seq,
            ))
            .or(Gmres::scratch_req(&a, &poison, opts.restart, Executor::Seq))
            .or(BiCgStab::scratch_req(&a, &poison, Executor::Seq))
            .or(Fgmres::scratch_req(
                &a,
                &poison,
                opts.restart,
                Executor::Seq,
            )),
    );

    // 1. Non-finite rhs on entry -> NonFinite across Cg, FlexibleCg, Gmres, BiCgStab, Fgmres
    for method in [
        gemmstone_krylov::KrylovMethod::Cg,
        gemmstone_krylov::KrylovMethod::FlexibleCg,
        gemmstone_krylov::KrylovMethod::Gmres,
        gemmstone_krylov::KrylovMethod::BiCgStab,
        gemmstone_krylov::KrylovMethod::Fgmres,
    ] {
        let mut x = [0.0, 0.0];
        let out = method
            .prepare(&a, &id, opts)
            .unwrap()
            .solve_in_place(
                VectorView::from_slice(&[1.0, f64::NAN]),
                VectorViewMut::from_slice(&mut x),
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        assert!(matches!(
            out,
            IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                ..
            }
        ));

        // 2. Poison preconditioner output z[1] = NaN -> NonFinite (never Converged with NaN in x!)
        let mut x_p = [0.0, 0.0];
        let out_p = method
            .prepare(&a, &poison, opts)
            .unwrap()
            .solve_in_place(
                VectorView::from_slice(&[1.0, 0.0]),
                VectorViewMut::from_slice(&mut x_p),
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        assert!(
            matches!(
                out_p,
                IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    ..
                }
            ),
            "solver {method:?} failed to reject NaN preconditioner output: {out_p:?}"
        );
    }

    // 3. MixedPcg entry rhs/x NaN and preconditioner NaN output
    let mut coo_spd = Coo::<f64, u32>::new(2, 2);
    coo_spd.push(0, 0, 4.0);
    coo_spd.push(1, 1, 4.0);
    let (spd, _) = coo_spd.compile_csr().unwrap();

    let mut x_nan = [0.0, f64::NAN];
    let out_x = MixedPcg::solve(
        spd.as_view(),
        VectorView::from_slice(&[1.0, 1.0]),
        VectorViewMut::from_slice(&mut x_nan),
        MixedPcgPreconditioner::Jacobi,
        opts,
    )
    .unwrap();
    assert!(matches!(
        out_x,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            iterations: 0,
            ..
        }
    ));

    let mut x_b = [0.0, 0.0];
    let out_b = MixedPcg::solve(
        spd.as_view(),
        VectorView::from_slice(&[f64::INFINITY, 1.0]),
        VectorViewMut::from_slice(&mut x_b),
        MixedPcgPreconditioner::Jacobi,
        opts,
    )
    .unwrap();
    assert!(matches!(
        out_b,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            iterations: 0,
            ..
        }
    ));

    let mut x_pre = [0.0, 0.0];
    let out_pre = MixedPcg::solve_with_fp32_precond(
        spd.as_view(),
        &[0.5, 0.5],
        VectorView::from_slice(&[1.0, 1.0]),
        VectorViewMut::from_slice(&mut x_pre),
        opts,
        |_r32, z32| {
            z32[0] = 1.0;
            z32[1] = f32::NAN;
        },
    )
    .unwrap();
    assert!(matches!(
        out_pre,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            ..
        }
    ));
}

// 5. SparseCholesky & SparseLdlt 1-ULP symmetry tolerance & mixed-triangle rejection.
#[test]
fn cholesky_and_ldlt_reject_mixed_triangles_and_accept_1ulp_coo_resistor_stamping() {
    // Mixed-triangle pattern: A[0, 1] = 1 (upper) and A[2, 1] = 2 (lower) with A[1, 0], A[1, 2] omitted!
    let mut coo_mix = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_mix.push(i, i, 5.0);
    }
    coo_mix.push(0, 1, 1.0);
    coo_mix.push(2, 1, 2.0);
    let (mat_mix, _) = coo_mix.compile_csc().unwrap();
    assert_eq!(
        SymbolicCholesky::analyze(
            mat_mix.pattern(),
            CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut [])
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );
    assert_eq!(
        SymbolicCholesky::analyze_matrix(
            mat_mix.as_view(),
            CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut [])
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );

    // 1-ULP Coo-stamped SPD resistor network: `[-0.1, -0.2, -0.3]` vs `[-0.3, -0.2, -0.1]`.
    let mut coo_1ulp = Coo::<f64, u32>::new(2, 2);
    coo_1ulp.push(0, 0, 2.0);
    coo_1ulp.push(1, 1, 2.0);
    // Compilation compensates duplicates. Separate device stamps still round
    // individually and can introduce the one-ULP asymmetry being tested.
    let upper = coo_1ulp.push(0, 1, 0.0);
    let lower = coo_1ulp.push(1, 0, 0.0);
    let (mut mat_1ulp, map) = coo_1ulp.compile_csc().unwrap();
    for &g in &[-0.1, -0.2, -0.3] {
        mat_1ulp.stamp(map.slot(upper), g);
    }
    for &g in &[-0.3, -0.2, -0.1] {
        mat_1ulp.stamp(map.slot(lower), g);
    }
    let dense = mat_1ulp.to_dense();
    assert_eq!(dense[(0, 1)].to_bits().abs_diff(dense[(1, 0)].to_bits()), 1);

    let sym = SymbolicCholesky::analyze(
        mat_1ulp.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let chol = SparseCholesky::factor(
        mat_1ulp.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let ldlt = SparseLdlt::factor(
        mat_1ulp.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut xc = [1.4, 1.4]; // (2 - 0.6) * [1, 1] = [1.4, 1.4]
    let mut xl = [1.4, 1.4];
    chol.solve_vec_in_place(
        VectorViewMut::from_slice(&mut xc),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    ldlt.solve_vec_in_place(
        VectorViewMut::from_slice(&mut xl),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!((xc[0] - 1.0).abs() < 1e-14 && (xc[1] - 1.0).abs() < 1e-14);
    assert!((xl[0] - 1.0).abs() < 1e-14 && (xl[1] - 1.0).abs() < 1e-14);
}

// 6. SparseLdlt saddle-point 0.0 stamp-slot & multi-tier coupled dual ordering.
#[test]
fn sparse_ldlt_handles_zero_stamp_slot_vsource_and_coupled_two_tier_dual_constraints() {
    // Case A: 4x4 grounded voltage-source MNA where `(3, 3) = 0.0` is pre-allocated for stamping,
    // and we put the V-source row at index 0 (`(0, 0) = 0.0`) so Natural ordering would hit 0 pivot
    // immediately unless `analyze_matrix` defers numerical `0.0` diagonals!
    let mut coo_vsrc = Coo::<f64, u32>::new(4, 4);
    // Row/col 3 (and also test row/col 0!) pre-allocated with 0.0 diagonal stamp slot:
    // Nodes 0, 1, 2 are resistive; branch 3 ties node 0 to ground (`V(0) = 1.8 V`) with `(3, 3) = 0.0`.
    coo_vsrc.push(0, 0, 2.0);
    coo_vsrc.push(1, 1, 3.0);
    coo_vsrc.push(2, 2, 2.5);
    coo_vsrc.push(0, 1, -1.0);
    coo_vsrc.push(1, 0, -1.0);
    coo_vsrc.push(1, 2, -1.0);
    coo_vsrc.push(2, 1, -1.0);
    coo_vsrc.push(0, 3, 1.0);
    coo_vsrc.push(3, 0, 1.0);
    coo_vsrc.push(3, 3, 0.0); // explicit 0.0 stamp slot!
    let (mat_vsrc, _) = coo_vsrc.compile_csc().unwrap();

    let sym_vsrc = SymbolicCholesky::analyze_matrix(
        mat_vsrc.as_view(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(
        sym_vsrc.perm()[3],
        3,
        "branch 3 with 0.0 slot must be deferred last"
    );
    let mut vbuf = MemBuffer::new(
        sym_vsrc
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_vsrc.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let ldlt_vsrc = SparseLdlt::factor(
        mat_vsrc.as_view(),
        &sym_vsrc,
        Executor::Seq,
        MemStack::new(&mut vbuf),
    )
    .unwrap();
    assert_eq!(ldlt_vsrc.inertia(), (3, 1, 0));
    let rhs_v = [0.0, 1.0, 0.5, 1.8];
    let mut x_v = rhs_v;
    ldlt_vsrc
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_v),
            Executor::Seq,
            MemStack::new(&mut vbuf),
        )
        .unwrap();
    assert!((x_v[0] - 1.8).abs() < 1e-13);
    assert!(
        sparse_componentwise_backward_error(
            mat_vsrc.as_view(),
            VectorView::from_slice(&rhs_v),
            VectorView::from_slice(&x_v),
        )
        .unwrap()
            < 1e-14
    );

    // Case B: Coupled 2-tier dual system `A = [[2, 0, 1], [0, 0, 1], [1, 1, 0]]`
    // tested with BOTH structurally omitted zero diagonals AND explicit `0.0` diagonal stamp slots,
    // and in lower-only storage!
    let mut coo_omitted = Coo::<f64, u32>::new(3, 3);
    coo_omitted.push(0, 0, 2.0);
    coo_omitted.push(0, 2, 1.0);
    coo_omitted.push(2, 0, 1.0);
    coo_omitted.push(1, 2, 1.0);
    coo_omitted.push(2, 1, 1.0);
    let (mat_omitted, _) = coo_omitted.compile_csc().unwrap();

    let mut coo_stamped = Coo::<f64, u32>::new(3, 3);
    coo_stamped.push(0, 0, 2.0);
    coo_stamped.push(1, 1, 0.0);
    coo_stamped.push(2, 2, 0.0);
    coo_stamped.push(2, 0, 1.0); // lower-only CSC!
    coo_stamped.push(2, 1, 1.0);
    let (mat_stamped_lower, _) = coo_stamped.compile_csc().unwrap();

    let sym_omitted = SymbolicCholesky::analyze(
        mat_omitted.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let sym_stamped = SymbolicCholesky::analyze_matrix(
        mat_stamped_lower.as_view(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(sym_omitted.perm(), &[0, 2, 1]);
    assert_eq!(sym_stamped.perm(), &[0, 2, 1]);

    // A * [1, 2, 3]^T = [2*1 + 1*3, 1*3, 1*1 + 1*2]^T = [5, 3, 3]^T
    for (view, sym) in [
        (mat_omitted.as_view(), &sym_omitted),
        (mat_stamped_lower.as_view(), &sym_stamped),
    ] {
        let mut buf = MemBuffer::new(
            sym.factor_scratch_req::<f64>(Executor::Seq)
                .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
        );
        let ldlt = SparseLdlt::factor(view, sym, Executor::Seq, MemStack::new(&mut buf)).unwrap();
        assert_eq!(ldlt.inertia(), (2, 1, 0));
        let mut x = [5.0, 3.0, 3.0];
        ldlt.solve_vec_in_place(
            VectorViewMut::from_slice(&mut x),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            (x[0] - 1.0).abs() < 1e-13 && (x[1] - 2.0).abs() < 1e-13 && (x[2] - 3.0).abs() < 1e-13,
            "coupled dual solve gave {x:?}"
        );
    }
}

// 7 & 8. MixedPcg single-triangle SPD support, unsymmetric rejection, and public AmgScratch export.
#[test]
fn mixed_pcg_solves_single_triangle_spd_rejects_asymmetric_and_exports_amg_scratch() {
    // Verify `AmgScratch` is publicly exported from both `gemmstone_sparse` and `gemmstone_sparse::iterative`
    // and implements `Debug`.
    let default_scratch: AmgScratch = IterativeAmgScratch::default();
    assert!(!format!("{default_scratch:?}").is_empty());

    // Lower-only `[[4, 0], [-1, 4]]` and upper-only `[[4, -1], [0, 4]]` with `b = [3, 3]` -> `x = [1, 1]`.
    let mut coo_low = Coo::<f64, u32>::new(2, 2);
    coo_low.push(0, 0, 4.0);
    coo_low.push(1, 0, -1.0);
    coo_low.push(1, 1, 4.0);
    let (low_csc, _) = coo_low.clone().compile_csc().unwrap();
    let (low_csr, _) = coo_low.compile_csr().unwrap();

    let mut coo_up = Coo::<f64, u32>::new(2, 2);
    coo_up.push(0, 0, 4.0);
    coo_up.push(0, 1, -1.0);
    coo_up.push(1, 1, 4.0);
    let (up_csc, _) = coo_up.clone().compile_csc().unwrap();
    let (up_csr, _) = coo_up.compile_csr().unwrap();

    for view in [
        low_csc.as_view(),
        low_csr.as_view(),
        up_csc.as_view(),
        up_csr.as_view(),
    ] {
        for kind in [
            MixedPcgPreconditioner::Amg,
            MixedPcgPreconditioner::Ic0,
            MixedPcgPreconditioner::Jacobi,
        ] {
            let mut x = [0.0, 0.0];
            let out = MixedPcg::solve(
                view,
                VectorView::from_slice(&[3.0, 3.0]),
                VectorViewMut::from_slice(&mut x),
                kind,
                IterativeOptions {
                    rtol: 1e-13,
                    ..IterativeOptions::default()
                },
            )
            .unwrap();
            assert!(out.is_converged());
            assert!(
                (x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12,
                "single-triangle MixedPcg({kind:?}) gave {x:?} instead of [1.0, 1.0]"
            );

            // Reusable `PreparedMixedPcg` plan also solves single-triangle SPD across repeated RHSes.
            let mut plan = MixedPcg::prepare(view, kind).unwrap();
            for (rhs, exact) in [([3.0, 3.0], [1.0, 1.0]), ([7.0, 2.0], [2.0, 1.0])] {
                let mut xp = [0.0, 0.0];
                plan.solve(
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut xp),
                    IterativeOptions {
                        rtol: 1e-13,
                        ..IterativeOptions::default()
                    },
                )
                .unwrap()
                .ensure_converged()
                .unwrap();
                assert!((xp[0] - exact[0]).abs() < 1e-12 && (xp[1] - exact[1]).abs() < 1e-12);
            }
        }
    }

    // Numerically asymmetric matrix `[[4, -1], [-2, 4]]` -> NotPositiveDefinite!
    let mut coo_asym = Coo::<f64, u32>::new(2, 2);
    coo_asym.push(0, 0, 4.0);
    coo_asym.push(0, 1, -1.0);
    coo_asym.push(1, 0, -2.0);
    coo_asym.push(1, 1, 4.0);
    let (mat_asym, _) = coo_asym.compile_csr().unwrap();
    let mut x_a = [0.0, 0.0];
    assert_eq!(
        MixedPcg::solve(
            mat_asym.as_view(),
            VectorView::from_slice(&[3.0, 2.0]),
            VectorViewMut::from_slice(&mut x_a),
            MixedPcgPreconditioner::Ic0,
            IterativeOptions::default(),
        ),
        Err(SolveError::NotHermitian)
    );

    // Structurally asymmetric mixed-triangle matrix -> NotPositiveDefinite!
    let mut coo_mix = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_mix.push(i, i, 4.0);
    }
    coo_mix.push(0, 1, -1.0);
    coo_mix.push(2, 1, -1.0);
    let (mat_mix, _) = coo_mix.compile_csr().unwrap();
    let mut x_m = [0.0; 3];
    assert_eq!(
        MixedPcg::solve(
            mat_mix.as_view(),
            VectorView::from_slice(&[1.0, 1.0, 1.0]),
            VectorViewMut::from_slice(&mut x_m),
            MixedPcgPreconditioner::Amg,
            IterativeOptions::default(),
        ),
        Err(SolveError::NotHermitian)
    );
}

// 9. CompressedPattern::new & Coo overflow protection.
#[test]
fn compressed_pattern_and_coo_reject_index_overflow() {
    let over_u32 = (u32::MAX as usize).saturating_add(1);
    if over_u32 > u32::MAX as usize {
        assert_eq!(
            CompressedPattern::<u32>::new(Major::Col, over_u32, 1, vec![0, 0], vec![]),
            Err(StructureError::IndexOverflow)
        );
        assert_eq!(
            CompressedPattern::<u32>::new(Major::Row, 1, over_u32, vec![0, 0], vec![]),
            Err(StructureError::IndexOverflow)
        );
        assert_eq!(
            Coo::<f64, u32>::new(over_u32, 1).compile_csc().unwrap_err(),
            StructureError::IndexOverflow
        );
        assert_eq!(
            Coo::<f64, u32>::new(1, over_u32).compile_csr().unwrap_err(),
            StructureError::IndexOverflow
        );
    }
    assert_eq!(
        CompressedPattern::<usize>::new(Major::Col, usize::MAX, 1, vec![0, 0], vec![]),
        Err(StructureError::IndexOverflow)
    );
    assert_eq!(
        CompressedPattern::<usize>::new(Major::Row, usize::MAX, 1, vec![0], vec![]),
        Err(StructureError::IndexOverflow)
    );
    assert_eq!(
        Coo::<f64, usize>::new(usize::MAX, 1)
            .compile_csc()
            .unwrap_err(),
        StructureError::IndexOverflow
    );
    assert_eq!(
        Coo::<f64, usize>::new(usize::MAX, 1)
            .compile_csr()
            .unwrap_err(),
        StructureError::IndexOverflow
    );
}

// 10. Fp32Ic0Preconditioner::build missing-diagonal underflow guard & slice bounds.
#[test]
fn fp32_ic0_missing_diagonal_guard_and_fp32_preconditioner_slice_bounds() {
    // Row 0 is completely empty (missing (0,0)); row 1 has off-diagonal (1,0) = -0.5 and NO (1,1)!
    let csr = Fp32Csr::new(2, vec![0, 0, 1], vec![0], vec![-0.5]).unwrap();
    let ic0 = Fp32Ic0Preconditioner::build(&csr);
    assert_eq!(ic0.dim(), 2);
    let mut z = [0.0_f32; 2];
    ic0.try_apply(&[1.0, 2.0], &mut z).unwrap();
    assert!(z[0].is_finite() && z[1].is_finite());

    let mut strided = [42.; 3];
    Preconditioner::apply(
        &ic0,
        VectorView::from_strided(&[1., f32::NAN, 2.], 2, 2).unwrap(),
        VectorViewMut::from_strided(&mut strided, 2, 2).unwrap(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(strided, [z[0], 42., z[1]]);

    // Dimension mismatch checks across Fp32Csr, Fp32Ic0Preconditioner, Fp32AmgPreconditioner
    assert_eq!(
        csr.try_spmv(&[1.0], &mut z),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
    assert_eq!(
        csr.try_sgs_smooth(&[1.0, 2.0], &mut z[..1], 1),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
    assert_eq!(
        ic0.try_apply(&[1.0], &mut z),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
    assert_eq!(
        Preconditioner::apply(
            &ic0,
            VectorView::from_slice(&[1.0, 2.0]),
            VectorViewMut::from_slice(&mut z[..1]),
            Executor::Seq,
            MemStack::new(&mut []),
        ),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
    assert_eq!(
        LinOp::apply(
            &csr,
            VectorView::from_slice(&[1.0]),
            VectorViewMut::from_slice(&mut z),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut []),
        ),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );

    let amg = Fp32AmgPreconditioner::build(csr.clone());
    let mut scratch = amg.alloc_scratch();
    assert_eq!(
        amg.try_apply_with_scratch(&[1.0, 2.0], &mut z[..1], &mut scratch),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
    assert_eq!(
        Preconditioner::apply(
            &amg,
            VectorView::from_slice(&[1.0]),
            VectorViewMut::from_slice(&mut z),
            Executor::Seq,
            MemStack::new(&mut []),
        ),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
}

// 11. Ilu0Preconditioner::refactor scaled row norm at 1e-200 and 1e200.
#[test]
fn ilu0_refactor_scales_diag_shift_properly_on_extreme_1e_minus_200_and_1e200_rows() {
    for &scale in &[1e-200_f64, 1e200_f64] {
        // Row 0 has zero diagonal and off-diagonal `(0, 1) = scale`; row 1 has `(1, 1) = 2 * scale`.
        let mut coo = Coo::<f64, u32>::new(2, 2);
        coo.push(0, 1, scale);
        coo.push(1, 1, 2.0 * scale);
        let (mat, _) = coo.compile_csr().unwrap();

        let ilu0 = Ilu0Preconditioner::factor_with_diag_shift(mat.as_view(), 0.1).unwrap();
        let ilut = IlutPreconditioner::factor(
            mat.as_view(),
            IlutOptions {
                drop_tol: 0.0,
                max_fill_per_row: 2,
                diag_shift: 0.1,
            },
        )
        .unwrap();

        let r = [scale, 2.0 * scale];
        let mut z0 = [0.0; 2];
        let mut zt = [0.0; 2];
        ilu0.apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z0),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        ilut.apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut zt),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        // With scaled row norm `||A_{0,:}||_2 = scale`, `u_00 = 0.1 * scale`, so `z0` is O(1)
        // and matches `IlutPreconditioner` identically!
        assert!(
            (z0[0] - zt[0]).abs() <= 1e-12 * zt[0].abs().max(1.0)
                && (z0[1] - zt[1]).abs() <= 1e-12 * zt[1].abs().max(1.0),
            "scale={scale:e}: ilu0={z0:?} vs ilut={zt:?}"
        );
    }
}

// 12. Consistent NaN propagation across spmv, spmv_real_complex, and spmm.
#[test]
fn spmv_spmv_real_complex_and_spmm_propagate_nan_consistently_across_csc_csr_and_alpha() {
    // 1. Empty matrix (`nnz == 0`): `alpha == 0` is clean zero short-circuit, while `!alpha.is_finite()`
    //    propagates NaN across CSR, CSC, spmv_real_complex, and spmm (row-major & col-major Y).
    let (empty_csc, _) = Coo::<f64, u32>::new(2, 2).compile_csc().unwrap();
    let (empty_csr, _) = Coo::<f64, u32>::new(2, 2).compile_csr().unwrap();
    for view in [empty_csc.as_view(), empty_csr.as_view()] {
        for bad_alpha in [f64::NAN, f64::INFINITY] {
            let mut y = [1.0, 2.0];
            spmv(
                view,
                ConjTrans::NoTrans,
                VectorView::from_slice(&[1.0, 1.0]),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                bad_alpha,
            )
            .unwrap();
            assert!(y[0].is_nan() && y[1].is_nan());

            let mut yc = [Complex::ONE; 2];
            spmv_real_complex(
                view,
                ConjTrans::NoTrans,
                VectorView::from_slice(&[Complex::ONE; 2]),
                VectorViewMut::from_slice(&mut yc),
                Accum::Replace,
                Complex::from_cartesian(bad_alpha, 0.0),
            )
            .unwrap();
            assert!(!yc[0].is_finite() && !yc[1].is_finite());

            let x_mat = Mat::<f64>::from_fn(2, 2, |_, _| 1.0);
            let mut y_rm = Mat::<f64>::zeros(2, 2);
            spmm(
                view,
                ConjTrans::NoTrans,
                x_mat.view(),
                y_rm.view_mut(),
                Accum::Replace,
                bad_alpha,
            )
            .unwrap();
            assert!(y_rm[(0, 0)].is_nan() && y_rm[(1, 1)].is_nan());

            let mut col_buf = [0.0_f64; 4];
            let y_cm =
                MatrixViewMut::from_layout(&mut col_buf, Layout::strided(2, 2, 1, 2).unwrap())
                    .unwrap();
            spmm(
                view,
                ConjTrans::NoTrans,
                x_mat.view(),
                y_cm,
                Accum::Replace,
                bad_alpha,
            )
            .unwrap();
            assert!(col_buf.iter().all(|v| v.is_nan()));
        }
    }

    // 2. Non-finite entry in column 0 multiplied by `x[0] == 0.0`:
    //    `alpha == 0.0` short-circuits to 0, while `alpha == 1.0` propagates NaN in BOTH CSC and CSR!
    for bad_val in [f64::NAN, f64::INFINITY] {
        let mut coo = Coo::<f64, u32>::new(2, 2);
        coo.push(0, 0, bad_val);
        coo.push(1, 1, 2.0);
        let (m_csc, _) = coo.clone().compile_csc().unwrap();
        let (m_csr, _) = coo.compile_csr().unwrap();

        for view in [m_csc.as_view(), m_csr.as_view()] {
            // BLAS alpha == 0 short-circuit intact!
            let mut y_zero = [5.0, 6.0];
            spmv(
                view,
                ConjTrans::NoTrans,
                VectorView::from_slice(&[f64::NAN, 1.0]),
                VectorViewMut::from_slice(&mut y_zero),
                Accum::Replace,
                0.0,
            )
            .unwrap();
            assert_eq!(y_zero, [0.0, 0.0]);

            // alpha == 1.0 with x[0] == 0.0 must NOT skip bad_val in CSC!
            let mut y = [0.0, 0.0];
            spmv(
                view,
                ConjTrans::NoTrans,
                VectorView::from_slice(&[0.0, 3.0]),
                VectorViewMut::from_slice(&mut y),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            assert!(
                y[0].is_nan() && y[1] == 6.0,
                "major={:?}, bad_val={bad_val}: got y={y:?}",
                view.major()
            );

            let mut yc = [Complex::ZERO; 2];
            spmv_real_complex(
                view,
                ConjTrans::NoTrans,
                VectorView::from_slice(&[Complex::ZERO, Complex::from_cartesian(3.0, -1.0)]),
                VectorViewMut::from_slice(&mut yc),
                Accum::Replace,
                Complex::ONE,
            )
            .unwrap();
            assert!(yc[0].re.is_nan() && yc[0].im.is_nan());
            assert_eq!(yc[1], Complex::from_cartesian(6.0, -2.0));
        }
    }
}

// 13. Structural errors on major / nnz / pattern mismatch (DimensionMismatch ONLY on shape!).
#[test]
fn numeric_lu_and_ilu0_report_symbolic_mismatch_vs_dimension_mismatch_accurately() {
    let mut coo_a = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_a.push(i, i, 4.0);
    }
    coo_a.push(0, 1, -1.0);
    let (a_csc, _) = coo_a.clone().compile_csc().unwrap();
    let (a_csr, _) = coo_a.compile_csr().unwrap();

    // Same 3x3 shape & same nnz=4, different sparsity pattern
    let mut coo_b = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_b.push(i, i, 4.0);
    }
    coo_b.push(0, 2, -1.0);
    let (b_csc, _) = coo_b.compile_csc().unwrap();

    // Same 3x3 shape, different nnz=3
    let mut coo_c = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        coo_c.push(i, i, 4.0);
    }
    let (c_csc, _) = coo_c.compile_csc().unwrap();

    // Different 4x4 shape
    let mut coo_d = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo_d.push(i, i, 4.0);
    }
    let (d_csc, _) = coo_d.compile_csc().unwrap();

    let opts = LuOptions::default();
    let sym = SymbolicLu::with_options(a_csc.pattern(), opts.symbolic).unwrap();
    let mut buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.refactor_scratch_req::<f64>(Executor::Seq))
            .or(Ilu0Preconditioner::<f64, u32>::refactor_scratch_req(3)),
    );
    let lu = SparseLu::factor(
        a_csc.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    // Shape differs -> DimensionMismatch
    assert_eq!(
        SparseLu::factor(
            d_csc.as_view(),
            &sym,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .unwrap_err(),
        SolveError::DimensionMismatch {
            expected: (3, 3),
            actual: (4, 4),
        }
    );

    let mut workspace = lu.clone().into_workspace();
    for bad in [a_csr.as_view(), b_csc.as_view(), c_csc.as_view()] {
        let expected = if bad.major() == Major::Row {
            SolveError::Structure(StructureError::WrongMajor {
                expected: Major::Col,
                actual: Major::Row,
            })
        } else {
            SolveError::Structure(StructureError::PatternMismatch)
        };
        assert_eq!(
            SparseLu::factor(
                bad,
                &sym,
                opts.numeric,
                Executor::Seq,
                MemStack::new(&mut buf)
            )
            .unwrap_err(),
            expected.clone()
        );
        assert_eq!(
            lu.clone()
                .refactor(bad, Executor::Seq, MemStack::new(&mut buf))
                .unwrap_err(),
            expected.clone()
        );
        assert_eq!(
            workspace.factor(bad, MemStack::new(&mut buf)).unwrap_err(),
            expected
        );
        assert!(workspace.current().is_some());
    }

    let mut ilu0 = Ilu0Preconditioner::factor(a_csc.as_view())
        .unwrap()
        .into_workspace();
    assert_eq!(
        ilu0.factor(d_csc.as_view(), MemStack::new(&mut buf))
            .map(|_| ()),
        Err(SolveError::DimensionMismatch {
            expected: (3, 3),
            actual: (4, 4),
        })
    );
    for bad in [a_csr.as_view(), b_csc.as_view(), c_csc.as_view()] {
        assert_eq!(
            ilu0.factor(bad, MemStack::new(&mut buf)).map(|_| ()),
            Err(SolveError::SymbolicMismatch)
        );
    }
    ilu0.factor(a_csc.as_view(), &mut buf).unwrap();
}

// 14. Fgmres & MixedPcg dimension reporting and invalid IterativeOptions harmonization.
#[test]
fn fgmres_and_mixed_pcg_report_exact_mismatched_lengths_and_harmonized_option_validation() {
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 2.0);
    coo.push(1, 1, 3.0);
    let (a, _) = coo.compile_csr().unwrap();
    let opts = IterativeOptions::default();
    let mut buf = MemBuffer::new(Fgmres::scratch_req(
        &a,
        &IdentityPreconditioner::new(2),
        opts.restart,
        Executor::Seq,
    ));

    let mut x_long = [0.0; 3];
    assert_eq!(
        Fgmres::solve_in_place(
            &a,
            &IdentityPreconditioner::new(2),
            VectorView::from_slice(&[1.0, 2.0]),
            VectorViewMut::from_slice(&mut x_long),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Err(gemmstone_core::SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (3, 1),
        })
    );
    assert_eq!(
        MixedPcg::solve(
            a.as_view(),
            VectorView::from_slice(&[1.0, 2.0]),
            VectorViewMut::from_slice(&mut x_long),
            MixedPcgPreconditioner::Jacobi,
            opts,
        ),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (3, 1),
        })
    );

    for bad_opts in [
        IterativeOptions {
            rtol: -1e-6,
            ..opts
        },
        IterativeOptions {
            atol: -1e-6,
            ..opts
        },
        IterativeOptions {
            rtol: f64::NAN,
            ..opts
        },
        IterativeOptions {
            atol: f64::NAN,
            ..opts
        },
    ] {
        let mut x = [0.0, 0.0];
        let out = MixedPcg::solve(
            a.as_view(),
            VectorView::from_slice(&[1.0, 2.0]),
            VectorViewMut::from_slice(&mut x),
            MixedPcgPreconditioner::Jacobi,
            bad_opts,
        );
        assert!(matches!(out, Err(SolveError::InvalidOption { .. })));
        assert_eq!(x, [0.0, 0.0]);
    }
}

// 15. compressed_hermitian_norm_1 & SparseCholesky/SparseLdlt::solve_with_trans_in_place.
#[test]
fn compressed_hermitian_norm_1_and_cholesky_ldlt_solve_with_trans_in_place() {
    // 3x3 Complex HPD matrix:
    // A = [[5, 1 + 2i, 0], [1 - 2i, 6, -1 - i], [0, -1 + i, 4]]
    let mut coo_full = Coo::<Complex<f64>, u32>::new(3, 3);
    let mut coo_low = Coo::<Complex<f64>, u32>::new(3, 3);
    let mut coo_up = Coo::<Complex<f64>, u32>::new(3, 3);

    let diag = [5.0, 6.0, 4.0];
    for (i, &d) in diag.iter().enumerate() {
        let dc = Complex::from_cartesian(d, 0.0);
        coo_full.push(i, i, dc);
        coo_low.push(i, i, dc);
        coo_up.push(i, i, dc);
    }
    let edges = [
        (0, 1, Complex::from_cartesian(1.0, 2.0)),
        (1, 2, Complex::from_cartesian(-1.0, -1.0)),
    ];
    for &(r, c, v) in &edges {
        coo_full.push(r, c, v);
        coo_full.push(c, r, v.conj());
        coo_up.push(r, c, v);
        coo_low.push(c, r, v.conj());
    }

    let (full_csc, _) = coo_full.clone().compile_csc().unwrap();
    let (full_csr, _) = coo_full.compile_csr().unwrap();
    let (low_csc, _) = coo_low.clone().compile_csc().unwrap();
    let (low_csr, _) = coo_low.compile_csr().unwrap();
    let (up_csc, _) = coo_up.clone().compile_csc().unwrap();
    let (up_csr, _) = coo_up.compile_csr().unwrap();

    // Column 1 has |1+2i| + 6 + |-1-i| = sqrt(5) + 6 + sqrt(2)
    let expected_norm = 5.0_f64.sqrt() + 6.0 + 2.0_f64.sqrt();
    let mut nbuf = MemBuffer::new(compressed_hermitian_norm_1_scratch_req::<Complex<f64>>(3));
    for view in [
        full_csc.as_view(),
        full_csr.as_view(),
        low_csc.as_view(),
        low_csr.as_view(),
        up_csc.as_view(),
        up_csr.as_view(),
    ] {
        let n1 = compressed_hermitian_norm_1(view).unwrap();
        let n2 = compressed_hermitian_norm_1_with_scratch(view, MemStack::new(&mut nbuf)).unwrap();
        assert!((n1 - expected_norm).abs() < 1e-14);
        assert!((n2 - expected_norm).abs() < 1e-14);
    }

    // Verify solve_with_trans_in_place & solve_vec_with_trans_in_place across NoTrans, ConjTrans, Trans!
    let sym = SymbolicCholesky::analyze(
        full_csc.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut sbuf = MemBuffer::new(
        sym.factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym.solve_scratch_req::<Complex<f64>>(2, Executor::Seq)),
    );
    let chol = SparseCholesky::factor(
        full_csc.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let ldlt = SparseLdlt::factor(
        full_csc.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();

    let b_vec = [
        Complex::from_cartesian(1.0, -0.5),
        Complex::from_cartesian(-2.0, 1.5),
        Complex::from_cartesian(0.75, 2.25),
    ];
    let b_mat = Mat::from_fn(3, 2, |r, c| {
        b_vec[r] * Complex::from_cartesian(1.0 + c as f64, -0.5 * c as f64)
    });

    for trans in [ConjTrans::NoTrans, ConjTrans::ConjTrans, ConjTrans::Trans] {
        let mut xc = b_vec;
        let mut xl = b_vec;
        chol.solve_vec_with_scratch(
            VectorViewMut::from_slice(&mut xc),
            trans,
            Executor::Seq,
            MemStack::new(&mut sbuf).into(),
        )
        .unwrap();
        ldlt.solve_vec_with_scratch(
            VectorViewMut::from_slice(&mut xl),
            trans,
            Executor::Seq,
            MemStack::new(&mut sbuf).into(),
        )
        .unwrap();

        let err_c = sparse_componentwise_backward_error_trans(
            full_csc.as_view(),
            trans,
            VectorView::from_slice(&b_vec),
            VectorView::from_slice(&xc),
        )
        .unwrap();
        let err_l = sparse_componentwise_backward_error_trans(
            full_csc.as_view(),
            trans,
            VectorView::from_slice(&b_vec),
            VectorView::from_slice(&xl),
        )
        .unwrap();
        assert!(
            err_c < 1e-14,
            "SparseCholesky {trans:?} backward error: {err_c:e}"
        );
        assert!(
            err_l < 1e-14,
            "SparseLdlt {trans:?} backward error: {err_l:e}"
        );

        // Multi-RHS solve_with_trans_in_place
        let mut mc = b_mat.clone();
        let mut ml = b_mat.clone();
        chol.solve_with_scratch(
            mc.view_mut(),
            trans,
            Executor::Seq,
            MemStack::new(&mut sbuf).into(),
        )
        .unwrap();
        ldlt.solve_with_scratch(
            ml.view_mut(),
            trans,
            Executor::Seq,
            MemStack::new(&mut sbuf).into(),
        )
        .unwrap();
        for col in 0..2 {
            let bc: Vec<_> = (0..3).map(|r| b_mat[(r, col)]).collect();
            let sc: Vec<_> = (0..3).map(|r| mc[(r, col)]).collect();
            let sl: Vec<_> = (0..3).map(|r| ml[(r, col)]).collect();
            assert!(
                sparse_componentwise_backward_error_trans(
                    full_csc.as_view(),
                    trans,
                    VectorView::from_slice(&bc),
                    VectorView::from_slice(&sc),
                )
                .unwrap()
                    < 1e-14
            );
            assert!(
                sparse_componentwise_backward_error_trans(
                    full_csc.as_view(),
                    trans,
                    VectorView::from_slice(&bc),
                    VectorView::from_slice(&sl),
                )
                .unwrap()
                    < 1e-14
            );
        }
    }
}

#[test]
fn fp32_csr_rejects_bad_structure_before_multiplication() {
    use gemmstone_core::StructureError;
    assert!(matches!(
        Fp32Csr::new(1, vec![0, 1], vec![1], vec![2.0]),
        Err(SolveError::Structure(StructureError::IndexOutOfBounds {
            index: 1,
            bound: 1
        }))
    ));
    assert!(Fp32Csr::new(1, vec![0, 2], vec![0, 0], vec![1., 1.]).is_err());
    assert!(Fp32Csr::new(1, vec![0, 1], vec![0], vec![]).is_err());
    assert!(Fp32Csr::new(1, vec![0, 1], vec![0], vec![f32::NAN]).is_err());
    let csc = CompressedPattern::new(Major::Col, 1, 1, vec![0u32, 1], vec![0]).unwrap();
    assert!(Fp32Csr::from_pattern_and_values(csc, vec![4.]).is_err());
    let rectangular = CompressedPattern::new(Major::Row, 1, 2, vec![0u32, 1], vec![0]).unwrap();
    assert!(matches!(
        Fp32Csr::from_pattern_and_values(rectangular, vec![4.]),
        Err(SolveError::NonSquare)
    ));
}

#[test]
fn amg_rejects_an_invalid_level_before_writing() {
    let pattern = CompressedPattern::new(Major::Row, 1, 1, vec![0u32, 1], vec![0]).unwrap();
    let a = Fp32Csr::from_pattern_and_values(pattern, vec![4.]).unwrap();
    assert_eq!(a.inv_diag(), &[0.25]);
    let amg = Fp32AmgPreconditioner::build(a);
    let mut x = [9.];
    assert!(
        amg.solve_from_level_with_scratch(1, &[1.], &mut x, &mut AmgScratch::default())
            .is_err()
    );
    assert_eq!(x, [9.]);
}
