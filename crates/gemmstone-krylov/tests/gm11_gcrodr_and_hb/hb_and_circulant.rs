use super::*;

/// Build signed harmonic frequency indices `k_h` for `H` samples:
/// - Odd `H`:  `0, 1, ..., (H-1)/2, -(H-1)/2, ..., -1`
/// - Even `H`: `0, 1, ..., H/2 - 1, 0 (Nyquist), -(H/2 - 1), ..., -1`
///
/// Guarantees `k_{(-h) mod H} = -k_h` so `(F_Hᴴ ⊗ I) blkdiag(G_0 + j k_h ω_0 C_0) (F_H ⊗ I)`
/// is strictly real.
fn signed_harmonic_indices(h: usize) -> Vec<i64> {
    (0..h)
        .map(|idx| {
            if idx == 0 || (h.is_multiple_of(2) && idx == h / 2) {
                0
            } else if idx <= h / 2 {
                idx as i64
            } else {
                (idx as i64) - (h as i64)
            }
        })
        .collect()
}

/// Assemble the exact dense `(H * nb) × (H * nb)` block-circulant matrix
/// `C = (F_Hᴴ ⊗ I_{nb}) blkdiag(Λ_0, ..., Λ_{H-1}) (F_H ⊗ I_{nb})`.
fn assemble_block_circulant_complex<R: KernelReal>(lambdas: &[Mat<Complex<R>>]) -> Mat<Complex<R>> {
    let h = lambdas.len();
    let nb = lambdas[0].nrows();
    let n = h * nb;
    let inv_h = KernelScalar::div_fast(R::ONE, R::from_f64(h as f64));

    // Block `(t, s)` of `C` is `C_{t - s} = (1 / H) sum_{k=0}^{H-1} exp(+j 2π k (t - s) / H) Λ_k`.
    let mut first_col_blocks: Vec<Mat<Complex<R>>> = Vec::with_capacity(h);

    for d in 0..h {
        let mut blk = Mat::<Complex<R>>::zeros(nb, nb);

        for (k, lam_k) in lambdas.iter().enumerate() {
            let angle = R::from_f64(core::f64::consts::TAU * ((k * d) as f64) / (h as f64));
            let (s, c) = Elementary::sin_cos(angle);
            let w = Complex::new(c, s).scale(inv_h);

            for r in 0..nb {
                for col in 0..nb {
                    blk[(r, col)] = Arithmetic::mul_add(w, lam_k[(r, col)], blk[(r, col)]);
                }
            }
        }

        first_col_blocks.push(blk);
    }

    let mut full = Mat::<Complex<R>>::zeros(n, n);

    for t in 0..h {
        for s in 0..h {
            let d = (t + h - s) % h;
            let blk = &first_col_blocks[d];

            for r in 0..nb {
                for c in 0..nb {
                    full[(t * nb + r, s * nb + c)] = blk[(r, c)];
                }
            }
        }
    }

    full
}

/// Build realistic non-symmetric LTI circuit matrices `(G_0, C_0)` of size `nb × nb`
/// (grounded conductances + ladder resistors + asymmetric transconductances + coupling caps).
fn build_lti_circuit_matrices(nb: usize) -> (Mat<f64>, Mat<f64>) {
    let mut g0 = Mat::zeros(nb, nb);
    let mut c0 = Mat::zeros(nb, nb);

    for i in 0..nb {
        // Grounded conductance + capacitance (with spread across nodes for nontrivial condition number).
        g0[(i, i)] = 0.05 + 0.15 * ((i % 4) as f64);
        c0[(i, i)] = 1.2 + 0.35 * ((i % 3) as f64);

        if i + 1 < nb {
            let g_link = 0.4;
            g0[(i, i)] += g_link;
            g0[(i + 1, i + 1)] += g_link;
            g0[(i, i + 1)] -= g_link;
            g0[(i + 1, i)] -= g_link;

            // Asymmetric transistor transconductance stage g_m (makes G_0 genuinely non-symmetric).
            let gm = 0.25 + 0.05 * ((i % 3) as f64);
            g0[(i + 1, i)] += gm;

            // Coupling capacitance.
            let c_link = 0.25;
            c0[(i, i)] += c_link;
            c0[(i + 1, i + 1)] += c_link;
            c0[(i, i + 1)] -= c_link;
            c0[(i + 1, i)] -= c_link;
        }
    }

    // Add feedback branch across circuit.
    if nb >= 4 {
        g0[(0, nb - 1)] += 0.18;
        g0[(nb - 1, 1)] -= 0.14;
    }

    (g0, c0)
}

#[test]
fn hb_real_and_complex_circulant_preconditioners_invert_lti_and_accelerate_nonlinear_hb() {
    let h = 8usize;
    let nb = 16usize;
    let n = h * nb; // 128 unknowns
    let omega0 = 2.5_f64;

    let (g0, c0) = build_lti_circuit_matrices(nb);
    let k_indices = signed_harmonic_indices(h);

    // Frequency-domain blocks Λ_h = G_0 + j k_h ω_0 C_0 and their exact dense LU factorizations.
    let mut lambdas = Vec::with_capacity(h);
    let mut solvers = Vec::with_capacity(h);

    for &kh in &k_indices {
        let lam = Mat::from_fn(nb, nb, |r, c| {
            Complex64::new(g0[(r, c)], (kh as f64) * omega0 * c0[(r, c)])
        });
        solvers.push(DenseLuPrecond::from_mat(&lam));
        lambdas.push(lam);
    }

    let c_circ_complex = assemble_block_circulant_complex(&lambdas);

    // Verify block-circulant matrix is strictly real (imaginary part ~ machine zero).
    let mut max_im = 0.0_f64;
    for r in 0..n {
        for c in 0..n {
            max_im = max_im.max(c_circ_complex[(r, c)].im.abs());
        }
    }
    assert!(
        max_im < 1e-13,
        "expected real LTI block-circulant operator, max |im| = {max_im:.3e}"
    );

    let c_circ_real = Mat::from_fn(n, n, |r, c| c_circ_complex[(r, c)].re);

    let complex_precond = CirculantBlockPreconditioner::<f64, _>::try_new(solvers.clone()).unwrap();
    let real_precond = RealCirculantBlockPreconditioner::<f64, _>::try_new(solvers).unwrap();

    assert_eq!(complex_precond.dim(), n);
    assert_eq!(complex_precond.num_harmonics(), h);
    assert_eq!(complex_precond.block_dim(), nb);
    assert_eq!(real_precond.dim(), n);

    let mut rng = TestRng::new(0x4842_5150_5353_0008);
    let rhs_real: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let rhs_complex: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();

    let pool = ScopedPool::new(4);
    let par_exec = pool.executor();

    // (A) Exact LTI block-circulant part is inverted in 1 iteration (< 1e-13) by both
    // RealCirculantBlockPreconditioner and CirculantBlockPreconditioner!
    {
        let mut x_r = vec![0.0_f64; n];
        let mut buf_r = MemBuffer::new(Gmres::scratch_req(
            &c_circ_real,
            &real_precond,
            10,
            par_exec,
        ));
        let out_r = Gmres::solve_in_place(
            &c_circ_real,
            &real_precond,
            VectorView::from_slice(&rhs_real),
            VectorViewMut::from_slice(&mut x_r),
            IterativeOptions::default()
                .with_restart(10)
                .with_rtol(1e-13),
            par_exec,
            &mut buf_r,
        )
        .unwrap();
        assert!(out_r.is_converged());
        assert_eq!(
            out_r.iterations(),
            1,
            "expected 1 iteration on exact real LTI block-circulant, got {}",
            out_r.iterations()
        );
        assert!(rel_residual(&c_circ_real, &x_r, &rhs_real) < 1e-13);

        let mut x_c = vec![Complex64::ZERO; n];
        let mut buf_c = MemBuffer::new(Gmres::scratch_req(
            &c_circ_complex,
            &complex_precond,
            10,
            par_exec,
        ));
        let out_c = Gmres::solve_in_place(
            &c_circ_complex,
            &complex_precond,
            VectorView::from_slice(&rhs_complex),
            VectorViewMut::from_slice(&mut x_c),
            IterativeOptions::default()
                .with_restart(10)
                .with_rtol(1e-13),
            par_exec,
            &mut buf_c,
        )
        .unwrap();
        assert!(out_c.is_converged());
        assert_eq!(
            out_c.iterations(),
            1,
            "expected 1 iteration on exact complex LTI block-circulant, got {}",
            out_c.iterations()
        );
        assert!(rel_residual(&c_circ_complex, &x_c, &rhs_complex) < 1e-13);
    }

    // (B) Construct realistic modulated nonlinear HB Jacobian J = C_circ + eps * J_mod
    // where J_mod is a periodic time-varying nonlinear transconductance modulation g_m(t).
    let eps_mod = 0.12_f64;
    let mut j_hb_real = c_circ_real.clone();

    for t in 0..h {
        let phi = std::f64::consts::TAU * (t as f64) / (h as f64);
        let m1 = phi.cos();
        let m2 = (2.0 * phi).sin();
        let base = t * nb;

        for i in 0..nb {
            j_hb_real[(base + i, base + i)] += eps_mod * (0.6 * m1 + 0.25 * m2);
            if i + 1 < nb {
                j_hb_real[(base + i + 1, base + i)] += eps_mod * (0.45 * m1 - 0.2 * m2);
            }
            if i + 2 < nb {
                j_hb_real[(base + i, base + i + 2)] += eps_mod * 0.2 * m2;
            }
        }
    }

    let j_hb_complex = Mat::from_fn(n, n, |r, c| Complex64::new(j_hb_real[(r, c)], 0.0));

    // Unpreconditioned GMRES needs > 50 iterations on J_HB.
    let id_real = IdentityPreconditioner::new(n);
    let mut x_unprec = vec![0.0_f64; n];
    let mut buf_unprec =
        MemBuffer::new(Gmres::scratch_req(&j_hb_real, &id_real, 30, Executor::Seq));
    let out_unprec = Gmres::solve_in_place(
        &j_hb_real,
        &id_real,
        VectorView::from_slice(&rhs_real),
        VectorViewMut::from_slice(&mut x_unprec),
        IterativeOptions::default()
            .with_restart(30)
            .with_max_iterations(600)
            .with_rtol(1e-11),
        Executor::Seq,
        &mut buf_unprec,
    )
    .unwrap();
    assert!(
        out_unprec.iterations() > 50,
        "expected unpreconditioned GMRES on HB Jacobian to take > 50 iters, got {}",
        out_unprec.iterations()
    );

    // Preconditioned GMRES with RealCirculantBlockPreconditioner converges in < 10 iterations!
    let mut x_prec_gmres = vec![0.0_f64; n];
    let mut buf_prec = MemBuffer::new(Gmres::scratch_req(&j_hb_real, &real_precond, 20, par_exec));
    let out_prec_gmres = Gmres::solve_in_place(
        &j_hb_real,
        &real_precond,
        VectorView::from_slice(&rhs_real),
        VectorViewMut::from_slice(&mut x_prec_gmres),
        IterativeOptions::default()
            .with_restart(20)
            .with_rtol(1e-11),
        par_exec,
        &mut buf_prec,
    )
    .unwrap();
    assert!(out_prec_gmres.is_converged());
    assert!(
        out_prec_gmres.iterations() < 10,
        "expected real HB-preconditioned GMRES < 10 iters, got {}",
        out_prec_gmres.iterations()
    );
    assert!(rel_residual(&j_hb_real, &x_prec_gmres, &rhs_real) < 1e-11);

    // Preconditioned GCRO-DR with RealCirculantBlockPreconditioner converges in < 10 iterations!
    let mut gcro_real = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(20)
            .with_recycle_dim(6)
            .with_rtol(1e-11),
    );
    let mut x_prec_gcro = vec![0.0_f64; n];
    let mut buf_gcro = MemBuffer::new(GcroDr::<f64>::scratch_req(
        &j_hb_real,
        &real_precond,
        par_exec,
    ));
    let out_prec_gcro = gcro_real
        .solve_in_place(
            &j_hb_real,
            &real_precond,
            VectorView::from_slice(&rhs_real),
            VectorViewMut::from_slice(&mut x_prec_gcro),
            par_exec,
            &mut buf_gcro,
        )
        .unwrap();
    assert!(out_prec_gcro.is_converged());
    assert!(
        out_prec_gcro.iterations() < 10,
        "expected real HB-preconditioned GCRO-DR < 10 iters, got {}",
        out_prec_gcro.iterations()
    );
    assert!(rel_residual(&j_hb_real, &x_prec_gcro, &rhs_real) < 1e-11);

    // Complex CirculantBlockPreconditioner with GMRES & GCRO-DR converges in < 10 iterations!
    let mut x_c_gmres = vec![Complex64::ZERO; n];
    let mut buf_c_gmres = MemBuffer::new(Gmres::scratch_req(
        &j_hb_complex,
        &complex_precond,
        20,
        par_exec,
    ));
    let out_c_gmres = Gmres::solve_in_place(
        &j_hb_complex,
        &complex_precond,
        VectorView::from_slice(&rhs_complex),
        VectorViewMut::from_slice(&mut x_c_gmres),
        IterativeOptions::default()
            .with_restart(20)
            .with_rtol(1e-11),
        par_exec,
        &mut buf_c_gmres,
    )
    .unwrap();
    assert!(out_c_gmres.is_converged());
    assert!(
        out_c_gmres.iterations() < 10,
        "expected complex HB-preconditioned GMRES < 10 iters, got {}",
        out_c_gmres.iterations()
    );
    assert!(rel_residual(&j_hb_complex, &x_c_gmres, &rhs_complex) < 1e-11);

    eprintln!(
        "[HB H=8 nb=16 N=128] unprecond GMRES={} iters | RealCirc GMRES={} iters, GCRO-DR={} iters | ComplexCirc GMRES={} iters",
        out_unprec.iterations(),
        out_prec_gmres.iterations(),
        out_prec_gcro.iterations(),
        out_c_gmres.iterations(),
    );

    // Verify InsufficientScratch handling on both circulant preconditioners.
    let mut tiny_buf = MemBuffer::new(StackReq::new::<u8>(16));
    let mut z_real_tmp = vec![0.0_f64; n];
    assert!(matches!(
        real_precond.apply(
            VectorView::from_slice(&rhs_real),
            VectorViewMut::from_slice(&mut z_real_tmp),
            par_exec,
            MemStack::new(&mut tiny_buf),
        ),
        Err(SolveError::InsufficientScratch { .. })
    ));

    let mut z_cplx_tmp = vec![Complex64::ZERO; n];
    assert!(matches!(
        complex_precond.apply(
            VectorView::from_slice(&rhs_complex),
            VectorViewMut::from_slice(&mut z_cplx_tmp),
            par_exec,
            MemStack::new(&mut tiny_buf),
        ),
        Err(SolveError::InsufficientScratch { .. })
    ));

    // (C) Parallel vs Sequential parity + exact Trans / ConjTrans checks on RealCirculantBlockPreconditioner!
    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut z_seq = vec![0.0_f64; n];
        let mut z_par = vec![0.0_f64; n];
        let mut s_buf = MemBuffer::new(real_precond.apply_scratch_req(Executor::Seq));
        let mut p_buf = MemBuffer::new(real_precond.apply_scratch_req(par_exec));

        real_precond
            .apply_trans(
                trans,
                VectorView::from_slice(&rhs_real),
                VectorViewMut::from_slice(&mut z_seq),
                Executor::Seq,
                MemStack::new(&mut s_buf),
            )
            .unwrap();

        real_precond
            .apply_trans(
                trans,
                VectorView::from_slice(&rhs_real),
                VectorViewMut::from_slice(&mut z_par),
                par_exec,
                MemStack::new(&mut p_buf),
            )
            .unwrap();

        for i in 0..n {
            assert!(
                (z_seq[i] - z_par[i]).abs() < 1e-13,
                "RealCirculant par vs seq mismatch for {trans:?} at {i}"
            );
        }

        let mut check = vec![0.0_f64; n];
        let mut op_buf = MemBuffer::new(c_circ_real.apply_scratch_req(Executor::Seq));
        c_circ_real
            .view()
            .apply_trans(
                trans,
                VectorView::from_slice(&z_par),
                VectorViewMut::from_slice(&mut check),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut op_buf),
            )
            .unwrap();

        for i in 0..n {
            assert!(
                (check[i] - rhs_real[i]).abs() < 1e-12,
                "RealCirculant op(C) * op(M⁻¹) != I for {trans:?} at {i}"
            );
        }
    }
}

#[test]
fn circulant_complex_non_hermitian_trans_vs_conj_trans_odd_and_fft_sizes() {
    // Test both odd H = 7 (direct DFT path) and power-of-2 H = 16 (radix-2 FFT path) on
    // general complex non-Hermitian, non-symmetric block-circulant matrices where Cᵀ ≠ Cᴴ!
    let pool = ScopedPool::new(4);
    let par_exec = pool.executor();
    let mut rng = TestRng::new(0x1122_3344_5566_7788);

    for (h, nb) in [(7usize, 4usize), (16usize, 3usize)] {
        let n = h * nb;
        let mut lambdas = Vec::with_capacity(h);
        let mut solvers = Vec::with_capacity(h);

        for k in 0..h {
            // Distinct non-symmetric, non-Hermitian complex blocks Λ_k (no conjugate symmetry).
            let lam = Mat::from_fn(nb, nb, |r, c| {
                if r == c {
                    Complex64::new(
                        4.0 + 0.3 * (k as f64) + 0.4 * (r as f64),
                        1.5 - 0.25 * (k as f64),
                    )
                } else {
                    Complex64::new(0.35 * rng.next_f64(), 0.3 * rng.next_f64())
                }
            });
            solvers.push(DenseLuPrecond::from_mat(&lam));
            lambdas.push(lam);
        }

        let c_full = assemble_block_circulant_complex(&lambdas);
        let precond = CirculantBlockPreconditioner::<f64, _>::try_new(solvers).unwrap();

        let rhs: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
            .collect();

        let mut z_trans = vec![Complex64::ZERO; n];
        let mut z_conj = vec![Complex64::ZERO; n];

        for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut z_seq = vec![Complex64::ZERO; n];
            let mut z_par = vec![Complex64::ZERO; n];
            let mut s_buf = MemBuffer::new(precond.apply_scratch_req(Executor::Seq));
            let mut p_buf = MemBuffer::new(precond.apply_scratch_req(par_exec));

            precond
                .apply_trans(
                    trans,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut z_seq),
                    Executor::Seq,
                    MemStack::new(&mut s_buf),
                )
                .unwrap();

            precond
                .apply_trans(
                    trans,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut z_par),
                    par_exec,
                    MemStack::new(&mut p_buf),
                )
                .unwrap();

            for i in 0..n {
                assert!(
                    (z_seq[i] - z_par[i]).abs() < 1e-13,
                    "Complex circulant par vs seq mismatch (H={h}, {trans:?}) at {i}"
                );
            }

            let mut check = vec![Complex64::ZERO; n];
            let mut op_buf = MemBuffer::new(c_full.apply_scratch_req(Executor::Seq));
            c_full
                .view()
                .apply_trans(
                    trans,
                    VectorView::from_slice(&z_par),
                    VectorViewMut::from_slice(&mut check),
                    Accum::Replace,
                    Complex64::ONE,
                    Executor::Seq,
                    MemStack::new(&mut op_buf),
                )
                .unwrap();

            for i in 0..n {
                assert!(
                    (check[i] - rhs[i]).abs() < 1e-12,
                    "Complex circulant op(C) * op(M⁻¹) != I (H={h}, {trans:?}) at {i}"
                );
            }

            if matches!(trans, ConjTrans::Trans) {
                z_trans = z_par;
            } else if matches!(trans, ConjTrans::ConjTrans) {
                z_conj = z_par;
            }
        }

        // Confirm Trans and ConjTrans genuinely differ for this complex non-Hermitian operator.
        let diff_sq: f64 = z_trans
            .iter()
            .zip(&z_conj)
            .map(|(&a, &b)| (a - b).abs_sq())
            .sum();
        assert!(
            diff_sq.sqrt() > 1e-2,
            "expected Trans and ConjTrans outputs to be distinct on complex non-Hermitian C (H={h})"
        );
    }

    // Also verify f32 / Complex32 parity for RealCirculantBlockPreconditioner & CirculantBlockPreconditioner.
    let h = 5usize;
    let nb = 4usize;
    let n = h * nb;
    let k_indices = signed_harmonic_indices(h);
    let (g0_64, c0_64) = build_lti_circuit_matrices(nb);

    let mut lambdas_32 = Vec::with_capacity(h);
    let mut solvers_32 = Vec::with_capacity(h);
    for &kh in &k_indices {
        let lam = Mat::from_fn(nb, nb, |r, c| {
            Complex32::new(
                g0_64[(r, c)] as f32,
                (kh as f32) * 1.8_f32 * (c0_64[(r, c)] as f32),
            )
        });
        solvers_32.push(DenseLuPrecond::from_mat(&lam));
        lambdas_32.push(lam);
    }

    let c32_complex = assemble_block_circulant_complex(&lambdas_32);
    let c32_real = Mat::from_fn(n, n, |r, c| c32_complex[(r, c)].re);
    let precond_r32 = RealCirculantBlockPreconditioner::<f32, _>::try_new(solvers_32).unwrap();

    let rhs_r32: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();
    let mut z_r32 = vec![0.0_f32; n];
    let mut buf_r32 = MemBuffer::new(precond_r32.apply_scratch_req(par_exec));

    precond_r32
        .apply(
            VectorView::from_slice(&rhs_r32),
            VectorViewMut::from_slice(&mut z_r32),
            par_exec,
            MemStack::new(&mut buf_r32),
        )
        .unwrap();

    let mut check_r32 = vec![0.0_f32; n];
    let mut op_buf32 = MemBuffer::new(c32_real.apply_scratch_req(Executor::Seq));
    c32_real
        .apply(
            VectorView::from_slice(&z_r32),
            VectorViewMut::from_slice(&mut check_r32),
            Accum::Replace,
            1.0_f32,
            Executor::Seq,
            MemStack::new(&mut op_buf32),
        )
        .unwrap();

    for i in 0..n {
        assert!(
            (check_r32[i] - rhs_r32[i]).abs() < 1e-4,
            "RealCirculant f32 mismatch at {i}: got {}, expected {}",
            check_r32[i],
            rhs_r32[i]
        );
    }
}

// ---------------------------------------------------------------------------
// 6. Odd recycle_dim 2x2 Conjugate-Block Retention & solve_same_operator_in_place
// ---------------------------------------------------------------------------

#[test]
fn gcrodr_odd_recycle_dim_retains_dominant_2x2_conjugate_blocks() {
    let n = 48usize;
    let mut a = Mat::<f64>::zeros(n, n);

    // Purely complex-conjugate dominant small eigenvalues (no small real eigenvalues!):
    // Pair 1: 0.010 +/- 0.018i, Pair 2: 0.025 +/- 0.030i.
    a[(0, 0)] = 0.010;
    a[(0, 1)] = 0.018;
    a[(1, 0)] = -0.018;
    a[(1, 1)] = 0.010;

    a[(2, 2)] = 0.025;
    a[(2, 3)] = 0.030;
    a[(3, 2)] = -0.030;
    a[(3, 3)] = 0.025;

    // Remaining eigenvalues are all complex conjugate pairs in [5.0, 12.0] so EVERY Schur block
    // is 2x2 (previously odd k_want = 1 would have dropped ALL blocks -> recycled_dim() == 0!).
    for pair in 2..(n / 2) {
        let i = 2 * pair;
        let re = 5.0 + 7.0 * ((pair - 2) as f64) / ((n / 2 - 2).max(1) as f64);
        let im = 0.8 + 0.1 * ((pair % 5) as f64);
        a[(i, i)] = re;
        a[(i, i + 1)] = im;
        a[(i + 1, i)] = -im;
        a[(i + 1, i + 1)] = re;
    }

    // Apply orthogonal mixing so the invariant subspace is non-axis-aligned.
    for step in 0..n {
        let j = (step * 19 + 7) % n;
        if step == j {
            continue;
        }
        let (s, c) = (0.31 + 0.07 * ((step % 5) as f64)).sin_cos();

        for col in 0..n {
            let v0 = a[(step, col)];
            let v1 = a[(j, col)];
            a[(step, col)] = c * v0 + s * v1;
            a[(j, col)] = -s * v0 + c * v1;
        }
        for row in 0..n {
            let v0 = a[(row, step)];
            let v1 = a[(row, j)];
            a[(row, step)] = c * v0 + s * v1;
            a[(row, j)] = -s * v0 + c * v1;
        }
    }

    let precond = IdentityPreconditioner::new(n);
    let mut rng = TestRng::new(0x0dd2_2222_cafe_1234);
    let b1: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let b2: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();

    // Case 1: recycle_dim = 1 (odd) with subspace_dim = 16 -> expands to k_eff = 2 retaining the
    // dominant 2x2 conjugate pair instead of dropping it!
    let mut solver1 = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(16)
            .with_recycle_dim(1)
            .with_max_iterations(400)
            .with_rtol(1e-11),
    );
    let x1 = solver1
        .solve(&a, &precond, VectorView::from_slice(&b1))
        .unwrap();
    assert!(rel_residual(&a, x1.as_slice(), &b1) < 1e-10);
    assert_eq!(
        solver1.recycled_dim(),
        2,
        "odd recycle_dim = 1 must expand to 2 to retain dominant 2x2 conjugate block"
    );
    verify_gcrodr_invariants(&solver1, &a, &precond, 1e-11);

    // Second solve preserves the 2-column recycled block without truncating it back to 1.
    let x1_b2 = solver1
        .solve(&a, &precond, VectorView::from_slice(&b2))
        .unwrap();
    assert!(rel_residual(&a, x1_b2.as_slice(), &b2) < 1e-10);
    assert_eq!(solver1.recycled_dim(), 2);
    verify_gcrodr_invariants(&solver1, &a, &precond, 1e-11);

    // Case 2: recycle_dim = 3 (odd) with subspace_dim = 16 -> expands to k_eff = 4 retaining BOTH
    // dominant 2x2 conjugate pairs!
    let mut solver3 = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(16)
            .with_recycle_dim(3)
            .with_max_iterations(400)
            .with_rtol(1e-11),
    );
    let x3 = solver3
        .solve(&a, &precond, VectorView::from_slice(&b1))
        .unwrap();
    assert!(rel_residual(&a, x3.as_slice(), &b1) < 1e-10);
    assert_eq!(
        solver3.recycled_dim(),
        4,
        "odd recycle_dim = 3 must expand to 4 to retain both dominant 2x2 conjugate blocks"
    );
    verify_gcrodr_invariants(&solver3, &a, &precond, 1e-11);
}

#[test]
fn gcrodr_solve_same_operator_in_place_parity_and_matvec_savings() {
    struct CountingPrecond<'a, T: KernelScalar, P: Preconditioner<T>> {
        inner: &'a P,
        applies: AtomicUsize,
        _marker: std::marker::PhantomData<fn(T) -> T>,
    }

    impl<'a, T: KernelScalar, P: Preconditioner<T>> CountingPrecond<'a, T, P> {
        fn new(inner: &'a P) -> Self {
            Self {
                inner,
                applies: AtomicUsize::new(0),
                _marker: std::marker::PhantomData,
            }
        }

        fn applies(&self) -> usize {
            self.applies.load(Ordering::Relaxed)
        }
    }

    impl<T: KernelScalar, P: Preconditioner<T>> Preconditioner<T> for CountingPrecond<'_, T, P> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
            self.inner.apply_scratch_req(exec)
        }

        fn apply(
            &self,
            r: VectorView<'_, T>,
            z: VectorViewMut<'_, T>,
            exec: Executor<'_>,
            scratch: &mut MemStack,
        ) -> Result<(), SolveError> {
            self.applies.fetch_add(1, Ordering::Relaxed);
            self.inner.apply(r, z, exec, scratch)
        }
    }

    // 1. Real f64 multi-RHS with exact same (A, M).
    let n = 120usize;
    let (a, _) = build_clustered_small_real_matrix(n);
    let jacobi = JacobiPrecond::from_mat(&a);
    let mut rng = TestRng::new(0x5a3e_0b01_1234_5678);
    let rhs_list: Vec<Vec<f64>> = (0..4)
        .map(|_| (0..n).map(|_| rng.next_f64()).collect())
        .collect();

    let opts = GcroDrOptions::default()
        .with_subspace_dim(22)
        .with_recycle_dim(8)
        .with_max_iterations(800)
        .with_rtol(1e-11);

    let mut solver_ref = GcroDr::<f64>::new(opts);
    let mut solver_fast = GcroDr::<f64>::new(opts);

    // Warm up both solvers identically on rhs_list[0].
    let _ = solver_ref
        .solve(&a, &jacobi, VectorView::from_slice(&rhs_list[0]))
        .unwrap();
    let _ = solver_fast
        .solve(&a, &jacobi, VectorView::from_slice(&rhs_list[0]))
        .unwrap();

    let k_recycled = solver_fast.recycled_dim();
    assert!(k_recycled >= 8);
    assert_eq!(solver_ref.recycled_dim(), k_recycled);

    let mut fast_buf =
        MemBuffer::new(solver_fast.solve_same_operator_scratch_req(&a, &jacobi, Executor::Seq));

    // Verify undersized fixed stack returns InsufficientScratch cleanly.
    let mut tiny_buf = MemBuffer::new(StackReq::new::<u8>(16));
    let mut x_tiny = vec![0.0_f64; n];
    let err = solver_fast
        .solve_same_operator_in_place(
            &a,
            &jacobi,
            VectorView::from_slice(&rhs_list[1]),
            VectorViewMut::from_slice(&mut x_tiny),
            Executor::Seq,
            MemStack::new(&mut tiny_buf),
        )
        .unwrap_err();
    assert!(matches!(err, SolveError::InsufficientScratch { .. }));

    // Compare solve_in_place vs solve_same_operator_in_place on rhs_list[1..4].
    for (idx, rhs) in rhs_list.iter().enumerate().skip(1) {
        let k_before = solver_fast.recycled_dim();

        let ref_op = CountingOp::new(&a);
        let ref_p = CountingPrecond::new(&jacobi);
        let mut x_ref = vec![0.0_f64; n];
        let mut ref_buf =
            MemBuffer::new(GcroDr::<f64>::scratch_req(&ref_op, &ref_p, Executor::Seq));
        let out_ref = solver_ref
            .solve_in_place(
                &ref_op,
                &ref_p,
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(&mut x_ref),
                Executor::Seq,
                &mut ref_buf,
            )
            .unwrap();

        let fast_op = CountingOp::new(&a);
        let fast_p = CountingPrecond::new(&jacobi);
        let mut x_fast = vec![0.0_f64; n];
        let out_fast = solver_fast
            .solve_same_operator_in_place(
                &fast_op,
                &fast_p,
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(&mut x_fast),
                Executor::Seq,
                MemStack::new(&mut fast_buf),
            )
            .unwrap();

        assert!(out_ref.is_converged() && out_fast.is_converged());
        assert!(rel_residual(&a, &x_fast, rhs) < 1e-10);
        verify_gcrodr_invariants(&solver_fast, &a, &jacobi, 1e-10);

        // Solution parity between standard and same-operator fast path.
        let mut diff_sq = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        for i in 0..n {
            diff_sq += (x_ref[i] - x_fast[i]).powi(2);
            norm_sq += x_ref[i].powi(2);
        }
        let sol_diff = (diff_sq / norm_sq.max(1.0)).sqrt();
        assert!(
            sol_diff < 1e-9,
            "RHS {idx}: solution parity diff = {sol_diff:.3e}"
        );

        // Same-operator fast path skips `k_before` SpMVs and `k_before` preconditioner applies!
        if idx == 1 {
            assert_eq!(
                out_fast.iterations(),
                out_ref.iterations(),
                "RHS 1 expected identical iteration counts"
            );
            assert_eq!(
                fast_op.matvecs() + k_before,
                ref_op.matvecs(),
                "expected exactly k={k_before} fewer LinOp::apply calls: fast={}, ref={}",
                fast_op.matvecs(),
                ref_op.matvecs()
            );
            assert_eq!(
                fast_p.applies() + k_before,
                ref_p.applies(),
                "expected exactly k={k_before} fewer Preconditioner::apply calls: fast={}, ref={}",
                fast_p.applies(),
                ref_p.applies()
            );
        } else {
            assert!(
                fast_op.matvecs() + k_before <= ref_op.matvecs() + 2,
                "RHS {idx}: expected ~k={k_before} fewer matvecs: fast={}, ref={}",
                fast_op.matvecs(),
                ref_op.matvecs()
            );
        }
    }

    // 2. Complex64 multi-RHS with exact same (A, M).
    let nc = 60usize;
    let ac = Mat::from_fn(nc, nc, |r, c| {
        if r == c {
            if r < 6 {
                Complex64::new(0.05 + 0.02 * (r as f64), 0.03 * ((r as f64) - 2.5))
            } else {
                Complex64::new(4.0 + 0.1 * (r as f64), 0.4)
            }
        } else if c == r + 1 {
            Complex64::new(0.3, -0.15)
        } else if r == c + 1 {
            Complex64::new(-0.25, 0.12)
        } else {
            Complex64::ZERO
        }
    });
    let pc = JacobiPrecond::from_mat(&ac);
    let bc1: Vec<Complex64> = (0..nc)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();
    let bc2: Vec<Complex64> = (0..nc)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();

    let c_opts = GcroDrOptions::default()
        .with_subspace_dim(18)
        .with_recycle_dim(6)
        .with_rtol(1e-11);
    let mut c_ref = GcroDr::<Complex64>::new(c_opts);
    let mut c_fast = GcroDr::<Complex64>::new(c_opts);
    let _ = c_ref.solve(&ac, &pc, VectorView::from_slice(&bc1)).unwrap();
    let _ = c_fast
        .solve(&ac, &pc, VectorView::from_slice(&bc1))
        .unwrap();

    let kc = c_fast.recycled_dim();
    assert_eq!(kc, 6);

    let c_ref_op = CountingOp::new(&ac);
    let mut xc_ref = vec![Complex64::ZERO; nc];
    let mut c_ref_buf = MemBuffer::new(GcroDr::<Complex64>::scratch_req(
        &c_ref_op,
        &pc,
        Executor::Seq,
    ));
    let out_c_ref = c_ref
        .solve_in_place(
            &c_ref_op,
            &pc,
            VectorView::from_slice(&bc2),
            VectorViewMut::from_slice(&mut xc_ref),
            Executor::Seq,
            &mut c_ref_buf,
        )
        .unwrap();

    let c_fast_op = CountingOp::new(&ac);
    let mut xc_fast = vec![Complex64::ZERO; nc];
    let mut c_fast_buf =
        MemBuffer::new(c_fast.solve_same_operator_scratch_req(&c_fast_op, &pc, Executor::Seq));
    let out_c_fast = c_fast
        .solve_same_operator_in_place(
            &c_fast_op,
            &pc,
            VectorView::from_slice(&bc2),
            VectorViewMut::from_slice(&mut xc_fast),
            Executor::Seq,
            MemStack::new(&mut c_fast_buf),
        )
        .unwrap();

    assert!(out_c_ref.is_converged() && out_c_fast.is_converged());
    assert_eq!(out_c_fast.iterations(), out_c_ref.iterations());
    assert_eq!(c_fast_op.matvecs() + kc, c_ref_op.matvecs());
    assert!(rel_residual(&ac, &xc_fast, &bc2) < 1e-10);
    verify_gcrodr_invariants(&c_fast, &ac, &pc, 1e-10);
}
