//! `GM22` parity, determinism, latency-hiding (`PipelinedCg`, `PipelinedGmres`, `CaGmres`),
//! `DeviceVectorSpace` solvers (`DeviceCg`, `DeviceGmres`, `DeviceBlockGmres`, `DeviceLanczos`,
//! `DeviceKrylovSchur`), and BLAS-3 `apply_block` verification tests.

use gemmstone_core::{
    Accum, Complex64, ConjTrans, CpuVectorSpace, DeterministicBackend,
    DeviceIdentityPreconditioner, DeviceVectorSpace, Executor, FnPreconditioner,
    IdentityPreconditioner, LinOp, MatrixView, MemBuffer, MemStack, Scratch, StackReq, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{
    CaBasisKind, CaGmres, CaGmresOptions, Cg, DeviceBlockGmres, DeviceCg, DeviceGmres,
    DeviceKrylovSchur, DeviceLanczos, EigenWhich, Gmres, IterativeOptions, KrylovSchur,
    KrylovSchurOptions, PipelinedCg, PipelinedCgOptions, PipelinedGmres, PipelinedGmresOptions,
    SparseEigenOptions, thick_restart_lanczos,
};
use gemmstone_matrix::{Mat, OpView};

fn build_spd_tridiag(n: usize, diag: f64, off: f64) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        a[(i, i)] = diag + 0.02 * (i as f64);

        if i + 1 < n {
            a[(i, i + 1)] = off;
            a[(i + 1, i)] = off;
        }
    }

    a
}

fn build_nonsym_conv_diff(n: usize) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        a[(i, i)] = 4.2 + 0.015 * (i as f64);

        if i + 1 < n {
            a[(i, i + 1)] = -1.35;
            a[(i + 1, i)] = -0.65;
        }

        if i + 2 < n {
            a[(i, i + 2)] = 0.12;
        }
    }

    a
}

fn build_indefinite_nonsym(n: usize) -> Mat<f64> {
    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        a[(i, i)] = sign * (3.5 + 0.03 * (i as f64));

        if i + 1 < n {
            a[(i, i + 1)] = 0.85;
            a[(i + 1, i)] = -0.45;
        }
    }

    a
}

fn build_hpd_complex(n: usize) -> Mat<Complex64> {
    let mut a = Mat::<Complex64>::zeros(n, n);

    for i in 0..n {
        a[(i, i)] = Complex64::new(5.0 + 0.04 * (i as f64), 0.0);

        if i + 1 < n {
            a[(i, i + 1)] = Complex64::new(-0.7, 0.35);
            a[(i + 1, i)] = Complex64::new(-0.7, -0.35);
        }
    }

    a
}

fn rel_residual_f64(a: &Mat<f64>, x: &[f64], b: &[f64]) -> f64 {
    let n = b.len();
    let mut r_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..n {
        let mut ax_i = 0.0_f64;

        for j in 0..n {
            ax_i += a[(i, j)] * x[j];
        }

        let diff = b[i] - ax_i;
        r_sq += diff * diff;
        b_sq += b[i] * b[i];
    }

    (r_sq / b_sq.max(1e-300)).sqrt()
}

fn rel_residual_c64(a: &Mat<Complex64>, x: &[Complex64], b: &[Complex64]) -> f64 {
    let n = b.len();
    let mut r_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..n {
        let mut ax_i = Complex64::new(0.0, 0.0);

        for j in 0..n {
            ax_i += a[(i, j)] * x[j];
        }

        let diff = b[i] - ax_i;
        r_sq += diff.norm_sqr();
        b_sq += b[i].norm_sqr();
    }

    (r_sq / b_sq.max(1e-300)).sqrt()
}

fn max_abs_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

#[test]
fn pipelined_cg_matches_classic_cg_on_real_spd_and_complex_hpd() {
    let n = 64usize;
    let a = build_spd_tridiag(n, 4.0, -1.0);
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin() + 1.0).collect();
    let inv_diag: Vec<f64> = (0..n).map(|i| 1.0 / a[(i, i)]).collect();
    let precond = FnPreconditioner::new(
        n,
        |r: VectorView<'_, f64>, mut z: VectorViewMut<'_, f64>| {
            for i in 0..n {
                z[i] = inv_diag[i] * r[i];
            }

            Ok(())
        },
    );

    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(400)
        .with_rtol(1e-13);
    let pcg_opts = PipelinedCgOptions::from_iterative(opts).with_residual_replacement_interval(20);

    let x_ref = Cg::solve(&a, &precond, VectorView::from_slice(&b), opts).unwrap();
    let x_pipe = PipelinedCg::solve(&a, &precond, VectorView::from_slice(&b), pcg_opts).unwrap();

    assert!(rel_residual_f64(&a, x_pipe.as_slice(), &b) <= 1e-12);
    assert!(max_abs_diff_f64(x_ref.as_slice(), x_pipe.as_slice()) <= 1e-11);

    // Complex HPD verification.
    let ac = build_hpd_complex(48);
    let bc: Vec<Complex64> = (0..48)
        .map(|i| Complex64::new(((i as f64) * 0.2).cos(), ((i as f64) * 0.3).sin()))
        .collect();
    let id_c = IdentityPreconditioner::new(48);

    let xc_ref = Cg::solve(&ac, &id_c, VectorView::from_slice(&bc), opts).unwrap();
    let xc_pipe = PipelinedCg::solve(&ac, &id_c, VectorView::from_slice(&bc), pcg_opts).unwrap();

    assert!(rel_residual_c64(&ac, xc_pipe.as_slice(), &bc) <= 1e-12);

    let diff_c = xc_ref
        .as_slice()
        .iter()
        .zip(xc_pipe.as_slice())
        .fold(0.0_f64, |acc, (&u, &v)| acc.max((u - v).norm()));
    assert!(diff_c <= 1e-11);
}

#[test]
fn pipelined_gmres_and_ca_gmres_all_bases_match_gmres_on_nonsym_and_indefinite() {
    let n = 56usize;
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos() + 0.5).collect();
    let id = IdentityPreconditioner::new(n);

    for (label, a) in [
        ("nonsym", build_nonsym_conv_diff(n)),
        ("indefinite", build_indefinite_nonsym(n)),
    ] {
        let base_opts = IterativeOptions::<f64>::default()
            .with_restart(30)
            .with_max_iterations(400)
            .with_rtol(1e-13);

        let x_ref = Gmres::solve(&a, &id, VectorView::from_slice(&b), base_opts).unwrap();
        let x_pgmres = PipelinedGmres::solve(
            &a,
            &id,
            VectorView::from_slice(&b),
            PipelinedGmresOptions::from_iterative(base_opts),
        )
        .unwrap();

        assert!(
            rel_residual_f64(&a, x_pgmres.as_slice(), &b) <= 1e-12,
            "{label} p-GMRES residual too large"
        );
        assert!(max_abs_diff_f64(x_ref.as_slice(), x_pgmres.as_slice()) <= 1e-11);

        for basis in [
            CaBasisKind::Monomial,
            CaBasisKind::Newton,
            CaBasisKind::Chebyshev,
        ] {
            let ca_opts = CaGmresOptions::from_iterative(base_opts)
                .with_step_size(4)
                .with_basis(basis);

            let x_ca = CaGmres::solve(&a, &id, VectorView::from_slice(&b), ca_opts).unwrap();

            assert!(
                rel_residual_f64(&a, x_ca.as_slice(), &b) <= 1e-12,
                "{label} CA-GMRES ({basis:?}) residual too large"
            );
            assert!(max_abs_diff_f64(x_ref.as_slice(), x_ca.as_slice()) <= 1e-10);
        }
    }
}

#[test]
fn device_krylov_solvers_on_cpu_vector_space_match_classic_solvers() {
    let n = 48usize;
    let a_spd = build_spd_tridiag(n, 4.5, -1.0);
    let a_ns = build_nonsym_conv_diff(n);
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin() + 1.2).collect();

    let space = CpuVectorSpace::<f64>::new(n, Executor::Seq);
    let id = DeviceIdentityPreconditioner::new(n);
    let op_spd = space.adapt_op(&a_spd);
    let op_ns = space.adapt_op(&a_ns);

    let mut b_dev = space.alloc_zero().unwrap();
    space.upload(&b, &mut b_dev).unwrap();

    // 1. DeviceCg
    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(300)
        .with_rtol(1e-13);
    let mut x_cg = space.alloc_zero().unwrap();
    let out_cg =
        DeviceCg::solve_in_place(&space, &op_spd, &id, &b_dev, &mut x_cg, cg_opts).unwrap();
    let mut x_cg_host = vec![0.0_f64; n];
    space.download(&x_cg, &mut x_cg_host).unwrap();

    assert!(out_cg.is_converged());
    assert!(rel_residual_f64(&a_spd, &x_cg_host, &b) <= 1e-12);

    // 2. DeviceGmres
    let gmres_opts = IterativeOptions::<f64>::default()
        .with_restart(24)
        .with_max_iterations(300)
        .with_rtol(1e-13);
    let mut x_gm = space.alloc_zero().unwrap();
    let out_gm =
        DeviceGmres::solve_in_place(&space, &op_ns, &id, &b_dev, &mut x_gm, gmres_opts).unwrap();
    let mut x_gm_host = vec![0.0_f64; n];
    space.download(&x_gm, &mut x_gm_host).unwrap();

    assert!(out_gm.is_converged());
    assert!(rel_residual_f64(&a_ns, &x_gm_host, &b) <= 1e-12);

    // 3. DeviceBlockGmres (3 RHS)
    let rhs_vecs: Vec<Vec<f64>> = (0..3)
        .map(|k| {
            (0..n)
                .map(|i| ((i as f64) * 0.25 + (k as f64) * 0.7).cos() + 0.5)
                .collect()
        })
        .collect();
    let mut b_block = Vec::with_capacity(3);
    let mut x_block = Vec::with_capacity(3);

    for rhs in &rhs_vecs {
        let mut bd = space.alloc_zero().unwrap();
        space.upload(rhs, &mut bd).unwrap();
        b_block.push(bd);
        x_block.push(space.alloc_zero().unwrap());
    }

    let out_blk =
        DeviceBlockGmres::solve_in_place(&space, &op_ns, &id, &b_block, &mut x_block, gmres_opts)
            .unwrap();

    assert!(out_blk.is_converged());

    for (k, rhs) in rhs_vecs.iter().enumerate() {
        let mut xh = vec![0.0_f64; n];
        space.download(&x_block[k], &mut xh).unwrap();
        assert!(rel_residual_f64(&a_ns, &xh, rhs) <= 1e-12);
    }

    // 4. DeviceLanczos vs classic Lanczos
    let eig_opts = SparseEigenOptions::<f64>::new(4)
        .with_which(EigenWhich::LargestAlgebraic)
        .with_ncv(24)
        .with_tol(1e-12)
        .with_max_restarts(200);
    let ref_eig = thick_restart_lanczos(&a_spd, None, eig_opts, Executor::Seq).unwrap();
    let dev_eig = DeviceLanczos::solve(&space, &op_spd, None, eig_opts).unwrap();

    assert!(dev_eig.all_converged());

    for (&e_ref, &e_dev) in ref_eig.eigenvalues.iter().zip(dev_eig.eigenvalues.iter()) {
        assert!((e_ref - e_dev).abs() <= 1e-11, "ref={e_ref}, dev={e_dev}");
    }

    // 5. DeviceKrylovSchur vs classic KrylovSchur
    let ks_opts = KrylovSchurOptions::<f64>::new(4)
        .with_which(EigenWhich::LargestMagnitude)
        .with_ncv(24)
        .with_tol(1e-12)
        .with_max_restarts(200);
    let ref_ks = KrylovSchur::solve_op(&a_ns, false, ks_opts, Executor::Seq).unwrap();
    let dev_ks = DeviceKrylovSchur::solve(&space, &op_ns, None, ks_opts).unwrap();

    assert!(dev_ks.all_converged());

    for &res in &dev_ks.right_residuals {
        assert!(res <= 1e-11, "DeviceKrylovSchur residual too large: {res}");
    }

    for (e_ref, e_dev) in ref_ks.eigenvalues.iter().zip(dev_ks.eigenvalues.iter()) {
        assert!(
            (*e_ref - *e_dev).norm() <= 1e-9,
            "ref={e_ref:?}, dev={e_dev:?}"
        );
    }
}

#[test]
fn parallel_executor_krylov_and_cpu_vector_space_are_deterministic_across_lane_counts() {
    struct SpdTridiagOp(usize);

    impl LinOp<f64> for SpdTridiagOp {
        fn nrows(&self) -> usize {
            self.0
        }

        fn ncols(&self) -> usize {
            self.0
        }

        fn apply(
            &self,
            x: VectorView<'_, f64>,
            mut y: VectorViewMut<'_, f64>,
            accum: Accum,
            alpha: f64,
            _exec: Executor<'_>,
            _stack: &mut MemStack,
        ) -> Result<(), gemmstone_core::SolveError> {
            let n = self.0;

            for i in 0..n {
                let mut sum = 4.0 * x[i];

                if i > 0 {
                    sum -= x[i - 1];
                }

                if i + 1 < n {
                    sum -= x[i + 1];
                }

                match accum {
                    Accum::Replace => y[i] = alpha * sum,
                    Accum::Add => y[i] += alpha * sum,
                }
            }

            Ok(())
        }
    }

    // Use `n = 16_384` sparse-like diagonal+tridiagonal operator so parallel vector-op thresholds
    // engage across lanes (`>= 8192`).
    let n = 16_384usize;

    let op = SpdTridiagOp(n);
    let id = IdentityPreconditioner::new(n);
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.013).sin() + 1.0).collect();

    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(200)
        .with_rtol(1e-12);
    let pcg_opts = PipelinedCgOptions::from_iterative(cg_opts);

    let b1 = DeterministicBackend::new(1);
    let b4 = DeterministicBackend::new(4);
    let e1 = Executor::from_backend(&b1);
    let e4 = Executor::from_backend(&b4);

    let mut x_cg_1 = vec![0.0_f64; n];
    let mut x_cg_4 = vec![0.0_f64; n];
    let mut buf1 = MemBuffer::new(Cg::scratch_req(&op, &id, e1));
    let mut buf4 = MemBuffer::new(Cg::scratch_req(&op, &id, e4));

    let out_cg_1 = Cg::solve_in_place(
        &op,
        &id,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_cg_1),
        cg_opts,
        e1,
        Scratch::Fixed(MemStack::new(&mut buf1)),
    )
    .unwrap();
    let out_cg_4 = Cg::solve_in_place(
        &op,
        &id,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_cg_4),
        cg_opts,
        e4,
        Scratch::Fixed(MemStack::new(&mut buf4)),
    )
    .unwrap();

    assert!(out_cg_1.is_converged());
    assert_eq!(out_cg_1.iterations(), out_cg_4.iterations());
    assert_eq!(x_cg_1, x_cg_4, "CG parallel lanes must be bit-identical");

    let mut x_pcg_1 = vec![0.0_f64; n];
    let mut x_pcg_4 = vec![0.0_f64; n];
    let mut pbuf1 = MemBuffer::new(PipelinedCg::scratch_req(&op, &id, e1));
    let mut pbuf4 = MemBuffer::new(PipelinedCg::scratch_req(&op, &id, e4));

    let out_pcg_1 = PipelinedCg::solve_in_place(
        &op,
        &id,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_pcg_1),
        pcg_opts,
        e1,
        Scratch::Fixed(MemStack::new(&mut pbuf1)),
    )
    .unwrap();
    let out_pcg_4 = PipelinedCg::solve_in_place(
        &op,
        &id,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_pcg_4),
        pcg_opts,
        e4,
        Scratch::Fixed(MemStack::new(&mut pbuf4)),
    )
    .unwrap();

    assert!(out_pcg_1.is_converged());
    assert_eq!(out_pcg_1.iterations(), out_pcg_4.iterations());
    assert_eq!(
        x_pcg_1, x_pcg_4,
        "PipelinedCg parallel lanes must be bit-identical"
    );

    // CpuVectorSpace bit-identical dot/norm2 across 1 vs 4 lanes.
    let s1 = CpuVectorSpace::<f64>::new(n, e1);
    let s4 = CpuVectorSpace::<f64>::new(n, e4);
    let mut v1 = s1.alloc_zero().unwrap();
    let mut v4 = s4.alloc_zero().unwrap();
    let mut w1 = s1.alloc_zero().unwrap();
    let mut w4 = s4.alloc_zero().unwrap();
    let c: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.017).cos()).collect();
    s1.upload(&b, &mut v1).unwrap();
    s4.upload(&b, &mut v4).unwrap();
    s1.upload(&c, &mut w1).unwrap();
    s4.upload(&c, &mut w4).unwrap();

    let mut sc1 = s1.alloc_scratch().unwrap();
    let mut sc4 = s4.alloc_scratch().unwrap();
    let d1 = s1.dot(&v1, &w1, &mut sc1).unwrap();
    let d4 = s4.dot(&v4, &w4, &mut sc4).unwrap();
    assert_eq!(d1.to_bits(), d4.to_bits());
}

#[test]
fn blas3_apply_block_matches_column_by_column_reference() {
    let m = 29usize;
    let k = 23usize;
    let nrhs = 11usize;

    let mut a_mat = Mat::<f64>::zeros(m, k);

    for r in 0..m {
        for c in 0..k {
            a_mat[(r, c)] = ((r * 7 + c * 13) as f64 * 0.11).sin();
        }
    }

    let mut x_mat = Mat::<f64>::zeros(k, nrhs);

    for r in 0..k {
        for c in 0..nrhs {
            x_mat[(r, c)] = ((r * 5 + c * 3) as f64 * 0.19).cos();
        }
    }

    let mut y_init = Mat::<f64>::zeros(m, nrhs);

    for r in 0..m {
        for c in 0..nrhs {
            y_init[(r, c)] = 0.25 * ((r + c) as f64);
        }
    }

    let alpha = 2.75_f64;

    for accum in [Accum::Replace, Accum::Add] {
        let mut y_view = y_init.clone();
        let mut y_mat = y_init.clone();
        let mut y_op = y_init.clone();
        let mut y_ref = y_init.clone();

        let a_view: MatrixView<'_, f64> = a_mat.view();
        let op_view = OpView::from(a_mat.view());

        let req = a_view
            .apply_block_scratch_req(ConjTrans::NoTrans, nrhs, Executor::Seq)
            .or(a_mat.apply_block_scratch_req(ConjTrans::NoTrans, nrhs, Executor::Seq))
            .or(op_view.apply_block_scratch_req(ConjTrans::NoTrans, nrhs, Executor::Seq))
            .or(StackReq::new::<f64>(m));
        let mut mem = MemBuffer::new(req);

        a_view
            .apply_block(
                ConjTrans::NoTrans,
                x_mat.view(),
                y_view.view_mut(),
                accum,
                alpha,
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        a_mat
            .apply_block(
                ConjTrans::NoTrans,
                x_mat.view(),
                y_mat.view_mut(),
                accum,
                alpha,
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();
        op_view
            .apply_block(
                ConjTrans::NoTrans,
                x_mat.view(),
                y_op.view_mut(),
                accum,
                alpha,
                Executor::Seq,
                MemStack::new(&mut mem),
            )
            .unwrap();

        for col in 0..nrhs {
            for r in 0..m {
                let mut sum = 0.0_f64;

                for j in 0..k {
                    sum += a_mat[(r, j)] * x_mat[(j, col)];
                }

                match accum {
                    Accum::Replace => y_ref[(r, col)] = alpha * sum,
                    Accum::Add => y_ref[(r, col)] += alpha * sum,
                }
            }
        }

        for r in 0..m {
            for c in 0..nrhs {
                let rval = y_ref[(r, c)];
                assert!((y_view[(r, c)] - rval).abs() <= 1e-12);
                assert!((y_mat[(r, c)] - rval).abs() <= 1e-12);
                assert!((y_op[(r, c)] - rval).abs() <= 1e-12);
            }
        }
    }
}
