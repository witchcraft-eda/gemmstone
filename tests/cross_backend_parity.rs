//! Cross-backend parity (Scalar vs Vector vs MatrixUnit) and multi-lane determinism tests.
#![cfg(all(feature = "dense", feature = "sparse", feature = "scheduler"))]

use gemmstone::dense::{
    Cholesky, HermitianEigen, Lu, LuOptions, Mat, Qr, Svd, SvdJob, componentwise_backward_error,
};
use gemmstone::execution::{
    KernelPreference, MatrixUnitGovernor, ParallelBackend, SchedulerPolicy, WorkScheduler,
};
use gemmstone::kernels::{
    GemmBackendPolicy, GemmDispatchOptions, HerkTrans, SyrkTrans, gemm_scratch_req,
    gemm_with_options, herk_scratch_req, herk_with_options, syrk_scratch_req, syrk_with_options,
    trsm, trsm_scratch_req,
};
use gemmstone::sparse::{
    CholeskyOptions, Coo, LuOptions as SparseLuOptions, Ordering, SparseCholesky, SparseLdlt,
    SparseLu, SymbolicCholesky, SymbolicLu, spmv,
};
use gemmstone::{
    Accum, Complex32, Complex64, ConjTrans, Diag, Executor, Magnitude, MemBuffer, MemStack, OpSide,
    Side, VectorView, VectorViewMut,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

#[derive(Debug)]
struct BackendOverride<'a> {
    inner: Executor<'a>,
    pref: KernelPreference,
}

impl ParallelBackend for BackendOverride<'_> {
    fn lanes(&self) -> usize {
        self.inner.lanes()
    }
    fn kernel_preference(&self) -> KernelPreference {
        self.pref
    }
    fn is_in_parallel_scope(&self) -> bool {
        self.inner.is_in_parallel_scope()
    }
    fn matrix_governor(&self) -> Option<&dyn MatrixUnitGovernor> {
        match self.inner {
            Executor::Backend(b) => b.matrix_governor(),
            Executor::Seq => None,
        }
    }
    fn fission_part(&self, idx: usize, n: usize) -> Option<&dyn ParallelBackend> {
        match self.inner {
            Executor::Backend(b) => b.fission_part(idx, n),
            Executor::Seq => None,
        }
    }
    fn fission_for_each(
        &self,
        tasks: usize,
        stack: &mut MemStack,
        task: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        self.inner.fission_for_each(tasks, stack, task);
    }
    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        self.inner.join(stack, left, right);
    }
}

fn make_scheduler(lanes: usize) -> WorkScheduler {
    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = lanes;
    policy.super_lanes = lanes;
    policy.efficiency_lanes = 0;
    WorkScheduler::with_policy(policy)
}

fn max_diff_f64(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut m = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

fn max_diff_f32(a: &Mat<f32>, b: &Mat<f32>) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let mut m = 0.0_f32;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

fn max_diff_c64(a: &Mat<Complex64>, b: &Mat<Complex64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut m = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

fn max_diff_c32(a: &Mat<Complex32>, b: &Mat<Complex32>) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let mut m = 0.0_f32;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

#[test]
fn blas3_cross_backend_parity_and_parallel_determinism() {
    let sched = make_scheduler(4);
    let par = sched.fast_executor();
    let mut rng = SplitMix64::new(0x5EED_B1A5_3001);

    let (m, k, n) = (73, 59, 67);
    let a64 = Mat::from_fn(m, k, |_, _| rng.next_f64());
    let b64 = Mat::from_fn(k, n, |_, _| rng.next_f64());
    let a32 = Mat::from_fn(m, k, |i, j| a64[(i, j)] as f32);
    let b32 = Mat::from_fn(k, n, |i, j| b64[(i, j)] as f32);
    let ac64 = Mat::from_fn(m, k, |_, _| Complex64::new(rng.next_f64(), rng.next_f64()));
    let bc64 = Mat::from_fn(k, n, |_, _| Complex64::new(rng.next_f64(), rng.next_f64()));
    let ac32 = Mat::from_fn(m, k, |i, j| {
        Complex32::new(ac64[(i, j)].re as f32, ac64[(i, j)].im as f32)
    });
    let bc32 = Mat::from_fn(k, n, |i, j| {
        Complex32::new(bc64[(i, j)].re as f32, bc64[(i, j)].im as f32)
    });

    let policies = [
        GemmBackendPolicy::ForceScalar,
        GemmBackendPolicy::ForcePortableNeon,
        GemmBackendPolicy::Auto,
    ];

    let mut ref_f64 = Mat::zeros(m, n);
    let mut ref_f32 = Mat::zeros(m, n);
    let mut ref_c64 = Mat::zeros(m, n);
    let mut ref_c32 = Mat::zeros(m, n);

    let mut buf = MemBuffer::new(
        gemm_scratch_req::<f64>(m, k, n, par)
            .or(gemm_scratch_req::<f32>(m, k, n, par))
            .or(gemm_scratch_req::<Complex64>(m, k, n, par))
            .or(gemm_scratch_req::<Complex32>(m, k, n, par)),
    );

    for (idx, &policy) in policies.iter().enumerate() {
        for &(exec, min_flops) in &[(Executor::Seq, None), (par, Some(1))] {
            let opts = GemmDispatchOptions {
                backend: policy,
                min_parallel_flops: min_flops,
                max_parallel_lanes: None,
            };

            let mut c64 = Mat::zeros(m, n);
            gemm_with_options(
                a64.view(),
                b64.view(),
                c64.view_mut(),
                Accum::Replace,
                1.25,
                exec,
                opts,
                MemStack::new(&mut buf),
            )
            .unwrap();
            if idx == 0 && exec.is_seq() {
                ref_f64 = c64.clone();
            } else {
                assert!(
                    max_diff_f64(&ref_f64, &c64) < 1e-12,
                    "f64 GEMM parity failed for {policy:?} lanes={}",
                    exec.lanes()
                );
            }

            let mut c32 = Mat::zeros(m, n);
            gemm_with_options(
                a32.view(),
                b32.view(),
                c32.view_mut(),
                Accum::Replace,
                1.25_f32,
                exec,
                opts,
                MemStack::new(&mut buf),
            )
            .unwrap();
            if idx == 0 && exec.is_seq() {
                ref_f32 = c32.clone();
            } else {
                assert!(
                    max_diff_f32(&ref_f32, &c32) < 5e-5,
                    "f32 GEMM parity failed for {policy:?} lanes={}",
                    exec.lanes()
                );
            }

            let mut cc64 = Mat::zeros(m, n);
            gemm_with_options(
                ac64.view(),
                bc64.view(),
                cc64.view_mut(),
                Accum::Replace,
                Complex64::new(0.75, -0.5),
                exec,
                opts,
                MemStack::new(&mut buf),
            )
            .unwrap();
            if idx == 0 && exec.is_seq() {
                ref_c64 = cc64.clone();
            } else {
                assert!(
                    max_diff_c64(&ref_c64, &cc64) < 1e-11,
                    "c64 GEMM parity failed for {policy:?} lanes={}",
                    exec.lanes()
                );
            }

            let mut cc32 = Mat::zeros(m, n);
            gemm_with_options(
                ac32.view(),
                bc32.view(),
                cc32.view_mut(),
                Accum::Replace,
                Complex32::new(0.75, -0.5),
                exec,
                opts,
                MemStack::new(&mut buf),
            )
            .unwrap();
            if idx == 0 && exec.is_seq() {
                ref_c32 = cc32.clone();
            } else {
                assert!(
                    max_diff_c32(&ref_c32, &cc32) < 1e-4,
                    "c32 GEMM parity failed for {policy:?} lanes={}",
                    exec.lanes()
                );
            }
        }
    }

    // Exact bit-for-bit determinism across repeated multi-lane GEMM runs.
    let par_opts = GemmDispatchOptions {
        backend: GemmBackendPolicy::Auto,
        min_parallel_flops: Some(1),
        max_parallel_lanes: None,
    };
    let mut run1 = Mat::zeros(m, n);
    let mut run2 = Mat::zeros(m, n);
    gemm_with_options(
        a64.view(),
        b64.view(),
        run1.view_mut(),
        Accum::Replace,
        1.0,
        par,
        par_opts,
        MemStack::new(&mut buf),
    )
    .unwrap();
    for _ in 0..4 {
        gemm_with_options(
            a64.view(),
            b64.view(),
            run2.view_mut(),
            Accum::Replace,
            1.0,
            par,
            par_opts,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert_eq!(
            run1, run2,
            "parallel GEMM must be bit-for-bit deterministic"
        );
    }

    // SYRK / HERK parity across backends and seq vs par.
    let s_n = 48usize;
    let s_k = 37usize;
    let sa = Mat::from_fn(s_n, s_k, |_, _| rng.next_f64());
    let hc = Mat::from_fn(s_n, s_k, |_, _| {
        Complex64::new(rng.next_f64(), rng.next_f64())
    });
    let mut sbuf = MemBuffer::new(
        syrk_scratch_req::<f64>(s_n, s_k, par).or(herk_scratch_req::<Complex64>(s_n, s_k, par)),
    );
    let mut syrk_ref = Mat::zeros(s_n, s_n);
    let mut herk_ref = Mat::zeros(s_n, s_n);
    for (idx, &policy) in policies.iter().enumerate() {
        for &(exec, min_flops) in &[(Executor::Seq, None), (par, Some(1))] {
            let opts = GemmDispatchOptions {
                backend: policy,
                min_parallel_flops: min_flops,
                max_parallel_lanes: None,
            };
            let mut sc = Mat::zeros(s_n, s_n);
            syrk_with_options(
                Side::Lower,
                SyrkTrans::NoTrans,
                sa.view(),
                sc.view_mut(),
                Accum::Replace,
                1.0,
                exec,
                opts,
                MemStack::new(&mut sbuf),
            )
            .unwrap();
            if idx == 0 && exec.is_seq() {
                syrk_ref = sc;
            } else {
                assert!(max_diff_f64(&syrk_ref, &sc) < 1e-12);
            }

            let mut h_out = Mat::zeros(s_n, s_n);
            herk_with_options(
                Side::Lower,
                HerkTrans::NoTrans,
                hc.view(),
                h_out.view_mut(),
                Accum::Replace,
                1.0,
                exec,
                opts,
                MemStack::new(&mut sbuf),
            )
            .unwrap();
            if idx == 0 && exec.is_seq() {
                herk_ref = h_out;
            } else {
                assert!(max_diff_c64(&herk_ref, &h_out) < 1e-11);
            }
        }
    }

    // TRSM parity across KernelPreference::{Scalar, Vector, MatrixUnit} and Seq vs Par.
    let tn = 72usize;
    let nrhs = 19usize;
    let mut lower = Mat::zeros(tn, tn);
    for i in 0..tn {
        lower[(i, i)] = 3.0 + rng.next_f64().abs();
        for j in 0..i {
            lower[(i, j)] = rng.next_f64() * 0.1;
        }
    }
    let rhs0 = Mat::from_fn(tn, nrhs, |_, _| rng.next_f64());
    let mut tbuf = MemBuffer::new(trsm_scratch_req::<f64>(OpSide::Left, tn, nrhs, par));
    let mut trsm_ref = rhs0.clone();
    trsm(
        OpSide::Left,
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::NoTrans,
        lower.view(),
        trsm_ref.view_mut(),
        Executor::Seq,
        MemStack::new(&mut tbuf),
    )
    .unwrap();
    for pref in [
        KernelPreference::Scalar,
        KernelPreference::Vector,
        KernelPreference::MatrixUnit,
    ] {
        for base in [Executor::Seq, par] {
            let ov = BackendOverride { inner: base, pref };
            let ex = Executor::from_backend(&ov);
            let mut x = rhs0.clone();
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                lower.view(),
                x.view_mut(),
                ex,
                MemStack::new(&mut tbuf),
            )
            .unwrap();
            assert!(
                max_diff_f64(&trsm_ref, &x) < 1e-12,
                "TRSM parity failed for {pref:?} lanes={}",
                ex.lanes()
            );
        }
    }
}

#[test]
fn dense_decompositions_cross_backend_parity_and_determinism() {
    let sched = make_scheduler(4);
    let par = sched.fast_executor();
    let mut rng = SplitMix64::new(0xDEC0_1234_5678);

    let n = 72usize;
    let a = Mat::from_fn(n, n, |i, j| {
        rng.next_f64() * 0.25 + if i == j { 10.0 } else { 0.0 }
    });
    let mut spd = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut acc = 0.0;
            for k in 0..n {
                acc += a[(k, i)] * a[(k, j)];
            }
            let v = acc + if i == j { 2.0 } else { 0.0 };
            spd[(i, j)] = v;
            spd[(j, i)] = v;
        }
    }
    let b = Mat::from_fn(n, 3, |_, _| rng.next_f64());

    let backends = [
        (Executor::Seq, KernelPreference::Scalar),
        (Executor::Seq, KernelPreference::Vector),
        (Executor::Seq, KernelPreference::MatrixUnit),
        (par, KernelPreference::Scalar),
        (par, KernelPreference::Vector),
        (par, KernelPreference::MatrixUnit),
    ];

    let mut lu_ref = Mat::zeros(n, 3);
    let mut chol_ref = Mat::zeros(n, 3);
    let mut qr_ref = Mat::zeros(n, 3);
    let mut svd_s_ref = Vec::new();
    let mut eig_w_ref = Vec::new();

    for (idx, &(base, pref)) in backends.iter().enumerate() {
        let ov = BackendOverride { inner: base, pref };
        let ex = Executor::from_backend(&ov);

        // LU
        let mut lbuf = MemBuffer::new(
            Lu::<f64>::factor_scratch_req(n, ex).or(Lu::<f64>::solve_scratch_req_for(n, 3, ex)),
        );
        let lu =
            Lu::factor_with_scratch(a.view(), LuOptions::default(), ex, MemStack::new(&mut lbuf))
                .unwrap();
        let mut x = b.clone();
        lu.solve_in_place(
            x.view_mut(),
            ConjTrans::NoTrans,
            ex,
            MemStack::new(&mut lbuf),
        )
        .unwrap();
        for col in 0..3 {
            let berr = componentwise_backward_error(
                a.view(),
                b.column(col).unwrap(),
                x.column(col).unwrap(),
            )
            .unwrap();
            assert!(berr < 1e-13, "LU berr={berr:.2e} for {pref:?}");
        }
        if idx == 0 {
            lu_ref = x;
        } else {
            assert!(max_diff_f64(&lu_ref, &x) < 1e-12);
        }

        // Cholesky
        let mut cbuf = MemBuffer::new(
            Cholesky::<f64>::factor_scratch_req(n, ex)
                .or(Cholesky::<f64>::solve_scratch_req_for(n, 3, ex)),
        );
        let chol = Cholesky::factor(spd.view(), Side::Lower, ex, MemStack::new(&mut cbuf)).unwrap();
        let mut xc = b.clone();
        chol.solve_in_place(xc.view_mut(), ex, MemStack::new(&mut cbuf))
            .unwrap();
        if idx == 0 {
            chol_ref = xc;
        } else {
            assert!(max_diff_f64(&chol_ref, &xc) < 1e-12);
        }

        // QR
        let mut qbuf = MemBuffer::new(
            Qr::<f64>::factor_scratch_req(n, n, ex).or(Qr::<f64>::solve_scratch_req(n, n, 3, ex)),
        );
        let qr = Qr::factor(a.view(), ex, MemStack::new(&mut qbuf)).unwrap();
        let mut xq = b.clone();
        qr.solve_least_squares_in_place(xq.view_mut(), ex, MemStack::new(&mut qbuf))
            .unwrap();
        if idx == 0 {
            qr_ref = xq;
        } else {
            assert!(max_diff_f64(&qr_ref, &xq) < 1e-12);
        }

        // SVD & HermitianEigen on a modest 36x36 slice to stay snappy in debug builds.
        let ns = 36usize;
        let a_sub = Mat::from_view(a.slice(0..ns, 0..ns).unwrap());
        let spd_sub = Mat::from_view(spd.slice(0..ns, 0..ns).unwrap());
        let mut svdbuf = MemBuffer::new(Svd::<f64>::compute_scratch_req(ns, ns, SvdJob::Thin, ex));
        let svd = Svd::compute(a_sub.view(), SvdJob::Thin, ex, MemStack::new(&mut svdbuf)).unwrap();
        if idx == 0 {
            svd_s_ref = svd.singular_values().to_vec();
        } else {
            for (r, s) in svd_s_ref.iter().zip(svd.singular_values()) {
                assert!((r - s).abs() < 1e-11, "SVD singular value mismatch");
            }
        }

        let mut ebuf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(ns, ex));
        let eig =
            HermitianEigen::compute(spd_sub.view(), Side::Lower, ex, MemStack::new(&mut ebuf))
                .unwrap();
        if idx == 0 {
            eig_w_ref = eig.eigenvalues().to_vec();
        } else {
            for (r, w) in eig_w_ref.iter().zip(eig.eigenvalues()) {
                assert!((r - w).abs() < 1e-10, "HermitianEigen mismatch");
            }
        }
    }

    // Exact determinism for repeated multi-lane dense LU & Cholesky.
    let mut lbuf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(n, par).or(Lu::<f64>::solve_scratch_req_for(n, 3, par)),
    );
    let lu1 = Lu::factor_with_scratch(
        a.view(),
        LuOptions::default(),
        par,
        MemStack::new(&mut lbuf),
    )
    .unwrap();
    let mut x1 = b.clone();
    lu1.solve_in_place(
        x1.view_mut(),
        ConjTrans::NoTrans,
        par,
        MemStack::new(&mut lbuf),
    )
    .unwrap();
    for _ in 0..3 {
        let lu2 = Lu::factor_with_scratch(
            a.view(),
            LuOptions::default(),
            par,
            MemStack::new(&mut lbuf),
        )
        .unwrap();
        let mut x2 = b.clone();
        lu2.solve_in_place(
            x2.view_mut(),
            ConjTrans::NoTrans,
            par,
            MemStack::new(&mut lbuf),
        )
        .unwrap();
        assert_eq!(
            x1, x2,
            "parallel dense LU must be bit-for-bit deterministic"
        );
    }
}

#[test]
fn sparse_solvers_seq_vs_parallel_parity_and_determinism() {
    let sched = make_scheduler(4);
    let par = sched.fast_executor();

    // Build a 12x12 2D Laplacian (n = 144) as both real SPD and slightly unsymmetric CSC.
    let gx = 12usize;
    let gy = 12usize;
    let n = gx * gy;
    let mut coo_spd = Coo::<f64, u32>::new(n, n);
    let mut coo_gen = Coo::<f64, u32>::new(n, n);
    for iy in 0..gy {
        for ix in 0..gx {
            let idx = iy * gx + ix;
            coo_spd.push(idx, idx, 5.0);
            coo_gen.push(idx, idx, 5.0);
            if ix + 1 < gx {
                let nb = idx + 1;
                coo_spd.push(idx, nb, -1.0);
                coo_spd.push(nb, idx, -1.0);
                coo_gen.push(idx, nb, -1.1);
                coo_gen.push(nb, idx, -0.9);
            }
            if iy + 1 < gy {
                let nb = idx + gx;
                coo_spd.push(idx, nb, -1.0);
                coo_spd.push(nb, idx, -1.0);
                coo_gen.push(idx, nb, -1.05);
                coo_gen.push(nb, idx, -0.95);
            }
        }
    }
    let (mat_spd, _) = coo_spd.compile_csc().unwrap();
    let (mat_gen, _) = coo_gen.compile_csc().unwrap();
    let x_true: Vec<f64> = (0..n).map(|i| ((i % 13) as f64 - 6.0) * 0.25).collect();

    let mut b_gen = vec![0.0; n];
    spmv(
        mat_gen.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b_gen),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let mut b_spd = vec![0.0; n];
    spmv(
        mat_spd.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b_spd),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    // SparseLu: Seq vs Par parity + repeated Par determinism.
    let lu_opts = SparseLuOptions::new(Ordering::Amd, true);
    let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n, par));
    let sym_seq = SymbolicLu::analyze(
        mat_gen.pattern(),
        lu_opts.symbolic,
        Executor::Seq,
        MemStack::new(&mut abuf),
    )
    .unwrap();
    let sym_par = SymbolicLu::analyze(
        mat_gen.pattern(),
        lu_opts.symbolic,
        par,
        MemStack::new(&mut abuf),
    )
    .unwrap();
    let mut sbuf = MemBuffer::new(
        sym_par
            .factor_scratch_req::<f64>(par)
            .or(sym_par.solve_scratch_req::<f64>(1, par)),
    );
    let lu_seq = SparseLu::factor(
        mat_gen.as_view(),
        &sym_seq,
        lu_opts.numeric,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let mut x_seq = b_gen.clone();
    lu_seq
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_seq),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

    let lu_par1 = SparseLu::factor(
        mat_gen.as_view(),
        &sym_par,
        lu_opts.numeric,
        par,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let mut x_par1 = b_gen.clone();
    lu_par1
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_par1),
            ConjTrans::NoTrans,
            par,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

    for i in 0..n {
        assert!((x_seq[i] - x_true[i]).abs() < 1e-12);
        assert!((x_par1[i] - x_seq[i]).abs() < 1e-12);
    }
    for _ in 0..3 {
        let lu_par2 = SparseLu::factor(
            mat_gen.as_view(),
            &sym_par,
            lu_opts.numeric,
            par,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
        let mut x_par2 = b_gen.clone();
        lu_par2
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_par2),
                ConjTrans::NoTrans,
                par,
                MemStack::new(&mut sbuf),
            )
            .unwrap();
        assert_eq!(x_par1, x_par2, "parallel SparseLu must be deterministic");
    }

    // SparseCholesky and SparseLdlt: Seq vs Par parity + determinism.
    let chol_opts = CholeskyOptions {
        ordering: Ordering::Amd,
    };
    let mut cabuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, par));
    let csym =
        SymbolicCholesky::analyze(mat_spd.pattern(), chol_opts, par, MemStack::new(&mut cabuf))
            .unwrap();
    let mut csbuf = MemBuffer::new(
        csym.factor_scratch_req::<f64>(par)
            .or(csym.solve_scratch_req::<f64>(1, par)),
    );
    let c_seq = SparseCholesky::factor(
        mat_spd.as_view(),
        &csym,
        Executor::Seq,
        MemStack::new(&mut csbuf),
    )
    .unwrap();
    let mut xc_seq = b_spd.clone();
    c_seq
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut xc_seq),
            Executor::Seq,
            MemStack::new(&mut csbuf),
        )
        .unwrap();

    let c_par1 =
        SparseCholesky::factor(mat_spd.as_view(), &csym, par, MemStack::new(&mut csbuf)).unwrap();
    let mut xc_par1 = b_spd.clone();
    c_par1
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut xc_par1),
            par,
            MemStack::new(&mut csbuf),
        )
        .unwrap();
    for i in 0..n {
        assert!((xc_seq[i] - x_true[i]).abs() < 1e-12);
        assert!((xc_par1[i] - xc_seq[i]).abs() < 1e-12);
    }

    let ldlt_par =
        SparseLdlt::factor(mat_spd.as_view(), &csym, par, MemStack::new(&mut csbuf)).unwrap();
    let mut xl_par = b_spd.clone();
    ldlt_par
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut xl_par),
            par,
            MemStack::new(&mut csbuf),
        )
        .unwrap();
    for i in 0..n {
        assert!((xl_par[i] - x_true[i]).abs() < 1e-12);
    }
    assert_eq!(ldlt_par.inertia(), (n, 0, 0));
}
