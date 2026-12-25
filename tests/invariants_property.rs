//! Deterministic randomized algebraic, structural, scratch-boundary, and scheduler invariant tests.
#![cfg(all(feature = "dense", feature = "sparse", feature = "scheduler"))]

use gemmstone::dense::{
    Cholesky, HermitianEigen, LeastSquares, LeastSquaresOptions, Lu, LuOptions, Mat,
    PivotedCholesky, Qr, Schur, Svd, SvdJob,
};
use gemmstone::execution::{DispatchOptions, SchedulerPolicy, WorkScheduler};
use gemmstone::iterative::{Cg, Gmres, IterativeOptions};
use gemmstone::sparse::{
    CompressedPattern, Coo, LuOptions as SparseLuOptions, Major, Ordering, SparseLu, SymbolicLu,
};
use gemmstone::{
    Complex64, Executor, IdentityPreconditioner, Magnitude, MemBuffer, MemStack, Side, SolveError,
    StackReq, StructureError, VectorView, VectorViewMut,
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
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn frob_diff_f64(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let d = a[(i, j)] - b[(i, j)];
            sum += d * d;
        }
    }
    sum.sqrt()
}

fn frob_norm_f64(a: &Mat<f64>) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let v = a[(i, j)];
            sum += v * v;
        }
    }
    sum.sqrt()
}

fn frob_diff_c64(a: &Mat<Complex64>, b: &Mat<Complex64>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let d = (a[(i, j)] - b[(i, j)]).abs();
            sum += d * d;
        }
    }
    sum.sqrt()
}

#[test]
fn dense_algebraic_invariants_across_tricky_square_and_rectangular_shapes() {
    let mut rng = SplitMix64::new(0xA16E_B4A1_0001);

    // Square shapes covering 0, 1, 2, 3, odd, power-of-two, block-boundary + 1.
    for &n in &[0usize, 1, 2, 3, 7, 16, 33] {
        let a = Mat::from_fn(n, n, |i, j| {
            rng.next_f64() + if i == j { (n as f64) + 2.0 } else { 0.0 }
        });
        let norm_a = frob_norm_f64(&a).max(1.0);

        // LU: solve A * X = B and verify ||A X - B||_F <= tol * ||A||_F * ||X||_F
        let lu = Lu::new(a.view()).unwrap();
        let x_true = Mat::from_fn(n, 2, |_, _| rng.next_f64());
        let b = &a * &x_true;
        let x = lu.solve(b.view()).unwrap();
        let res = frob_diff_f64(&(&a * &x), &b);
        assert!(
            res <= 1e-12 * norm_a * frob_norm_f64(&x).max(1.0),
            "LU residual n={n}: {res:.2e}"
        );

        // SPD matrix: Cholesky, PivotedCholesky, HermitianEigen
        let mut spd = &a * a.transpose();
        for i in 0..n {
            spd[(i, i)] += 1.0;
        }
        let norm_spd = frob_norm_f64(&spd).max(1.0);

        let chol = Cholesky::new(spd.view(), Side::Lower).unwrap();
        let x_c = chol.solve(b.view()).unwrap();
        let res_c = frob_diff_f64(&(&spd * &x_c), &b);
        assert!(
            res_c <= 1e-11 * norm_spd * frob_norm_f64(&x_c).max(1.0),
            "Cholesky residual n={n}: {res_c:.2e}"
        );

        if n > 0 {
            let pchol = PivotedCholesky::factor_with_tolerance(
                spd.view(),
                Side::Lower,
                Some(1e-14),
                Executor::Seq,
            )
            .unwrap();
            assert_eq!(pchol.rank(), n);
            let g = pchol.factor_unpermuted();
            let recon = &g * g.transpose();
            assert!(
                frob_diff_f64(&recon, &spd) <= 1e-11 * norm_spd,
                "PivotedCholesky reconstruction n={n}"
            );

            let eig = HermitianEigen::new(spd.view(), Side::Lower).unwrap();
            let q = Mat::from_view(eig.eigenvectors());
            let qtq = q.transpose() * &q;
            assert!(
                frob_diff_f64(&qtq, &Mat::identity(n)) <= 1e-12 * (n as f64),
                "HermitianEigen orthogonality n={n}"
            );
            let mut diag_l = Mat::zeros(n, n);
            for i in 0..n {
                diag_l[(i, i)] = eig.eigenvalues()[i];
            }
            let recon_eig = &(&q * &diag_l) * q.transpose();
            assert!(
                frob_diff_f64(&recon_eig, &spd) <= 1e-11 * norm_spd,
                "HermitianEigen reconstruction n={n}"
            );

            // Complex Schur: A = Q T Q^H, Q^H Q = I
            let ac = Mat::from_fn(n, n, |_, _| Complex64::new(rng.next_f64(), rng.next_f64()));
            let schur = Schur::new(ac.view()).unwrap();
            let qs = Mat::from_view(schur.q());
            let ts = Mat::from_view(schur.t());
            let qhq = qs.adjoint() * &qs;
            assert!(
                frob_diff_c64(&qhq, &Mat::identity(n)) <= 1e-11 * (n as f64),
                "Complex Schur unitarity n={n}"
            );
            let recon_s = &(&qs * &ts) * qs.adjoint();
            let norm_ac = ac.norm_frobenius().max(1.0);
            assert!(
                frob_diff_c64(&recon_s, &ac) <= 1e-11 * norm_ac,
                "Complex Schur reconstruction n={n}"
            );
        }
    }

    // Rectangular shapes covering 0-dim, tall, wide, skinny, and odd dimensions.
    for &(m, n) in &[
        (0usize, 0usize),
        (0, 5),
        (5, 0),
        (1, 7),
        (7, 1),
        (17, 9),
        (9, 17),
        (33, 19),
    ] {
        let a = Mat::from_fn(m, n, |_, _| rng.next_f64());
        let norm_a = frob_norm_f64(&a).max(1.0);

        // SVD: A = U * diag(S) * V^T, U^T U = I, V^T V = I
        let svd = Svd::new(a.view(), SvdJob::Thin).unwrap();
        let k = m.min(n);
        assert_eq!(svd.singular_values().len(), k);
        if k > 0 {
            let u = Mat::from_view(svd.u());
            let v = Mat::from_view(svd.v());
            assert!(frob_diff_f64(&(u.transpose() * &u), &Mat::identity(k)) <= 1e-11 * (k as f64));
            assert!(frob_diff_f64(&(v.transpose() * &v), &Mat::identity(k)) <= 1e-11 * (k as f64));
            let mut s_mat = Mat::zeros(k, k);
            for i in 0..k {
                s_mat[(i, i)] = svd.singular_values()[i];
            }
            let recon = &(&u * &s_mat) * v.transpose();
            assert!(
                frob_diff_f64(&recon, &a) <= 1e-11 * norm_a,
                "SVD reconstruction ({m}x{n})"
            );
        }

        // QR + LeastSquares::solve_auto normal-equation orthogonality: A^T (b - A x) ≈ 0
        if m > 0 && n > 0 {
            let b = Mat::from_fn(m, 2, |_, _| rng.next_f64());
            let (x_ls, _rep) =
                LeastSquares::solve_auto(a.view(), b.view(), LeastSquaresOptions::default())
                    .unwrap();
            let r = &b - &(&a * &x_ls);
            let atr = a.transpose() * &r;
            assert!(
                frob_norm_f64(&atr) <= 1e-10 * norm_a * frob_norm_f64(&b).max(1.0),
                "LeastSquares normal-eq orthogonality ({m}x{n})"
            );
        }
        if m >= n && n > 0 {
            let qr = Qr::new(a.view()).unwrap();
            let b = Mat::from_fn(m, 1, |_, _| rng.next_f64());
            let mut qbuf = MemBuffer::new(Qr::<f64>::solve_scratch_req(m, n, 1, Executor::Seq));
            let x_qr = qr
                .solve_least_squares(b.view(), Executor::Seq, MemStack::new(&mut qbuf))
                .unwrap();
            let r = &b - &(&a * &x_qr);
            let atr = a.transpose() * &r;
            assert!(
                frob_norm_f64(&atr) <= 1e-10 * norm_a * frob_norm_f64(&b).max(1.0),
                "QR normal-eq orthogonality ({m}x{n})"
            );
        }
    }
}

#[test]
fn extreme_scaling_rank_deficient_and_psd_projection_invariants() {
    // 1. Extreme row-graded matrix solved accurately via equilibrated LU.
    let a_graded = Mat::from_rows([
        [1e-120_f64, 2e-120, -1e-120],
        [1.0, 4.0, 2.0],
        [3e120, -1e120, 5e120],
    ]);
    let x_true = Mat::from_rows([[1.5_f64], [-2.0], [0.75]]);
    let b = &a_graded * &x_true;
    let lu = Lu::new(a_graded.view()).unwrap();
    let x = lu.solve(b.view()).unwrap();
    for i in 0..3 {
        assert!((x[(i, 0)] - x_true[(i, 0)]).abs() < 1e-12);
    }

    // 2. Rank-deficient symmetric PSD matrix: PivotedCholesky detects exact rank,
    //    and LeastSquares::solve_auto falls back cleanly to SVD.
    let v = Mat::from_fn(6, 2, |i, j| {
        let base = (i + 1) as f64 * 0.5;
        if j == 0 { base } else { base * base }
    });
    let rank2 = &v * v.transpose();
    let pchol = PivotedCholesky::factor_with_tolerance(
        rank2.view(),
        Side::Lower,
        Some(1e-12),
        Executor::Seq,
    )
    .unwrap();
    assert_eq!(pchol.rank(), 2);

    let b_rd = Mat::from_fn(6, 1, |i, _| (i + 1) as f64);
    let (x_rd, rep) =
        LeastSquares::solve_auto(rank2.view(), b_rd.view(), LeastSquaresOptions::default())
            .unwrap();
    assert_eq!(rep.rank, 2);
    let res_rd = &b_rd - &(&rank2 * &x_rd);
    assert!(frob_norm_f64(&(rank2.transpose() * &res_rd)) < 1e-10);

    // 3. Indefinite symmetric matrix projected to PSD has all eigenvalues >= floor.
    let indef = Mat::from_rows([[2.0_f64, 3.0, 0.0], [3.0, -4.0, 1.0], [0.0, 1.0, 5.0]]);
    let floor = 1e-3;
    let proj = HermitianEigen::project_psd(indef.view(), Side::Lower, floor).unwrap();
    let eig_proj = HermitianEigen::new(proj.view(), Side::Lower).unwrap();
    for &w in eig_proj.eigenvalues() {
        assert!(w >= floor - 1e-12, "projected eigenvalue {w} < {floor}");
    }
}

#[test]
fn sparse_structure_fuzz_and_coo_accumulation_invariants() {
    let mut rng = SplitMix64::new(0x5A45_F022_0007);

    // 1. Randomized malformed CompressedPattern inputs must return Err(StructureError), never panic.
    for _ in 0..100 {
        let nrows = rng.next_usize(8);
        let ncols = rng.next_usize(8);
        let major = if (rng.next_u64() & 1) == 0 {
            Major::Col
        } else {
            Major::Row
        };
        let major_len = match major {
            Major::Col => ncols,
            Major::Row => nrows,
        };
        let minor_len = match major {
            Major::Col => nrows,
            Major::Row => ncols,
        };

        // Case A: wrong pointer length
        let bad_ptrs = vec![0u32; major_len]; // missing +1
        assert!(matches!(
            CompressedPattern::<u32>::new(major, nrows, ncols, bad_ptrs, vec![]),
            Err(StructureError::InvalidPointerLength { .. })
        ));

        // Case B: first pointer != 0
        let mut nz_first = vec![1u32; major_len + 1];
        nz_first[0] = 1;
        assert!(matches!(
            CompressedPattern::<u32>::new(major, nrows, ncols, nz_first, vec![0]),
            Err(StructureError::FirstPointerNotZero { actual: 1 })
        ));

        // Case C: non-monotonic pointers (when major_len >= 2 && minor_len >= 1)
        if major_len >= 2 && minor_len >= 1 {
            let mut ptrs = vec![0u32; major_len + 1];
            ptrs[1] = 1;
            ptrs[2] = 0;
            for p in &mut ptrs[2..] {
                *p = 0;
            }
            assert!(matches!(
                CompressedPattern::<u32>::new(major, nrows, ncols, ptrs, vec![0]),
                Err(StructureError::NonMonotonicPointers { .. })
            ));
        }

        // Case D: out-of-range minor index or duplicate index
        if major_len >= 1 && minor_len >= 1 {
            let mut ptrs = vec![0u32; major_len + 1];
            for p in &mut ptrs[1..] {
                *p = 1;
            }
            assert!(matches!(
                CompressedPattern::<u32>::new(
                    major,
                    nrows,
                    ncols,
                    ptrs.clone(),
                    vec![minor_len as u32],
                ),
                Err(StructureError::IndexOutOfBounds { .. })
            ));

            for p in &mut ptrs[1..] {
                *p = 2;
            }
            assert!(matches!(
                CompressedPattern::<u32>::new(major, nrows, ncols, ptrs, vec![0, 0]),
                Err(StructureError::DuplicateIndex { .. })
            ));
        }
    }

    // 2. Randomized COO duplicate accumulation matches dense reference for both CSC and CSR.
    for trial in 0..25 {
        let nrows = 1 + rng.next_usize(12);
        let ncols = 1 + rng.next_usize(12);
        let mut dense = Mat::<f64>::zeros(nrows, ncols);
        let mut coo_csc = Coo::<f64, u32>::new(nrows, ncols);
        let mut coo_csr = Coo::<f64, u32>::new(nrows, ncols);
        let nt = 1 + rng.next_usize(60);
        for _ in 0..nt {
            let r = rng.next_usize(nrows);
            let c = rng.next_usize(ncols);
            let v = rng.next_f64();
            dense[(r, c)] += v;
            coo_csc.push(r, c, v);
            coo_csr.push(r, c, v);
        }
        let (csc, _) = coo_csc.compile_csc().unwrap();
        let (csr, _) = coo_csr.compile_csr().unwrap();
        assert_eq!(csc.nnz(), csr.nnz(), "trial {trial} CSC/CSR nnz mismatch");
        for i in 0..nrows {
            for j in 0..ncols {
                let vc = csc.get(i, j).copied().unwrap_or(0.0);
                let vr = csr.get(i, j).copied().unwrap_or(0.0);
                assert!((vc - dense[(i, j)]).abs() < 1e-13);
                assert!((vr - dense[(i, j)]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn scratch_fixed_exact_boundary_req_minus_one_fails_and_req_succeeds() {
    let exec = Executor::Seq;
    let n = 12usize;
    let mut a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            10.0 + i as f64
        } else if i.abs_diff(j) == 1 {
            -1.0
        } else {
            0.0
        }
    });
    for i in 0..n {
        for j in 0..n {
            if i != j && i.abs_diff(j) == 2 {
                a[(i, j)] = 0.25;
            }
        }
    }

    fn check_boundary(
        name: &str,
        req: StackReq,
        mut op: impl FnMut(&mut MemStack) -> Result<(), SolveError>,
    ) {
        if req.size_bytes() > 0 {
            let short_req = StackReq::new_aligned::<u8>(req.size_bytes() - 1, req.align_bytes());
            let mut short_buf = MemBuffer::new(short_req);
            let err = op(MemStack::new(&mut short_buf)).unwrap_err();
            assert!(
                matches!(err, SolveError::InsufficientScratch { .. }),
                "{name}: expected InsufficientScratch for req-1, got {err:?}"
            );
        }
        let mut exact_buf = MemBuffer::new(req);
        op(MemStack::new(&mut exact_buf))
            .unwrap_or_else(|e| panic!("{name}: failed with exact scratch req: {e:?}"));
    }

    check_boundary(
        "Lu::factor",
        Lu::<f64>::factor_scratch_req(n, exec),
        |stack| Lu::factor_with_scratch(a.view(), LuOptions::default(), exec, stack).map(|_| ()),
    );

    check_boundary(
        "Cholesky::factor",
        Cholesky::<f64>::factor_scratch_req(n, exec),
        |stack| Cholesky::factor(a.view(), Side::Lower, exec, stack).map(|_| ()),
    );

    check_boundary(
        "Qr::factor",
        Qr::<f64>::factor_scratch_req(n, n, exec),
        |stack| Qr::factor(a.view(), exec, stack).map(|_| ()),
    );

    check_boundary(
        "Svd::compute",
        Svd::<f64>::compute_scratch_req(n, n, SvdJob::Thin, exec),
        |stack| Svd::compute(a.view(), SvdJob::Thin, exec, stack).map(|_| ()),
    );

    check_boundary(
        "HermitianEigen::compute",
        HermitianEigen::<f64>::compute_scratch_req(n, exec),
        |stack| HermitianEigen::compute(a.view(), Side::Lower, exec, stack).map(|_| ()),
    );

    // Sparse SymbolicLu & SparseLu boundary.
    let mut coo = Coo::<f64, u32>::new(n, n);
    for i in 0..n {
        for j in 0..n {
            if a[(i, j)] != 0.0 {
                coo.push(i, j, a[(i, j)]);
            }
        }
    }
    let (csc, _) = coo.compile_csc().unwrap();
    let lu_opts = SparseLuOptions::new(Ordering::Amd, true);
    let sym_req = SymbolicLu::<u32>::analyze_scratch_req(n, exec);
    check_boundary("SymbolicLu::analyze", sym_req, |stack| {
        SymbolicLu::analyze(csc.pattern(), lu_opts.symbolic, exec, stack).map(|_| ())
    });
    let mut abuf = MemBuffer::new(sym_req);
    let sym = SymbolicLu::analyze(
        csc.pattern(),
        lu_opts.symbolic,
        exec,
        MemStack::new(&mut abuf),
    )
    .unwrap();
    check_boundary(
        "SparseLu::factor",
        sym.factor_scratch_req::<f64>(exec),
        |stack| SparseLu::factor(csc.as_view(), &sym, lu_opts.numeric, exec, stack).map(|_| ()),
    );

    // Krylov CG & GMRES boundary.
    let id = IdentityPreconditioner::new(n);
    let b = vec![1.0_f64; n];
    let k_opts = IterativeOptions::<f64>::default().with_restart(6);
    check_boundary(
        "Cg::solve_in_place",
        Cg::scratch_req(&a.view(), &id, exec),
        |stack| {
            let mut x = vec![0.0_f64; n];
            Cg::solve_in_place(
                &a.view(),
                &id,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                k_opts,
                exec,
                stack,
            )
            .map(|_| ())
        },
    );
    check_boundary(
        "Gmres::solve_in_place",
        Gmres::scratch_req(&a.view(), &id, k_opts.restart, exec),
        |stack| {
            let mut x = vec![0.0_f64; n];
            Gmres::solve_in_place(
                &a.view(),
                &id,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                k_opts,
                exec,
                stack,
            )
            .map(|_| ())
        },
    );
}

#[test]
fn scheduler_fission_join_and_try_map_lanes_invariants() {
    let mut policy = SchedulerPolicy::default_for_host().clone();
    policy.fast_lanes = 4;
    policy.super_lanes = 4;
    policy.efficiency_lanes = 0;
    let sched = WorkScheduler::with_policy(policy);
    let exec = sched.fast_executor();

    // 1. par_try_map_lanes_or_serial matches serial results across 0..=17 items and propagates errors.
    for n in 0..=17usize {
        let out = sched
            .par_try_map_lanes_or_serial(
                n,
                DispatchOptions::interactive(),
                || Ok::<usize, usize>(0),
                || usize::MAX,
                |i, lane_calls, _ctx| {
                    *lane_calls += 1;
                    Ok(i * i + 1)
                },
            )
            .unwrap();
        let expected: Vec<usize> = (0..n).map(|i| i * i + 1).collect();
        assert_eq!(out, expected);

        if n > 0 {
            let fail_at = n / 2;
            let err = sched
                .par_try_map_lanes_or_serial(
                    n,
                    DispatchOptions::interactive(),
                    || Ok::<(), usize>(()),
                    || usize::MAX,
                    |i, _, _| if i == fail_at { Err(fail_at) } else { Ok(i) },
                )
                .unwrap_err();
            assert_eq!(err, fail_at);
        }
    }

    // 2. Executor::fission_for_each covers every task index exactly once with disjoint scratch.
    let per_lane = StackReq::new_aligned::<u64>(64, 64);
    let mut buf = MemBuffer::new(exec.fission_scratch_req(per_lane));
    let counts: Vec<std::sync::atomic::AtomicUsize> = (0..37)
        .map(|_| std::sync::atomic::AtomicUsize::new(0))
        .collect();
    exec.fission_for_each(37, MemStack::new(&mut buf), |idx, sub, stack| {
        assert!(stack.can_hold(sub.fission_scratch_req(per_lane)));
        let (slot, _) = stack.make_with::<u64>(64, |k| (idx + k) as u64);
        assert_eq!(slot[63], (idx + 63) as u64);
        counts[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    });
    assert!(
        counts
            .iter()
            .all(|c| c.load(std::sync::atomic::Ordering::Relaxed) == 1)
    );
}
