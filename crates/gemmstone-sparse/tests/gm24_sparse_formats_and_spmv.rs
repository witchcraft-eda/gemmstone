//! GM24 comprehensive parity tests for `BcsrMat`, `SellCSigmaMat`, decoupled `(u64, u32)` CSR,
//! NNZ-balanced Merge-Path CSR SpMV on skewed hub graphs, and row-major packed micro-panel SpMM.

use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone_core::{
    Accum, Complex64, ConjTrans, LinOp, MemBuffer, MemStack, Preconditioner, VectorView,
    VectorViewMut,
};
use gemmstone_matrix::Mat;
use gemmstone_sparse::{
    BcsrMat, CholeskyOptions, CompressedMat, Coo, CsrMat, NonsymAmgOptions,
    NonsymAmgPreconditioner, RasOptions, RasPreconditioner, SellCSigmaMat, SpmmWorkspace,
    SymbolicCholesky, SymbolicLu, SymbolicLuOptions, VALID_SELL_SLICE_HEIGHTS, merge_path_search,
    spmm_csr_decoupled_with_executor, spmm_packed_scratch_req, spmm_scaled_with_workspace,
    spmm_with_scratch, spmm_with_workspace, spmv, spmv_csr_decoupled_with_executor,
    spmv_with_executor,
};

fn build_block_poisson_csr_f64(grid_side: usize, block_dim: usize) -> CompressedMat<f64, usize> {
    let nodes = grid_side * grid_side;
    let n = nodes * block_dim;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for gy in 0..grid_side {
        for gx in 0..grid_side {
            let u = gy * grid_side + gx;

            for r in 0..block_dim {
                for c in 0..block_dim {
                    let val = if r == c {
                        10.0 + 0.3 * (r as f64) + 0.01 * ((u % 11) as f64)
                    } else {
                        0.25 * ((r as f64) - 0.5 * (c as f64))
                    };
                    coo.push(u * block_dim + r, u * block_dim + c, val);
                }
            }

            let neighbors = [
                (gx > 0).then(|| u - 1),
                (gx + 1 < grid_side).then(|| u + 1),
                (gy > 0).then(|| u - grid_side),
                (gy + 1 < grid_side).then(|| u + grid_side),
            ];

            for (dir, opt_v) in neighbors.into_iter().enumerate() {
                if let Some(v) = opt_v {
                    for r in 0..block_dim {
                        for c in 0..block_dim {
                            let val = -0.4 / (1.0 + ((r + c + dir) as f64));
                            coo.push(u * block_dim + r, v * block_dim + c, val);
                        }
                    }
                }
            }
        }
    }

    coo.compile_csr().unwrap().0
}

fn build_complex_nonsym_csr(n: usize) -> CompressedMat<Complex64, usize> {
    let mut coo = Coo::<Complex64, usize>::new(n, n);

    for i in 0..n {
        let diag = Complex64::from_cartesian(6.0 + (i % 5) as f64 * 0.2, 0.4 * ((i % 3) as f64));
        coo.push(i, i, diag);

        if i + 1 < n {
            coo.push(i, i + 1, Complex64::from_cartesian(-0.8, 0.25));
        }

        if i > 0 {
            coo.push(i, i - 1, Complex64::from_cartesian(-0.6, -0.3));
        }

        let jump = (i * 17 + 7) % n;

        if jump != i {
            coo.push(i, jump, Complex64::from_cartesian(0.15, -0.2));
        }
    }

    coo.compile_csr().unwrap().0
}

fn max_rel_diff_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        num = num.max((x - y).abs());
        den = den.max(x.abs()).max(y.abs());
    }

    num / den.max(1.0)
}

fn max_rel_diff_c64(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        let mag = (d.re * d.re + d.im * d.im).sqrt();
        let mx = (x.re * x.re + x.im * x.im).sqrt();
        let my = (y.re * y.re + y.im * y.im).sqrt();
        num = num.max(mag);
        den = den.max(mx).max(my);
    }

    num / den.max(1.0)
}

fn make_pool(lanes: usize) -> WorkScheduler {
    let mut policy = SchedulerPolicy::from_hardware(HardwareTopology::detect());
    policy.fast_lanes = lanes;
    WorkScheduler::with_policy(policy)
}

#[test]
fn bcsr_all_block_sizes_real_complex_roundtrip_and_parallel_parity() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();

    // Specialized unrolled kernels (2x2, 3x3, 4x4, 6x6) + general rectangular fallback (5x3) +
    // non-multiple dimensions.
    for &(br, bc, side) in &[(2, 2, 14), (3, 3, 12), (4, 4, 10), (6, 6, 8), (5, 3, 10)] {
        let base_csr = build_block_poisson_csr_f64(side, br.max(bc));
        // Trim non-square test case cleanly when br != bc.
        let mut coo = Coo::<f64, usize>::new(base_csr.nrows() - 1, base_csr.ncols() - 2);

        for r in 0..(base_csr.nrows() - 1) {
            let (cols, vals) = base_csr.as_view().lane(r);

            for (&c, &v) in cols.iter().zip(vals) {
                if c < base_csr.ncols() - 2 {
                    coo.push(r, c, v);
                }
            }
        }

        let csr = coo.compile_csr().unwrap().0;
        let bcsr: BcsrMat<f64, u64, u32> = BcsrMat::from_compressed(csr.as_view(), br, bc).unwrap();
        let roundtrip = bcsr.to_compressed::<usize>().unwrap();

        let (m, n) = csr.shape();
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13 + 0.2).sin()).collect();
        let xt: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.09 - 0.1).cos()).collect();

        for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let (xin, out_len) = match trans {
                ConjTrans::NoTrans => (&x[..], m),
                ConjTrans::Trans | ConjTrans::ConjTrans => (&xt[..], n),
            };

            for (accum, alpha) in [(Accum::Replace, 1.0), (Accum::Add, -1.75)] {
                let mut y_ref = vec![0.42_f64; out_len];
                let mut y_bcsr_seq = vec![0.42_f64; out_len];
                let mut y_bcsr_par = vec![0.42_f64; out_len];
                let mut y_rt = vec![0.42_f64; out_len];

                spmv(
                    csr.as_view(),
                    trans,
                    VectorView::from_slice(xin),
                    VectorViewMut::from_slice(&mut y_ref),
                    accum,
                    alpha,
                )
                .unwrap();
                bcsr.spmv(
                    trans,
                    VectorView::from_slice(xin),
                    VectorViewMut::from_slice(&mut y_bcsr_seq),
                    accum,
                    alpha,
                )
                .unwrap();
                bcsr.spmv_with_executor(
                    trans,
                    VectorView::from_slice(xin),
                    VectorViewMut::from_slice(&mut y_bcsr_par),
                    accum,
                    alpha,
                    exec,
                )
                .unwrap();
                spmv(
                    roundtrip.as_view(),
                    trans,
                    VectorView::from_slice(xin),
                    VectorViewMut::from_slice(&mut y_rt),
                    accum,
                    alpha,
                )
                .unwrap();

                assert!(
                    max_rel_diff_f64(&y_ref, &y_bcsr_seq) <= 1e-12,
                    "BCSR ({br}x{bc}) seq mismatch for {trans:?}"
                );
                assert!(
                    max_rel_diff_f64(&y_ref, &y_bcsr_par) <= 1e-12,
                    "BCSR ({br}x{bc}) par mismatch for {trans:?}"
                );
                assert!(
                    max_rel_diff_f64(&y_ref, &y_rt) <= 1e-12,
                    "BCSR ({br}x{bc}) roundtrip mismatch"
                );
            }
        }

        // Verify LinOp trait on square BCSR.
        let bcsr_sq: BcsrMat<f64, u64, u32> =
            BcsrMat::from_compressed(base_csr.as_view(), br, bc).unwrap();
        let xsq: Vec<f64> = (0..base_csr.ncols())
            .map(|i| ((i as f64) * 0.07).cos())
            .collect();
        let mut y_linop = vec![0.0_f64; base_csr.nrows()];
        let mut y_ref = vec![0.0_f64; base_csr.nrows()];

        bcsr_sq
            .apply(
                VectorView::from_slice(&xsq),
                VectorViewMut::from_slice(&mut y_linop),
                Accum::Replace,
                1.0,
                exec,
                MemStack::new(&mut []),
            )
            .unwrap();
        spmv(
            base_csr.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&xsq),
            VectorViewMut::from_slice(&mut y_ref),
            Accum::Replace,
            1.0,
        )
        .unwrap();
        assert!(max_rel_diff_f64(&y_ref, &y_linop) <= 1e-12);
    }

    // Complex64 ConjTrans parity for BcsrMat (3x3).
    let c_csr = build_complex_nonsym_csr(97);
    let c_bcsr: BcsrMat<Complex64, usize, u32> =
        BcsrMat::from_compressed(c_csr.as_view(), 3, 3).unwrap();
    let cx: Vec<Complex64> = (0..97)
        .map(|i| Complex64::from_cartesian((i as f64 * 0.11).sin(), (i as f64 * 0.07).cos()))
        .collect();
    let mut cy_ref = vec![Complex64::from_cartesian(0.0, 0.0); 97];
    let mut cy_bcsr = vec![Complex64::from_cartesian(0.0, 0.0); 97];

    spmv(
        c_csr.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&cx),
        VectorViewMut::from_slice(&mut cy_ref),
        Accum::Replace,
        Complex64::from_cartesian(1.2, -0.5),
    )
    .unwrap();
    c_bcsr
        .spmv(
            ConjTrans::ConjTrans,
            VectorView::from_slice(&cx),
            VectorViewMut::from_slice(&mut cy_bcsr),
            Accum::Replace,
            Complex64::from_cartesian(1.2, -0.5),
        )
        .unwrap();
    assert!(max_rel_diff_c64(&cy_ref, &cy_bcsr) <= 1e-12);
}

#[test]
fn sell_c_sigma_all_slice_heights_and_sorting_windows_match_csr() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();

    // Skewed matrix with variable row lengths to exercise sigma sorting & padding.
    let n = 650;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for r in 0..n {
        coo.push(r, r, 5.0 + (r % 9) as f64 * 0.25);
        let extra = match r % 11 {
            0 => 45,
            1 => 18,
            _ => 4,
        };

        for k in 1..=extra {
            let c = (r + k * 7) % n;

            if c != r {
                coo.push(r, c, -0.15 / (k as f64));
            }
        }
    }

    let csr = coo.compile_csr().unwrap().0;
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.051).sin()).collect();

    for &slice_h in &VALID_SELL_SLICE_HEIGHTS {
        for &sigma in &[1usize, 32, n] {
            let sell: SellCSigmaMat<f64, u32> =
                SellCSigmaMat::from_compressed(csr.as_view(), slice_h, sigma).unwrap();
            assert_eq!(sell.perm().len(), n);
            assert_eq!(sell.inv_perm().len(), n);

            for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let mut y_ref = vec![0.3_f64; n];
                let mut y_seq = vec![0.3_f64; n];
                let mut y_par = vec![0.3_f64; n];

                spmv(
                    csr.as_view(),
                    trans,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_ref),
                    Accum::Add,
                    1.35,
                )
                .unwrap();
                sell.spmv(
                    trans,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_seq),
                    Accum::Add,
                    1.35,
                )
                .unwrap();
                sell.spmv_with_executor(
                    trans,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_par),
                    Accum::Add,
                    1.35,
                    exec,
                )
                .unwrap();

                assert!(
                    max_rel_diff_f64(&y_ref, &y_seq) <= 1e-12,
                    "SELL-{slice_h}-{sigma} seq mismatch for {trans:?}"
                );
                assert!(
                    max_rel_diff_f64(&y_ref, &y_par) <= 1e-12,
                    "SELL-{slice_h}-{sigma} par mismatch for {trans:?}"
                );
            }

            // Permuted SpMV must match `y_ref[perm[p]]`!
            let mut y_ref = vec![0.0_f64; n];
            let mut y_perm = vec![0.0_f64; n];
            spmv(
                csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y_ref),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            sell.spmv_permuted_with_executor(
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y_perm),
                Accum::Replace,
                1.0,
                exec,
            )
            .unwrap();

            for (p, &orig_row) in sell.perm().iter().enumerate() {
                assert!(
                    (y_perm[p] - y_ref[orig_row]).abs() <= 1e-12 * y_ref[orig_row].abs().max(1.0),
                    "SELL-{slice_h}-{sigma} permuted mismatch at {p}"
                );
            }
        }
    }
}

#[test]
fn decoupled_u64_u32_csr_ops_and_symbolic_preconditioner_adapters() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();

    // 2D SPD grid for Cholesky, LU, RAS, and NonsymAMG decoupled adapters.
    let side = 16usize;
    let n = side * side;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for gy in 0..side {
        for gx in 0..side {
            let u = gy * side + gx;
            coo.push(u, u, 4.5);

            if gx > 0 {
                coo.push(u, u - 1, -1.0);
            }

            if gx + 1 < side {
                coo.push(u, u + 1, -1.0);
            }

            if gy > 0 {
                coo.push(u, u - side, -1.0);
            }

            if gy + 1 < side {
                coo.push(u, u + side, -1.0);
            }
        }
    }

    let csr_std = coo.compile_csr().unwrap().0;
    let csr_dec: CsrMat<f64, u64, u32> = CsrMat::from_compressed(csr_std.as_view()).unwrap();
    let roundtrip = csr_dec.to_compressed::<usize>().unwrap();
    assert_eq!(roundtrip.nnz(), csr_std.nnz());

    // SpMV + LinOp + SpMM parity on decoupled (u64, u32) CSR.
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
    let mut y_ref = vec![0.0_f64; n];
    let mut y_dec = vec![0.0_f64; n];
    let mut y_linop = vec![0.0_f64; n];

    spmv(
        csr_std.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y_ref),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    spmv_csr_decoupled_with_executor(
        csr_dec.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y_dec),
        Accum::Replace,
        1.0,
        exec,
    )
    .unwrap();
    csr_dec
        .apply(
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut y_linop),
            Accum::Replace,
            1.0,
            exec,
            MemStack::new(&mut []),
        )
        .unwrap();

    assert!(max_rel_diff_f64(&y_ref, &y_dec) <= 1e-12);
    assert!(max_rel_diff_f64(&y_ref, &y_linop) <= 1e-12);

    // Multi-RHS decoupled SpMM.
    let nrhs = 6usize;
    let mut bx = Mat::try_zeros(n, nrhs).unwrap();
    let mut by = Mat::try_zeros(n, nrhs).unwrap();

    for c in 0..nrhs {
        for r in 0..n {
            bx[(r, c)] = ((r * 3 + c * 11) as f64 * 0.05).cos();
        }
    }

    spmm_csr_decoupled_with_executor(
        csr_dec.as_view(),
        ConjTrans::NoTrans,
        bx.view(),
        by.view_mut(),
        Accum::Replace,
        1.5,
        exec,
    )
    .unwrap();

    for c in 0..nrhs {
        let mut col_ref = vec![0.0_f64; n];
        let col_x: Vec<f64> = (0..n).map(|r| bx[(r, c)]).collect();
        spmv(
            csr_std.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&col_x),
            VectorViewMut::from_slice(&mut col_ref),
            Accum::Replace,
            1.5,
        )
        .unwrap();
        let col_got: Vec<f64> = (0..n).map(|r| by[(r, c)]).collect();
        assert!(max_rel_diff_f64(&col_ref, &col_got) <= 1e-12);
    }

    // Decoupled adapters for SymbolicCholesky, SymbolicLu, RAS, and NonsymAMG.
    let mut sym_buf = MemBuffer::new(gemmstone_core::StackReq::new::<u8>(2 * 1024 * 1024));
    let sym_chol = SymbolicCholesky::analyze_decoupled(
        csr_dec.pattern(),
        CholeskyOptions::default(),
        exec,
        MemStack::new(sym_buf.as_mut()),
    )
    .unwrap();
    assert_eq!(sym_chol.nrows(), n);

    let sym_lu = SymbolicLu::analyze_decoupled(
        csr_dec.pattern(),
        SymbolicLuOptions::default(),
        exec,
        MemStack::new(sym_buf.as_mut()),
    )
    .unwrap();
    assert_eq!(sym_lu.nrows(), n);

    let ras = RasPreconditioner::setup_csr_decoupled(
        csr_dec.as_view(),
        RasOptions::default().with_num_subdomains(4),
        exec,
    )
    .unwrap();
    let mut ras_buf = MemBuffer::new(ras.apply_scratch_req(exec));
    let mut z_ras = vec![0.0_f64; n];
    ras.apply(
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut z_ras),
        exec,
        MemStack::new(ras_buf.as_mut()),
    )
    .unwrap();
    assert!(z_ras.iter().all(|v| v.is_finite()));

    let amg = NonsymAmgPreconditioner::setup_csr_decoupled(
        csr_dec.as_view(),
        NonsymAmgOptions::default(),
    )
    .unwrap();
    let mut amg_buf = MemBuffer::new(amg.apply_scratch_req(exec));
    let mut z_amg = vec![0.0_f64; n];
    amg.apply(
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut z_amg),
        exec,
        MemStack::new(amg_buf.as_mut()),
    )
    .unwrap();
    assert!(z_amg.iter().all(|v| v.is_finite()));

    // BCSR and SELL-C-sigma directly from decoupled (u64, u32) CSR.
    let bcsr: BcsrMat<f64, u64, u32> =
        BcsrMat::from_csr_decoupled(csr_dec.as_view(), 4, 4).unwrap();
    let sell: SellCSigmaMat<f64, u32> =
        SellCSigmaMat::from_csr_decoupled(csr_dec.as_view(), 8, 32).unwrap();
    let mut y_b = vec![0.0_f64; n];
    let mut y_s = vec![0.0_f64; n];
    bcsr.spmv(
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y_b),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    sell.spmv(
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y_s),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    assert!(max_rel_diff_f64(&y_ref, &y_b) <= 1e-12);
    assert!(max_rel_diff_f64(&y_ref, &y_s) <= 1e-12);
}

#[test]
fn merge_path_spmv_on_skewed_power_law_hub_matrix_matches_serial() {
    // Heavily skewed hub matrix: rows 0, 1, 2 each have ~8,000 nonzeros (forcing intra-row
    // Merge-Path splitting across threads!) while rows 3..n have only 5 nonzeros.
    let n = 10_000usize;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for hub in 0..3 {
        for c in (0..n).step_by(2) {
            coo.push(hub, c, 0.01 * (((hub + 1) * (c % 17 + 1)) as f64));
        }
    }

    for r in 3..n {
        coo.push(r, r, 4.0);
        coo.push(r, (r * 3 + 1) % n, -0.5);
        coo.push(r, (r * 7 + 5) % n, 0.25);
        coo.push(r, r % 3, -0.1);
    }

    let csr = coo.compile_csr().unwrap().0;
    let ptrs = csr.as_view().ptrs();
    let total_work = n + csr.nnz();

    // Verify merge_path_search invariants across sampled diagonals.
    for p in 0..=16 {
        let diag = (p * total_work) / 16;
        let (r, k) = merge_path_search(ptrs, n, diag);
        assert_eq!(r + k, diag);
        assert!(r <= n);

        if r < n {
            assert!(ptrs[r] <= k && k <= ptrs[r + 1]);
        }
    }

    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.019).sin()).collect();
    let mut y_seq = vec![0.25_f64; n];

    spmv(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut y_seq),
        Accum::Add,
        1.5,
    )
    .unwrap();

    for lanes in [2, 4] {
        let sched = make_pool(lanes);
        let mut y_par = vec![0.25_f64; n];
        spmv_with_executor(
            csr.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut y_par),
            Accum::Add,
            1.5,
            sched.fast_executor(),
        )
        .unwrap();

        assert!(
            max_rel_diff_f64(&y_seq, &y_par) <= 1e-12,
            "Merge-Path skewed SpMV mismatch on {lanes} lanes"
        );
    }
}

#[test]
fn packed_spmm_workspace_and_scratch_match_column_spmv() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();
    let csr = build_block_poisson_csr_f64(18, 2); // n = 648
    let n = csr.nrows();

    let mut ws = SpmmWorkspace::<f64>::new();

    for &nrhs in &[4usize, 16, 25, 32] {
        let mut x = Mat::try_zeros(n, nrhs).unwrap();

        for c in 0..nrhs {
            for r in 0..n {
                x[(r, c)] = (((r * 5 + c * 13) as f64) * 0.03).sin();
            }
        }

        for trans in [ConjTrans::NoTrans, ConjTrans::Trans] {
            let mut y_ref = Mat::try_zeros(n, nrhs).unwrap();
            let mut y_ws = Mat::try_zeros(n, nrhs).unwrap();
            let mut y_scaled = Mat::try_zeros(n, nrhs).unwrap();
            let mut y_scratch = Mat::try_zeros(n, nrhs).unwrap();

            for c in 0..nrhs {
                for r in 0..n {
                    let init = 0.2 * ((r + c) % 7) as f64;
                    y_ref[(r, c)] = init;
                    y_ws[(r, c)] = init;
                    y_scaled[(r, c)] = init;
                    y_scratch[(r, c)] = init;
                }
            }

            // Reference: column-by-column SpMV (`y = 0.5 * y + 1.25 * op(A) * x` for scaled,
            // and `y += 1.25 * op(A) * x` for workspace/scratch).
            for c in 0..nrhs {
                let xcol: Vec<f64> = (0..n).map(|r| x[(r, c)]).collect();
                let mut ycol: Vec<f64> = (0..n).map(|r| y_ref[(r, c)]).collect();
                spmv(
                    csr.as_view(),
                    trans,
                    VectorView::from_slice(&xcol),
                    VectorViewMut::from_slice(&mut ycol),
                    Accum::Add,
                    1.25,
                )
                .unwrap();

                for r in 0..n {
                    y_ref[(r, c)] = ycol[r];
                }
            }

            spmm_with_workspace(
                csr.as_view(),
                trans,
                x.view(),
                y_ws.view_mut(),
                Accum::Add,
                1.25,
                exec,
                &mut ws,
            )
            .unwrap();

            let req = spmm_packed_scratch_req::<f64>(n, nrhs);
            let mut buf = MemBuffer::new(req);
            spmm_with_scratch(
                csr.as_view(),
                trans,
                x.view(),
                y_scratch.view_mut(),
                Accum::Add,
                1.25,
                exec,
                MemStack::new(buf.as_mut()),
            )
            .unwrap();

            spmm_scaled_with_workspace(
                csr.as_view(),
                trans,
                x.view(),
                y_scaled.view_mut(),
                1.25,
                1.0,
                exec,
                &mut ws,
            )
            .unwrap();

            for c in 0..nrhs {
                let rcol: Vec<f64> = (0..n).map(|r| y_ref[(r, c)]).collect();
                let wcol: Vec<f64> = (0..n).map(|r| y_ws[(r, c)]).collect();
                let scol: Vec<f64> = (0..n).map(|r| y_scratch[(r, c)]).collect();
                let bcol: Vec<f64> = (0..n).map(|r| y_scaled[(r, c)]).collect();

                assert!(
                    max_rel_diff_f64(&rcol, &wcol) <= 1e-12,
                    "spmm_with_workspace mismatch (nrhs={nrhs}, trans={trans:?})"
                );
                assert!(
                    max_rel_diff_f64(&rcol, &scol) <= 1e-12,
                    "spmm_with_scratch mismatch (nrhs={nrhs}, trans={trans:?})"
                );
                assert!(
                    max_rel_diff_f64(&rcol, &bcol) <= 1e-12,
                    "spmm_scaled_with_workspace mismatch (nrhs={nrhs}, trans={trans:?})"
                );
            }
        }
    }

    // Complex64 packed SpMM check.
    let c_csr = build_complex_nonsym_csr(120);
    let mut cx = Mat::try_zeros(120, 18).unwrap();
    let mut cy_got = Mat::try_zeros(120, 18).unwrap();

    for c in 0..18 {
        for r in 0..120 {
            cx[(r, c)] = Complex64::from_cartesian(
                ((r + c) as f64 * 0.05).sin(),
                ((r * 2 + c) as f64 * 0.03).cos(),
            );
        }
    }

    let mut cws = SpmmWorkspace::<Complex64>::new();
    let alpha = Complex64::from_cartesian(0.8, -0.3);
    spmm_with_workspace(
        c_csr.as_view(),
        ConjTrans::ConjTrans,
        cx.view(),
        cy_got.view_mut(),
        Accum::Replace,
        alpha,
        exec,
        &mut cws,
    )
    .unwrap();

    for c in 0..18 {
        let xcol: Vec<Complex64> = (0..120).map(|r| cx[(r, c)]).collect();
        let mut rcol = vec![Complex64::from_cartesian(0.0, 0.0); 120];
        spmv(
            c_csr.as_view(),
            ConjTrans::ConjTrans,
            VectorView::from_slice(&xcol),
            VectorViewMut::from_slice(&mut rcol),
            Accum::Replace,
            alpha,
        )
        .unwrap();
        let gcol: Vec<Complex64> = (0..120).map(|r| cy_got[(r, c)]).collect();
        assert!(max_rel_diff_c64(&rcol, &gcol) <= 1e-12);
    }
}
