//! Sprint GM20 integration tests for CKTSO (`CAMD` + portfolio, `SpeculativeEGraphLu`,
//! `HybridParallelTrsv`) and Caracal (`StaticSupernodalSchedule`, right-looking `OocCholesky`
//! target-`cblk` residency & slot recycling, and `OocLu` cold async eviction).

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Complex64, ConjTrans, Diag, Executor, Float, KernelScalar, MemBuffer, MemStack, Side,
    VectorViewMut,
};
use gemmstone_sparse::ooc::{OocCholesky, OocLu, OocOptions};
use gemmstone_sparse::{
    CholeskyOptions, CircuitOrderingKind, CompressedMat, CompressedView, Coo, HybridParallelTrsv,
    HybridTrsvOptions, LuOptions, Major, Ordering, RefactorStatus, SparseCholesky, SparseIndex,
    SparseLu, SpeculativeEGraphLu, SpeculativeEGraphWorkspace, SpeculativeLuOptions,
    StaticScheduleOptions, StaticSupernodalSchedule, SupernodalTaskKind, SymbolicCholesky,
    SymbolicLu, SymbolicLuOptions, amf_order, camd_order, compressed_norm_1,
    incomplete_nd_camd_order, select_best_circuit_ordering,
    select_best_circuit_ordering_with_executor, sptrsv,
};

/// Build an unsymmetric 2D/3D circuit MNA matrix with optional diagonal perturbation on chosen
/// columns to trigger controlled mid-factorization pivoting.
fn build_3d_circuit_csc<T: KernelScalar>(
    nx: usize,
    ny: usize,
    nz: usize,
    diag_scale: f64,
    perturb_col: Option<(usize, f64)>,
) -> CompressedMat<T, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut coo = Coo::<T, u32>::new(n, n);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                let mut d = diag_scale + 0.05 * ((u % 11) as f64);
                let mut col_off_mult = 1.0_f64;

                if let Some((pc, val)) = perturb_col
                    && u == pc
                {
                    d = val;
                    col_off_mult = 200.0;
                }

                let diag_v = T::from_real_imag(T::Real::from_f64(d), T::Real::from_f64(0.2));
                coo.push(u, u, diag_v);

                if x + 1 < nx {
                    coo.push(
                        u,
                        u + 1,
                        T::from_real_imag(T::Real::from_f64(-1.3), T::Real::from_f64(0.15)),
                    );
                    coo.push(
                        u + 1,
                        u,
                        T::from_real_imag(
                            T::Real::from_f64(-0.7 * col_off_mult),
                            T::Real::from_f64(-0.1),
                        ),
                    );
                }

                if y + 1 < ny {
                    coo.push(
                        u,
                        u + nx,
                        T::from_real_imag(T::Real::from_f64(-1.1), T::Real::from_f64(-0.12)),
                    );
                    coo.push(
                        u + nx,
                        u,
                        T::from_real_imag(
                            T::Real::from_f64(-0.8 * col_off_mult),
                            T::Real::from_f64(0.08),
                        ),
                    );
                }

                if z + 1 < nz {
                    coo.push(
                        u,
                        u + stride_z,
                        T::from_real_imag(T::Real::from_f64(-1.2), T::Real::from_f64(0.05)),
                    );
                    coo.push(
                        u + stride_z,
                        u,
                        T::from_real_imag(
                            T::Real::from_f64(-0.6 * col_off_mult),
                            T::Real::from_f64(-0.07),
                        ),
                    );
                }
            }
        }
    }

    // Add a few long-range feedback transconductance edges to exercise wide EGraph + BTF core.
    if n >= 32 {
        for i in (0..n).step_by(17) {
            let j = (i * 7 + 13) % n;

            if i != j {
                coo.push(
                    i,
                    j,
                    T::from_real_imag(T::Real::from_f64(0.18), T::Real::from_f64(-0.04)),
                );
            }
        }
    }

    coo.compile_csc().expect("valid 3D circuit CSC").0
}

/// Build an SPD 3D 7-point Laplacian CSC matrix.
fn build_3d_spd_csc(nx: usize, ny: usize, nz: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                coo.push(u, u, 7.5 + 0.02 * ((u % 7) as f64));

                if x + 1 < nx {
                    coo.push(u, u + 1, -1.0);
                    coo.push(u + 1, u, -1.0);
                }

                if y + 1 < ny {
                    coo.push(u, u + nx, -1.0);
                    coo.push(u + nx, u, -1.0);
                }

                if z + 1 < nz {
                    coo.push(u, u + stride_z, -1.0);
                    coo.push(u + stride_z, u, -1.0);
                }
            }
        }
    }

    coo.compile_csc().expect("valid 3D SPD CSC").0
}

fn deterministic_rhs<T: KernelScalar>(n: usize, seed: usize) -> Vec<T> {
    (0..n)
        .map(|i| {
            let p = ((i.wrapping_mul(29) + seed.wrapping_mul(53)) % 997) as f64;
            let re = (p * 0.017).sin() + 0.3 * ((i as f64) * 0.013).cos();
            let im = (p * 0.023).cos() - 0.2 * ((i as f64) * 0.019).sin();
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        })
        .collect()
}

fn apply_op_csc<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    mode: ConjTrans,
    x: &[T],
) -> Vec<T> {
    let n = mat.nrows();
    let mut y = vec![T::ZERO; n];

    match mode {
        ConjTrans::NoTrans => {
            for (col, &xc) in x.iter().enumerate().take(n) {
                let (rows, vals) = mat.lane(col);

                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    y[r.to_usize()] += v * xc;
                }
            }
        }
        ConjTrans::Trans => {
            for (col, y_slot) in y.iter_mut().enumerate().take(n) {
                let (rows, vals) = mat.lane(col);
                let mut sum = T::ZERO;

                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    sum += v * x[r.to_usize()];
                }

                *y_slot = sum;
            }
        }
        ConjTrans::ConjTrans => {
            for (col, y_slot) in y.iter_mut().enumerate().take(n) {
                let (rows, vals) = mat.lane(col);
                let mut sum = T::ZERO;

                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    sum += v.conj() * x[r.to_usize()];
                }

                *y_slot = sum;
            }
        }
    }

    y
}

fn scaled_residual<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    mode: ConjTrans,
    x: &[T],
    b: &[T],
) -> f64 {
    let ax = apply_op_csc(mat, mode, x);
    let mut err_sq = 0.0_f64;
    let mut x_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..x.len() {
        err_sq += (ax[i] - b[i]).abs_sq().to_f64();
        x_sq += x[i].abs_sq().to_f64();
        b_sq += b[i].abs_sq().to_f64();
    }

    let a_norm = compressed_norm_1(mat).expect("norm_1").to_f64();
    let denom = a_norm * x_sq.sqrt() + b_sq.sqrt();

    if denom == 0.0 {
        err_sq.sqrt()
    } else {
        err_sq.sqrt() / denom
    }
}

fn max_rel_diff<T: KernelScalar>(a: &[T], b: &[T]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        diff_sq += (x - y).abs_sq().to_f64();
        ref_sq += y.abs_sq().to_f64();
    }

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / ref_sq.sqrt()
    }
}

fn assert_valid_permutation(perm: &[usize], n: usize) {
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];

    for &p in perm {
        assert!(p < n, "out-of-range permutation index {p} >= {n}");
        assert!(!seen[p], "duplicate permutation index {p}");
        seen[p] = true;
    }
}

#[test]
fn camd_respects_group_constraints_and_portfolio_races_deterministically() {
    let mat = build_3d_spd_csc(12, 12, 4);
    let pat = mat.pattern();
    let n = pat.nrows();

    // Build explicit 3-tier separator constraints: leaves 0 & 1 before separator 2.
    let mut constraints = vec![0usize; n];

    for (v, slot) in constraints.iter_mut().enumerate() {
        let z = v / 144;
        let y = (v % 144) / 12;

        if y == 6 {
            *slot = 2;
        } else if z >= 2 {
            *slot = 1;
        } else {
            *slot = 0;
        }
    }

    let camd_perm = camd_order(pat, &constraints).expect("camd_order succeeds");
    let amf_perm = amf_order(pat).expect("amf_order succeeds");
    let nd_camd_perm = incomplete_nd_camd_order(pat, 3).expect("incomplete_nd_camd_order succeeds");

    let pool = ThreadPool::new(4);
    let best_seq = select_best_circuit_ordering(pat).expect("seq portfolio");
    let best_par = select_best_circuit_ordering_with_executor(pat, pool.executor())
        .expect("parallel portfolio");

    assert_valid_permutation(&camd_perm, n);
    assert_valid_permutation(&amf_perm, n);
    assert_valid_permutation(&nd_camd_perm, n);

    for i in 1..n {
        assert!(
            constraints[camd_perm[i - 1]] <= constraints[camd_perm[i]],
            "CAMD violated group priority monotonicity at position {i}"
        );
    }

    assert_eq!(best_seq.kind, best_par.kind);
    assert_eq!(best_seq.perm, best_par.perm);
    assert_eq!(best_seq.predicted_nnz_l, best_par.predicted_nnz_l);
    assert_eq!(best_seq.candidates, best_par.candidates);
    assert_eq!(best_seq.candidates.len(), 3);

    let min_cand = best_seq
        .candidates
        .iter()
        .map(|&(_, nnz)| nnz)
        .min()
        .unwrap();
    assert_eq!(best_seq.predicted_nnz_l, min_cand);
    assert!(matches!(
        best_seq.kind,
        CircuitOrderingKind::Amd | CircuitOrderingKind::Amf | CircuitOrderingKind::IncompleteNdCamd
    ));
}

#[test]
fn speculative_egraph_lu_fast_path_and_forced_repivot_cluster_and_pipeline_no_deadlock() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    // 8x8x6 = 384-node unsymmetric 3D circuit producing wide Cluster levels + narrow Pipeline tail.
    let base_mat = build_3d_circuit_csc::<f64>(8, 8, 6, 9.5, None);
    let n = base_mat.nrows();
    let rhs = deterministic_rhs::<f64>(n, 11);

    let spec_opts = SpeculativeLuOptions::default()
        .with_pivot_tolerance(0.05)
        .with_cluster_min_width(8);
    let lu_opts = LuOptions {
        symbolic: SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
        numeric: Default::default(),
    };

    let mut spec =
        SpeculativeEGraphLu::factor_with_options(base_mat.as_view(), lu_opts, spec_opts, exec)
            .expect("initial SpeculativeEGraphLu");
    let mut ws = SpeculativeEGraphWorkspace::for_solver(&spec, exec);

    assert!(
        spec.cluster_cols() > 0 && spec.pipeline_cols() > 0,
        "expected both Cluster ({}) and Pipeline ({}) columns",
        spec.cluster_cols(),
        spec.pipeline_cols()
    );

    // 1. Fast-path speculative refactorization (perturbed values, pivots remain stable).
    let warm_mat = build_3d_circuit_csc::<f64>(8, 8, 6, 10.25, None);
    let fast_report = spec
        .refactor_with_workspace(warm_mat.as_view(), &mut ws, exec)
        .expect("fast-path refactor");

    assert_eq!(fast_report.status, RefactorStatus::Reused);
    assert!(!fast_report.egraph_rebuilt);
    assert_eq!(fast_report.tail_repivoted_cols, 0);

    // Reference SparseLu parity across NoTrans, Trans, ConjTrans.
    let mut sym_buf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n, exec));
    let sym = SymbolicLu::analyze(warm_mat.pattern(), lu_opts.symbolic, exec, &mut sym_buf)
        .expect("ref symbolic");
    let mut fac_buf = MemBuffer::new(sym.factor_scratch_req::<f64>(exec));
    let ref_lu = SparseLu::factor(
        warm_mat.as_view(),
        &sym,
        lu_opts.numeric,
        exec,
        &mut fac_buf,
    )
    .expect("ref SparseLu");

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x_spec = rhs.clone();
        spec.solve_vec_in_place(VectorViewMut::from_slice(&mut x_spec), mode, &mut ws)
            .expect("spec fast solve");
        let res = scaled_residual(warm_mat.as_view(), mode, &x_spec, &rhs);
        assert!(res < 1e-12, "fast-path {mode:?} residual {res:e}");

        let rhs_m = gemmstone_sparse::Mat::from_fn(n, 1, |r, _| rhs[r]);
        let x_ref_m = ref_lu.solve_trans(mode, rhs_m.view()).expect("ref solve");
        let x_ref: Vec<f64> = (0..n).map(|r| x_ref_m[(r, 0)]).collect();
        assert!(max_rel_diff(&x_spec, &x_ref) < 1e-12);
    }

    // 2. Forced mid-factorization re-pivoting stress tests:
    //    Explicitly target columns in BOTH Cluster Mode (wide front) AND Pipeline Mode (narrow
    //    tail) by perturbing `A[col, col] = 1e-12` and boosting ONLY a lower-eliminated neighbor
    //    in that column by `1e5x` (leaving upper neighbors unchanged so Schur fill on the
    //    diagonal stays O(1) while `max_{k>i} |x_k| >= 1e5`), guaranteeing mid-flight pivot
    //    failure across active `cauldrun` worker threads (verifying zero deadlock + exact parity)!
    let col_perm_snapshot = spec.symbolic().col_perm().to_vec();
    let mut inv_col_perm = vec![0usize; n];

    for (pos, &oc) in col_perm_snapshot.iter().enumerate() {
        inv_col_perm[oc.to_usize()] = pos;
    }

    let c_cols = spec.cluster_cols();
    let p_cols = spec.pipeline_cols();
    let find_with_lower = |start_pos: usize, lo: usize, hi: usize| -> usize {
        let ptrs = warm_mat.pattern().ptrs();
        let idxs = warm_mat.pattern().indices();

        for delta in 0..(hi - lo) {
            for cand in [
                start_pos.saturating_add(delta),
                start_pos.saturating_sub(delta),
            ] {
                if cand < lo || cand >= hi {
                    continue;
                }

                let oc = col_perm_snapshot[cand].to_usize();
                let cs = ptrs[oc] as usize;
                let ce = ptrs[oc + 1] as usize;

                if idxs[cs..ce]
                    .iter()
                    .any(|&r| inv_col_perm[r as usize] > cand)
                {
                    return cand;
                }
            }
        }

        lo
    };
    let stress_targets = [
        find_with_lower(0, 0, c_cols),
        find_with_lower(c_cols / 2, 0, c_cols),
        find_with_lower(c_cols, c_cols, n - 1),
        find_with_lower(c_cols + p_cols / 2, c_cols, n - 1),
    ];

    for (iter, &target_pos) in stress_targets.iter().enumerate() {
        let orig_col = col_perm_snapshot[target_pos].to_usize();
        let mut vals = warm_mat.values().to_vec();
        let ptrs = warm_mat.pattern().ptrs();
        let idxs = warm_mat.pattern().indices();
        let cs = ptrs[orig_col] as usize;
        let ce = ptrs[orig_col + 1] as usize;
        let mut boosted_lower = false;

        for pos in cs..ce {
            let r = idxs[pos] as usize;

            if r == orig_col {
                vals[pos] = 1e-12;
            } else if inv_col_perm[r] > target_pos {
                vals[pos] *= 1e5;
                boosted_lower = true;
            }
        }

        assert!(
            boosted_lower,
            "target_pos={target_pos} must have at least one lower-eliminated neighbor"
        );

        let bad_mat = CompressedMat::new(Major::Col, n, n, ptrs.to_vec(), idxs.to_vec(), vals)
            .expect("perturbed CSC");

        let rep = spec
            .refactor_with_workspace(bad_mat.as_view(), &mut ws, exec)
            .expect("forced re-pivot tail restart must not deadlock or fail");

        assert_eq!(
            rep.status,
            RefactorStatus::Repivoted,
            "iter {iter} (target_pos={target_pos}, orig_col={orig_col}) must trigger re-pivoting"
        );
        assert!(rep.tail_repivoted_cols > 0);
        assert!(
            rep.egraph_rebuilt,
            "iter {iter} must rebuild EGraph on actual pivot change"
        );

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans] {
            let mut x = rhs.clone();
            spec.solve_vec_in_place(VectorViewMut::from_slice(&mut x), mode, &mut ws)
                .expect("solve after re-pivot");
            let res = scaled_residual(bad_mat.as_view(), mode, &x, &rhs);
            assert!(
                res < 1e-12,
                "forced re-pivot iter {iter} {mode:?} residual {res:e}"
            );
        }

        // Subsequent refactorization with the SAME newly pivoted matrix must now hit fast path!
        let follow = spec
            .refactor_with_workspace(bad_mat.as_view(), &mut ws, exec)
            .expect("subsequent fast-path after EGraph update");
        assert_eq!(follow.status, RefactorStatus::Reused);
        assert!(!follow.egraph_rebuilt);
    }

    // 3. Complex64 parity smoke test on multi-threaded pool.
    let c_mat = build_3d_circuit_csc::<Complex64>(5, 5, 4, 9.5, None);
    let cn = c_mat.nrows();
    let c_rhs = deterministic_rhs::<Complex64>(cn, 21);
    let mut c_spec =
        SpeculativeEGraphLu::factor_with_options(c_mat.as_view(), lu_opts, spec_opts, exec)
            .expect("complex SpeculativeEGraphLu");
    let mut c_ws = SpeculativeEGraphWorkspace::for_solver(&c_spec, exec);
    let c_mat2 = build_3d_circuit_csc::<Complex64>(5, 5, 4, 10.5, Some((cn / 2, 1e-10)));
    let _ = c_spec
        .refactor_with_workspace(c_mat2.as_view(), &mut c_ws, exec)
        .expect("complex refactor with repivot");

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x = c_rhs.clone();
        c_spec
            .solve_vec_in_place(VectorViewMut::from_slice(&mut x), mode, &mut c_ws)
            .expect("complex solve");
        let res = scaled_residual(c_mat2.as_view(), mode, &x, &c_rhs);
        assert!(res < 1e-12, "complex {mode:?} residual {res:e}");
    }
}

/// Build a triangular factor (`Lower` or `Upper`) with a sparse top-left (`0..p0`) and a dense
/// bottom-right circuit separator corner (`p0..n`) holding `>= 70%` of total triangular NNZ.
fn build_dense_corner_triangular(
    n: usize,
    p0: usize,
    side: Side,
    major: Major,
) -> CompressedMat<f64, u32> {
    let mut coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        coo.push(i, i, 5.0 + 0.03 * ((i % 13) as f64));
    }

    // Sparse top-left: wide independent leaves feeding into sparse tree edges + corner coupling.
    for i in 0..p0 {
        if i >= 16 {
            let dep = i - 16;
            let val = -0.15 / (1.0 + ((i % 7) as f64));

            match side {
                Side::Lower => {
                    coo.push(i, dep, val);
                }
                Side::Upper => {
                    coo.push(dep, i, val);
                }
            }
        }

        if i % 5 == 0 && p0 < n {
            let corner_idx = p0 + (i % (n - p0));
            let val = 0.08 / (1.0 + ((i % 5) as f64));

            match side {
                Side::Lower => {
                    coo.push(corner_idx, i, val);
                }
                Side::Upper => {
                    coo.push(i, corner_idx, val);
                }
            }
        }
    }

    // Dense bottom-right corner `[p0..n, p0..n]` (~85% filled).
    for r in p0..n {
        for c in p0..r {
            if (r + c) % 7 != 0 {
                let sign = if (r * 3 + c) % 2 == 0 { 1.0 } else { -1.0 };
                let val = sign * 0.02 / (1.0 + ((r - c) as f64));

                match side {
                    Side::Lower => {
                        coo.push(r, c, val);
                    }
                    Side::Upper => {
                        coo.push(c, r, val);
                    }
                }
            }
        }
    }

    match major {
        Major::Row => coo.compile_csr().expect("valid triangular CSR").0,
        Major::Col => coo.compile_csc().expect("valid triangular CSC").0,
    }
}

#[test]
fn hybrid_parallel_trsv_sparse_and_dense_corner_exact_parity() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    // 1. Dense-corner circuit factors (`L` and `U`, CSR & CSC, NoTrans/Trans/ConjTrans,
    //    Unit & NonUnit diagonals) triggering `P0 < n` and `m = 8` trapezoid slices!
    let n = 192usize;
    let p0_expected = 112usize;
    let rhs = deterministic_rhs::<f64>(n, 33);
    let dense_opts = HybridTrsvOptions::default()
        .with_dense_ratio(0.70)
        .with_dense_min_nnz(1_000)
        .with_num_slices(8)
        .with_cluster_min_width(8)
        .with_cluster_min_work(16);

    for major in [Major::Row, Major::Col] {
        for side in [Side::Lower, Side::Upper] {
            let mat = build_dense_corner_triangular(n, p0_expected, side, major);

            for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let sched = HybridParallelTrsv::analyze(mat.pattern(), side, trans, dense_opts)
                    .expect("analyze dense-corner");
                let st = sched.stats();

                assert!(
                    sched.has_dense_corner(),
                    "expected dense corner for {major:?} {side:?} {trans:?}: {st:?}"
                );
                assert_eq!(st.num_slices, 8, "expected m = 8 equal-NNZ slices");
                assert!(st.split_index < n);

                let mut scratch = MemBuffer::new(sched.scratch_req::<f64>());

                for diag in [Diag::NonUnit, Diag::Unit] {
                    let mut x_par = rhs.clone();
                    sched
                        .solve_in_place(
                            mat.as_view(),
                            diag,
                            VectorViewMut::from_slice(&mut x_par),
                            exec,
                            MemStack::new(&mut scratch),
                        )
                        .expect("hybrid trsv solve");

                    let mut x_ref = rhs.clone();
                    sptrsv(
                        mat.as_view(),
                        side,
                        diag,
                        trans,
                        VectorViewMut::from_slice(&mut x_ref),
                    )
                    .expect("sequential sptrsv ref");

                    let diff = max_rel_diff(&x_par, &x_ref);
                    assert!(
                        diff < 1e-13,
                        "dense-corner {major:?} {side:?} {trans:?} {diag:?} diff {diff:e}"
                    );
                }
            }
        }
    }

    // 2. Sparse-only circuit factor (`dense_min_nnz = 300_000` default -> `P0 == n`, 0 slices).
    let sparse_mat = build_dense_corner_triangular(160, 144, Side::Lower, Major::Row);
    let sparse_opts = HybridTrsvOptions::default()
        .with_cluster_min_width(8)
        .with_cluster_min_work(16);
    let sparse_sched = HybridParallelTrsv::analyze(
        sparse_mat.pattern(),
        Side::Lower,
        ConjTrans::NoTrans,
        sparse_opts,
    )
    .expect("analyze sparse-only");

    assert!(!sparse_sched.has_dense_corner());
    assert_eq!(sparse_sched.split_index(), 160);
    assert!(sparse_sched.slices().is_empty());

    let rhs_s = deterministic_rhs::<f64>(160, 44);
    let mut x_par = rhs_s.clone();
    let mut scratch = MemBuffer::new(sparse_sched.scratch_req::<f64>());
    sparse_sched
        .solve_in_place(
            sparse_mat.as_view(),
            Diag::NonUnit,
            VectorViewMut::from_slice(&mut x_par),
            exec,
            MemStack::new(&mut scratch),
        )
        .expect("sparse-only hybrid trsv");

    let mut x_ref = rhs_s.clone();
    sptrsv(
        sparse_mat.as_view(),
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::NoTrans,
        VectorViewMut::from_slice(&mut x_ref),
    )
    .expect("seq sptrsv");
    assert!(max_rel_diff(&x_par, &x_ref) < 1e-13);
}

#[test]
fn caracal_static_schedule_and_right_looking_ooc_residency_and_slot_recycling() {
    let spd = build_3d_spd_csc(12, 12, 6);
    let n = spd.nrows();

    // 1. Verify Caracal StaticSupernodalSchedule invariants.
    let sym = SymbolicCholesky::analyze(
        spd.pattern(),
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("SymbolicCholesky");

    let sched = StaticSupernodalSchedule::plan(
        &sym,
        StaticScheduleOptions::default()
            .with_num_lanes(4)
            .with_row_tile_size(32),
    )
    .expect("StaticSupernodalSchedule::plan");

    assert_eq!(sched.dim(), n);
    assert!(sched.num_supernodes() > 4);
    assert!(sched.waves().len() >= 3);
    assert!(
        sched.peak_live_slots() < sched.num_supernodes(),
        "interval coloring must recycle slots: peak={} vs snodes={}",
        sched.peak_live_slots(),
        sched.num_supernodes()
    );

    // Every wave must be target-`cblk` conflict-free and barrier-separated after wave 0.
    let mut final_counts = vec![0usize; sched.num_supernodes()];

    for (w_idx, wave) in sched.waves().iter().enumerate() {
        let wave_tasks = &sched.tasks()[wave.task_start..wave.task_end];
        assert!(!wave_tasks.is_empty());

        if w_idx > 0 {
            assert!(wave.barrier_before);
            assert!(wave_tasks[0].barrier_before);
        }

        let mut written_targets = Vec::new();

        for task in wave_tasks {
            assert!(task.lane < 4);

            match task.kind {
                SupernodalTaskKind::Potrf { cblk, .. } => {
                    assert!(!written_targets.contains(&cblk));
                    written_targets.push(cblk);
                }
                SupernodalTaskKind::Trsm { .. } => {}
                SupernodalTaskKind::SyrkGemmUpdate {
                    src_cblk,
                    dst_cblk,
                    is_final_consumption,
                    ..
                } => {
                    assert!(!written_targets.contains(&dst_cblk));
                    written_targets.push(dst_cblk);

                    if is_final_consumption {
                        final_counts[src_cblk] += 1;
                    }
                }
            }
        }
    }

    for sn in sched.supernodes() {
        let expected_finals = usize::from(sn.outgoing_consumers > 0);
        assert_eq!(
            final_counts[sn.cblk], expected_finals,
            "cblk {} must trigger final consumption exactly {expected_finals} times",
            sn.cblk
        );
    }

    // 2. Verify Caracal right-looking OocCholesky target-cblk residency, slot recycling,
    //    immediate async eviction, strict RAM budget, and < 1e-12 parity vs SparseCholesky.
    let budget_bytes = 256 * 1024_u64;
    let ooc_opts = OocOptions::default()
        .with_ram_budget_bytes(budget_bytes)
        .with_ordering(Ordering::MultilevelNd)
        .with_right_looking_target_caching(true);
    let ooc_chol = OocCholesky::factor(spd.as_view(), ooc_opts, Executor::Seq)
        .expect("right-looking OocCholesky");

    let rhs = deterministic_rhs::<f64>(n, 77);
    let x_ooc = ooc_chol
        .solve_vec(&rhs, Executor::Seq)
        .expect("OocCholesky solve");
    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let in_core = SparseCholesky::factor(spd.as_view(), &sym, Executor::Seq, &mut fbuf)
        .expect("in-core SparseCholesky");
    let rhs_m = gemmstone_sparse::Mat::from_fn(n, 1, |r, _| rhs[r]);
    let x_ref_m = in_core.solve(rhs_m.view()).expect("in-core solve");
    let x_ref: Vec<f64> = (0..n).map(|r| x_ref_m[(r, 0)]).collect();

    assert!(scaled_residual(spd.as_view(), ConjTrans::NoTrans, &x_ooc, &rhs) < 1e-12);
    assert!(max_rel_diff(&x_ooc, &x_ref) < 1e-12);

    ooc_chol.flush().expect("flush");
    let tel = ooc_chol.telemetry();
    assert!(tel.peak_resident_bytes <= budget_bytes);
    assert!(
        tel.target_residency_hits > 0,
        "expected target_residency_hits > 0, got {tel:?}"
    );
    assert!(
        tel.recycled_slots > 0,
        "expected recycled_slots > 0, got {tel:?}"
    );
    assert!(
        tel.immediate_async_evictions > 0,
        "expected immediate_async_evictions > 0, got {tel:?}"
    );

    // 3. Verify OocLu overlapped cold-U and BTF-block async eviction + accuracy.
    let unsym = build_3d_circuit_csc::<f64>(8, 8, 6, 9.5, None);
    let ooc_lu = OocLu::factor(
        unsym.as_view(),
        OocOptions::default()
            .with_ram_budget_bytes(128 * 1024)
            .with_ordering(Ordering::MultilevelNd)
            .with_right_looking_target_caching(true),
        Executor::Seq,
    )
    .expect("OocLu");
    let rhs_u = deterministic_rhs::<f64>(unsym.nrows(), 88);
    let x_lu = ooc_lu
        .solve_vec(&rhs_u, Executor::Seq)
        .expect("OocLu solve");

    assert!(scaled_residual(unsym.as_view(), ConjTrans::NoTrans, &x_lu, &rhs_u) < 1e-12);
    ooc_lu.flush().expect("OocLu flush");
    let tel_lu = ooc_lu.telemetry();
    assert!(tel_lu.peak_resident_bytes <= 128 * 1024);
    assert!(
        tel_lu.immediate_async_evictions > 0,
        "expected OocLu immediate_async_evictions > 0, got {tel_lu:?}"
    );
}
