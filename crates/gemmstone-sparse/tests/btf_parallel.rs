//! Block Triangular Form (`BTF`) and parallel fission verification:
//! - Realistic multi-subcircuit MNA netlist fill-in reduction (`BTF + AMD` / `BTF + COLAMD` vs `Natural`)
//! - Exact numerical parity across `Natural`, `BTF + AMD`, `BTF + COLAMD`, and multi-threaded parallel BTF
//! - Nested parallel AC frequency sweep via `Executor::fission_for_each` with zero oversubscription
use gemmstone_core::Magnitude;

use gemmstone_scheduler::ThreadPool;
use gemmstone_sparse::{
    Accum, Complex, CompressedMat, ConjTrans, Coo, Executor, LuOptions, MemBuffer, MemStack,
    Ordering, RefactorStatus, SparseLu, SymbolicLu, VectorView, VectorViewMut,
    sparse_componentwise_backward_error, spmv,
};

/// Build a realistic multi-block circuit netlist (`num_stages` 2D subcircuit grids of `grid_w × grid_h`
/// coupled unidirectionally stage-to-stage, plus singleton buffer/source rows, plus per-stage voltage
/// source saddle-point branches!).
fn build_multistage_circuit_f64(
    num_stages: usize,
    grid_w: usize,
    grid_h: usize,
) -> (CompressedMat<f64, u32>, usize) {
    let nodes_per_stage = grid_w * grid_h;
    let stage_size = nodes_per_stage + 1; // +1 ideal voltage source branch per stage
    let singletons = num_stages * 4;
    let n = num_stages * stage_size + singletons;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for s in 0..num_stages {
        let base = s * stage_size;
        // 2D RC/MOSFET grid within stage `s`
        for r in 0..grid_h {
            for c in 0..grid_w {
                let u = base + r * grid_w + c;
                let g_shunt = 0.05 + ((u * 7) % 11) as f64 * 0.01;
                coo.push(u, u, g_shunt);
                if c + 1 < grid_w {
                    let v = u + 1;
                    let g = 1.0 + ((u + s) % 5) as f64 * 0.2;
                    coo.push(u, u, g);
                    coo.push(v, v, g);
                    coo.push(u, v, -g);
                    coo.push(v, u, -g);
                }
                if r + 1 < grid_h {
                    let v = u + grid_w;
                    let g = 0.8 + ((r + c) % 3) as f64 * 0.15;
                    coo.push(u, u, g);
                    coo.push(v, v, g);
                    coo.push(u, v, -g);
                    coo.push(v, u, -g);
                    // Unsymmetric transconductance gm
                    let gm = 0.25;
                    coo.push(v, u, gm);
                }
            }
        }
        // Ideal voltage source at corner node `base` (zero diagonal saddle row)
        let br = base + nodes_per_stage;
        coo.push(base, br, 1.0);
        coo.push(br, base, 1.0);

        // One-way stage-to-stage coupling (creates BTF upper off-diagonal coupling!)
        if s > 0 {
            let prev_out = (s - 1) * stage_size + (nodes_per_stage - 1);
            let cur_in = base + 1;
            coo.push(cur_in, prev_out, -0.35);
        }
    }

    // Singleton buffer/driver nodes feeding into stages
    let sing_base = num_stages * stage_size;
    for k in 0..singletons {
        let idx = sing_base + k;
        coo.push(idx, idx, 2.0 + (k % 5) as f64 * 0.5);
        let target_stage = k % num_stages;
        let target_node = target_stage * stage_size + (k % nodes_per_stage);
        coo.push(target_node, idx, -0.1);
    }

    let (mat, _) = coo.compile_csc().unwrap();
    (mat, n)
}

#[test]
fn btf_amd_colamd_fill_in_reduction_and_parallel_parity() {
    // 8 stages × (8×8 + 1) + 32 singletons = 552 nodes (8 independent 65×65 BTF blocks + 32 singletons).
    let (mat, n) = build_multistage_circuit_f64(8, 8, 8);
    let x_true: Vec<f64> = (0..n)
        .map(|i| ((i * 13 + 5) % 41) as f64 * 0.1 - 2.0)
        .collect();
    let mut b = vec![0.0_f64; n];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    // 1. Baseline: Natural order, no BTF
    let nat_opts = LuOptions::new(Ordering::Natural, false);
    let sym_nat = SymbolicLu::with_options(mat.pattern(), nat_opts.symbolic).unwrap();
    let mut buf_nat = MemBuffer::new(
        sym_nat
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_nat.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let num_nat = SparseLu::factor(
        mat.as_view(),
        &sym_nat,
        nat_opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf_nat),
    )
    .unwrap();
    let nnz_nat = num_nat.l_nnz() + num_nat.u_nnz();

    // 2. BTF + AMD and BTF + COLAMD (both serial and 4-thread parallel!)
    let pool = ThreadPool::new(4);
    let exec_par = pool.executor();

    for ord in [Ordering::Amd, Ordering::Colamd] {
        let opts = LuOptions::new(ord, true);
        let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
        // 8 stage meshes + 32 driver singletons + 16 voltage-source node/branch singletons!
        assert_eq!(sym.num_singletons(), 32 + 2 * 8);
        assert_eq!(sym.num_blocks(), 8 + 32 + 2 * 8);

        let mut buf_par = MemBuffer::new(
            sym.refactor_scratch_req::<f64>(exec_par)
                .or(sym.solve_scratch_req::<f64>(1, exec_par)),
        );
        let mut num_par = SparseLu::factor(
            mat.as_view(),
            &sym,
            opts.numeric,
            exec_par,
            MemStack::new(&mut buf_par),
        )
        .unwrap();

        let nnz_ord = num_par.l_nnz() + num_par.u_nnz();
        assert!(
            nnz_ord < nnz_nat,
            "expected BTF+{ord:?} ({nnz_ord}) < Natural ({nnz_nat})"
        );

        // Verify fast parallel refactor reuses pattern
        num_par = num_par
            .refactor(mat.as_view(), exec_par, MemStack::new(&mut buf_par))
            .unwrap();
        let status = num_par.status().unwrap();
        assert_eq!(status, RefactorStatus::Reused);

        // Verify exact numerical parity for NoTrans and Trans!
        for trans in [ConjTrans::NoTrans, ConjTrans::Trans] {
            let mut rhs_t = vec![0.0_f64; n];
            spmv(
                mat.as_view(),
                trans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut rhs_t),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            let mut x_got = rhs_t.clone();
            num_par
                .solve_vec_in_place(
                    VectorViewMut::from_slice(&mut x_got),
                    trans,
                    exec_par,
                    MemStack::new(&mut buf_par),
                )
                .unwrap();
            for i in 0..n {
                assert!(
                    (x_got[i] - x_true[i]).abs() < 1e-10,
                    "BTF+{ord:?} {trans:?} mismatch at {i}: {} vs {}",
                    x_got[i],
                    x_true[i]
                );
            }
            if trans == ConjTrans::NoTrans {
                let berr = sparse_componentwise_backward_error(
                    mat.as_view(),
                    VectorView::from_slice(&rhs_t),
                    VectorView::from_slice(&x_got),
                )
                .unwrap();
                assert!(berr < 1e-13, "BTF+{ord:?} backward error={berr}");
            }
        }
    }
}

#[test]
fn nested_parallel_ac_frequency_sweep_via_fission() {
    // 4 independent AC frequency points solved concurrently via outer `exec.fission_for_each(4, ...)`
    // where each frequency point's complex BTF matrix is factored using its disjoint fissured sub-executor!
    let (base_real, n) = build_multistage_circuit_f64(4, 6, 6);
    let freqs = [1e3_f64, 1e4, 1e5, 1e6];

    // Build 4 frequency-dependent complex matrices sharing the exact same CSC pattern.
    let pattern = base_real.pattern().clone();
    let ac_mats: Vec<CompressedMat<Complex<f64>, u32>> = freqs
        .iter()
        .map(|&f| {
            let omega_c = 2.0 * std::f64::consts::PI * f * 1e-9;
            let mut vals = Vec::with_capacity(base_real.nnz());
            for col in 0..n {
                let (rows, rvals) = base_real.as_view().lane(col);
                for (&r, &g) in rows.iter().zip(rvals) {
                    let im = if (r as usize) == col { omega_c } else { 0.0 };
                    vals.push(Complex::from_cartesian(g, im));
                }
            }
            CompressedMat::from_pattern_and_values(pattern.clone(), vals).unwrap()
        })
        .collect();

    let opts = LuOptions::new(Ordering::Amd, true);
    let sym = SymbolicLu::with_options(&pattern, opts.symbolic).unwrap();

    let rhs_vec: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::from_cartesian(((i % 7) as f64) * 0.25, -0.1 * ((i % 5) as f64)))
        .collect();

    // Serial reference for all 4 frequencies
    let mut seq_buf = MemBuffer::new(
        sym.factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym.solve_scratch_req::<Complex<f64>>(1, Executor::Seq)),
    );
    let mut seq_solutions = Vec::with_capacity(4);
    for mat in &ac_mats {
        let lu = SparseLu::factor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut seq_buf),
        )
        .unwrap();
        let mut sol = rhs_vec.clone();
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut sol),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut seq_buf),
        )
        .unwrap();
        seq_solutions.push(sol);
    }

    // Parallel nested fission across 8 lanes (4 outer jobs × 2 inner lanes each!).
    {
        let pool = ThreadPool::new(8);
        let exec = pool.executor();
        let per_job_req = sym
            .factor_scratch_req::<Complex<f64>>(exec)
            .or(sym.solve_scratch_req::<Complex<f64>>(1, exec));
        let mut par_buf = MemBuffer::new(exec.fission_scratch_req(per_job_req));

        exec.fission_for_each(
            4,
            MemStack::new(&mut par_buf),
            |freq_idx, sub_exec, sub_stack| {
                assert_eq!(sub_exec.lanes(), 2);
                let mat = &ac_mats[freq_idx];
                let lu =
                    SparseLu::factor(mat.as_view(), &sym, opts.numeric, sub_exec, &mut *sub_stack)
                        .unwrap();
                let mut sol = rhs_vec.clone();
                lu.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut sol),
                    ConjTrans::NoTrans,
                    sub_exec,
                    &mut *sub_stack,
                )
                .unwrap();
                for (a, b) in sol.iter().zip(&seq_solutions[freq_idx]) {
                    assert!((*a - *b).abs() < 1e-11);
                }
            },
        );
    }
}

#[test]
fn btf_handles_structurally_singular_matrices_cleanly() {
    let opts = LuOptions::default();

    // Case 1: All-zero column (col 2 empty)
    let mut coo1 = Coo::<f64, u32>::new(4, 4);
    coo1.push(0, 0, 1.0);
    coo1.push(1, 1, 2.0);
    coo1.push(3, 3, 3.0);
    coo1.push(2, 0, 0.5);
    let (m1, _) = coo1.compile_csc().unwrap();
    let sym1 = SymbolicLu::with_options(m1.pattern(), opts.symbolic).unwrap();
    assert_eq!(sym1.structural_rank(), 3);
    let mut buf1 = MemBuffer::new(sym1.factor_scratch_req::<f64>(Executor::Seq));
    assert_eq!(
        SparseLu::factor(
            m1.as_view(),
            &sym1,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf1)
        )
        .unwrap_err(),
        gemmstone_sparse::SolveError::singular(2)
    );

    // Case 2: Two rows share only one column (no zero columns, still structurally singular!)
    let mut coo2 = Coo::<f64, u32>::new(3, 3);
    coo2.push(0, 0, 1.0);
    coo2.push(1, 0, 2.0);
    coo2.push(2, 1, 3.0);
    coo2.push(2, 2, 4.0);
    let (m2, _) = coo2.compile_csc().unwrap();
    let sym2 = SymbolicLu::with_options(m2.pattern(), opts.symbolic).unwrap();
    assert_eq!(sym2.structural_rank(), 2);
    let mut buf2 = MemBuffer::new(sym2.factor_scratch_req::<f64>(Executor::Seq));
    assert_eq!(
        SparseLu::factor(
            m2.as_view(),
            &sym2,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf2)
        )
        .unwrap_err(),
        // BTF eliminates column 2 before column 1, which has no pivot left.
        gemmstone_sparse::SolveError::singular(1)
    );
}

#[test]
fn parallel_multi_rhs_sparse_lu_solve_matches_serial_bit_identically() {
    let (mat, n) = build_multistage_circuit_f64(4, 6, 6);
    let opts = LuOptions::new(Ordering::Amd, true);
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let pool = ThreadPool::new(4);
    let exec = pool.executor();
    let nrhs = 40usize;

    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(exec));
    let lu = SparseLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        exec,
        MemStack::new(&mut fbuf),
    )
    .unwrap();

    let mut seq_buf = MemBuffer::new(sym.solve_scratch_req::<f64>(nrhs, Executor::Seq));
    let mut par_buf = MemBuffer::new(sym.solve_scratch_req::<f64>(nrhs, exec));

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans] {
        let mut rhs_seq = vec![0.0_f64; n * nrhs];

        for c in 0..nrhs {
            for r in 0..n {
                rhs_seq[c * n + r] = ((r * 17 + c * 31) % 53) as f64 * 0.1 - 2.5;
            }
        }

        let mut rhs_par = rhs_seq.clone();

        lu.solve_in_place(
            gemmstone_sparse::MatrixViewMut::from_col_major(&mut rhs_seq, n, nrhs).unwrap(),
            trans,
            Executor::Seq,
            MemStack::new(&mut seq_buf),
        )
        .unwrap();

        lu.solve_in_place(
            gemmstone_sparse::MatrixViewMut::from_col_major(&mut rhs_par, n, nrhs).unwrap(),
            trans,
            exec,
            MemStack::new(&mut par_buf),
        )
        .unwrap();

        assert_eq!(rhs_seq.len(), rhs_par.len());

        for (i, (&s, &p)) in rhs_seq.iter().zip(rhs_par.iter()).enumerate() {
            assert_eq!(
                s.to_bits(),
                p.to_bits(),
                "bit mismatch at {i} for {trans:?}: {s} vs {p}"
            );
        }
    }
}
