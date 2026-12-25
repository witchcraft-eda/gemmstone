//! Release benchmark suite targeting `ginger-spice` workloads:
//!   cargo bench -p gemmstone --bench spice_workloads_bench
//!
//! Measures median wall-clock time across:
//! 1. `SparseLu<f64, u32>`: single-block & multi-block BTF `refactor`, `solve_vec`, `solve_multi_rhs`
//! 2. `SparseLu<Complex64, u32>`: `.ac`/`.noise`/`stb`/`HB` `refactor`, `solve_vec` (`NoTrans`/`Trans`)
//! 3. `DenseLu<Complex64>` (`n = 32, 48`) & `DenseLu<f64>` (`n = 128`) `factor` + `solve`
//! 4. `BatchRefactorTape` CPU SoA (`B = 256` Monte Carlo / PVT trials)
//! 5. `spmv`, `spmm` (`PSS` monodromy), `Ilu0<Complex64>` (`HB`), `Gmres<Complex64>` (`HB`/`PSS`)
//! 6. `btf_qz` multi-stage pole-zero (`Seq` vs `WorkScheduler`)

use gemmstone::dense::{ConjTrans, Lu, LuOptions as DenseLuOptions, LuWorkspace, Mat};
use gemmstone::execution::WorkScheduler;
use gemmstone::iterative::{Cg, Gmres, IterativeOptions};
use gemmstone::kernels::Accum;
use gemmstone::sparse::{
    BatchRefactorTape, BlockDiagPreconditioner, BtfQzOptions, CompressedMat, Coo,
    DEFAULT_TAPE_MIN_PIVOT, IdentityPreconditioner, Ilu0Options, Ilu0Preconditioner, IlutOptions,
    IlutPreconditioner, IlutWorkspace, LinOp, LuOptions, Ordering, PatternSlots, Preconditioner,
    SparseLu, SparseLuWorkspace, SymbolicLu, btf_qz, spmm_with_executor, spmv_with_executor,
};
use gemmstone::{Complex64, Executor, MemBuffer, MemStack, VectorView, VectorViewMut};
use std::hint::black_box;
use std::time::Instant;

fn median_us(rounds: usize, repeats: usize, mut f: impl FnMut()) -> f64 {
    f();
    f();

    let mut samples = Vec::with_capacity(rounds);

    for _ in 0..rounds {
        let t = Instant::now();

        for _ in 0..repeats {
            f();
        }

        samples.push(t.elapsed().as_secs_f64() * 1e6 / repeats as f64);
    }

    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn build_single_block_circuit(w: usize, h: usize) -> CompressedMat<f64, u32> {
    let per = w * h;
    let n = per + 2;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for r in 0..h {
        for c in 0..w {
            let u = r * w + c;
            coo.push(u, u, 0.08 + ((u * 11) % 13) as f64 * 0.01);

            if c + 1 < w {
                let v = u + 1;
                coo.push(u, u, 1.0);
                coo.push(v, v, 1.0);
                coo.push(u, v, -1.0);
                coo.push(v, u, -1.0);
                coo.push(v, u, 0.15);
            }

            if r + 1 < h {
                let v = u + w;
                coo.push(u, u, 0.7);
                coo.push(v, v, 0.7);
                coo.push(u, v, -0.7);
                coo.push(v, u, -0.7);
                coo.push(u, v, -0.12);
            }
        }
    }

    // Two feedback voltage-source branches tying the block into one SCC.
    let b0 = per;
    let b1 = per + 1;
    coo.push(0, b0, 1.0);
    coo.push(b0, 0, 1.0);
    coo.push(per - 1, b1, 1.0);
    coo.push(b1, per - 1, 1.0);
    coo.push(0, per - 1, -0.2);
    coo.push(per - 1, 0, 0.25);

    coo.compile_csc().unwrap().0
}

fn build_multistage_btf_circuit(stages: usize, w: usize, h: usize) -> CompressedMat<f64, u32> {
    let per = w * h;
    let stage_sz = per + 1;
    let singletons = stages * 4;
    let n = stages * stage_sz + singletons;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for s in 0..stages {
        let base = s * stage_sz;

        for r in 0..h {
            for c in 0..w {
                let u = base + r * w + c;
                coo.push(u, u, 0.05 + ((u * 7) % 11) as f64 * 0.01);

                if c + 1 < w {
                    let v = u + 1;
                    coo.push(u, u, 1.0);
                    coo.push(v, v, 1.0);
                    coo.push(u, v, -1.0);
                    coo.push(v, u, -1.0);
                }

                if r + 1 < h {
                    let v = u + w;
                    coo.push(u, u, 0.8);
                    coo.push(v, v, 0.8);
                    coo.push(u, v, -0.8);
                    coo.push(v, u, -0.8);
                    coo.push(v, u, 0.25);
                }
            }
        }

        let br = base + per;
        coo.push(base, br, 1.0);
        coo.push(br, base, 1.0);

        if s > 0 {
            coo.push(base + 1, (s - 1) * stage_sz + (per - 1), -0.35);
        }
    }

    let sbase = stages * stage_sz;

    for k in 0..singletons {
        let idx = sbase + k;
        coo.push(idx, idx, 2.5);
        coo.push((k % stages) * stage_sz + (k % per), idx, -0.1);
    }

    coo.compile_csc().unwrap().0
}

fn make_complex_circuit(
    real: &CompressedMat<f64, u32>,
    omega: f64,
) -> CompressedMat<Complex64, u32> {
    let n = real.nrows();
    let mut vals = Vec::with_capacity(real.nnz());

    for col in 0..n {
        let (rows, rvals) = real.as_view().lane(col);

        for (&r, &g) in rows.iter().zip(rvals) {
            let imag = if (r as usize) == col {
                omega * (1.0 + (col % 5) as f64 * 0.2)
            } else {
                -0.15 * omega * g.signum()
            };
            vals.push(Complex64::new(g, imag));
        }
    }

    CompressedMat::from_pattern_and_values(real.pattern().clone(), vals).unwrap()
}

fn bench_sparse_lu_real() {
    println!("=== 1. SparseLu<f64, u32> (DC/Tran Newton & PSS Monodromy) ===");

    for (label, mat, nrhs) in [
        (
            "single-block 627",
            build_single_block_circuit(25, 25),
            64usize,
        ),
        (
            "btf-8x122 (1k)",
            build_multistage_btf_circuit(8, 11, 11),
            64usize,
        ),
        (
            "btf-24x197 (4.8k)",
            build_multistage_btf_circuit(24, 14, 14),
            32usize,
        ),
    ] {
        let n = mat.nrows();
        let opts = LuOptions::new(Ordering::Amd, true);
        let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
        let mut ws =
            SparseLuWorkspace::<f64, u32>::from_symbolic(sym.clone(), opts.numeric).unwrap();
        let req = sym
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.refactor_scratch_req::<f64>(Executor::Seq))
            .or(sym.solve_scratch_req::<f64>(nrhs, Executor::Seq));
        let mut buf = MemBuffer::new(req);

        ws.factor(mat.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
            .unwrap();

        let refac_us = median_us(9, 10, || {
            ws.factor(mat.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
        });

        // Compare external gather + factor (legacy KLU pattern) vs direct zero-copy `factor_slots`.
        let nnz = mat.nnz();
        let stride_slots = nnz * 2;
        let primary_slots: Vec<usize> = (0..nnz).map(|k| ((k * 37) % nnz) * 2 + 1).collect();
        let mut slot_arena = vec![0.0_f64; stride_slots];
        for (k, &s) in primary_slots.iter().enumerate() {
            slot_arena[s] = mat.values()[k];
        }
        let slot_map = PatternSlots::from_primary_slots(mat.pattern(), primary_slots).unwrap();
        let mut gathered = CompressedMat::zeros_with_pattern(mat.pattern().clone());
        let mut ws_slots =
            SparseLuWorkspace::<f64, u32>::from_symbolic(sym.clone(), opts.numeric).unwrap();
        ws_slots
            .factor_slots(
                &slot_arena,
                &slot_map,
                (Executor::Seq, MemStack::new(&mut buf)),
            )
            .unwrap();

        let gather_and_refac_us = median_us(9, 10, || {
            slot_map
                .gather_into_mat(&slot_arena, &mut gathered)
                .unwrap();
            ws.factor(gathered.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
        });

        let slots_refac_us = median_us(9, 10, || {
            ws_slots
                .factor_slots(
                    &slot_arena,
                    &slot_map,
                    (Executor::Seq, MemStack::new(&mut buf)),
                )
                .unwrap();
        });

        let lu = ws.current().unwrap();
        let mut rhs = vec![1.0_f64; n];

        let solve_nt_us = median_us(9, 50, || {
            rhs.fill(1.0);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        let solve_tr_us = median_us(9, 50, || {
            rhs.fill(1.0);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::Trans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        let mut rhs_mat = Mat::<f64>::from_fn(n, nrhs, |r, c| ((r + c) % 7) as f64 * 0.1 + 0.5);
        let solve_multi_us = median_us(7, 5, || {
            lu.solve_in_place(
                rhs_mat.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs_mat);
        });

        println!(
            "  {label:18} (n={n:4}, blks={:3}, lu_nnz={:6}): refactor={refac_us:7.1} us | gather+ref={gather_and_refac_us:7.1} us | slots_ref={slots_refac_us:7.1} us | solve_nt={solve_nt_us:5.1} us | solve_tr={solve_tr_us:5.1} us | multi({nrhs})={solve_multi_us:7.1} us",
            sym.num_blocks(),
            lu.l_nnz() + lu.u_nnz()
        );
    }

    // Compare AMD vs Markowitz on asymmetric 627-node single-block analog circuit.
    let mk_mat = build_single_block_circuit(25, 25);
    let mk_opts = LuOptions::new(Ordering::Markowitz, true);
    let mk_sym = SymbolicLu::with_options(mk_mat.pattern(), mk_opts.symbolic).unwrap();
    let mut mk_ws =
        SparseLuWorkspace::<f64, u32>::from_symbolic(mk_sym.clone(), mk_opts.numeric).unwrap();
    let mut mk_buf = MemBuffer::new(
        mk_sym
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(mk_sym.refactor_scratch_req::<f64>(Executor::Seq)),
    );
    mk_ws
        .factor(
            mk_mat.as_view(),
            (Executor::Seq, MemStack::new(&mut mk_buf)),
        )
        .unwrap();
    let mk_refac_us = median_us(9, 10, || {
        mk_ws
            .factor(
                mk_mat.as_view(),
                (Executor::Seq, MemStack::new(&mut mk_buf)),
            )
            .unwrap();
    });
    let mk_lu = mk_ws.current().unwrap();
    println!(
        "  markowitz 627      (n={:4}, blks={:3}, lu_nnz={:6}): refactor={mk_refac_us:7.1} us",
        mk_mat.nrows(),
        mk_sym.num_blocks(),
        mk_lu.l_nnz() + mk_lu.u_nnz()
    );
}

fn bench_sparse_lu_complex() {
    println!("\n=== 2. SparseLu<Complex64, u32> (.ac / .noise / stb / HB / PAC) ===");

    for (label, real_mat) in [
        ("single-block 627", build_single_block_circuit(25, 25)),
        ("btf-8x122 (1k)", build_multistage_btf_circuit(8, 11, 11)),
        (
            "btf-24x197 (4.8k)",
            build_multistage_btf_circuit(24, 14, 14),
        ),
    ] {
        let mat = make_complex_circuit(&real_mat, 0.35);
        let n = mat.nrows();
        let opts = LuOptions::new(Ordering::Amd, true);
        let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
        let mut ws =
            SparseLuWorkspace::<Complex64, u32>::from_symbolic(sym.clone(), opts.numeric).unwrap();
        let req = sym
            .factor_scratch_req::<Complex64>(Executor::Seq)
            .or(sym.refactor_scratch_req::<Complex64>(Executor::Seq))
            .or(sym.solve_scratch_req::<Complex64>(1, Executor::Seq));
        let mut buf = MemBuffer::new(req);

        ws.factor(mat.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
            .unwrap();

        let refac_us = median_us(9, 8, || {
            ws.factor(mat.as_view(), (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
        });

        let lu = ws.current().unwrap();
        let mut rhs = vec![Complex64::new(1.0, -0.5); n];

        let solve_nt_us = median_us(9, 40, || {
            rhs.fill(Complex64::new(1.0, -0.5));
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        let solve_tr_us = median_us(9, 40, || {
            rhs.fill(Complex64::new(1.0, -0.5));
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::Trans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        println!(
            "  {label:18} (n={n:4}, lu_nnz={:6}): refactor={refac_us:8.1} us | solve_nt={solve_nt_us:6.1} us | solve_tr={solve_tr_us:6.1} us",
            lu.l_nnz() + lu.u_nnz()
        );
    }
}

fn bench_dense_lu() {
    println!("\n=== 3. DenseLu (Small-Signal Complex <= 48 & PSS Floquet f64 128) ===");

    for &n in &[32usize, 48] {
        let mat = Mat::<Complex64>::from_fn(n, n, |r, c| {
            if r == c {
                Complex64::new((n as f64) * 1.5, 0.75)
            } else {
                Complex64::new(
                    (((r * 13 + c * 7) % 19) as f64 - 9.0) * 0.02,
                    (((r * 5 + c * 11) % 17) as f64 - 8.0) * 0.015,
                )
            }
        });
        let opts = DenseLuOptions::default().equilibrate(false);
        let mut ws = LuWorkspace::<Complex64>::new();
        let req = Lu::<Complex64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<Complex64>::solve_scratch_req_for(n, 3, Executor::Seq));
        let mut buf = MemBuffer::new(req);
        let mut rhs = vec![Complex64::new(1.0, 0.25); n];
        let rhs3_init = Mat::<Complex64>::from_fn(n, 3, |r, c| {
            Complex64::new(1.0 + 0.05 * (r + c) as f64, -0.25)
        });
        let mut rhs3 = rhs3_init.clone();

        let factor_us = median_us(9, 50, || {
            ws.factor_with(mat.view(), opts, (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
        });

        let lu = ws.current().unwrap();
        let solve_us = median_us(9, 200, || {
            rhs.fill(Complex64::new(1.0, 0.25));
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        let solve_tr_us = median_us(9, 200, || {
            rhs.fill(Complex64::new(1.0, 0.25));
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::Trans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        let solve_3rhs_us = median_us(9, 100, || {
            rhs3.view_mut().copy_from(rhs3_init.view()).unwrap();
            lu.solve_in_place(
                rhs3.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs3);
        });

        println!(
            "  Complex64 n={n:3} (no-eq): factor={factor_us:7.2} us | solve_nt={solve_us:5.2} us | solve_tr={solve_tr_us:5.2} us | solve_3rhs={solve_3rhs_us:5.2} us"
        );
    }

    for &n in &[64usize, 128] {
        let mat = Mat::<f64>::from_fn(n, n, |r, c| {
            if r == c {
                (n as f64) * 1.5
            } else {
                (((r * 13 + c * 7) % 19) as f64 - 9.0) * 0.02
            }
        });
        let opts = DenseLuOptions::default().equilibrate(false);
        let mut ws = LuWorkspace::<f64>::new();
        let req = Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Lu::<f64>::solve_scratch_req_for(n, 1, Executor::Seq));
        let mut buf = MemBuffer::new(req);
        let mut rhs = vec![1.0_f64; n];

        let factor_us = median_us(9, 20, || {
            ws.factor_with(mat.view(), opts, (Executor::Seq, MemStack::new(&mut buf)))
                .unwrap();
        });

        let lu = ws.current().unwrap();
        let solve_us = median_us(9, 100, || {
            rhs.fill(1.0);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            black_box(&rhs);
        });

        println!(
            "  f64       n={n:3} (no-eq): factor={factor_us:7.2} us | solve={solve_us:6.2} us"
        );
    }
}

fn bench_batch_tape() {
    println!("\n=== 4. BatchRefactorTape CPU SoA (Batched MC / PVT B=256) ===");

    let mat = build_single_block_circuit(8, 8);
    let n = mat.nrows();
    let sym = SymbolicLu::with_options(mat.pattern(), LuOptions::default().symbolic).unwrap();
    let mut sbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let lu = SparseLu::factor(
        mat.as_view(),
        &sym,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let tape = BatchRefactorTape::compile_from_lu(&lu).unwrap();
    let pat_slots = tape.map_pattern_slots(mat.pattern()).unwrap();

    let batch = 256usize;
    let stride = batch;
    let mut init_slots = vec![0.0_f64; tape.num_slots() * stride];

    for lane in 0..batch {
        tape.scatter_compressed_lane(&pat_slots, mat.values(), &mut init_slots, lane, stride)
            .unwrap();
    }

    let mut slots = init_slots.clone();
    let mut rhs = vec![1.0_f64; n * stride];
    let mut ok = vec![false; batch];

    let factor_us = median_us(9, 15, || {
        slots.copy_from_slice(&init_slots);
        let cnt = tape
            .factor_soa(&mut slots, batch, stride, DEFAULT_TAPE_MIN_PIVOT, &mut ok)
            .unwrap();
        black_box(cnt);
    });

    let solve_us = median_us(9, 30, || {
        rhs.fill(1.0);
        let cnt = tape
            .solve_pivoted_soa(
                &slots,
                &mut rhs,
                batch,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
            )
            .unwrap();
        black_box(cnt);
    });

    let fused_us = median_us(9, 15, || {
        slots.copy_from_slice(&init_slots);
        rhs.fill(1.0);
        let cnt = tape
            .factor_and_solve_pivoted_soa(
                &mut slots,
                &mut rhs,
                batch,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
            )
            .unwrap();
        black_box(cnt);
    });

    println!(
        "  f64 n={n:3}, slots={:4}, fma_ops={:5}, B={batch}: factor={factor_us:6.1} us | solve={solve_us:5.1} us | fused_seq={fused_us:6.1} us",
        tape.num_slots(),
        tape.fma_ops().len()
    );

    let exec = WorkScheduler::global().fast_executor();
    let mut par_buf = MemBuffer::new(tape.factor_and_solve_soa_scratch_req(batch, exec));
    let fused_par_us = median_us(9, 15, || {
        slots.copy_from_slice(&init_slots);
        rhs.fill(1.0);
        let cnt = tape
            .factor_and_solve_pivoted_soa_with_executor(
                &mut slots,
                &mut rhs,
                batch,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
                exec,
                MemStack::new(&mut par_buf),
            )
            .unwrap();
        black_box(cnt);
    });

    let mut init_slabs = vec![0.0_f64; tape.slab_slots_len(batch)];
    for lane in 0..batch {
        tape.scatter_compressed_slab_lane(&pat_slots, mat.values(), &mut init_slabs, lane, batch)
            .unwrap();
    }
    let mut slabs = init_slabs.clone();
    let mut slabs_rhs = vec![1.0_f64; tape.slab_rhs_len(batch)];
    let slabs_par_us = median_us(9, 25, || {
        slabs.copy_from_slice(&init_slabs);
        slabs_rhs.fill(1.0);
        let cnt = tape
            .factor_and_solve_slabs_with_executor(
                &mut slabs,
                &mut slabs_rhs,
                batch,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
                exec,
            )
            .unwrap();
        black_box(cnt);
    });

    // Planar-SoA Complex64 batched AC / RF Monte Carlo sweep (B=256)
    let cmat = make_complex_circuit(&mat, 0.35);
    let mut init_re = vec![0.0_f64; tape.num_slots() * stride];
    let mut init_im = vec![0.0_f64; tape.num_slots() * stride];
    let mut init_slabs_re = vec![0.0_f64; tape.slab_slots_len(batch)];
    let mut init_slabs_im = vec![0.0_f64; tape.slab_slots_len(batch)];
    for lane in 0..batch {
        tape.scatter_compressed_lane_complex(
            &pat_slots,
            cmat.values(),
            &mut init_re,
            &mut init_im,
            lane,
            stride,
        )
        .unwrap();
        tape.scatter_compressed_slab_lane_complex(
            &pat_slots,
            cmat.values(),
            &mut init_slabs_re,
            &mut init_slabs_im,
            lane,
            batch,
        )
        .unwrap();
    }
    let mut cre = init_re.clone();
    let mut cim = init_im.clone();
    let mut crhs_re = vec![1.0_f64; n * stride];
    let mut crhs_im = vec![-0.25_f64; n * stride];

    let cfused_seq_us = median_us(9, 10, || {
        cre.copy_from_slice(&init_re);
        cim.copy_from_slice(&init_im);
        crhs_re.fill(1.0);
        crhs_im.fill(-0.25);
        let cnt = tape
            .factor_and_solve_pivoted_soa_complex(
                &mut cre,
                &mut cim,
                &mut crhs_re,
                &mut crhs_im,
                batch,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
            )
            .unwrap();
        black_box(cnt);
    });

    let mut cpar_buf = MemBuffer::new(tape.factor_and_solve_soa_complex_scratch_req(batch, exec));
    let cfused_par_us = median_us(9, 15, || {
        cre.copy_from_slice(&init_re);
        cim.copy_from_slice(&init_im);
        crhs_re.fill(1.0);
        crhs_im.fill(-0.25);
        let cnt = tape
            .factor_and_solve_pivoted_soa_complex_with_executor(
                &mut cre,
                &mut cim,
                &mut crhs_re,
                &mut crhs_im,
                batch,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
                exec,
                MemStack::new(&mut cpar_buf),
            )
            .unwrap();
        black_box(cnt);
    });

    let mut cslabs_re = init_slabs_re.clone();
    let mut cslabs_im = init_slabs_im.clone();
    let mut cslabs_rhs_re = vec![1.0_f64; tape.slab_rhs_len(batch)];
    let mut cslabs_rhs_im = vec![-0.25_f64; tape.slab_rhs_len(batch)];
    let cslabs_par_us = median_us(9, 20, || {
        cslabs_re.copy_from_slice(&init_slabs_re);
        cslabs_im.copy_from_slice(&init_slabs_im);
        cslabs_rhs_re.fill(1.0);
        cslabs_rhs_im.fill(-0.25);
        let cnt = tape
            .factor_and_solve_slabs_complex_with_executor(
                &mut cslabs_re,
                &mut cslabs_im,
                &mut cslabs_rhs_re,
                &mut cslabs_rhs_im,
                batch,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok,
                exec,
            )
            .unwrap();
        black_box(cnt);
    });

    println!(
        "  f64 parallel B={batch}: fused_par={fused_par_us:6.1} us | slabs_par={slabs_par_us:6.1} us"
    );
    println!(
        "  c64 planar   B={batch}: fused_seq={cfused_seq_us:6.1} us | fused_par={cfused_par_us:6.1} us | slabs_par={cslabs_par_us:6.1} us"
    );
}

fn bench_iterative_and_rf() {
    println!("\n=== 5. RF Iterative (spmv, spmm, Ilu0<Complex64>, Gmres<Complex64>) ===");

    let csc_real = build_multistage_btf_circuit(24, 14, 14);
    let csr_real = csc_real.as_view().to_csr().unwrap();
    let n = csr_real.nrows();
    let exec = WorkScheduler::global().fast_executor();

    let x_r = vec![1.25_f64; n];
    let mut y_r = vec![0.0_f64; n];

    let spmv_csr_seq_us = median_us(9, 100, || {
        spmv_with_executor(
            csr_real.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_r),
            VectorViewMut::from_slice(&mut y_r),
            Accum::Replace,
            1.0,
            Executor::Seq,
        )
        .unwrap();
        black_box(&y_r);
    });

    let spmv_csr_par_us = median_us(9, 100, || {
        spmv_with_executor(
            csr_real.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_r),
            VectorViewMut::from_slice(&mut y_r),
            Accum::Replace,
            1.0,
            exec,
        )
        .unwrap();
        black_box(&y_r);
    });

    let nrhs = 64usize;
    let x_mat = Mat::<f64>::from_fn(n, nrhs, |r, c| ((r + c) % 11) as f64 * 0.1 + 0.5);
    let mut y_mat = Mat::<f64>::zeros(n, nrhs);

    let spmm_seq_us = median_us(7, 5, || {
        spmm_with_executor(
            csr_real.as_view(),
            ConjTrans::NoTrans,
            x_mat.view(),
            y_mat.view_mut(),
            Accum::Replace,
            1.0,
            Executor::Seq,
        )
        .unwrap();
        black_box(&y_mat);
    });

    let spmm_par_us = median_us(7, 5, || {
        spmm_with_executor(
            csr_real.as_view(),
            ConjTrans::NoTrans,
            x_mat.view(),
            y_mat.view_mut(),
            Accum::Replace,
            1.0,
            exec,
        )
        .unwrap();
        black_box(&y_mat);
    });

    let spmv_scaled_us = median_us(9, 100, || {
        spmv_with_executor(
            csr_real.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_r),
            VectorViewMut::from_slice(&mut y_r),
            Accum::Replace,
            2.5,
            Executor::Seq,
        )
        .unwrap();
        black_box(&y_r);
    });

    println!(
        "  CSR n={n} nnz={}: spmv_seq={spmv_csr_seq_us:6.1} us | spmv_scaled={spmv_scaled_us:6.1} us | spmv_par={spmv_csr_par_us:6.1} us | spmm({nrhs})_seq={spmm_seq_us:7.1} us | spmm({nrhs})_par={spmm_par_us:7.1} us",
        csr_real.nnz()
    );

    // Complex ILU(0) refactor + apply (HB preconditioner workload)
    let csc_c = make_complex_circuit(&csc_real, 0.35);
    let ilu_opts = Ilu0Options::default().with_diag_shift(1e-6);
    let mut ilu_ws = Ilu0Preconditioner::factor_with_options(csc_c.as_view(), ilu_opts)
        .unwrap()
        .into_workspace();
    let mut ilu_buf = MemBuffer::new(Ilu0Preconditioner::<Complex64, u32>::refactor_scratch_req(
        n,
    ));

    let ilu_refac_us = median_us(9, 10, || {
        ilu_ws
            .factor(csc_c.as_view(), MemStack::new(&mut ilu_buf))
            .unwrap();
    });

    let ilu = ilu_ws
        .factor(csc_c.as_view(), MemStack::new(&mut ilu_buf))
        .unwrap();
    let r_c = vec![Complex64::new(1.0, -0.3); n];
    let mut z_c = vec![Complex64::ZERO; n];

    let ilu_apply_us = median_us(9, 40, || {
        ilu.apply(
            VectorView::from_slice(&r_c),
            VectorViewMut::from_slice(&mut z_c),
            Executor::Seq,
            MemStack::new(&mut ilu_buf),
        )
        .unwrap();
        black_box(&z_c);
    });

    println!(
        "  ILU(0) Complex64 n={n}: refactor={ilu_refac_us:7.1} us | apply={ilu_apply_us:6.1} us"
    );

    // Complex ILUT(12, 1e-3) + 9-harmonic BlockDiagPreconditioner (HB workload)
    let ilut_opts = IlutOptions::default()
        .with_max_fill_per_row(12)
        .with_drop_tol(1e-3)
        .with_diag_shift(1e-6);
    let mut ilut_ws = IlutWorkspace::<Complex64, u32>::new();
    let mut ilut_buf = MemBuffer::new(IlutPreconditioner::<Complex64, u32>::factor_scratch_req(n));
    ilut_ws
        .factor(csc_c.as_view(), ilut_opts, MemStack::new(&mut ilut_buf))
        .unwrap();

    let ilut_factor_us = median_us(7, 4, || {
        ilut_ws
            .factor(csc_c.as_view(), ilut_opts, MemStack::new(&mut ilut_buf))
            .unwrap();
    });

    let ilut_pre = ilut_ws
        .factor(csc_c.as_view(), ilut_opts, MemStack::new(&mut ilut_buf))
        .unwrap();

    let ilut_apply_us = median_us(9, 40, || {
        ilut_pre
            .apply(
                VectorView::from_slice(&r_c),
                VectorViewMut::from_slice(&mut z_c),
                Executor::Seq,
                MemStack::new(&mut ilut_buf),
            )
            .unwrap();
        black_box(&z_c);
    });

    let hb_blocks = 9usize;
    let hb_real = build_single_block_circuit(25, 25);
    let hb_mats: Vec<_> = (0..hb_blocks)
        .map(|h| make_complex_circuit(&hb_real, 0.2 * (h as f64 + 1.0)))
        .collect();
    let hb_n = hb_real.nrows();
    let hb_per_lane = IlutPreconditioner::<Complex64, u32>::factor_scratch_req(hb_n);
    let mut hb_buf = MemBuffer::new(BlockDiagPreconditioner::<
        Complex64,
        IlutPreconditioner<Complex64, u32>,
    >::update_scratch_req(hb_blocks, hb_per_lane, exec));
    let hb_pre = BlockDiagPreconditioner::try_from_fn_with_scratch(
        hb_blocks,
        hb_per_lane,
        exec,
        MemStack::new(&mut hb_buf),
        |h, _e, _s| IlutPreconditioner::factor(hb_mats[h].as_view(), ilut_opts),
    )
    .unwrap();
    let hb_r = vec![Complex64::new(1.0, -0.2); hb_pre.dim()];
    let mut hb_z = vec![Complex64::ZERO; hb_pre.dim()];
    let mut hb_abuf = MemBuffer::new(hb_pre.apply_scratch_req(exec));

    let hb_seq_us = median_us(9, 15, || {
        hb_pre
            .apply(
                VectorView::from_slice(&hb_r),
                VectorViewMut::from_slice(&mut hb_z),
                Executor::Seq,
                MemStack::new(&mut hb_abuf),
            )
            .unwrap();
        black_box(&hb_z);
    });

    let hb_par_us = median_us(9, 15, || {
        hb_pre
            .apply(
                VectorView::from_slice(&hb_r),
                VectorViewMut::from_slice(&mut hb_z),
                exec,
                MemStack::new(&mut hb_abuf),
            )
            .unwrap();
        black_box(&hb_z);
    });

    println!(
        "  ILUT(12) Complex64 n={n}: factor={ilut_factor_us:7.1} us | apply={ilut_apply_us:6.1} us | HB 9x627 apply seq={hb_seq_us:6.1} us par={hb_par_us:6.1} us"
    );

    // GMRES(40) Complex64 on n = 4096 (HB Arnoldi orthogonalization workload)
    let m_gmres = 4096usize;
    let op_diag: Vec<Complex64> = (0..m_gmres)
        .map(|i| Complex64::new(2.0 + (i as f64) * 0.01, 0.5 + ((i * 7) % 19) as f64 * 0.02))
        .collect();

    struct DiagTridiagOp(Vec<Complex64>);

    impl LinOp<Complex64> for DiagTridiagOp {
        fn nrows(&self) -> usize {
            self.0.len()
        }

        fn ncols(&self) -> usize {
            self.0.len()
        }

        fn apply(
            &self,
            x: VectorView<'_, Complex64>,
            mut y: VectorViewMut<'_, Complex64>,
            accum: Accum,
            alpha: Complex64,
            _exec: Executor<'_>,
            _stack: &mut MemStack,
        ) -> Result<(), gemmstone::SolveError> {
            let n = self.0.len();

            for i in 0..n {
                let mut v = self.0[i] * x[i];

                if i > 0 {
                    v += Complex64::new(-0.3, 0.05) * x[i - 1];
                }

                if i + 1 < n {
                    v += Complex64::new(-0.25, -0.04) * x[i + 1];
                }

                let scaled = alpha * v;

                if accum == Accum::Replace {
                    y[i] = scaled;
                } else {
                    y[i] += scaled;
                }
            }

            Ok(())
        }
    }

    let op = DiagTridiagOp(op_diag);
    let pre = IdentityPreconditioner::new(m_gmres);
    let rhs_g = vec![Complex64::new(1.0, -0.25); m_gmres];
    let mut x_g = vec![Complex64::ZERO; m_gmres];
    let gmres_opts = IterativeOptions::<f64>::default()
        .with_restart(40)
        .with_max_iterations(40)
        .with_rtol(1e-12);
    let mut gbuf = MemBuffer::new(Gmres::scratch_req(&op, &pre, 40, Executor::Seq));

    let gmres_us = median_us(7, 3, || {
        x_g.fill(Complex64::ZERO);
        let out = Gmres::solve_in_place(
            &op,
            &pre,
            VectorView::from_slice(&rhs_g),
            VectorViewMut::from_slice(&mut x_g),
            gmres_opts,
            Executor::Seq,
            MemStack::new(&mut gbuf),
        )
        .unwrap();
        let _ = black_box(out);
    });

    println!("  GMRES(40) Complex64 n={m_gmres}: 40-iter cycle={gmres_us:8.1} us");

    // Preconditioned CG f64 on SPD 2D mesh (n = 4096, 40 iterations)
    let cg_side = 64usize;
    let cg_n = cg_side * cg_side;
    let mut cg_coo = Coo::<f64, u32>::new(cg_n, cg_n);

    for r in 0..cg_side {
        for c in 0..cg_side {
            let u = r * cg_side + c;
            cg_coo.push(u, u, 4.05);

            if c + 1 < cg_side {
                cg_coo.push(u, u + 1, -1.0);
                cg_coo.push(u + 1, u, -1.0);
            }

            if r + 1 < cg_side {
                cg_coo.push(u, u + cg_side, -1.0);
                cg_coo.push(u + cg_side, u, -1.0);
            }
        }
    }

    let (cg_mat, _) = cg_coo.compile_csr().unwrap();
    let cg_pre = IdentityPreconditioner::new(cg_n);
    let cg_rhs = vec![1.0_f64; cg_n];
    let mut cg_x = vec![0.0_f64; cg_n];
    let cg_opts = IterativeOptions::<f64>::default()
        .with_max_iterations(40)
        .with_rtol(1e-14);
    let mut cg_buf = MemBuffer::new(Cg::scratch_req(&cg_mat, &cg_pre, Executor::Seq));

    let cg_us = median_us(9, 10, || {
        cg_x.fill(0.0);
        let out = Cg::solve_in_place(
            &cg_mat,
            &cg_pre,
            VectorView::from_slice(&cg_rhs),
            VectorViewMut::from_slice(&mut cg_x),
            cg_opts,
            Executor::Seq,
            MemStack::new(&mut cg_buf),
        )
        .unwrap();
        let _ = black_box(out);
    });

    println!("  CG(40)    f64       n={cg_n}: 40-iter sweep={cg_us:8.1} us");
}

fn bench_btf_qz() {
    println!("\n=== 6. BTF-QZ Pole-Zero (8 cascaded 16x16 stages, n=128) ===");

    let stages = 8usize;
    let bs = 16usize;
    let n = stages * bs;
    let mut coo_a = Coo::<f64, u32>::new(n, n);
    let mut coo_b = Coo::<f64, u32>::new(n, n);

    for s in 0..stages {
        let base = s * bs;

        for r in 0..bs {
            for c in 0..bs {
                let va = if r == c {
                    -2.0 - (r as f64) * 0.3 - (s as f64) * 0.05
                } else if r.abs_diff(c) <= 2 {
                    (((r * 7 + c * 11 + s) % 9) as f64 - 4.0) * 0.15
                } else {
                    0.0
                };

                if va != 0.0 {
                    coo_a.push(base + r, base + c, va);
                }

                if r == c && r < bs - 2 {
                    coo_b.push(base + r, base + c, 1.0 + 0.1 * (r as f64));
                }
            }
        }

        if s > 0 {
            coo_a.push(base, (s - 1) * bs + (bs - 1), 0.25);
        }
    }

    let a = coo_a.compile_csc().unwrap().0;
    let b = coo_b.compile_csc().unwrap().0;
    let exec = WorkScheduler::global().fast_executor();

    let seq_us = median_us(7, 3, || {
        let res = btf_qz(
            a.as_view(),
            b.as_view(),
            BtfQzOptions::default(),
            Executor::Seq,
        )
        .unwrap();
        black_box(res.eigenvalues.len());
    });

    let par_us = median_us(7, 3, || {
        let res = btf_qz(a.as_view(), b.as_view(), BtfQzOptions::default(), exec).unwrap();
        black_box(res.eigenvalues.len());
    });

    println!("  8x16 BTF-QZ (n={n}): seq={seq_us:8.1} us | par={par_us:8.1} us");
}

fn warmup_p_cores() {
    let mut acc = 1.0001_f64;

    for i in 0..2_000_000_u64 {
        acc = acc.mul_add(1.0000001, (i & 7) as f64 * 1e-9);
    }

    black_box(acc);
}

fn main() {
    warmup_p_cores();
    bench_sparse_lu_real();
    bench_sparse_lu_complex();
    bench_dense_lu();
    bench_batch_tape();
    bench_iterative_and_rf();
    bench_btf_qz();
}
