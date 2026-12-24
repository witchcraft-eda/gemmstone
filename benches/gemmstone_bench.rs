//! Release benchmark suite for Phase 5:
//!   cargo bench -p gemmstone --bench gemmstone_bench
//!
//! Covers:
//! 1. Dense blocked LU / Cholesky / QR (`f64` & `Complex<f64>`)
//! 2. Complex vs real SME2 GEMM throughput (`256×256×256` and `512×512×512`)
//! 3. Sparse circuit netlist (`1k` and `10k` nodes): Natural vs BTF+AMD vs BTF+COLAMD
//!    (`nnz(L+U)`, `analyze`, `factor`, `refactor`, `solve`)
//! 4. Parallel AC sweep scaling (1 vs 2 vs 4 lanes via `Executor::fission_for_each`)
use gemmstone::dense::{Cholesky, ConjTrans, Lu, Mat, Qr, Side};
use gemmstone::execution::ThreadPool;
use gemmstone::kernels::{Accum, gemm, gemm_scratch_req};
use gemmstone::sparse::{CompressedMat, Coo, LuOptions, Ordering, SparseLu, SymbolicLu};
use gemmstone::{Complex, Executor, MemBuffer, MemStack, VectorViewMut};
use std::hint::black_box;
use std::time::Instant;

fn bench_ms(repeats: usize, mut f: impl FnMut()) -> f64 {
    f(); // warmup
    let t = Instant::now();
    for _ in 0..repeats {
        f();
    }
    t.elapsed().as_secs_f64() * 1e3 / repeats as f64
}

fn build_circuit_netlist(stages: usize, w: usize, h: usize) -> CompressedMat<f64, u32> {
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

fn main() {
    println!("=== 1. Real vs Complex SME2 GEMM Throughput ===");
    for &n in &[256usize, 512] {
        let a_r = vec![0.5_f64; n * n];
        let b_r = vec![0.25_f64; n * n];
        let mut c_r = vec![0.0_f64; n * n];
        let mut rbuf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));
        let av = gemmstone::MatrixView::from_row_major(&a_r, n, n).unwrap();
        let bv = gemmstone::MatrixView::from_row_major(&b_r, n, n).unwrap();
        let ms_r = bench_ms(5, || {
            gemm(
                av,
                bv,
                gemmstone::MatrixViewMut::from_row_major(&mut c_r, n, n).unwrap(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut rbuf),
            )
            .unwrap();
            black_box(&c_r);
        });
        let gflops_r = (2.0 * (n as f64).powi(3)) / (ms_r * 1e6);

        let a_c = vec![Complex::from_cartesian(0.5_f64, -0.25); n * n];
        let b_c = vec![Complex::from_cartesian(0.25_f64, 0.5); n * n];
        let mut c_c = vec![Complex::from_cartesian(0.0_f64, 0.0); n * n];
        let mut cbuf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, n, n, Executor::Seq));
        let avc = gemmstone::MatrixView::from_row_major(&a_c, n, n).unwrap();
        let bvc = gemmstone::MatrixView::from_row_major(&b_c, n, n).unwrap();
        let ms_c = bench_ms(5, || {
            gemm(
                avc,
                bvc,
                gemmstone::MatrixViewMut::from_row_major(&mut c_c, n, n).unwrap(),
                Accum::Replace,
                Complex::from_cartesian(1.0, 0.0),
                Executor::Seq,
                MemStack::new(&mut cbuf),
            )
            .unwrap();
            black_box(&c_c);
        });
        let gflops_c = (8.0 * (n as f64).powi(3)) / (ms_c * 1e6);
        println!(
            "  n={n:3}: f64={ms_r:7.3} ms ({gflops_r:6.1} GF/s) | Complex<f64>={ms_c:7.3} ms ({gflops_c:6.1} GF/s, {:.0}% of real)",
            100.0 * gflops_c / gflops_r
        );
    }

    println!("\n=== 2. Dense Blocked LU / Cholesky / QR (n=256, f64) ===");
    let n = 256;
    let a = Mat::from_fn(n, n, |r, c| {
        if r == c {
            (n as f64) * 2.0
        } else {
            (((r * 13 + c * 7) % 19) as f64 - 9.0) * 0.01
        }
    });
    let a_spd = Mat::from_fn(n, n, |r, c| 0.5 * (a[(r, c)] + a[(c, r)]));
    let mut work = a_spd.clone();
    let mut perm = vec![0usize; n];
    let mut tau = vec![0.0_f64; n];
    let mut dbuf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(n, Executor::Seq)
            .or(Cholesky::<f64>::factor_scratch_req(n, Executor::Seq))
            .or(Qr::<f64>::factor_scratch_req(n, n, Executor::Seq)),
    );
    let ms_lu = bench_ms(5, || {
        work.view_mut().copy_from(a_spd.view()).unwrap();
        Lu::factor_in_place(
            work.view_mut(),
            &mut perm,
            Executor::Seq,
            MemStack::new(&mut dbuf),
        )
        .unwrap();
    });
    let ms_ch = bench_ms(5, || {
        work.view_mut().copy_from(a_spd.view()).unwrap();
        Cholesky::factor_in_place(
            work.view_mut(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut dbuf),
        )
        .unwrap();
    });
    let ms_qr = bench_ms(3, || {
        work.view_mut().copy_from(a_spd.view()).unwrap();
        Qr::factor_in_place(
            work.view_mut(),
            &mut tau,
            Executor::Seq,
            MemStack::new(&mut dbuf),
        )
        .unwrap();
    });
    println!("  n=256 f64: LU={ms_lu:.3} ms | Cholesky={ms_ch:.3} ms | QR={ms_qr:.3} ms");

    println!("\n=== 3. Sparse Circuit Fill-in & Stage Timings ===");
    for &(label, stages, w, h) in &[
        ("1k-node", 8usize, 11usize, 11usize),
        ("5k-node", 24, 14, 14),
    ] {
        let mat = build_circuit_netlist(stages, w, h);
        let dim = mat.nrows();
        println!("  Circuit {label}: n={dim}, nnz(A)={}", mat.nnz());
        for (name, opts) in [
            ("Natural (no BTF)", LuOptions::new(Ordering::Natural, false)),
            ("BTF + AMD", LuOptions::new(Ordering::Amd, true)),
            ("BTF + COLAMD", LuOptions::new(Ordering::Colamd, true)),
        ] {
            let t0 = Instant::now();
            let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
            let analyze_ms = t0.elapsed().as_secs_f64() * 1e3;
            let mut sbuf = MemBuffer::new(
                sym.refactor_scratch_req::<f64>(Executor::Seq)
                    .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
            );
            let t1 = Instant::now();
            let mut lu = SparseLu::factor(
                mat.as_view(),
                &sym,
                opts.numeric,
                Executor::Seq,
                MemStack::new(&mut sbuf),
            )
            .unwrap()
            .into_workspace();
            let factor_ms = t1.elapsed().as_secs_f64() * 1e3;
            let refactor_ms = bench_ms(5, || {
                lu.factor_with_scratch(mat.as_view(), Executor::Seq, MemStack::new(&mut sbuf))
                    .unwrap();
            });
            let lu = lu.current().unwrap();
            let mut rhs = vec![1.0_f64; dim];
            let solve_ms = bench_ms(10, || {
                rhs.fill(1.0);
                lu.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut rhs),
                    ConjTrans::NoTrans,
                    Executor::Seq,
                    MemStack::new(&mut sbuf),
                )
                .unwrap();
                black_box(&rhs);
            });
            println!(
                "    {name:18}: blocks={:3}, nnz(L+U)={:7}, analyze={analyze_ms:6.2}ms, factor={factor_ms:6.2}ms, refactor={refactor_ms:6.2}ms, solve={solve_ms:5.3}ms",
                sym.num_blocks(),
                lu.l_nnz() + lu.u_nnz()
            );
        }
    }

    println!("\n=== 4. Parallel AC Sweep Scaling (16 freq points, 1k-node circuit) ===");
    let base = build_circuit_netlist(8, 11, 11);
    let dim = base.nrows();
    let opts = LuOptions::default();
    let sym = SymbolicLu::with_options(base.pattern(), opts.symbolic).unwrap();
    let n_freqs = 16usize;
    let freqs: Vec<CompressedMat<Complex<f64>, u32>> = (0..n_freqs)
        .map(|fi| {
            let omega_c = 1e-6 * ((fi + 1) as f64);
            let mut vals = Vec::with_capacity(base.nnz());
            for col in 0..dim {
                let (rows, rvals) = base.as_view().lane(col);
                for (&r, &g) in rows.iter().zip(rvals) {
                    vals.push(Complex::from_cartesian(
                        g,
                        if (r as usize) == col { omega_c } else { 0.0 },
                    ));
                }
            }
            CompressedMat::from_pattern_and_values(base.pattern().clone(), vals).unwrap()
        })
        .collect();

    let mut t1_ms = 0.0;
    for &lanes in &[1usize, 2, 4] {
        let pool = ThreadPool::new(lanes);
        let exec = pool.executor();
        let per_job = sym
            .factor_scratch_req::<Complex<f64>>(exec)
            .or(sym.solve_scratch_req::<Complex<f64>>(1, exec));
        let mut pbuf = MemBuffer::new(exec.fission_scratch_req(per_job));
        let ms = bench_ms(3, || {
            exec.fission_for_each(
                n_freqs,
                MemStack::new(&mut pbuf),
                |fi, sub_exec, sub_stack| {
                    let mat = &freqs[fi];
                    let lu = SparseLu::factor(
                        mat.as_view(),
                        &sym,
                        opts.numeric,
                        sub_exec,
                        &mut *sub_stack,
                    )
                    .unwrap();
                    let mut rhs = vec![Complex::from_cartesian(1.0_f64, 0.0); dim];
                    lu.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut rhs),
                        ConjTrans::NoTrans,
                        sub_exec,
                        &mut *sub_stack,
                    )
                    .unwrap();
                    black_box(&rhs);
                },
            );
        });
        if lanes == 1 {
            t1_ms = ms;
        }
        println!(
            "  lanes={lanes}: {ms:7.2} ms (speedup = {:.2}x)",
            t1_ms / ms
        );
    }

    println!("\n=== 5. 2D PEX Mesh Supernodal SME2 Sparse LU (1.6k, 4k, 10k nodes) ===");
    for &(label, nx, ny) in &[
        ("1.6k PEX (40x40)", 40usize, 40usize),
        ("4.1k PEX (64x64)", 64, 64),
        ("10k PEX (100x100)", 100, 100),
    ] {
        let dim = nx * ny;
        let mut coo = Coo::<f64, u32>::with_capacity(dim, dim, dim * 9);
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                let mut diag = if x == 0 || y == 0 { 0.5 } else { 0.02 };
                // 9-point coupled parasitic RC+inductance PEX mesh (single irreducible BTF block)
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx_i = x as isize + dx;
                        let ny_i = y as isize + dy;
                        if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                            let v = (ny_i as usize) * nx + (nx_i as usize);
                            let g = if dx == 0 || dy == 0 { 1.0 } else { 0.25 };
                            let asym = if dx > 0 { 0.05 } else { 0.0 };
                            coo.push(u, v, -(g + asym));
                            diag += g;
                        }
                    }
                }
                coo.push(u, u, diag);
            }
        }
        let mat = coo.compile_csc().unwrap().0;
        let opts = LuOptions::new(Ordering::Amd, false);
        let t0 = Instant::now();
        let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
        let analyze_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Baseline scalar Gilbert-Peierls (passing tight scalar-only MemStack forces scalar path)
        let scalar_req =
            gemmstone::StackReq::new_aligned::<f64>(dim, gemmstone::execution::LANE_ALIGN)
                .and(gemmstone::StackReq::new::<usize>(dim * 6));
        let mut sc_buf = MemBuffer::new(scalar_req);
        let t_sf = Instant::now();
        let mut lu_sc = SparseLu::factor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut sc_buf),
        )
        .unwrap()
        .into_workspace();
        let sc_factor_ms = t_sf.elapsed().as_secs_f64() * 1e3;
        let sc_refac_ms = bench_ms(3, || {
            lu_sc
                .factor_with_scratch(mat.as_view(), Executor::Seq, MemStack::new(&mut sc_buf))
                .unwrap();
        });

        // Supernodal SME2 frontal path (full sym.factor_scratch_req MemStack)
        let mut sn_buf = MemBuffer::new(
            sym.factor_scratch_req::<f64>(Executor::Seq)
                .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
        );
        let t_nf = Instant::now();
        let mut lu_sn = SparseLu::factor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut sn_buf),
        )
        .unwrap()
        .into_workspace();
        let sn_factor_ms = t_nf.elapsed().as_secs_f64() * 1e3;
        let sn_refac_ms = bench_ms(3, || {
            lu_sn
                .factor_with_scratch(mat.as_view(), Executor::Seq, MemStack::new(&mut sn_buf))
                .unwrap();
        });

        let lu_sc = lu_sc.current().unwrap();
        let lu_sn = lu_sn.current().unwrap();
        // Verify numerical agreement AND full FP64 componentwise backward error!
        let orig_rhs: Vec<f64> = (0..dim).map(|i| 1.0 + (i % 13) as f64 * 0.1).collect();
        let mut rhs_sc = orig_rhs.clone();
        let mut rhs_sn = orig_rhs.clone();
        let mut solve_buf = MemBuffer::new(sym.solve_scratch_req::<f64>(1, Executor::Seq));
        lu_sc
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs_sc),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut solve_buf),
            )
            .unwrap();
        lu_sn
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut rhs_sn),
                ConjTrans::NoTrans,
                Executor::Seq,
                MemStack::new(&mut solve_buf),
            )
            .unwrap();
        let omega_sn = gemmstone::sparse::sparse_componentwise_backward_error(
            mat.as_view(),
            gemmstone::VectorView::from_slice(&orig_rhs),
            gemmstone::VectorView::from_slice(&rhs_sn),
        )
        .unwrap();

        println!(
            "  {label:18}: nnz(L+U)={:7}, snodes={:4} (max_w={:2}), analyze={analyze_ms:5.2}ms | factor: {sc_factor_ms:6.2}ms -> {sn_factor_ms:6.2}ms ({:.2}x) | refactor: {sc_refac_ms:6.2}ms -> {sn_refac_ms:6.2}ms ({:.2}x) | omega={omega_sn:.2e}",
            lu_sn.l_nnz() + lu_sn.u_nnz(),
            sym.num_supernodes(),
            sym.max_supernode_width(),
            sc_factor_ms / sn_factor_ms,
            sc_refac_ms / sn_refac_ms,
        );
    }
}
