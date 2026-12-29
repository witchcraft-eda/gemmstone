//! Sprint GM16 Track A integration tests and `1,024`-circuit benchmarks for
//! [`MetalBatchedSparseLu`] (VRAM-resident GPU-batched sparse LU with BTF + `Ordering::Amd` /
//! `Ordering::MultilevelNd`, double-buffered `MetalFlight` `FP64` refinement polish, VRAM-resident
//! `factor_vram` + `solve_vram` reuse, singular lane isolation, and `CAULDRUN_DISABLE_METAL=1`
//! CPU fallback).

#![cfg(feature = "sparse")]

use std::time::Instant;

use cauldrun_metal::MetalContext;
use gemmstone_core::{
    Complex, ConjTrans, Executor, MemBuffer, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_metal::{
    BatchedSparseLuOptions, BatchedSparsePrecision, MetalBatchedSparseLu, PodTapeDivOp,
    PodTapeFmaOp, PodTapeTriOp,
};
use gemmstone_sparse::{
    CompressedMat, CompressedView, Coo, NumericLuOptions, Ordering, SparseLu, SymbolicLu,
    SymbolicLuOptions, sparse_componentwise_backward_error,
};

/// Build a realistic `96 × 96` 3D multi-layer analog MNA conductance/transconductance sparse
/// circuit (`8` upstream BTF bias singletons + `4 × 4 × 5` 3D active interconnect/transconductance
/// core + `8` downstream BTF output buffer singletons, `96` nodes total).
fn build_real_mna_circuit(lane: usize, singular: bool) -> CompressedMat<f64, u32> {
    let nx = 4usize;
    let ny = 4usize;
    let nz = 5usize;
    let bias_n = 8usize;
    let core_n = nx * ny * nz; // 80 active 3D MNA core nodes
    let out_n = 8usize;
    let n = bias_n + core_n + out_n; // 96 total nodes

    let p = -0.18 + 0.36 * (((lane * 37 + 13) % 1024) as f64 / 1024.0);
    let q = ((lane as f64) * 0.073).sin() * 0.12;
    let dead_node = bias_n + 23;

    let mut coo = Coo::<f64, u32>::new(n, n);

    // Upstream bias singletons (upper-triangular coupling into core -> BTF blocks).
    for b in 0..bias_n {
        let diag = 3.2 + 0.25 * (b as f64) + 0.4 * p;
        coo.push(b, b, diag);
        let target = bias_n + b * 9;
        coo.push(b, target, -0.35 + 0.05 * q);
    }

    // 4 × 4 × 5 3D active resistive + VCCS transconductance core (multi-metal + substrate MNA).
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = bias_n + (z * ny + y) * nx + x;
                let mut diag = 2.4 + 0.03 * ((u - bias_n) as f64) + 0.25 * p + 0.15 * q;

                if x + 1 < nx {
                    let v = bias_n + (z * ny + y) * nx + (x + 1);
                    let g = 1.05 + 0.15 * (((x + y + z + lane) % 7) as f64 / 7.0) + 0.1 * p;
                    let gm = 0.24 + 0.06 * q;
                    diag += g;

                    if !(singular && (u == dead_node || v == dead_node)) {
                        coo.push(u, v, -(g + gm));
                        coo.push(v, u, -g);
                    } else {
                        coo.push(u, v, 0.0);
                        coo.push(v, u, 0.0);
                    }
                }

                if y + 1 < ny {
                    let v = bias_n + (z * ny + (y + 1)) * nx + x;
                    let g = 0.90 + 0.12 * (((x * 2 + y + z + lane) % 5) as f64 / 5.0) - 0.08 * q;
                    let gm = 0.16 * (1.0 + 0.25 * p);
                    diag += g;

                    if !(singular && (u == dead_node || v == dead_node)) {
                        coo.push(u, v, -g);
                        coo.push(v, u, -(g - gm));
                    } else {
                        coo.push(u, v, 0.0);
                        coo.push(v, u, 0.0);
                    }
                }

                if z + 1 < nz {
                    let v = bias_n + ((z + 1) * ny + y) * nx + x;
                    let g = 0.78 + 0.10 * (((x + y * 3 + z + lane) % 6) as f64 / 6.0) + 0.07 * q;
                    let gm = 0.12 * (1.0 - 0.2 * p);
                    diag += g;

                    if !(singular && (u == dead_node || v == dead_node)) {
                        coo.push(u, v, -(g + gm));
                        coo.push(v, u, -g);
                    } else {
                        coo.push(u, v, 0.0);
                        coo.push(v, u, 0.0);
                    }
                }

                // Cross-layer Miller/cascode feedback bridges.
                if z == 0 && x + 1 < nx && y + 1 < ny {
                    let far = bias_n + ((nz - 1) * ny + (ny - 1 - y)) * nx + (nx - 1 - x);
                    let fb = if singular && (u == dead_node || far == dead_node) {
                        0.0
                    } else {
                        0.15 + 0.025 * p
                    };
                    coo.push(u, far, -fb);
                    coo.push(far, u, 0.12 * fb);
                    diag += fb.abs();
                }

                if singular && u == dead_node {
                    coo.push(u, u, 0.0);
                } else {
                    coo.push(u, u, diag);
                }
            }
        }
    }

    // Downstream BTF output buffer singletons (fed from core -> additional BTF blocks).
    for o in 0..out_n {
        let row = bias_n + core_n + o;
        let src = bias_n + core_n - out_n + o;
        let diag = 2.8 + 0.18 * (o as f64) - 0.2 * p;
        coo.push(row, src, -0.42 + 0.04 * q);
        coo.push(row, row, diag);
    }

    coo.compile_csc().expect("compile real MNA CSC").0
}

/// Build a realistic `64 × 64` complex RF/AC admittance matrix `Y(j * omega)` with series RL
/// branches, shunt capacitors, and phase-shifted VCCS transconductance `g_m * exp(-j w tau)`.
fn build_complex_rf_circuit(lane: usize, singular: bool) -> CompressedMat<Complex<f64>, u32> {
    let rows = 8usize;
    let cols = 8usize;
    let n = rows * cols; // 64 nodes

    let omega = 0.4 + 0.008 * (lane as f64);
    let pert = -0.1 + 0.2 * (((lane * 29 + 7) % 1024) as f64 / 1024.0);
    let dead_node = 13usize;

    let mut coo = Coo::<Complex<f64>, u32>::new(n, n);

    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            let mut diag = Complex::new(
                1.5 + 0.05 * (u as f64) + 0.2 * pert,
                omega * (0.28 + 0.03 * ((u % 6) as f64)),
            );

            if c + 1 < cols {
                let v = r * cols + (c + 1);
                let z_rl = Complex::new(
                    0.75 + 0.04 * ((r + c) as f64) + 0.1 * pert,
                    omega * (0.22 + 0.02 * ((u % 4) as f64)),
                );
                let y_rl = Complex::<f64>::ONE / z_rl;
                let tau = 0.06 + 0.005 * ((u % 3) as f64);
                let phase = -omega * tau;
                let gm = Complex::new(0.24 * phase.cos(), 0.24 * phase.sin());
                diag += y_rl;

                if singular && (u == dead_node || v == dead_node) {
                    coo.push(u, v, Complex::ZERO);
                    coo.push(v, u, Complex::ZERO);
                } else {
                    coo.push(u, v, -(y_rl + gm));
                    coo.push(v, u, -y_rl);
                }
            }

            if r + 1 < rows {
                let v = (r + 1) * cols + c;
                let y_rc =
                    Complex::new(0.65 + 0.08 * pert, omega * (0.16 + 0.02 * ((r + c) as f64)));
                diag += y_rc;

                if singular && (u == dead_node || v == dead_node) {
                    coo.push(u, v, Complex::ZERO);
                    coo.push(v, u, Complex::ZERO);
                } else {
                    coo.push(u, v, -y_rc);
                    coo.push(v, u, -y_rc);
                }
            }

            if r == 0 && c + 2 < cols {
                let far = (rows - 1) * cols + (c + 2);
                let y_fb = Complex::new(0.08, omega * 0.05);
                diag += y_fb;

                if singular && (u == dead_node || far == dead_node) {
                    coo.push(u, far, Complex::ZERO);
                    coo.push(far, u, Complex::ZERO);
                } else {
                    coo.push(u, far, -y_fb);
                    coo.push(far, u, y_fb * Complex::new(0.4, -0.2));
                }
            }

            if singular && u == dead_node {
                coo.push(u, u, Complex::ZERO);
            } else {
                coo.push(u, u, diag);
            }
        }
    }

    coo.compile_csc().expect("compile complex RF CSC").0
}

fn make_real_rhs(batch_size: usize, nrhs: usize, n: usize, seed: usize) -> Vec<f64> {
    let mut rhs = vec![0.0_f64; batch_size * nrhs * n];
    for lane in 0..batch_size {
        for col in 0..nrhs {
            for r in 0..n {
                let idx = (lane * nrhs + col) * n + r;
                let arg = ((lane * 7 + col * 31 + r * 13 + seed * 53) as f64) * 0.17;
                rhs[idx] = arg.sin() + 0.35 * (arg * 0.5).cos();
            }
        }
    }
    rhs
}

fn make_complex_rhs(batch_size: usize, nrhs: usize, n: usize, seed: usize) -> Vec<Complex<f64>> {
    let mut rhs = vec![Complex::ZERO; batch_size * nrhs * n];
    for lane in 0..batch_size {
        for col in 0..nrhs {
            for r in 0..n {
                let idx = (lane * nrhs + col) * n + r;
                let a = ((lane * 11 + col * 23 + r * 7 + seed * 41) as f64) * 0.13;
                rhs[idx] = Complex::new(a.cos() + 0.4, 0.75 * a.sin() - 0.25);
            }
        }
    }
    rhs
}

#[test]
fn gm16_real_mna_1024_benchmark_and_parity_amd_and_multilevel_nd() {
    let batch_size = 1024usize;
    let nominal = build_real_mna_circuit(0, false);
    let n = nominal.nrows();
    let nnz = nominal.nnz();

    // Assemble 1,024 perturbed MNA circuit instances sharing one sparsity pattern.
    let mut values_batch = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        let mat = build_real_mna_circuit(lane, false);
        assert_eq!(mat.nnz(), nnz);
        values_batch.extend_from_slice(mat.values());
    }
    let rhs_batch = make_real_rhs(batch_size, 1, n, 1);

    // Sequential CPU SparseLu reference across all 1,024 circuits (symbolic analysis once).
    let sym = SymbolicLu::with_options(
        nominal.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
    )
    .expect("symbolic analysis");
    let mut cpu_scratch = MemBuffer::new(StackReq::EMPTY);
    let mut cpu_solutions = vec![0.0_f64; batch_size * n];

    let cpu_t0 = Instant::now();
    for lane in 0..batch_size {
        let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
        let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
        let lu = SparseLu::factor(
            view,
            &sym,
            NumericLuOptions::default(),
            Executor::Seq,
            &mut cpu_scratch,
        )
        .expect("CPU SparseLu factor");
        let dst = &mut cpu_solutions[lane * n..(lane + 1) * n];
        dst.copy_from_slice(&rhs_batch[lane * n..(lane + 1) * n]);
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(dst),
            ConjTrans::NoTrans,
            Executor::Seq,
            &mut cpu_scratch,
        )
        .expect("CPU SparseLu solve");
    }
    let cpu_elapsed = cpu_t0.elapsed();

    for (ordering, precision) in [
        (Ordering::MultilevelNd, BatchedSparsePrecision::DoubleSingle),
        (Ordering::Amd, BatchedSparsePrecision::DoubleSingle),
        (Ordering::Amd, BatchedSparsePrecision::Fp32),
    ] {
        let opts = BatchedSparseLuOptions::default_real()
            .with_ordering(ordering)
            .with_use_btf(true)
            .with_precision(precision)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(256)
            .with_max_batch_size(batch_size);

        let mut solver =
            MetalBatchedSparseLu::prepare_real(nominal.as_view(), opts).expect("prepare_real");
        assert_eq!(solver.dim(), n);
        assert_eq!(solver.nnz_pattern(), nnz);
        assert!(
            solver.num_btf_blocks() >= 2,
            "expected multiple BTF blocks, got {}",
            solver.num_btf_blocks()
        );
        assert_eq!(solver.is_using_gpu(), MetalContext::is_available());

        let mut x_out = vec![0.0_f64; batch_size * n];

        // Warmup sweeps stabilize GPU boost clocks in `--release` and verify zero VRAM
        // reallocations across repeated Monte Carlo sweeps.
        let warmup_iters = if cfg!(debug_assertions) {
            1usize
        } else {
            4usize
        };
        let mut warmup_report = None;

        for _ in 0..warmup_iters {
            let rep = solver
                .factor_and_solve_contiguous_f64(
                    batch_size,
                    1,
                    &values_batch,
                    &rhs_batch,
                    &mut x_out,
                )
                .expect("warmup batched sparse LU");
            assert_eq!(rep.converged_lanes, batch_size);
            assert_eq!(solver.vram_reallocations(), 0);
            warmup_report = Some(rep);
        }

        let _ = warmup_report;

        // Time steady-state 1,024-circuit Monte Carlo sweeps (best of 8 in `--release` to avoid
        // transient OS/parallel-test GPU scheduling jitter).
        let timed_iters = if cfg!(debug_assertions) {
            1usize
        } else {
            8usize
        };
        let mut best_gpu_elapsed = std::time::Duration::MAX;
        let mut report = None;

        for _ in 0..timed_iters {
            let gpu_t0 = Instant::now();
            let rep = solver
                .factor_and_solve_contiguous_f64(
                    batch_size,
                    1,
                    &values_batch,
                    &rhs_batch,
                    &mut x_out,
                )
                .expect("timed batched sparse LU");
            let elapsed = gpu_t0.elapsed();

            if elapsed < best_gpu_elapsed {
                best_gpu_elapsed = elapsed;
                report = Some(rep);
            }
        }

        let gpu_elapsed = best_gpu_elapsed;
        let report = report.expect("timed report");

        assert_eq!(solver.vram_reallocations(), 0);
        assert_eq!(report.batch_size, batch_size);
        assert_eq!(report.nrhs, 1);
        assert_eq!(report.dim, n);
        assert_eq!(report.nnz_pattern, nnz);
        assert_eq!(report.converged_lanes, batch_size);
        assert!(report.singular_lanes.is_empty());
        assert!(
            report.max_backward_error < 1e-12,
            "ordering={ordering:?} precision={precision:?} max_berr={:e}",
            report.max_backward_error
        );

        if MetalContext::is_available() {
            assert!(report.used_gpu, "expected live Metal GPU execution");
            assert_eq!(report.gpu_flights_submitted, 4);
            assert!(
                report.overlapped_chunks > 0,
                "expected overlapped_chunks > 0, got {:?}",
                report
            );
            assert_eq!(report.overlapped_chunks, 3);
        } else {
            assert!(!report.used_gpu);
            assert_eq!(report.gpu_flights_submitted, 0);
            assert_eq!(report.overlapped_chunks, 0);
            assert_eq!(report.fallback_lanes, batch_size);
        }

        // Verify ALL 1,024 circuits against exact sparse_componentwise_backward_error and CPU SparseLu.
        let mut worst_cberr = 0.0_f64;
        let mut worst_rel_err = 0.0_f64;

        for lane in 0..batch_size {
            let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
            let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
            let b_lane = &rhs_batch[lane * n..(lane + 1) * n];
            let x_lane = &x_out[lane * n..(lane + 1) * n];
            let x_ref = &cpu_solutions[lane * n..(lane + 1) * n];

            let cberr = sparse_componentwise_backward_error(
                view,
                VectorView::from_slice(b_lane),
                VectorView::from_slice(x_lane),
            )
            .expect("cberr");
            worst_cberr = worst_cberr.max(cberr);
            assert!(
                cberr < 1e-12,
                "ordering={ordering:?} precision={precision:?} lane={lane} cberr={cberr:e}"
            );

            let ref_inf = x_ref
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                .max(1.0);
            let diff_inf = x_lane
                .iter()
                .zip(x_ref.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
            let rel = diff_inf / ref_inf;
            worst_rel_err = worst_rel_err.max(rel);
            assert!(
                rel < 1e-10,
                "ordering={ordering:?} precision={precision:?} lane={lane} rel_err={rel:e}"
            );
        }

        let speedup = cpu_elapsed.as_secs_f64() / gpu_elapsed.as_secs_f64().max(1e-9);
        println!(
            "[GM16 Real 1024×MNA n={n} nnz={nnz} slots={}] ordering={ordering:?} precision={precision:?} | \
             CPU SparseLu: {:.3} ms | MetalBatchedSparseLu: {:.3} ms (gpu_us={}) | speedup: {:.2}x | \
             max_cberr={worst_cberr:.2e} max_rel_err={worst_rel_err:.2e} polished={} fallback={}",
            solver.num_factor_slots(),
            cpu_elapsed.as_secs_f64() * 1e3,
            gpu_elapsed.as_secs_f64() * 1e3,
            report.total_gpu_us,
            speedup,
            report.polished_lanes,
            report.fallback_lanes,
        );

        let mtl_debug = std::env::var("MTL_DEBUG_LAYER")
            .map(|v| v == "1")
            .unwrap_or(false);

        #[cfg(not(debug_assertions))]
        if MetalContext::is_available() && !mtl_debug {
            // CPU `SparseLu` refactorization improved ~2× (~30 ms -> ~14–18 ms on 1,024 circuits),
            // while wave-scheduled `MetalBatchedSparseLu` runs in ~1.1–2.1 ms depending on GPU
            // DVFS state (~7–19× speedup). Gate both relative speedup and absolute GPU latency.
            let gpu_ms = gpu_elapsed.as_secs_f64() * 1e3;
            assert!(
                speedup >= 6.0 && gpu_ms < 3.0,
                "expected >= 6x speedup and < 3.0 ms GPU wall time on 1,024 MNA circuits in \
                 --release, got {speedup:.2}x (CPU {:.3} ms vs GPU {gpu_ms:.3} ms, \
                 ordering={ordering:?}, precision={precision:?})",
                cpu_elapsed.as_secs_f64() * 1e3,
            );
        }

        let _ = mtl_debug;
    }

    // Verify per-circuit slice-of-slices API parity (`factor_and_solve_batch_f64`).
    let mut batch_solver = MetalBatchedSparseLu::prepare_real(
        nominal.as_view(),
        BatchedSparseLuOptions::default_real()
            .with_ordering(Ordering::MultilevelNd)
            .with_chunk_size(256),
    )
    .expect("prepare slice API");
    let vals_slices: Vec<&[f64]> = (0..batch_size)
        .map(|l| &values_batch[l * nnz..(l + 1) * nnz])
        .collect();
    let rhs_slices: Vec<&[f64]> = (0..batch_size)
        .map(|l| &rhs_batch[l * n..(l + 1) * n])
        .collect();
    let mut x_vecs: Vec<Vec<f64>> = (0..batch_size).map(|_| Vec::new()).collect();

    let slice_report = batch_solver
        .factor_and_solve_batch_f64(&vals_slices, &rhs_slices, &mut x_vecs)
        .expect("factor_and_solve_batch_f64");
    assert_eq!(slice_report.converged_lanes, batch_size);
    assert!(slice_report.max_backward_error < 1e-12);
    assert_eq!(batch_solver.vram_reallocations(), 0);

    for (lane, x_vec) in x_vecs.iter().enumerate() {
        let x_ref = &cpu_solutions[lane * n..(lane + 1) * n];
        let diff = x_vec
            .iter()
            .zip(x_ref.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(diff < 1e-10, "slice API lane {lane} diff={diff:e}");
    }
}

#[test]
fn gm16_complex_rf_ac_sweep_1024_dsc_and_c32() {
    let batch_size = 1024usize;
    let nominal = build_complex_rf_circuit(0, false);
    let n = nominal.nrows();
    let nnz = nominal.nnz();

    let mut values_batch = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        let mat = build_complex_rf_circuit(lane, false);
        assert_eq!(mat.nnz(), nnz);
        values_batch.extend_from_slice(mat.values());
    }
    let rhs_batch = make_complex_rhs(batch_size, 1, n, 3);

    // Reference CPU SparseLu<Complex<f64>> for spot-check parity across lanes.
    let sym = SymbolicLu::with_options(
        nominal.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
    )
    .expect("complex symbolic");
    let mut cpu_scratch = MemBuffer::new(StackReq::EMPTY);
    let cpu_t0 = Instant::now();
    let mut cpu_solutions = vec![Complex::ZERO; batch_size * n];

    for lane in 0..batch_size {
        let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
        let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
        let lu = SparseLu::factor(
            view,
            &sym,
            NumericLuOptions::default(),
            Executor::Seq,
            &mut cpu_scratch,
        )
        .expect("CPU complex factor");
        let dst = &mut cpu_solutions[lane * n..(lane + 1) * n];
        dst.copy_from_slice(&rhs_batch[lane * n..(lane + 1) * n]);
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(dst),
            ConjTrans::NoTrans,
            Executor::Seq,
            &mut cpu_scratch,
        )
        .expect("CPU complex solve");
    }
    let cpu_elapsed = cpu_t0.elapsed();

    for precision in [
        BatchedSparsePrecision::DoubleSingleComplex,
        BatchedSparsePrecision::Complex32,
    ] {
        let opts = BatchedSparseLuOptions::default_complex()
            .with_ordering(Ordering::Amd)
            .with_precision(precision)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(256)
            .with_max_batch_size(batch_size);

        let mut solver = MetalBatchedSparseLu::prepare_complex(nominal.as_view(), opts)
            .expect("prepare_complex");
        assert!(solver.is_complex());
        assert_eq!(solver.options().precision, precision);

        let mut x_out = vec![Complex::ZERO; batch_size * n];
        let warmup_iters = if cfg!(debug_assertions) {
            1usize
        } else {
            4usize
        };

        for _ in 0..warmup_iters {
            let _ = solver
                .factor_and_solve_contiguous_complex64(
                    batch_size,
                    1,
                    &values_batch,
                    &rhs_batch,
                    &mut x_out,
                )
                .expect("warmup complex");
        }

        let timed_iters = if cfg!(debug_assertions) {
            1usize
        } else {
            5usize
        };
        let mut best_elapsed = std::time::Duration::MAX;
        let mut report = None;

        for _ in 0..timed_iters {
            let t0 = Instant::now();
            let rep = solver
                .factor_and_solve_contiguous_complex64(
                    batch_size,
                    1,
                    &values_batch,
                    &rhs_batch,
                    &mut x_out,
                )
                .expect("timed complex");
            let dt = t0.elapsed();

            if dt < best_elapsed {
                best_elapsed = dt;
                report = Some(rep);
            }
        }

        let elapsed = best_elapsed;
        let report = report.expect("timed complex report");

        assert_eq!(solver.vram_reallocations(), 0);
        assert_eq!(report.converged_lanes, batch_size);
        assert!(report.singular_lanes.is_empty());
        assert!(
            report.max_backward_error < 1e-12,
            "precision={precision:?} max_berr={:e}",
            report.max_backward_error
        );

        if MetalContext::is_available() {
            assert!(report.used_gpu);
            assert_eq!(report.gpu_flights_submitted, 4);
            assert_eq!(report.overlapped_chunks, 3);
        } else {
            assert!(!report.used_gpu);
            assert_eq!(report.gpu_flights_submitted, 0);
            assert_eq!(report.overlapped_chunks, 0);
        }

        let mut worst_cberr = 0.0_f64;

        for lane in 0..batch_size {
            let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
            let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
            let b_lane = &rhs_batch[lane * n..(lane + 1) * n];
            let x_lane = &x_out[lane * n..(lane + 1) * n];
            let x_ref = &cpu_solutions[lane * n..(lane + 1) * n];

            let cberr = sparse_componentwise_backward_error(
                view,
                VectorView::from_slice(b_lane),
                VectorView::from_slice(x_lane),
            )
            .expect("complex cberr");
            worst_cberr = worst_cberr.max(cberr);
            assert!(
                cberr < 1e-12,
                "complex precision={precision:?} lane={lane} cberr={cberr:e}"
            );

            let ref_inf = x_ref
                .iter()
                .fold(0.0_f64, |acc, z| acc.max(z.norm()))
                .max(1.0);
            let diff_inf = x_lane
                .iter()
                .zip(x_ref.iter())
                .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).norm()));
            assert!(
                diff_inf / ref_inf < 1e-10,
                "complex precision={precision:?} lane={lane} rel_err={:e}",
                diff_inf / ref_inf
            );
        }

        let speedup = cpu_elapsed.as_secs_f64() / elapsed.as_secs_f64().max(1e-9);
        println!(
            "[GM16 Complex 1024×RF n={n} nnz={nnz}] precision={precision:?} | \
             CPU SparseLu: {:.3} ms | MetalBatchedSparseLu: {:.3} ms (gpu_us={}) | speedup: {:.2}x | \
             max_cberr={worst_cberr:.2e} polished={}",
            cpu_elapsed.as_secs_f64() * 1e3,
            elapsed.as_secs_f64() * 1e3,
            report.total_gpu_us,
            speedup,
            report.polished_lanes,
        );
    }

    // Verify per-circuit slice-of-slices complex API (`factor_and_solve_batch_complex64`).
    let mut batch_solver = MetalBatchedSparseLu::prepare_complex(
        nominal.as_view(),
        BatchedSparseLuOptions::default(), // verifies automatic normalization to DoubleSingleComplex
    )
    .expect("prepare default complex");
    assert_eq!(
        batch_solver.options().precision,
        BatchedSparsePrecision::DoubleSingleComplex
    );

    let vals_slices: Vec<&[Complex<f64>]> = (0..64)
        .map(|l| &values_batch[l * nnz..(l + 1) * nnz])
        .collect();
    let rhs_slices: Vec<&[Complex<f64>]> =
        (0..64).map(|l| &rhs_batch[l * n..(l + 1) * n]).collect();
    let mut x_vecs: Vec<Vec<Complex<f64>>> = (0..64).map(|_| Vec::new()).collect();

    let slice_report = batch_solver
        .factor_and_solve_batch_complex64(&vals_slices, &rhs_slices, &mut x_vecs)
        .expect("factor_and_solve_batch_complex64");
    assert_eq!(slice_report.converged_lanes, 64);
    assert!(slice_report.max_backward_error < 1e-12);
}

#[test]
fn gm16_vram_resident_factor_once_solve_three_rhs_batches() {
    let batch_size = 1024usize;
    let nominal = build_real_mna_circuit(0, false);
    let n = nominal.nrows();
    let nnz = nominal.nnz();

    let mut values_batch = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        values_batch.extend_from_slice(build_real_mna_circuit(lane, false).values());
    }

    let opts = BatchedSparseLuOptions::default_real()
        .with_ordering(Ordering::MultilevelNd)
        .with_precision(BatchedSparsePrecision::DoubleSingle)
        .with_chunk_size(256)
        .with_max_batch_size(batch_size)
        .with_max_nrhs(3);

    let mut solver =
        MetalBatchedSparseLu::prepare_real(nominal.as_view(), opts).expect("prepare VRAM real");

    // Factor all 1,024 matrices ONCE into persistent VRAM factor slots.
    let fac_report = solver
        .factor_vram_f64(batch_size, &values_batch)
        .expect("factor_vram_f64");
    assert_eq!(fac_report.batch_size, batch_size);
    assert_eq!(fac_report.nrhs, 0);
    assert_eq!(fac_report.converged_lanes, batch_size);
    assert!(fac_report.singular_lanes.is_empty());
    assert_eq!(solver.factored_vram_batch_size(), batch_size);
    assert_eq!(solver.vram_reallocations(), 0);
    assert_eq!(fac_report.used_gpu, MetalContext::is_available());

    // Solve 3 distinct RHS batches directly from VRAM without re-factoring or re-uploading matrices.
    for (sweep_idx, nrhs) in [(1usize, 1usize), (2usize, 2usize), (3usize, 3usize)] {
        let rhs_batch = make_real_rhs(batch_size, nrhs, n, 100 + sweep_idx);
        let mut x_out = vec![0.0_f64; batch_size * nrhs * n];

        let solve_report = solver
            .solve_vram_f64(nrhs, &rhs_batch, &mut x_out)
            .expect("solve_vram_f64");

        assert_eq!(solver.vram_reallocations(), 0);
        assert_eq!(solve_report.batch_size, batch_size);
        assert_eq!(solve_report.nrhs, nrhs);
        assert_eq!(solve_report.converged_lanes, batch_size);
        assert!(solve_report.singular_lanes.is_empty());
        assert!(
            solve_report.max_backward_error < 1e-12,
            "VRAM sweep {sweep_idx} nrhs={nrhs} max_berr={:e}",
            solve_report.max_backward_error
        );

        if MetalContext::is_available() {
            assert!(solve_report.used_gpu);
            assert_eq!(solve_report.gpu_flights_submitted, 4);
            assert_eq!(solve_report.overlapped_chunks, 3);
        } else {
            assert!(!solve_report.used_gpu);
        }

        // Verify exact componentwise backward error across all 1,024 circuits and all RHS columns.
        for lane in 0..batch_size {
            let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
            let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
            let nr = nrhs * n;

            for col in 0..nrhs {
                let b_col = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                let x_col = &x_out[lane * nr + col * n..lane * nr + (col + 1) * n];
                let cberr = sparse_componentwise_backward_error(
                    view,
                    VectorView::from_slice(b_col),
                    VectorView::from_slice(x_col),
                )
                .expect("vram cberr");
                assert!(
                    cberr < 1e-12,
                    "VRAM sweep {sweep_idx} lane={lane} col={col} cberr={cberr:e}"
                );
            }
        }
    }

    // Complex VRAM-resident factor_vram_complex64 + 3 repeated solve_vram_complex64 sweeps.
    let c_batch = 512usize;
    let c_nom = build_complex_rf_circuit(0, false);
    let cn = c_nom.nrows();
    let cnnz = c_nom.nnz();
    let mut c_vals = Vec::with_capacity(c_batch * cnnz);
    for lane in 0..c_batch {
        c_vals.extend_from_slice(build_complex_rf_circuit(lane, false).values());
    }

    let mut c_solver = MetalBatchedSparseLu::prepare_complex(
        c_nom.as_view(),
        BatchedSparseLuOptions::default_complex()
            .with_chunk_size(128)
            .with_max_batch_size(c_batch)
            .with_max_nrhs(2),
    )
    .expect("prepare complex VRAM");

    let c_fac = c_solver
        .factor_vram_complex64(c_batch, &c_vals)
        .expect("factor_vram_complex64");
    assert_eq!(c_fac.converged_lanes, c_batch);
    assert_eq!(c_solver.vram_reallocations(), 0);

    for sweep in 0..3 {
        let nrhs = 2usize;
        let rhs = make_complex_rhs(c_batch, nrhs, cn, 200 + sweep);
        let mut x = vec![Complex::ZERO; c_batch * nrhs * cn];
        let rep = c_solver
            .solve_vram_complex64(nrhs, &rhs, &mut x)
            .expect("solve_vram_complex64");
        assert_eq!(rep.converged_lanes, c_batch);
        assert!(rep.max_backward_error < 1e-12);
        assert_eq!(c_solver.vram_reallocations(), 0);
        if MetalContext::is_available() {
            assert!(rep.used_gpu);
            assert_eq!(rep.overlapped_chunks, 3);
        }
    }
}

#[test]
fn gm16_singular_lane_isolation_among_1024_circuits() {
    let batch_size = 1024usize;
    let expected_singular = vec![0usize, 17, 255, 512, 1023];
    let nominal = build_real_mna_circuit(1, false);
    let n = nominal.nrows();
    let nnz = nominal.nnz();

    let mut values_batch = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        let is_sing = expected_singular.contains(&lane);
        values_batch.extend_from_slice(build_real_mna_circuit(lane, is_sing).values());
    }
    let rhs_batch = make_real_rhs(batch_size, 1, n, 77);

    let opts = BatchedSparseLuOptions::default_real()
        .with_ordering(Ordering::Amd)
        .with_precision(BatchedSparsePrecision::DoubleSingle)
        .with_chunk_size(256)
        .with_max_batch_size(batch_size);

    let mut solver =
        MetalBatchedSparseLu::prepare_real(nominal.as_view(), opts).expect("prepare singular test");
    let mut x_out = vec![0.0_f64; batch_size * n];

    let report = solver
        .factor_and_solve_contiguous_f64(batch_size, 1, &values_batch, &rhs_batch, &mut x_out)
        .expect("factor_and_solve with singular lanes");

    assert_eq!(report.singular_lanes, expected_singular);
    assert_eq!(report.converged_lanes, batch_size - expected_singular.len());
    assert!(report.max_backward_error < 1e-12);
    assert_eq!(report.used_gpu, MetalContext::is_available());

    for lane in 0..batch_size {
        if expected_singular.contains(&lane) {
            continue;
        }
        let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
        let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
        let b_lane = &rhs_batch[lane * n..(lane + 1) * n];
        let x_lane = &x_out[lane * n..(lane + 1) * n];
        let cberr = sparse_componentwise_backward_error(
            view,
            VectorView::from_slice(b_lane),
            VectorView::from_slice(x_lane),
        )
        .expect("non-singular lane cberr");
        assert!(cberr < 1e-12, "lane {lane} cberr={cberr:e}");
    }

    // Also verify singular lane isolation across factor_vram_f64 + solve_vram_f64.
    let vram_fac = solver
        .factor_vram_f64(batch_size, &values_batch)
        .expect("factor_vram singular");
    assert_eq!(vram_fac.singular_lanes, expected_singular);
    assert_eq!(vram_fac.converged_lanes, 1019);

    let mut x_vram = vec![0.0_f64; batch_size * n];
    let vram_solve = solver
        .solve_vram_f64(1, &rhs_batch, &mut x_vram)
        .expect("solve_vram singular");
    assert_eq!(vram_solve.singular_lanes, expected_singular);
    assert_eq!(vram_solve.converged_lanes, 1019);
    assert!(vram_solve.max_backward_error < 1e-12);

    // Complex singular lane isolation among 1,024 circuits.
    let c_nom = build_complex_rf_circuit(1, false);
    let cn = c_nom.nrows();
    let cnnz = c_nom.nnz();
    let mut c_vals = Vec::with_capacity(batch_size * cnnz);
    for lane in 0..batch_size {
        let is_sing = expected_singular.contains(&lane);
        c_vals.extend_from_slice(build_complex_rf_circuit(lane, is_sing).values());
    }
    let c_rhs = make_complex_rhs(batch_size, 1, cn, 88);
    let mut c_out = vec![Complex::ZERO; batch_size * cn];

    let mut c_solver = MetalBatchedSparseLu::prepare_complex(
        c_nom.as_view(),
        BatchedSparseLuOptions::default_complex()
            .with_chunk_size(256)
            .with_max_batch_size(batch_size),
    )
    .expect("prepare complex singular");

    let c_rep = c_solver
        .factor_and_solve_contiguous_complex64(batch_size, 1, &c_vals, &c_rhs, &mut c_out)
        .expect("complex singular solve");
    assert_eq!(c_rep.singular_lanes, expected_singular);
    assert_eq!(c_rep.converged_lanes, 1019);
    assert!(c_rep.max_backward_error < 1e-12);
}

#[test]
fn gm16_options_validation_csr_pattern_and_ordering_variants() {
    let nominal_csc = build_real_mna_circuit(0, false);
    let nominal_csr = nominal_csc.to_csr().expect("to_csr");
    let n = nominal_csr.nrows();
    let nnz = nominal_csr.nnz();

    // Option validation checks.
    assert!(matches!(
        BatchedSparseLuOptions::default()
            .with_chunk_size(0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "chunk_size",
            ..
        })
    ));
    assert!(matches!(
        BatchedSparseLuOptions::default()
            .with_min_pivot_abs(-1.0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "min_pivot_abs",
            ..
        })
    ));
    assert!(matches!(
        BatchedSparseLuOptions::default()
            .with_target_berr(0.0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "target_berr",
            ..
        })
    ));

    // CSR pattern + ordering variants (`Colamd`, `Rcm`, `Natural`, `use_btf = false`).
    let batch_size = 64usize;
    let mut csr_vals = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        let m_csr = build_real_mna_circuit(lane, false)
            .to_csr()
            .expect("to_csr");
        csr_vals.extend_from_slice(m_csr.values());
    }
    let rhs = make_real_rhs(batch_size, 1, n, 19);

    for (ordering, use_btf) in [
        (Ordering::Colamd, true),
        (Ordering::Rcm, true),
        (Ordering::Natural, false),
    ] {
        let mut solver = MetalBatchedSparseLu::analyze_and_prepare(
            nominal_csr.as_view(),
            BatchedSparseLuOptions::default_real()
                .with_ordering(ordering)
                .with_use_btf(use_btf)
                .with_chunk_size(32)
                .with_max_batch_size(batch_size),
        )
        .expect("prepare CSR variant");

        let mut x = vec![0.0_f64; batch_size * n];
        let rep = solver
            .factor_and_solve_contiguous_f64(batch_size, 1, &csr_vals, &rhs, &mut x)
            .expect("solve CSR variant");
        assert_eq!(rep.converged_lanes, batch_size);
        assert!(rep.singular_lanes.is_empty());
        assert!(rep.max_backward_error < 1e-12);
    }

    // Calling solve_vram before factor_vram returns InvalidFactorization, and domain mismatch
    // returns InvalidOption.
    let mut solver = MetalBatchedSparseLu::prepare_real(
        nominal_csc.as_view(),
        BatchedSparseLuOptions::default_real(),
    )
    .expect("prepare");
    let mut dummy_x = vec![0.0_f64; n];
    assert!(matches!(
        solver.solve_vram_f64(1, &rhs[..n], &mut dummy_x),
        Err(SolveError::InvalidFactorization)
    ));
    let mut dummy_cx = vec![Complex::ZERO; n];
    assert!(matches!(
        solver.factor_and_solve_contiguous_complex64(
            1,
            1,
            &vec![Complex::ZERO; nnz],
            &vec![Complex::ZERO; n],
            &mut dummy_cx
        ),
        Err(SolveError::InvalidOption {
            name: "precision",
            ..
        })
    ));
}

/// Build a stiff `48 × 48` MNA circuit (`cond ~ 1e4`) where a single FP32 mixed-precision IR
/// iteration leaves backward error around `~1e-10..1e-9` and a second/third GPU IR step drives
/// every lane straight below `1e-12` without falling back to host CPU polish.
fn build_stiff_real_circuit(lane: usize) -> CompressedMat<f64, u32> {
    let n = 48usize;
    let pert = 1.0 + 0.002 * ((lane % 64) as f64);
    let mut coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        // Stiff ladder with alternating conductance ratios creating kappa ~ 1e4..5e4.
        let stiff = if i % 4 == 0 { 1.0e4 } else { 1.0 };
        let mut diag = stiff * (2.0004 * pert);

        if i + 1 < n {
            let g = if i % 4 == 0 { 1.0e4 } else { 1.0 } * pert;
            coo.push(i, i + 1, -g);
            coo.push(i + 1, i, -(g * 0.999));
            diag += g * 0.001;
        }
        if i + 4 < n {
            let fb = 0.25 * pert;
            coo.push(i, i + 4, -fb);
            coo.push(i + 4, i, 0.2 * fb);
            diag += fb;
        }

        coo.push(i, i, diag);
    }

    coo.compile_csc().expect("compile stiff real CSC").0
}

fn build_stiff_complex_circuit(lane: usize) -> CompressedMat<Complex<f64>, u32> {
    let n = 48usize;
    let pert = 1.0 + 0.002 * ((lane % 64) as f64);
    let mut coo = Coo::<Complex<f64>, u32>::new(n, n);

    for i in 0..n {
        let stiff = if i % 4 == 0 { 1.0e4 } else { 1.0 };
        let mut diag = Complex::new(stiff * (2.0005 * pert), stiff * 0.15);

        if i + 1 < n {
            let g = if i % 4 == 0 { 1.0e4 } else { 1.0 } * pert;
            coo.push(i, i + 1, Complex::new(-g, -0.05 * g));
            coo.push(i + 1, i, Complex::new(-(g * 0.999), -0.04 * g));
            diag += Complex::new(g * 0.001, 0.0);
        }
        if i + 4 < n {
            let fb = Complex::new(0.25 * pert, -0.08 * pert);
            coo.push(i, i + 4, -fb);
            coo.push(i + 4, i, fb * Complex::new(0.2, 0.1));
            diag += Complex::new(0.25 * pert, 0.0);
        }

        coo.push(i, i, diag);
    }

    coo.compile_csc().expect("compile stiff complex CSC").0
}

#[test]
fn gm16_stiff_circuits_converge_below_1e12_on_gpu_mixed_precision_ir() {
    let batch_size = 128usize;

    // Real stiff circuit (`Fp32` + GPU mixed-precision DS IR).
    let nom_r = build_stiff_real_circuit(0);
    let n = nom_r.nrows();
    let nnz = nom_r.nnz();
    let mut vals_r = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        vals_r.extend_from_slice(build_stiff_real_circuit(lane).values());
    }
    let rhs_r = make_real_rhs(batch_size, 1, n, 313);
    let mut x_r = vec![0.0_f64; batch_size * n];

    let mut solver_r = MetalBatchedSparseLu::prepare_real(
        nom_r.as_view(),
        BatchedSparseLuOptions::default_real()
            .with_precision(BatchedSparsePrecision::Fp32)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(64)
            .with_max_batch_size(batch_size),
    )
    .expect("prepare stiff real");

    let rep_r = solver_r
        .factor_and_solve_contiguous_f64(batch_size, 1, &vals_r, &rhs_r, &mut x_r)
        .expect("solve stiff real");

    assert_eq!(rep_r.converged_lanes, batch_size);
    assert!(rep_r.singular_lanes.is_empty());
    assert!(
        rep_r.max_backward_error < 1e-12,
        "stiff real max_berr={:e}",
        rep_r.max_backward_error
    );
    if MetalContext::is_available() {
        assert!(rep_r.used_gpu);
        assert_eq!(
            rep_r.fallback_lanes, 0,
            "stiff real lanes should converge on GPU IR without CPU fallback: {rep_r:?}"
        );
        assert_eq!(rep_r.polished_lanes, batch_size);
    }

    // Complex stiff circuit (`Complex32` + GPU mixed-precision DSC IR).
    let nom_c = build_stiff_complex_circuit(0);
    let cn = nom_c.nrows();
    let cnnz = nom_c.nnz();
    let mut vals_c = Vec::with_capacity(batch_size * cnnz);
    for lane in 0..batch_size {
        vals_c.extend_from_slice(build_stiff_complex_circuit(lane).values());
    }
    let rhs_c = make_complex_rhs(batch_size, 1, cn, 419);
    let mut x_c = vec![Complex::ZERO; batch_size * cn];

    let mut solver_c = MetalBatchedSparseLu::prepare_complex(
        nom_c.as_view(),
        BatchedSparseLuOptions::default_complex()
            .with_precision(BatchedSparsePrecision::Complex32)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(64)
            .with_max_batch_size(batch_size),
    )
    .expect("prepare stiff complex");

    let rep_c = solver_c
        .factor_and_solve_contiguous_complex64(batch_size, 1, &vals_c, &rhs_c, &mut x_c)
        .expect("solve stiff complex");

    assert_eq!(rep_c.converged_lanes, batch_size);
    assert!(rep_c.singular_lanes.is_empty());
    assert!(
        rep_c.max_backward_error < 1e-12,
        "stiff complex max_berr={:e}",
        rep_c.max_backward_error
    );
    if MetalContext::is_available() {
        assert!(rep_c.used_gpu);
        assert_eq!(
            rep_c.fallback_lanes, 0,
            "stiff complex lanes should converge on GPU IR without CPU fallback: {rep_c:?}"
        );
        assert_eq!(rep_c.polished_lanes, batch_size);
    }
}

#[derive(Debug)]
struct ScopedParallelBackend {
    lanes: usize,
    sub_half: Option<Box<ScopedParallelBackend>>,
}

impl ScopedParallelBackend {
    fn new(lanes: usize) -> Self {
        let sub_half = if lanes > 1 {
            Some(Box::new(Self::new(lanes / 2)))
        } else {
            None
        };
        Self { lanes, sub_half }
    }
}

impl gemmstone_core::ParallelBackend for ScopedParallelBackend {
    fn lanes(&self) -> usize {
        self.lanes
    }

    fn fission_part(
        &self,
        _index: usize,
        _total_parts: usize,
    ) -> Option<&dyn gemmstone_core::ParallelBackend> {
        self.sub_half
            .as_deref()
            .map(|b| b as &dyn gemmstone_core::ParallelBackend)
    }

    fn fission_scratch_req(&self, per_lane: StackReq) -> StackReq {
        per_lane
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut gemmstone_core::MemStack,
        work: &(dyn Fn(usize, Executor<'_>, &mut gemmstone_core::MemStack) + Sync),
    ) {
        for idx in 0..n {
            work(idx, Executor::Seq, stack);
        }
    }

    fn join_raw(
        &self,
        _stack: &mut gemmstone_core::MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut gemmstone_core::MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut gemmstone_core::MemStack) + Send),
    ) {
        let sub_exec = self
            .sub_half
            .as_deref()
            .map_or(Executor::Seq, |b| Executor::Backend(b));

        std::thread::scope(|s| {
            let handle = s.spawn(move || {
                right(sub_exec, gemmstone_core::MemStack::new(&mut []));
            });
            left(sub_exec, gemmstone_core::MemStack::new(&mut []));
            handle.join().expect("parallel join worker");
        });
    }
}

/// Build a 2D `20 × 20 = 400`-node sparse grid whose `DoubleSingle` factor slots exceed the
/// `28 KiB` cooperative-SRAM threshold, exercising the 32-lane AoSoA SoA packing/unpacking path.
fn build_large_soa_real_circuit(lane: usize) -> CompressedMat<f64, u32> {
    let side = 20usize;
    let n = side * side;
    let pert = 0.001 * ((lane % 64) as f64);
    let mut coo = Coo::<f64, u32>::new(n, n);

    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            let mut diag = 5.0 + pert + 0.01 * ((u % 11) as f64);

            if c + 1 < side {
                let v = r * side + (c + 1);
                coo.push(u, v, -1.0);
                coo.push(v, u, -0.95);
                diag += 1.0;
            }
            if r + 1 < side {
                let v = (r + 1) * side + c;
                coo.push(u, v, -1.0);
                coo.push(v, u, -1.05);
                diag += 1.0;
            }
            coo.push(u, u, diag);
        }
    }

    coo.compile_csc().expect("compile 400-node real CSC").0
}

#[test]
fn gm16_parallel_executor_pack_unpack_matches_seq_bit_for_bit() {
    let backend = ScopedParallelBackend::new(4);
    let par_exec = Executor::Backend(&backend);
    let batch_size = 160usize;

    // 1. Cooperative SRAM path (real `DoubleSingle` + `Fp32`, streaming + VRAM + per-circuit).
    let nom_r = build_real_mna_circuit(0, false);
    let n = nom_r.nrows();
    let nnz = nom_r.nnz();
    let mut vals_r = Vec::with_capacity(batch_size * nnz);
    for lane in 0..batch_size {
        vals_r.extend_from_slice(build_real_mna_circuit(lane, false).values());
    }
    let rhs_r = make_real_rhs(batch_size, 1, n, 501);

    for precision in [
        BatchedSparsePrecision::DoubleSingle,
        BatchedSparsePrecision::Fp32,
    ] {
        let mut solver = MetalBatchedSparseLu::prepare_real(
            nom_r.as_view(),
            BatchedSparseLuOptions::default_real()
                .with_precision(precision)
                .with_chunk_size(128)
                .with_max_batch_size(batch_size),
        )
        .expect("prepare real parallel pack test");

        let mut x_seq = vec![0.0_f64; batch_size * n];
        let mut x_par = vec![0.0_f64; batch_size * n];

        let r_seq = solver
            .factor_and_solve_contiguous_f64_with_executor(
                batch_size,
                1,
                &vals_r,
                &rhs_r,
                &mut x_seq,
                Executor::Seq,
            )
            .expect("seq stream");
        let r_par = solver
            .factor_and_solve_contiguous_f64_with_executor(
                batch_size, 1, &vals_r, &rhs_r, &mut x_par, par_exec,
            )
            .expect("par stream");

        assert_eq!(r_seq.converged_lanes, batch_size);
        assert_eq!(r_par.converged_lanes, batch_size);
        assert_eq!(
            x_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "parallel stream pack/unpack diverged from Seq for {precision:?}"
        );

        // VRAM factor + solve bit-for-bit parity.
        let mut v_seq = vec![0.0_f64; batch_size * n];
        let mut v_par = vec![0.0_f64; batch_size * n];

        solver
            .factor_vram_f64_with_executor(batch_size, &vals_r, Executor::Seq)
            .expect("seq factor_vram");
        solver
            .solve_vram_f64_with_executor(1, &rhs_r, &mut v_seq, Executor::Seq)
            .expect("seq solve_vram");

        solver
            .factor_vram_f64_with_executor(batch_size, &vals_r, par_exec)
            .expect("par factor_vram");
        solver
            .solve_vram_f64_with_executor(1, &rhs_r, &mut v_par, par_exec)
            .expect("par solve_vram");

        assert_eq!(
            v_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            v_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "parallel VRAM pack/unpack diverged from Seq for {precision:?}"
        );
    }

    // 2. Complex cooperative SRAM path (`DoubleSingleComplex` + `Complex32`).
    let nom_c = build_complex_rf_circuit(0, false);
    let cn = nom_c.nrows();
    let cnnz = nom_c.nnz();
    let mut vals_c = Vec::with_capacity(batch_size * cnnz);
    for lane in 0..batch_size {
        vals_c.extend_from_slice(build_complex_rf_circuit(lane, false).values());
    }
    let rhs_c = make_complex_rhs(batch_size, 1, cn, 607);

    for precision in [
        BatchedSparsePrecision::DoubleSingleComplex,
        BatchedSparsePrecision::Complex32,
    ] {
        let mut solver = MetalBatchedSparseLu::prepare_complex(
            nom_c.as_view(),
            BatchedSparseLuOptions::default_complex()
                .with_precision(precision)
                .with_chunk_size(128)
                .with_max_batch_size(batch_size),
        )
        .expect("prepare complex parallel pack test");

        let mut x_seq = vec![Complex::ZERO; batch_size * cn];
        let mut x_par = vec![Complex::ZERO; batch_size * cn];

        solver
            .factor_and_solve_contiguous_complex64_with_executor(
                batch_size,
                1,
                &vals_c,
                &rhs_c,
                &mut x_seq,
                Executor::Seq,
            )
            .expect("seq complex");
        solver
            .factor_and_solve_contiguous_complex64_with_executor(
                batch_size, 1, &vals_c, &rhs_c, &mut x_par, par_exec,
            )
            .expect("par complex");

        assert_eq!(
            x_seq
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect::<Vec<_>>(),
            x_par
                .iter()
                .map(|z| (z.re.to_bits(), z.im.to_bits()))
                .collect::<Vec<_>>(),
            "parallel complex pack/unpack diverged from Seq for {precision:?}"
        );
    }

    // 3. 32-lane AoSoA SoA path (`400`-node grid overflows 28 KiB SRAM in `DoubleSingle`).
    let nom_soa = build_large_soa_real_circuit(0);
    let sn = nom_soa.nrows();
    let snnz = nom_soa.nnz();
    let soa_batch = 96usize;
    let mut vals_soa = Vec::with_capacity(soa_batch * snnz);
    for lane in 0..soa_batch {
        vals_soa.extend_from_slice(build_large_soa_real_circuit(lane).values());
    }
    let rhs_soa = make_real_rhs(soa_batch, 1, sn, 709);

    let mut solver_soa = MetalBatchedSparseLu::prepare_real(
        nom_soa.as_view(),
        BatchedSparseLuOptions::default_real()
            .with_precision(BatchedSparsePrecision::DoubleSingle)
            .with_chunk_size(96)
            .with_max_batch_size(soa_batch),
    )
    .expect("prepare AoSoA parallel test");
    assert!(
        solver_soa.num_factor_slots() * 8 > 28 * 1024,
        "expected AoSoA device-memory schedule, got {} slots",
        solver_soa.num_factor_slots()
    );

    let mut xs_seq = vec![0.0_f64; soa_batch * sn];
    let mut xs_par = vec![0.0_f64; soa_batch * sn];

    let rep_seq = solver_soa
        .factor_and_solve_contiguous_f64_with_executor(
            soa_batch,
            1,
            &vals_soa,
            &rhs_soa,
            &mut xs_seq,
            Executor::Seq,
        )
        .expect("seq AoSoA");
    let rep_par = solver_soa
        .factor_and_solve_contiguous_f64_with_executor(
            soa_batch,
            1,
            &vals_soa,
            &rhs_soa,
            &mut xs_par,
            par_exec,
        )
        .expect("par AoSoA");

    assert_eq!(rep_seq.converged_lanes, soa_batch);
    assert_eq!(rep_par.converged_lanes, soa_batch);
    assert!(rep_par.max_backward_error < 1e-12);
    assert_eq!(
        xs_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        xs_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "parallel AoSoA pack/unpack diverged from Seq"
    );
}

#[test]
fn batched_sparse_lu_per_lane_berr_and_public_pod_tape_views() {
    let nominal = build_real_mna_circuit(0, false);
    let n = nominal.nrows();

    let batch_size = 8usize;
    let singular_lane = 3usize;
    let mats: Vec<_> = (0..batch_size)
        .map(|lane| build_real_mna_circuit(lane, lane == singular_lane))
        .collect();
    let val_refs: Vec<&[f64]> = mats.iter().map(CompressedMat::values).collect();
    let rhs_flat = make_real_rhs(batch_size, 1, n, 911);
    let rhs_refs: Vec<&[f64]> = (0..batch_size)
        .map(|lane| &rhs_flat[lane * n..(lane + 1) * n])
        .collect();

    let mut solver = MetalBatchedSparseLu::prepare_real(
        nominal.as_view(),
        BatchedSparseLuOptions::default_real()
            .with_precision(BatchedSparsePrecision::DoubleSingle)
            .with_max_batch_size(batch_size),
    )
    .expect("prepare per-lane berr solver");

    let mut x_out = vec![vec![0.0_f64; n]; batch_size];
    let mut berr_out = vec![-1.0_f64; batch_size];

    let report = solver
        .factor_and_solve_batch_f64_with_berr(&val_refs, &rhs_refs, &mut x_out, &mut berr_out)
        .expect("factor_and_solve_batch_f64_with_berr");

    assert_eq!(report.singular_lanes, vec![singular_lane]);
    assert_eq!(berr_out[singular_lane], f64::INFINITY);

    for (lane, &berr) in berr_out.iter().enumerate() {
        if lane == singular_lane {
            continue;
        }
        assert!(
            berr.is_finite() && berr < 1e-12,
            "lane {lane} berr {berr:e} exceeds 1e-12"
        );
    }

    // Wrong `berr_out` length is rejected cleanly.
    let mut short_berr = vec![0.0_f64; batch_size - 1];
    assert!(matches!(
        solver.factor_and_solve_batch_f64_with_berr(
            &val_refs,
            &rhs_refs,
            &mut x_out,
            &mut short_berr
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // Verify public zero-copy `PodTape*Op::as_pod_slice` wrappers.
    let div_ops = [gemmstone_sparse::TapeDivOp {
        dst_slot: 4,
        piv_slot: 1,
    }];
    let fma_ops = [gemmstone_sparse::TapeFmaOp {
        dst_slot: 5,
        l_slot: 4,
        u_slot: 2,
    }];
    let tri_ops = [gemmstone_sparse::TapeTriOp {
        dst_row: 3,
        src_row: 1,
        slot: 4,
    }];

    assert_eq!(PodTapeDivOp::as_pod_slice(&div_ops)[0].op, div_ops[0]);
    assert_eq!(PodTapeFmaOp::as_pod_slice(&fma_ops)[0].op, fma_ops[0]);
    assert_eq!(PodTapeTriOp::as_pod_slice(&tri_ops)[0].op, tri_ops[0]);
}
