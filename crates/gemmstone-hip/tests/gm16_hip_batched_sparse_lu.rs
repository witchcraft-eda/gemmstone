//! Integration tests for [`HipBatchedSparseLu`] (`GM13`/`GM16` HIP):
//! - `1,024` simultaneous 3D real MNA circuits (`Ordering::Amd` and `Ordering::MultilevelNd`),
//! - `1,024` simultaneous complex RF AC sweep circuits (`DoubleSingleComplex`, `Complex32`,
//!   `Complex64`, `Auto`),
//! - Two-stage VRAM-resident `factor_vram_*` + 3 consecutive `solve_vram_*` batches (single &
//!   multi-RHS, real & complex, zero VRAM reallocations),
//! - Singular-lane isolation and dynamic-pivoting `SparseLu` rescue among `1,024` circuits,
//! - Option validation, CSR/CSC `prepare_from_pattern`, domain/dimension error paths, and
//!   `CAULDRUN_DISABLE_HIP=1` CPU fallback.
#![cfg(feature = "sparse")]

use gemmstone_core::{
    Complex64, ConjTrans, Executor, MemBuffer, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_hip::{
    HipBatchedSparseLu, HipBatchedSparseLuOptions, HipBatchedSparsePrecision, HipContext,
    hip_disabled_by_env,
};
use gemmstone_sparse::{
    CompressedMat, CompressedView, Coo, NumericLuOptions, Ordering, SparseLu, SymbolicLu,
    SymbolicLuOptions, sparse_componentwise_backward_error,
};

/// Build a `96 x 96` 3D multi-layer analog MNA conductance/transconductance sparse circuit
/// (`8` upstream BTF bias singletons + `4 x 4 x 5` active 3D core + `8` downstream output
/// singletons).
fn build_real_mna_circuit(lane: usize, singular: bool) -> CompressedMat<f64, u32> {
    let nx = 4usize;
    let ny = 4usize;
    let nz = 5usize;
    let bias_n = 8usize;
    let core_n = nx * ny * nz;
    let out_n = 8usize;
    let n = bias_n + core_n + out_n;

    let p = -0.18 + 0.36 * (((lane * 37 + 13) % 1024) as f64 / 1024.0);
    let q = ((lane as f64) * 0.073).sin() * 0.12;
    let dead_node = bias_n + 23;

    let mut coo = Coo::<f64, u32>::new(n, n);

    for b in 0..bias_n {
        let diag = 3.2 + 0.25 * (b as f64) + 0.4 * p;
        coo.push(b, b, diag);
        let target = bias_n + b * 9;
        coo.push(b, target, -0.35 + 0.05 * q);
    }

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

                    if singular && (u == dead_node || v == dead_node) {
                        coo.push(u, v, 0.0);
                        coo.push(v, u, 0.0);
                    } else {
                        coo.push(u, v, -(g + gm));
                        coo.push(v, u, -g);
                    }
                }

                if y + 1 < ny {
                    let v = bias_n + (z * ny + (y + 1)) * nx + x;
                    let g = 0.90 + 0.12 * (((x * 2 + y + z + lane) % 5) as f64 / 5.0) - 0.08 * q;
                    let gm = 0.16 * (1.0 + 0.25 * p);
                    diag += g;

                    if singular && (u == dead_node || v == dead_node) {
                        coo.push(u, v, 0.0);
                        coo.push(v, u, 0.0);
                    } else {
                        coo.push(u, v, -g);
                        coo.push(v, u, -(g - gm));
                    }
                }

                if z + 1 < nz {
                    let v = bias_n + ((z + 1) * ny + y) * nx + x;
                    let g = 0.78 + 0.10 * (((x + y * 3 + z + lane) % 6) as f64 / 6.0) + 0.07 * q;
                    let gm = 0.12 * (1.0 - 0.2 * p);
                    diag += g;

                    if singular && (u == dead_node || v == dead_node) {
                        coo.push(u, v, 0.0);
                        coo.push(v, u, 0.0);
                    } else {
                        coo.push(u, v, -(g + gm));
                        coo.push(v, u, -g);
                    }
                }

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

    for o in 0..out_n {
        let row = bias_n + core_n + o;
        let src = bias_n + core_n - out_n + o;
        let diag = 2.8 + 0.18 * (o as f64) - 0.2 * p;
        coo.push(row, src, -0.42 + 0.04 * q);
        coo.push(row, row, diag);
    }

    coo.compile_csc().expect("compile real MNA CSC").0
}

/// Build a `64 x 64` complex RF/AC admittance matrix `Y(j * omega)` with series RL branches,
/// shunt capacitors, and phase-shifted VCCS transconductance `g_m * exp(-j * omega * tau)`.
fn build_complex_rf_circuit(lane: usize, singular: bool) -> CompressedMat<Complex64, u32> {
    let rows = 8usize;
    let cols = 8usize;
    let n = rows * cols;

    let omega = 0.4 + 0.008 * (lane as f64);
    let pert = -0.1 + 0.2 * (((lane * 29 + 7) % 1024) as f64 / 1024.0);
    let dead_node = 13usize;

    let mut coo = Coo::<Complex64, u32>::new(n, n);

    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            let mut diag = Complex64::new(
                1.5 + 0.05 * (u as f64) + 0.2 * pert,
                omega * (0.28 + 0.03 * ((u % 6) as f64)),
            );

            if c + 1 < cols {
                let v = r * cols + (c + 1);
                let z_rl = Complex64::new(
                    0.75 + 0.04 * ((r + c) as f64) + 0.1 * pert,
                    omega * (0.22 + 0.02 * ((u % 4) as f64)),
                );
                let y_rl = Complex64::ONE / z_rl;
                let tau = 0.06 + 0.005 * ((u % 3) as f64);
                let phase = -omega * tau;
                let gm = Complex64::new(0.24 * phase.cos(), 0.24 * phase.sin());
                diag += y_rl;

                if singular && (u == dead_node || v == dead_node) {
                    coo.push(u, v, Complex64::ZERO);
                    coo.push(v, u, Complex64::ZERO);
                } else {
                    coo.push(u, v, -(y_rl + gm));
                    coo.push(v, u, -y_rl);
                }
            }

            if r + 1 < rows {
                let v = (r + 1) * cols + c;
                let y_rc =
                    Complex64::new(0.65 + 0.08 * pert, omega * (0.16 + 0.02 * ((r + c) as f64)));
                diag += y_rc;

                if singular && (u == dead_node || v == dead_node) {
                    coo.push(u, v, Complex64::ZERO);
                    coo.push(v, u, Complex64::ZERO);
                } else {
                    coo.push(u, v, -y_rc);
                    coo.push(v, u, -y_rc);
                }
            }

            if r == 0 && c + 2 < cols {
                let far = (rows - 1) * cols + (c + 2);
                let y_fb = Complex64::new(0.08, omega * 0.05);
                diag += y_fb;

                if singular && (u == dead_node || far == dead_node) {
                    coo.push(u, far, Complex64::ZERO);
                    coo.push(far, u, Complex64::ZERO);
                } else {
                    coo.push(u, far, -y_fb);
                    coo.push(far, u, y_fb * Complex64::new(0.4, -0.2));
                }
            }

            if singular && u == dead_node {
                coo.push(u, u, Complex64::ZERO);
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

fn make_complex_rhs(batch_size: usize, nrhs: usize, n: usize, seed: usize) -> Vec<Complex64> {
    let mut rhs = vec![Complex64::ZERO; batch_size * nrhs * n];

    for lane in 0..batch_size {
        for col in 0..nrhs {
            for r in 0..n {
                let idx = (lane * nrhs + col) * n + r;
                let a = ((lane * 11 + col * 23 + r * 7 + seed * 41) as f64) * 0.13;
                rhs[idx] = Complex64::new(a.cos() + 0.4, 0.75 * a.sin() - 0.25);
            }
        }
    }

    rhs
}

#[test]
fn gm16_hip_real_mna_1024_parity_amd_and_multilevel_nd() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let batch_size = 1024usize;
    let nominal = build_real_mna_circuit(0, false);
    let n = nominal.nrows();
    let nnz = nominal.nnz();

    let mut values_batch = Vec::with_capacity(batch_size * nnz);

    for lane in 0..batch_size {
        let mat = build_real_mna_circuit(lane, false);
        assert_eq!(mat.nnz(), nnz);
        values_batch.extend_from_slice(mat.values());
    }

    let rhs_batch = make_real_rhs(batch_size, 1, n, 1);

    // CPU SparseLu reference across all 1,024 circuits.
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

    for (ordering, precision) in [
        (Ordering::Amd, HipBatchedSparsePrecision::Auto),
        (
            Ordering::MultilevelNd,
            HipBatchedSparsePrecision::DoubleSingle,
        ),
        (Ordering::Amd, HipBatchedSparsePrecision::Fp32),
        (Ordering::MultilevelNd, HipBatchedSparsePrecision::Fp64),
    ] {
        let opts = HipBatchedSparseLuOptions::default_real()
            .with_ordering(ordering)
            .with_use_btf(true)
            .with_precision(precision)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(256)
            .with_max_batch_size(batch_size)
            .with_use_hip_graph(true);

        let mut solver = HipBatchedSparseLu::prepare_from_sample_f64(nominal.as_view(), opts)
            .expect("prepare_from_sample_f64");
        assert_eq!(solver.dim(), n);
        assert_eq!(solver.nnz_pattern(), nnz);
        assert!(solver.num_slots() >= nnz);
        assert!(solver.num_btf_blocks() >= 2);
        assert_eq!(solver.is_gpu_active(), hip_active);
        assert_eq!(solver.vram_realloc_count(), 0);
        assert_eq!(solver.vram_batch_size(), 0);
        assert_eq!(solver.tape().nrows(), n);

        let mut x_out = vec![0.0_f64; batch_size * n];
        let rep = solver
            .solve_batch_f64(
                &values_batch,
                &rhs_batch,
                &mut x_out,
                batch_size,
                1,
                Executor::Seq,
            )
            .expect("solve_batch_f64");

        assert_eq!(rep.batch_size, batch_size);
        assert_eq!(rep.nrhs, 1);
        assert_eq!(rep.chunks, 4);
        assert_eq!(rep.singular_lanes, 0);
        assert_eq!(rep.gpu_lanes + rep.cpu_fallback_lanes, batch_size);
        assert_eq!(rep.vram_reallocs, 0);
        assert_eq!(solver.vram_realloc_count(), 0);
        assert_eq!(rep.used_gpu, hip_active);
        assert!(
            rep.max_berr < 1e-12,
            "ordering={ordering:?} precision={precision:?} max_berr={:e}",
            rep.max_berr
        );

        if !hip_active {
            assert_eq!(rep.gpu_lanes, 0);
            assert_eq!(rep.cpu_fallback_lanes, batch_size);
            assert_eq!(rep.used_precision, HipBatchedSparsePrecision::Fp64);
        }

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
            assert!(
                diff_inf / ref_inf < 1e-10,
                "ordering={ordering:?} precision={precision:?} lane={lane} rel={:e}",
                diff_inf / ref_inf
            );
        }
    }

    // Also exercise the per-circuit slice API (`solve_batch_slices_f64`).
    let mut slice_solver = HipBatchedSparseLu::prepare_from_sample_f64(
        nominal.as_view(),
        HipBatchedSparseLuOptions::default_real()
            .with_ordering(Ordering::MultilevelNd)
            .with_chunk_size(256)
            .with_max_batch_size(batch_size),
    )
    .expect("prepare slice solver");

    let vals_slices: Vec<&[f64]> = (0..batch_size)
        .map(|l| &values_batch[l * nnz..(l + 1) * nnz])
        .collect();
    let rhs_slices: Vec<&[f64]> = (0..batch_size)
        .map(|l| &rhs_batch[l * n..(l + 1) * n])
        .collect();
    let mut x_vecs: Vec<Vec<f64>> = (0..batch_size).map(|_| Vec::new()).collect();

    let slice_rep = slice_solver
        .solve_batch_slices_f64(&vals_slices, &rhs_slices, &mut x_vecs, 1, Executor::Seq)
        .expect("solve_batch_slices_f64");

    assert_eq!(slice_rep.singular_lanes, 0);
    assert_eq!(
        slice_rep.gpu_lanes + slice_rep.cpu_fallback_lanes,
        batch_size
    );
    assert!(slice_rep.max_berr < 1e-12);
    assert_eq!(slice_solver.vram_realloc_count(), 0);

    for (lane, x_vec) in x_vecs.iter().enumerate() {
        let x_ref = &cpu_solutions[lane * n..(lane + 1) * n];
        let diff = x_vec
            .iter()
            .zip(x_ref.iter())
            .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(diff < 1e-10, "slice API lane={lane} diff={diff:e}");
    }
}

#[test]
fn gm16_hip_complex_rf_ac_sweep_1024() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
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

    // Spot-check CPU SparseLu reference on every 16th lane.
    let sym = SymbolicLu::with_options(
        nominal.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
    )
    .expect("complex symbolic");
    let mut cpu_scratch = MemBuffer::new(StackReq::EMPTY);
    let mut spot_refs: Vec<(usize, Vec<Complex64>)> = Vec::new();

    for lane in (0..batch_size).step_by(16) {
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
        let mut x = rhs_batch[lane * n..(lane + 1) * n].to_vec();
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut x),
            ConjTrans::NoTrans,
            Executor::Seq,
            &mut cpu_scratch,
        )
        .expect("CPU complex solve");
        spot_refs.push((lane, x));
    }

    for precision in [
        HipBatchedSparsePrecision::Auto,
        HipBatchedSparsePrecision::DoubleSingleComplex,
        HipBatchedSparsePrecision::Complex32,
        HipBatchedSparsePrecision::Complex64,
    ] {
        let opts = HipBatchedSparseLuOptions::default_complex()
            .with_ordering(Ordering::Amd)
            .with_precision(precision)
            .with_polish_fp64(true)
            .with_target_berr(1e-12)
            .with_chunk_size(256)
            .with_max_batch_size(batch_size);

        let mut solver = HipBatchedSparseLu::prepare_from_sample_complex64(nominal.as_view(), opts)
            .expect("prepare_from_sample_complex64");
        assert_eq!(solver.is_gpu_active(), hip_active);

        let mut x_out = vec![Complex64::ZERO; batch_size * n];
        let rep = solver
            .solve_batch_complex64(
                &values_batch,
                &rhs_batch,
                &mut x_out,
                batch_size,
                1,
                Executor::Seq,
            )
            .expect("solve_batch_complex64");

        assert_eq!(rep.batch_size, batch_size);
        assert_eq!(rep.nrhs, 1);
        assert_eq!(rep.chunks, 4);
        assert_eq!(rep.singular_lanes, 0);
        assert_eq!(rep.gpu_lanes + rep.cpu_fallback_lanes, batch_size);
        assert_eq!(rep.vram_reallocs, 0);
        assert_eq!(solver.vram_realloc_count(), 0);
        assert_eq!(rep.used_gpu, hip_active);
        assert!(
            rep.max_berr < 1e-12,
            "complex precision={precision:?} max_berr={:e}",
            rep.max_berr
        );

        for lane in 0..batch_size {
            let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
            let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
            let b_lane = &rhs_batch[lane * n..(lane + 1) * n];
            let x_lane = &x_out[lane * n..(lane + 1) * n];
            let cberr = sparse_componentwise_backward_error(
                view,
                VectorView::from_slice(b_lane),
                VectorView::from_slice(x_lane),
            )
            .expect("complex cberr");
            assert!(
                cberr < 1e-12,
                "complex precision={precision:?} lane={lane} cberr={cberr:e}"
            );
        }

        for &(lane, ref x_ref) in &spot_refs {
            let x_lane = &x_out[lane * n..(lane + 1) * n];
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
                "complex precision={precision:?} lane={lane} rel={:e}",
                diff_inf / ref_inf
            );
        }
    }

    // Exercise per-circuit complex slice API (`solve_batch_slices_complex64`).
    let mut slice_solver = HipBatchedSparseLu::prepare_from_sample_complex64(
        nominal.as_view(),
        HipBatchedSparseLuOptions::default_complex()
            .with_chunk_size(32)
            .with_max_batch_size(64),
    )
    .expect("prepare complex slice solver");
    let vals_slices: Vec<&[Complex64]> = (0..64)
        .map(|l| &values_batch[l * nnz..(l + 1) * nnz])
        .collect();
    let rhs_slices: Vec<&[Complex64]> = (0..64).map(|l| &rhs_batch[l * n..(l + 1) * n]).collect();
    let mut x_vecs: Vec<Vec<Complex64>> = (0..64).map(|_| Vec::new()).collect();

    let slice_rep = slice_solver
        .solve_batch_slices_complex64(&vals_slices, &rhs_slices, &mut x_vecs, 1, Executor::Seq)
        .expect("solve_batch_slices_complex64");
    assert_eq!(slice_rep.singular_lanes, 0);
    assert_eq!(slice_rep.gpu_lanes + slice_rep.cpu_fallback_lanes, 64);
    assert!(slice_rep.max_berr < 1e-12);
}

#[test]
fn gm16_hip_vram_resident_factor_once_solve_three_rhs_batches() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();

    // 1. Real factor-once + 3 consecutive RHS batches (nrhs = 1, 2, 3).
    let batch_size = 512usize;
    let nominal = build_real_mna_circuit(0, false);
    let n = nominal.nrows();
    let nnz = nominal.nnz();
    let mut values_batch = Vec::with_capacity(batch_size * nnz);

    for lane in 0..batch_size {
        values_batch.extend_from_slice(build_real_mna_circuit(lane, false).values());
    }

    let opts = HipBatchedSparseLuOptions::default_real()
        .with_ordering(Ordering::MultilevelNd)
        .with_precision(HipBatchedSparsePrecision::Auto)
        .with_chunk_size(128)
        .with_max_batch_size(batch_size)
        .with_max_nrhs(3);

    let mut solver = HipBatchedSparseLu::prepare_from_sample_f64(nominal.as_view(), opts)
        .expect("prepare VRAM real");

    let fac_rep = solver
        .factor_vram_f64(&values_batch, batch_size, Executor::Seq)
        .expect("factor_vram_f64");
    assert_eq!(fac_rep.batch_size, batch_size);
    assert_eq!(fac_rep.nrhs, 0);
    assert_eq!(fac_rep.singular_lanes, 0);
    assert_eq!(fac_rep.gpu_lanes + fac_rep.cpu_fallback_lanes, batch_size);
    assert_eq!(fac_rep.vram_reallocs, 0);
    assert_eq!(fac_rep.used_gpu, hip_active);
    assert_eq!(solver.vram_batch_size(), batch_size);
    assert_eq!(solver.vram_realloc_count(), 0);

    for (sweep_idx, nrhs) in [(1usize, 1usize), (2usize, 2usize), (3usize, 3usize)] {
        let rhs_batch = make_real_rhs(batch_size, nrhs, n, 100 + sweep_idx);
        let mut x_out = vec![0.0_f64; batch_size * nrhs * n];

        let solve_rep = solver
            .solve_vram_f64(&rhs_batch, &mut x_out, nrhs, Executor::Seq)
            .expect("solve_vram_f64");
        assert_eq!(solve_rep.batch_size, batch_size);
        assert_eq!(solve_rep.nrhs, nrhs);
        assert_eq!(solve_rep.singular_lanes, 0);
        assert_eq!(
            solve_rep.gpu_lanes + solve_rep.cpu_fallback_lanes,
            batch_size
        );
        assert_eq!(solve_rep.vram_reallocs, 0);
        assert_eq!(solver.vram_realloc_count(), 0);
        assert_eq!(solve_rep.used_gpu, hip_active);
        assert!(
            solve_rep.max_berr < 1e-12,
            "real VRAM sweep {sweep_idx} nrhs={nrhs} max_berr={:e}",
            solve_rep.max_berr
        );

        let nr = nrhs * n;

        for lane in 0..batch_size {
            let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
            let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");

            for col in 0..nrhs {
                let b_col = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                let x_col = &x_out[lane * nr + col * n..lane * nr + (col + 1) * n];
                let cberr = sparse_componentwise_backward_error(
                    view,
                    VectorView::from_slice(b_col),
                    VectorView::from_slice(x_col),
                )
                .expect("real vram cberr");
                assert!(
                    cberr < 1e-12,
                    "real VRAM sweep {sweep_idx} lane={lane} col={col} cberr={cberr:e}"
                );
            }
        }
    }

    // 2. Complex factor-once + 3 consecutive RHS batches (nrhs = 1, 2, 3).
    let c_batch = 256usize;
    let c_nom = build_complex_rf_circuit(0, false);
    let cn = c_nom.nrows();
    let cnnz = c_nom.nnz();
    let mut c_vals = Vec::with_capacity(c_batch * cnnz);

    for lane in 0..c_batch {
        c_vals.extend_from_slice(build_complex_rf_circuit(lane, false).values());
    }

    let mut c_solver = HipBatchedSparseLu::prepare_from_sample_complex64(
        c_nom.as_view(),
        HipBatchedSparseLuOptions::default_complex()
            .with_chunk_size(64)
            .with_max_batch_size(c_batch)
            .with_max_nrhs(3),
    )
    .expect("prepare complex VRAM");

    let c_fac = c_solver
        .factor_vram_complex64(&c_vals, c_batch, Executor::Seq)
        .expect("factor_vram_complex64");
    assert_eq!(c_fac.singular_lanes, 0);
    assert_eq!(c_fac.gpu_lanes + c_fac.cpu_fallback_lanes, c_batch);
    assert_eq!(c_fac.vram_reallocs, 0);
    assert_eq!(c_solver.vram_batch_size(), c_batch);
    assert_eq!(c_solver.vram_realloc_count(), 0);

    for (sweep_idx, nrhs) in [(1usize, 1usize), (2usize, 2usize), (3usize, 3usize)] {
        let rhs = make_complex_rhs(c_batch, nrhs, cn, 200 + sweep_idx);
        let mut x = vec![Complex64::ZERO; c_batch * nrhs * cn];
        let rep = c_solver
            .solve_vram_complex64(&rhs, &mut x, nrhs, Executor::Seq)
            .expect("solve_vram_complex64");

        assert_eq!(rep.batch_size, c_batch);
        assert_eq!(rep.nrhs, nrhs);
        assert_eq!(rep.singular_lanes, 0);
        assert_eq!(rep.gpu_lanes + rep.cpu_fallback_lanes, c_batch);
        assert_eq!(rep.vram_reallocs, 0);
        assert_eq!(c_solver.vram_realloc_count(), 0);
        assert_eq!(rep.used_gpu, hip_active);
        assert!(
            rep.max_berr < 1e-12,
            "complex VRAM sweep {sweep_idx} nrhs={nrhs} max_berr={:e}",
            rep.max_berr
        );

        let nr = nrhs * cn;

        for lane in 0..c_batch {
            let vals = &c_vals[lane * cnnz..(lane + 1) * cnnz];
            let view = CompressedView::from_parts(c_nom.pattern(), vals).expect("view");

            for col in 0..nrhs {
                let b_col = &rhs[lane * nr + col * cn..lane * nr + (col + 1) * cn];
                let x_col = &x[lane * nr + col * cn..lane * nr + (col + 1) * cn];
                let cberr = sparse_componentwise_backward_error(
                    view,
                    VectorView::from_slice(b_col),
                    VectorView::from_slice(x_col),
                )
                .expect("complex vram cberr");
                assert!(
                    cberr < 1e-12,
                    "complex VRAM sweep {sweep_idx} lane={lane} col={col} cberr={cberr:e}"
                );
            }
        }
    }
}

#[test]
fn gm16_hip_singular_lane_isolation_among_1024_circuits() {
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

    let opts = HipBatchedSparseLuOptions::default_real()
        .with_ordering(Ordering::Amd)
        .with_precision(HipBatchedSparsePrecision::DoubleSingle)
        .with_chunk_size(256)
        .with_max_batch_size(batch_size);

    let mut solver = HipBatchedSparseLu::prepare_from_sample_f64(nominal.as_view(), opts)
        .expect("prepare singular test");
    let mut x_out = vec![1.0_f64; batch_size * n];

    let rep = solver
        .solve_batch_f64(
            &values_batch,
            &rhs_batch,
            &mut x_out,
            batch_size,
            1,
            Executor::Seq,
        )
        .expect("solve_batch_f64 with singular lanes");

    assert_eq!(rep.singular_lanes, expected_singular.len());
    assert_eq!(solver.last_singular_lanes(), expected_singular.as_slice());
    assert_eq!(
        rep.gpu_lanes + rep.cpu_fallback_lanes,
        batch_size - expected_singular.len()
    );
    assert!(rep.max_berr < 1e-12);

    for lane in 0..batch_size {
        let x_lane = &x_out[lane * n..(lane + 1) * n];

        if expected_singular.contains(&lane) {
            assert!(
                x_lane.iter().all(|&v| v == 0.0),
                "singular lane {lane} must be zeroed"
            );
            continue;
        }

        let vals = &values_batch[lane * nnz..(lane + 1) * nnz];
        let view = CompressedView::from_parts(nominal.pattern(), vals).expect("view");
        let b_lane = &rhs_batch[lane * n..(lane + 1) * n];
        let cberr = sparse_componentwise_backward_error(
            view,
            VectorView::from_slice(b_lane),
            VectorView::from_slice(x_lane),
        )
        .expect("sibling lane cberr");
        assert!(cberr < 1e-12, "valid sibling lane {lane} cberr={cberr:e}");
    }

    // Verify singular isolation across VRAM-resident factor + solve too.
    let vram_fac = solver
        .factor_vram_f64(&values_batch, batch_size, Executor::Seq)
        .expect("factor_vram singular");
    assert_eq!(vram_fac.singular_lanes, expected_singular.len());
    assert_eq!(solver.last_singular_lanes(), expected_singular.as_slice());
    assert_eq!(
        vram_fac.gpu_lanes + vram_fac.cpu_fallback_lanes,
        batch_size - expected_singular.len()
    );

    let mut x_vram = vec![1.0_f64; batch_size * n];
    let vram_solve = solver
        .solve_vram_f64(&rhs_batch, &mut x_vram, 1, Executor::Seq)
        .expect("solve_vram singular");
    assert_eq!(vram_solve.singular_lanes, expected_singular.len());
    assert_eq!(solver.last_singular_lanes(), expected_singular.as_slice());
    assert!(vram_solve.max_berr < 1e-12);

    // Complex singular isolation among 1,024 circuits.
    let c_nom = build_complex_rf_circuit(1, false);
    let cn = c_nom.nrows();
    let cnnz = c_nom.nnz();
    let mut c_vals = Vec::with_capacity(batch_size * cnnz);

    for lane in 0..batch_size {
        let is_sing = expected_singular.contains(&lane);
        c_vals.extend_from_slice(build_complex_rf_circuit(lane, is_sing).values());
    }

    let c_rhs = make_complex_rhs(batch_size, 1, cn, 88);
    let mut c_out = vec![Complex64::ONE; batch_size * cn];

    let mut c_solver = HipBatchedSparseLu::prepare_from_sample_complex64(
        c_nom.as_view(),
        HipBatchedSparseLuOptions::default_complex()
            .with_chunk_size(256)
            .with_max_batch_size(batch_size),
    )
    .expect("prepare complex singular");

    let c_rep = c_solver
        .solve_batch_complex64(&c_vals, &c_rhs, &mut c_out, batch_size, 1, Executor::Seq)
        .expect("complex singular solve");
    assert_eq!(c_rep.singular_lanes, expected_singular.len());
    assert_eq!(c_solver.last_singular_lanes(), expected_singular.as_slice());
    assert_eq!(
        c_rep.gpu_lanes + c_rep.cpu_fallback_lanes,
        batch_size - expected_singular.len()
    );
    assert!(c_rep.max_berr < 1e-12);

    // Verify pivot-shifted non-singular matrix rescue via dynamic-pivoting SparseLu.
    let mut coo_nom = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo_nom.push(i, i, 4.0);
        coo_nom.push(i, (i + 1) % 4, 1.0);
    }
    let nom4 = coo_nom.compile_csc().expect("nom4").0;
    let mut shifted_vals = nom4.values().to_vec();
    // Zero out diagonal (0, 0) while keeping (0, 1) and (3, 0) nonzero -> non-singular with pivot swap!
    let col0_start = nom4.pattern().ptrs()[0] as usize;
    let col0_end = nom4.pattern().ptrs()[1] as usize;

    for (&row, val) in nom4.pattern().indices()[col0_start..col0_end]
        .iter()
        .zip(&mut shifted_vals[col0_start..col0_end])
    {
        if row == 0 {
            *val = 0.0;
        }
    }

    let mut rescue_solver = HipBatchedSparseLu::prepare_from_sample_f64(
        nom4.as_view(),
        HipBatchedSparseLuOptions::default_real().with_use_btf(false),
    )
    .expect("prepare rescue");
    let b4 = vec![1.0, 2.0, 3.0, 4.0];
    let mut x4 = vec![0.0; 4];
    let rescue_rep = rescue_solver
        .solve_batch_f64(&shifted_vals, &b4, &mut x4, 1, 1, Executor::Seq)
        .expect("rescue solve");
    assert_eq!(rescue_rep.singular_lanes, 0);
    assert_eq!(rescue_rep.cpu_fallback_lanes, 1);
    assert!(rescue_rep.max_berr < 1e-12);
}

#[test]
fn gm16_hip_options_validation_csr_pattern_and_error_paths() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let nominal_csc = build_real_mna_circuit(0, false);
    let nominal_csr = nominal_csc.to_csr().expect("to_csr");
    let n = nominal_csr.nrows();
    let nnz = nominal_csr.nnz();

    // 1. Option validation errors.
    assert!(matches!(
        HipBatchedSparseLuOptions::default()
            .with_chunk_size(0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "chunk_size",
            ..
        })
    ));
    assert!(matches!(
        HipBatchedSparseLuOptions::default()
            .with_max_batch_size(0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "max_batch_size",
            ..
        })
    ));
    assert!(matches!(
        HipBatchedSparseLuOptions::default()
            .with_max_nrhs(0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "max_nrhs",
            ..
        })
    ));
    assert!(matches!(
        HipBatchedSparseLuOptions::default()
            .with_min_pivot_abs(-1.0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "min_pivot_abs",
            ..
        })
    ));
    assert!(matches!(
        HipBatchedSparseLuOptions::default()
            .with_min_pivot_abs(f64::NAN)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "min_pivot_abs",
            ..
        })
    ));
    assert!(matches!(
        HipBatchedSparseLuOptions::default()
            .with_target_berr(0.0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "target_berr",
            ..
        })
    ));

    // 2. CSR and CSC `prepare_from_pattern` with Auto precision solves BOTH real & complex!
    let batch_size = 64usize;
    let mut csr_vals = Vec::with_capacity(batch_size * nnz);
    let mut csr_cvals = Vec::with_capacity(batch_size * nnz);

    for lane in 0..batch_size {
        let m_csr = build_real_mna_circuit(lane, false)
            .to_csr()
            .expect("to_csr");
        csr_vals.extend_from_slice(m_csr.values());
        csr_cvals.extend(
            m_csr
                .values()
                .iter()
                .map(|&v| Complex64::new(v, 0.05 * v.abs() + 0.01)),
        );
    }

    let rhs_r = make_real_rhs(batch_size, 1, n, 19);
    let rhs_c = make_complex_rhs(batch_size, 1, n, 29);

    for (ordering, use_btf) in [
        (Ordering::Colamd, true),
        (Ordering::Rcm, true),
        (Ordering::NestedDissection, true),
        (Ordering::Markowitz, true),
        (Ordering::Natural, false),
    ] {
        let mut solver = HipBatchedSparseLu::prepare_from_pattern(
            nominal_csr.pattern().clone(),
            HipBatchedSparseLuOptions::default()
                .with_ordering(ordering)
                .with_use_btf(use_btf)
                .with_chunk_size(32)
                .with_max_batch_size(batch_size),
        )
        .expect("prepare_from_pattern CSR");

        let mut xr = vec![0.0_f64; batch_size * n];
        let rep_r = solver
            .solve_batch_f64(&csr_vals, &rhs_r, &mut xr, batch_size, 1, Executor::Seq)
            .expect("CSR pattern real solve");
        assert_eq!(rep_r.singular_lanes, 0);
        assert!(rep_r.max_berr < 1e-12);
        assert_eq!(rep_r.used_gpu, hip_active);
        assert_eq!(solver.vram_realloc_count(), 0);

        let mut xc = vec![Complex64::ZERO; batch_size * n];
        let rep_c = solver
            .solve_batch_complex64(&csr_cvals, &rhs_c, &mut xc, batch_size, 1, Executor::Seq)
            .expect("CSR pattern complex solve");
        assert_eq!(rep_c.singular_lanes, 0);
        assert!(rep_c.max_berr < 1e-12);
        assert_eq!(rep_c.used_gpu, hip_active);
        assert_eq!(solver.vram_realloc_count(), 0);
    }

    // CSC `prepare_from_pattern` check.
    let mut csc_pat_solver = HipBatchedSparseLu::prepare_from_pattern(
        nominal_csc.pattern().clone(),
        HipBatchedSparseLuOptions::default_real()
            .with_precision(HipBatchedSparsePrecision::DoubleSingle)
            .with_max_batch_size(4),
    )
    .expect("prepare_from_pattern CSC");
    let mut x1 = vec![0.0_f64; n];
    let rep_csc = csc_pat_solver
        .solve_batch_f64(
            nominal_csc.values(),
            &rhs_r[..n],
            &mut x1,
            1,
            1,
            Executor::Seq,
        )
        .expect("CSC pattern solve");
    assert_eq!(rep_csc.singular_lanes, 0);
    assert!(rep_csc.max_berr < 1e-12);

    // 3. Error paths: solve_vram before factor_vram, dimension mismatch, domain mismatch.
    let mut solver = HipBatchedSparseLu::prepare_from_sample_f64(
        nominal_csc.as_view(),
        HipBatchedSparseLuOptions::default_real(),
    )
    .expect("prepare");
    let mut dummy_x = vec![0.0_f64; n];

    assert!(matches!(
        solver.solve_vram_f64(&rhs_r[..n], &mut dummy_x, 1, Executor::Seq),
        Err(SolveError::InvalidFactorization)
    ));

    // Dimension mismatches on values, rhs, and x.
    assert!(matches!(
        solver.solve_batch_f64(
            &nominal_csc.values()[..nnz - 1],
            &rhs_r[..n],
            &mut dummy_x,
            1,
            1,
            Executor::Seq
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        solver.solve_batch_f64(
            nominal_csc.values(),
            &rhs_r[..n - 1],
            &mut dummy_x,
            1,
            1,
            Executor::Seq
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        solver.solve_batch_f64(
            nominal_csc.values(),
            &rhs_r[..n],
            &mut dummy_x[..n - 1],
            1,
            1,
            Executor::Seq
        ),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // Domain mismatch: calling complex solve on real-prepared engine.
    let mut dummy_cx = vec![Complex64::ZERO; n];
    assert!(matches!(
        solver.solve_batch_complex64(
            &vec![Complex64::ZERO; nnz],
            &vec![Complex64::ZERO; n],
            &mut dummy_cx,
            1,
            1,
            Executor::Seq
        ),
        Err(SolveError::InvalidOption {
            name: "precision",
            ..
        })
    ));

    // 4. Verify transparent CPU fallback when HIP is disabled via `CAULDRUN_DISABLE_HIP=1`.
    if hip_disabled_by_env() {
        assert!(!solver.is_gpu_active());
        let rep = solver
            .solve_batch_f64(
                nominal_csc.values(),
                &rhs_r[..n],
                &mut dummy_x,
                1,
                1,
                Executor::Seq,
            )
            .expect("CPU fallback solve");
        assert!(!rep.used_gpu);
        assert_eq!(rep.gpu_lanes, 0);
        assert_eq!(rep.cpu_fallback_lanes, 1);
        assert_eq!(rep.used_precision, HipBatchedSparsePrecision::Fp64);
        assert_eq!(rep.graph_replays, 0);
        assert_eq!(rep.vram_reallocs, 0);
        assert!(rep.max_berr < 1e-12);
    }
}
