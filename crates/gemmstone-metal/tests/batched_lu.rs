//! Integration tests for `MetalContext::upload_shared` and GPU-accelerated
//! batched taped LU factorization and solve (`BatchedTapedLu`) in real (`Fp32`, `DoubleSingle`),
//! real multi-RHS, and complex (`Complex32`, `DoubleSingleComplex`) single- and multi-RHS modes
//! against CPU `f64` / `Complex<f64>` references.

#![cfg(feature = "sparse")]
use cauldrun_metal::{MetalContext, SharedMetalArena, ds_to_f64, f64_to_ds};
use gemmstone_core::{Accum, Complex, ConjTrans, VectorView, VectorViewMut};
use gemmstone_metal::{
    BatchedTapedComplexPrecision, BatchedTapedLu, BatchedTapedPrecision, DsComplex2,
};
use gemmstone_sparse::{BatchRefactorTape, CompressedMat, Coo, DEFAULT_TAPE_MIN_PIVOT, spmv};

fn build_batch_matrix(n: usize, pert: f64, singular: bool) -> CompressedMat<f64, u32> {
    let mut coo = Coo::<f64, u32>::new(n, n);
    for i in 0..n {
        let diag = if singular && i == 2 {
            0.0
        } else {
            4.5 + 0.1 * (i as f64) + pert * (1.0 + 0.2 * (i as f64))
        };
        coo.push(i, i, diag);
        if i + 1 < n {
            coo.push(
                i,
                i + 1,
                if singular && i == 2 {
                    0.0
                } else {
                    -1.1 + 0.04 * pert
                },
            );
            coo.push(
                i + 1,
                i,
                if singular && i + 1 == 2 {
                    0.0
                } else {
                    -0.8 - 0.02 * pert
                },
            );
        }
    }
    if n >= 6 {
        coo.push(0, n - 1, 0.35);
        coo.push(n - 1, 0, -0.45);
        coo.push(1, n - 2, -0.25 + 0.03 * pert);
    }
    coo.compile_csc().unwrap().0
}

fn rel_residual(mat: &CompressedMat<f64, u32>, rhs: &[f64], x: &[f64]) -> f64 {
    let mut ax = vec![0.0_f64; rhs.len()];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let r_inf = rhs
        .iter()
        .zip(&ax)
        .map(|(b, y)| (b - y).abs())
        .fold(0.0_f64, f64::max);
    let b_inf = rhs.iter().map(|b| b.abs()).fold(0.0_f64, f64::max).max(1.0);
    r_inf / b_inf
}

#[test]
fn metal_context_upload_shared_roundtrips_nonempty_and_empty_slices() {
    let Some(ctx) = MetalContext::global() else {
        return;
    };
    let data = [11u32, 22, 33, 44, 55];
    let buf = ctx.upload_shared(&data).expect("upload_shared non-empty");
    assert_eq!(buf.as_slice::<u32>(data.len()), &data);

    let empty = ctx.upload_shared::<u32>(&[]).expect("upload_shared empty");
    assert!(empty.byte_len() >= cauldrun_metal::METAL_PAGE_ALIGN);
    assert_eq!(empty.as_slice::<u32>(1), &[0u32]);
}

#[test]
fn batched_taped_lu_fp32_and_double_single_match_cpu_and_flag_singular_lanes() {
    let n = 16usize;
    let batch_size = 64usize;
    let stride = 64usize;
    let nominal = build_batch_matrix(n, 0.0, false);
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view()).unwrap();
    let pattern_slots = tape.map_pattern_slots(nominal.pattern()).unwrap();
    let gpu_lu = BatchedTapedLu::new(tape.clone());

    let mut mats = Vec::with_capacity(batch_size);
    let mut rhs_orig = vec![0.0_f64; n * stride];
    for lane in 0..batch_size {
        let singular = lane == 5 || lane == 41;
        let pert = -0.25 + 0.01 * (lane as f64);
        mats.push(build_batch_matrix(n, pert, singular));
        for r in 0..n {
            rhs_orig[r * stride + lane] = ((r * 11 + lane * 5) as f64 * 0.13).cos() + 0.5;
        }
    }
    let val_refs: Vec<&[f64]> = mats.iter().map(|m| m.values()).collect();

    // CPU FP64 reference.
    let mut slots_cpu = vec![0.0_f64; tape.num_slots() * stride];
    tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots_cpu, stride)
        .unwrap();
    let mut rhs_cpu = vec![0.0_f64; n * stride];
    tape.permute_rhs_soa(&rhs_orig, &mut rhs_cpu, batch_size, stride)
        .unwrap();
    let mut ok_cpu = vec![false; batch_size];
    let stable_cpu = tape
        .factor_and_solve_pivoted_soa(
            &mut slots_cpu,
            &mut rhs_cpu,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_cpu,
        )
        .unwrap();
    assert_eq!(stable_cpu, batch_size - 2);

    let mut sol_cpu = vec![0.0_f64; n * stride];
    tape.unpermute_sol_soa(&rhs_cpu, &mut sol_cpu, batch_size, stride)
        .unwrap();

    for (precision, tol) in [
        (BatchedTapedPrecision::Fp32, 5e-5_f64),
        (BatchedTapedPrecision::DoubleSingle, 1e-12_f64),
    ] {
        let mut slots = vec![0.0_f64; tape.num_slots() * stride];
        tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots, stride)
            .unwrap();
        let mut rhs_piv = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv, batch_size, stride)
            .unwrap();
        let mut ok = vec![false; batch_size];

        let report = gpu_lu
            .factor_and_solve_pivoted_f64(
                &mut slots,
                &mut rhs_piv,
                batch_size,
                stride,
                precision,
                1e-12,
                &mut ok,
            )
            .unwrap();
        assert_eq!(report.stable_lanes, batch_size - 2);
        assert_eq!(report.used_metal, MetalContext::is_available());
        assert_eq!(ok, ok_cpu);

        let mut sol = vec![0.0_f64; n * stride];
        tape.unpermute_sol_soa(&rhs_piv, &mut sol, batch_size, stride)
            .unwrap();
        for (lane, m) in mats.iter().enumerate() {
            if !ok[lane] {
                continue;
            }
            let rhs_l: Vec<f64> = (0..n).map(|r| rhs_orig[r * stride + lane]).collect();
            let sol_l: Vec<f64> = (0..n).map(|r| sol[r * stride + lane]).collect();
            let res = rel_residual(m, &rhs_l, &sol_l);
            assert!(
                res <= tol,
                "precision {precision:?} lane {lane} residual {res:.3e} > {tol:.3e}"
            );
            for r in 0..n {
                let diff = (sol[r * stride + lane] - sol_cpu[r * stride + lane]).abs();
                let scale = sol_cpu[r * stride + lane].abs().max(1.0);
                assert!(
                    diff <= tol * scale,
                    "precision {precision:?} lane {lane} row {r} mismatch {diff:.3e}"
                );
            }
        }
    }

    // Exercise zero-copy Unified-Memory factor + solve split buffers when Metal is available.
    if let Some(arena) = SharedMetalArena::global() {
        let mut slots_base = vec![0.0_f64; tape.num_slots() * stride];
        tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots_base, stride)
            .unwrap();
        let mut rhs_piv = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv, batch_size, stride)
            .unwrap();

        let total_s = tape.num_slots() * stride;
        let total_r = n * stride;
        let mut s_hi = arena.lease::<f32>(total_s).unwrap();
        let mut s_lo = arena.lease::<f32>(total_s).unwrap();
        let mut r_hi = arena.lease::<f32>(total_r).unwrap();
        let mut r_lo = arena.lease::<f32>(total_r).unwrap();
        let mut status = arena.lease::<u32>(batch_size).unwrap();
        for (i, &val) in slots_base.iter().enumerate() {
            let [h, l] = f64_to_ds(val);
            s_hi.as_mut_slice::<f32>(total_s)[i] = h;
            s_lo.as_mut_slice::<f32>(total_s)[i] = l;
        }
        for (i, &val) in rhs_piv.iter().enumerate() {
            let [h, l] = f64_to_ds(val);
            r_hi.as_mut_slice::<f32>(total_r)[i] = h;
            r_lo.as_mut_slice::<f32>(total_r)[i] = l;
        }
        gpu_lu
            .factor_buffers_ds(
                &mut s_hi,
                &mut s_lo,
                &mut r_hi,
                &mut r_lo,
                &mut status,
                batch_size,
                stride,
                1e-12,
            )
            .unwrap();
        gpu_lu
            .solve_buffers_ds(
                &mut s_hi,
                &mut s_lo,
                &mut r_hi,
                &mut r_lo,
                &mut status,
                batch_size,
                stride,
                1e-12,
            )
            .unwrap();
        let mut solved_piv = vec![0.0_f64; total_r];
        let r_hi_s = r_hi.as_slice::<f32>(total_r);
        let r_lo_s = r_lo.as_slice::<f32>(total_r);
        for ((dst, &h), &l) in solved_piv.iter_mut().zip(r_hi_s).zip(r_lo_s) {
            *dst = ds_to_f64([h, l]);
        }
        let mut solved_orig = vec![0.0_f64; total_r];
        tape.unpermute_sol_soa(&solved_piv, &mut solved_orig, batch_size, stride)
            .unwrap();
        for lane in 0..batch_size {
            if !ok_cpu[lane] {
                continue;
            }
            for r in 0..n {
                let diff = (solved_orig[r * stride + lane] - sol_cpu[r * stride + lane]).abs();
                assert!(diff <= 1e-12 * sol_cpu[r * stride + lane].abs().max(1.0));
            }
        }
    }
}

fn rel_residual_complex(
    mat: &CompressedMat<Complex<f64>, u32>,
    rhs: &[Complex<f64>],
    x: &[Complex<f64>],
) -> f64 {
    let mut ax = vec![Complex::<f64>::ZERO; rhs.len()];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        Complex::<f64>::ONE,
    )
    .unwrap();

    let r_inf = rhs
        .iter()
        .zip(&ax)
        .map(|(b, y)| (*b - *y).norm())
        .fold(0.0_f64, f64::max);
    let b_inf = rhs
        .iter()
        .map(|b| b.norm())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    r_inf / b_inf
}

/// Build an unsymmetric sparse complex RF circuit nodal admittance matrix `Y(s)` with resistors,
/// series RL branches, shunt/feedback capacitors, and active VCCS transconductance `g_m * e^{-j w tau}`.
fn build_rf_y_matrix(n: usize, omega: f64, singular: bool) -> CompressedMat<Complex<f64>, u32> {
    let mut coo = Coo::<Complex<f64>, u32>::new(n, n);
    let dead_node = 4usize;

    for i in 0..n {
        let mut diag = Complex::new(
            1.4 + 0.05 * (i as f64),
            omega * (0.35 + 0.04 * ((i % 5) as f64)),
        );

        if i + 1 < n {
            let z_rl = Complex::new(
                0.8 + 0.03 * (i as f64),
                omega * (0.25 + 0.02 * ((i % 3) as f64)),
            );
            let y_rl = Complex::<f64>::ONE / z_rl;
            diag += y_rl;

            let off = if singular && (i == dead_node || i + 1 == dead_node) {
                Complex::<f64>::ZERO
            } else {
                -y_rl
            };
            coo.push(i, i + 1, off);
            coo.push(i + 1, i, off);
        }

        if i > 0 {
            let z_prev = Complex::new(
                0.8 + 0.03 * ((i - 1) as f64),
                omega * (0.25 + 0.02 * (((i - 1) % 3) as f64)),
            );
            diag += Complex::<f64>::ONE / z_prev;
        }

        if i + 3 < n {
            let y_fb = Complex::new(0.0, omega * (0.09 + 0.01 * ((i % 4) as f64)));
            diag += y_fb;

            let off = if singular && (i == dead_node || i + 3 == dead_node) {
                Complex::<f64>::ZERO
            } else {
                -y_fb
            };
            coo.push(i, i + 3, off);
            coo.push(i + 3, i, off);
        }

        if i >= 3 {
            let y_fb_prev = Complex::new(0.0, omega * (0.09 + 0.01 * (((i - 3) % 4) as f64)));
            diag += y_fb_prev;
        }

        if i.is_multiple_of(2) && i + 2 < n {
            let gm = Complex::cis(-omega * 0.15) * 0.35;
            let val = if singular && (i == dead_node || i + 2 == dead_node) {
                Complex::<f64>::ZERO
            } else {
                gm
            };
            coo.push(i + 2, i, val);
        }

        let diag_val = if singular && i == dead_node {
            Complex::<f64>::ZERO
        } else {
            diag
        };
        coo.push(i, i, diag_val);
    }

    coo.compile_csc().unwrap().0
}

#[test]
fn batched_taped_lu_real_multi_rhs_fp32_and_double_single() {
    let n = 16usize;
    let batch_size = 32usize;
    let stride = 32usize;
    let nrhs = 4usize;
    let nr = n * nrhs;

    let nominal = build_batch_matrix(n, 0.0, false);
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view()).unwrap();
    let pattern_slots = tape.map_pattern_slots(nominal.pattern()).unwrap();
    let solver = BatchedTapedLu::new(tape.clone());

    let mut mats = Vec::with_capacity(batch_size);
    let mut rhs_orig = vec![0.0_f64; batch_size * nr];

    for lane in 0..batch_size {
        let singular = lane == 3 || lane == 21;
        let pert = -0.2 + 0.015 * (lane as f64);
        mats.push(build_batch_matrix(n, pert, singular));

        for col in 0..nrhs {
            for r in 0..n {
                rhs_orig[lane * nr + col * n + r] =
                    ((r * 7 + col * 13 + lane * 5) as f64 * 0.19).sin() + 0.4 * (col as f64 + 1.0);
            }
        }
    }

    let val_refs: Vec<&[f64]> = mats.iter().map(|m| m.values()).collect();
    let mut slots = vec![0.0_f64; tape.num_slots() * stride];
    tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots, stride)
        .unwrap();

    // CPU FP64 reference per RHS column.
    let mut cpu_sols = vec![0.0_f64; batch_size * nr];
    let mut ok_cpu = vec![false; batch_size];
    let mut slots_ref = slots.clone();
    let stable_ref = tape
        .factor_soa(
            &mut slots_ref,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_cpu,
        )
        .unwrap();
    assert_eq!(stable_ref, batch_size - 2);

    for col in 0..nrhs {
        let mut rhs_soa = vec![0.0_f64; n * stride];
        for lane in 0..batch_size {
            for r in 0..n {
                rhs_soa[r * stride + lane] = rhs_orig[lane * nr + col * n + r];
            }
        }
        let mut rhs_piv = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa(&rhs_soa, &mut rhs_piv, batch_size, stride)
            .unwrap();
        let mut col_ok = vec![false; batch_size];
        tape.solve_pivoted_soa(
            &slots_ref,
            &mut rhs_piv,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut col_ok,
        )
        .unwrap();
        let mut sol_soa = vec![0.0_f64; n * stride];
        tape.unpermute_sol_soa(&rhs_piv, &mut sol_soa, batch_size, stride)
            .unwrap();
        for lane in 0..batch_size {
            if ok_cpu[lane] {
                for r in 0..n {
                    cpu_sols[lane * nr + col * n + r] = sol_soa[r * stride + lane];
                }
            }
        }
    }

    for precision in [
        BatchedTapedPrecision::Fp32,
        BatchedTapedPrecision::DoubleSingle,
    ] {
        let mut rhs_batch = rhs_orig.clone();
        let mut ok = vec![false; batch_size];

        let report = solver
            .solve_batch_multi_rhs(
                &slots,
                &mut rhs_batch,
                batch_size,
                stride,
                nrhs,
                precision,
                1e-12,
                &mut ok,
            )
            .unwrap();

        assert_eq!(report.stable_lanes, batch_size - 2);
        assert_eq!(report.nrhs, nrhs);
        assert_eq!(report.precision, precision);
        assert_eq!(report.used_metal, MetalContext::is_available());
        assert_eq!(ok, ok_cpu);

        for (lane, m) in mats.iter().enumerate() {
            if !ok[lane] {
                continue;
            }
            for col in 0..nrhs {
                let b_col = &rhs_orig[lane * nr + col * n..lane * nr + (col + 1) * n];
                let x_col = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                let x_ref = &cpu_sols[lane * nr + col * n..lane * nr + (col + 1) * n];
                let res = rel_residual(m, b_col, x_col);

                assert!(
                    res < 1e-12,
                    "multi-RHS {precision:?} lane {lane} col {col} residual {res:.3e}"
                );

                for r in 0..n {
                    let diff = (x_col[r] - x_ref[r]).abs();
                    let scale = x_ref[r].abs().max(1.0);
                    assert!(
                        diff <= 1e-12 * scale,
                        "multi-RHS {precision:?} lane {lane} col {col} row {r} diff {diff:.3e}"
                    );
                }
            }
        }
    }

    // Exercise zero-copy Unified-Memory multi-RHS DS dispatch when Metal is active.
    if let Some(arena) = SharedMetalArena::global() {
        let total_s = tape.num_slots() * stride;
        let total_r = nr * stride;
        let mut s_hi = arena.lease::<f32>(total_s).unwrap();
        let mut s_lo = arena.lease::<f32>(total_s).unwrap();
        let mut r_hi = arena.lease::<f32>(total_r).unwrap();
        let mut r_lo = arena.lease::<f32>(total_r).unwrap();
        let mut status = arena.lease::<u32>(batch_size).unwrap();

        {
            let sh = s_hi.as_mut_slice::<f32>(total_s);
            let sl = s_lo.as_mut_slice::<f32>(total_s);
            for (i, &val) in slots.iter().enumerate() {
                let [h, l] = f64_to_ds(val);
                sh[i] = h;
                sl[i] = l;
            }
        }

        {
            let rh = r_hi.as_mut_slice::<f32>(total_r);
            let rl = r_lo.as_mut_slice::<f32>(total_r);
            let row_perm = tape.row_perm();
            for lane in 0..batch_size {
                for col in 0..nrhs {
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        let [h, l] = f64_to_ds(rhs_orig[lane * nr + col * n + orig_r as usize]);
                        let idx = (col * n + piv_r) * stride + lane;
                        rh[idx] = h;
                        rl[idx] = l;
                    }
                }
            }
        }

        solver
            .factor_and_solve_buffers_ds_multi_rhs(
                &mut s_hi,
                &mut s_lo,
                &mut r_hi,
                &mut r_lo,
                &mut status,
                nrhs,
                batch_size,
                stride,
                1e-12,
            )
            .unwrap();

        let st = status.as_slice::<u32>(batch_size);
        let rh = r_hi.as_slice::<f32>(total_r);
        let rl = r_lo.as_slice::<f32>(total_r);
        let col_perm = tape.col_perm();

        for lane in 0..batch_size {
            assert_eq!(st[lane] == 1, ok_cpu[lane]);
            if !ok_cpu[lane] {
                continue;
            }
            for col in 0..nrhs {
                for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                    let idx = (col * n + piv_c) * stride + lane;
                    let got = ds_to_f64([rh[idx], rl[idx]]);
                    let expected = cpu_sols[lane * nr + col * n + orig_c as usize];
                    assert!(
                        (got - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                        "buffer DS multi-RHS lane {lane} col {col} orig_c {orig_c}"
                    );
                }
            }
        }
    }
}

#[test]
fn batched_taped_lu_complex_rf_y_matrix_frequency_sweep_single_and_multi_rhs() {
    let n = 20usize;
    let batch_size = 16usize;
    let stride = 16usize;
    let nrhs = 4usize;
    let nr = n * nrhs;
    let singular_lane = 9usize;

    let nominal = build_rf_y_matrix(n, 2.0, false);
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view()).unwrap();
    let pattern_slots = tape.map_pattern_slots(nominal.pattern()).unwrap();
    let solver = BatchedTapedLu::new(tape.clone());

    let mut mats = Vec::with_capacity(batch_size);
    let mut rhs_multi = vec![Complex::<f64>::ZERO; batch_size * nr];
    let mut rhs_single = vec![Complex::<f64>::ZERO; batch_size * n];

    for lane in 0..batch_size {
        let omega = 0.5 + 0.35 * (lane as f64);
        mats.push(build_rf_y_matrix(n, omega, lane == singular_lane));

        for col in 0..nrhs {
            for r in 0..n {
                let val = Complex::new(
                    ((lane * 5 + col * 11 + r * 3) as f64 * 0.23).cos() + 0.3,
                    ((lane * 7 + col * 3 + r * 13) as f64 * 0.17).sin() - 0.2,
                );
                rhs_multi[lane * nr + col * n + r] = val;
                if col == 0 {
                    rhs_single[lane * n + r] = val;
                }
            }
        }
    }

    let val_refs: Vec<&[Complex<f64>]> = mats.iter().map(|m| m.values()).collect();
    let mut slots_re = vec![0.0_f64; tape.num_slots() * stride];
    let mut slots_im = vec![0.0_f64; tape.num_slots() * stride];
    tape.scatter_compressed_batch_complex(
        &pattern_slots,
        &val_refs,
        &mut slots_re,
        &mut slots_im,
        stride,
    )
    .unwrap();

    // CPU Complex<f64> reference factorization + multi-RHS solve.
    let mut ref_slots_re = slots_re.clone();
    let mut ref_slots_im = slots_im.clone();
    let mut ok_cpu = vec![false; batch_size];
    let stable_cpu = tape
        .factor_soa_complex(
            &mut ref_slots_re,
            &mut ref_slots_im,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_cpu,
        )
        .unwrap();
    assert_eq!(stable_cpu, batch_size - 1);
    assert!(!ok_cpu[singular_lane]);

    let mut cpu_sols = vec![Complex::<f64>::ZERO; batch_size * nr];
    for col in 0..nrhs {
        let mut r_orig_re = vec![0.0_f64; n * stride];
        let mut r_orig_im = vec![0.0_f64; n * stride];
        for lane in 0..batch_size {
            for r in 0..n {
                let v = rhs_multi[lane * nr + col * n + r];
                r_orig_re[r * stride + lane] = v.re;
                r_orig_im[r * stride + lane] = v.im;
            }
        }
        let mut r_piv_re = vec![0.0_f64; n * stride];
        let mut r_piv_im = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa_complex(
            &r_orig_re,
            &r_orig_im,
            &mut r_piv_re,
            &mut r_piv_im,
            batch_size,
            stride,
        )
        .unwrap();
        let mut col_ok = vec![false; batch_size];
        tape.solve_pivoted_soa_complex(
            &ref_slots_re,
            &ref_slots_im,
            &mut r_piv_re,
            &mut r_piv_im,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut col_ok,
        )
        .unwrap();
        let mut s_orig_re = vec![0.0_f64; n * stride];
        let mut s_orig_im = vec![0.0_f64; n * stride];
        tape.unpermute_sol_soa_complex(
            &r_piv_re,
            &r_piv_im,
            &mut s_orig_re,
            &mut s_orig_im,
            batch_size,
            stride,
        )
        .unwrap();
        for lane in 0..batch_size {
            if ok_cpu[lane] {
                for r in 0..n {
                    cpu_sols[lane * nr + col * n + r] =
                        Complex::new(s_orig_re[r * stride + lane], s_orig_im[r * stride + lane]);
                }
            }
        }
    }

    // 1. Single-RHS and multi-RHS complex sweeps in BOTH Complex32 and DoubleSingleComplex.
    for precision in [
        BatchedTapedComplexPrecision::Complex32,
        BatchedTapedComplexPrecision::DoubleSingleComplex,
    ] {
        let mut sol_single = rhs_single.clone();
        let mut ok_single = vec![false; batch_size];

        let rep_single = solver
            .solve_batch_complex(
                &slots_re,
                &slots_im,
                &mut sol_single,
                batch_size,
                stride,
                precision,
                1e-12,
                &mut ok_single,
            )
            .unwrap();

        assert_eq!(rep_single.stable_lanes, batch_size - 1);
        assert_eq!(rep_single.nrhs, 1);
        assert_eq!(rep_single.precision, precision);
        assert_eq!(rep_single.used_metal, MetalContext::is_available());
        assert_eq!(ok_single, ok_cpu);
        if rep_single.used_metal {
            assert_eq!(rep_single.fallback_lanes, 0);
        }

        for (lane, m) in mats.iter().enumerate() {
            if !ok_single[lane] {
                continue;
            }
            let b_l = &rhs_single[lane * n..(lane + 1) * n];
            let x_l = &sol_single[lane * n..(lane + 1) * n];
            let res = rel_residual_complex(m, b_l, x_l);
            assert!(
                res < 1e-12,
                "single complex {precision:?} lane {lane} residual {res:.3e}"
            );
            for r in 0..n {
                let x_ref = cpu_sols[lane * nr + r];
                let diff = (x_l[r] - x_ref).norm();
                assert!(
                    diff <= 1e-12 * x_ref.norm().max(1.0),
                    "single complex {precision:?} lane {lane} row {r} diff {diff:.3e}"
                );
            }
        }

        let mut sol_multi = rhs_multi.clone();
        let mut ok_multi = vec![false; batch_size];

        let rep_multi = solver
            .solve_batch_complex_multi_rhs(
                &slots_re,
                &slots_im,
                &mut sol_multi,
                batch_size,
                stride,
                nrhs,
                precision,
                1e-12,
                &mut ok_multi,
            )
            .unwrap();

        assert_eq!(rep_multi.stable_lanes, batch_size - 1);
        assert_eq!(rep_multi.nrhs, nrhs);
        assert_eq!(rep_multi.precision, precision);
        assert_eq!(rep_multi.used_metal, MetalContext::is_available());
        assert_eq!(ok_multi, ok_cpu);
        if rep_multi.used_metal {
            assert_eq!(rep_multi.fallback_lanes, 0);
        }

        for (lane, m) in mats.iter().enumerate() {
            if !ok_multi[lane] {
                continue;
            }
            for col in 0..nrhs {
                let b_col = &rhs_multi[lane * nr + col * n..lane * nr + (col + 1) * n];
                let x_col = &sol_multi[lane * nr + col * n..lane * nr + (col + 1) * n];
                let x_ref = &cpu_sols[lane * nr + col * n..lane * nr + (col + 1) * n];
                let res = rel_residual_complex(m, b_col, x_col);
                assert!(
                    res < 1e-12,
                    "multi complex {precision:?} lane {lane} col {col} residual {res:.3e}"
                );
                for r in 0..n {
                    let diff = (x_col[r] - x_ref[r]).norm();
                    assert!(
                        diff <= 1e-12 * x_ref[r].norm().max(1.0),
                        "multi complex {precision:?} lane {lane} col {col} row {r} diff {diff:.3e}"
                    );
                }
            }
        }

        // Pivoted planar-SoA single-RHS complex API.
        let mut piv_slots_re = slots_re.clone();
        let mut piv_slots_im = slots_im.clone();
        let mut rhs_orig_re = vec![0.0_f64; n * stride];
        let mut rhs_orig_im = vec![0.0_f64; n * stride];
        for lane in 0..batch_size {
            for r in 0..n {
                let v = rhs_single[lane * n + r];
                rhs_orig_re[r * stride + lane] = v.re;
                rhs_orig_im[r * stride + lane] = v.im;
            }
        }
        let mut rhs_piv_re = vec![0.0_f64; n * stride];
        let mut rhs_piv_im = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa_complex(
            &rhs_orig_re,
            &rhs_orig_im,
            &mut rhs_piv_re,
            &mut rhs_piv_im,
            batch_size,
            stride,
        )
        .unwrap();
        let mut ok_piv = vec![false; batch_size];

        let rep_piv = solver
            .factor_and_solve_pivoted_complex_f64(
                &mut piv_slots_re,
                &mut piv_slots_im,
                &mut rhs_piv_re,
                &mut rhs_piv_im,
                batch_size,
                stride,
                precision,
                1e-12,
                &mut ok_piv,
            )
            .unwrap();

        assert_eq!(rep_piv.stable_lanes, batch_size - 1);
        assert_eq!(rep_piv.used_metal, MetalContext::is_available());
        assert_eq!(ok_piv, ok_cpu);

        let mut sol_piv_orig_re = vec![0.0_f64; n * stride];
        let mut sol_piv_orig_im = vec![0.0_f64; n * stride];
        tape.unpermute_sol_soa_complex(
            &rhs_piv_re,
            &rhs_piv_im,
            &mut sol_piv_orig_re,
            &mut sol_piv_orig_im,
            batch_size,
            stride,
        )
        .unwrap();

        for lane in 0..batch_size {
            if !ok_piv[lane] {
                continue;
            }
            for r in 0..n {
                let got = Complex::new(
                    sol_piv_orig_re[r * stride + lane],
                    sol_piv_orig_im[r * stride + lane],
                );
                let x_ref = cpu_sols[lane * nr + r];
                assert!(
                    (got - x_ref).norm() <= 1e-12 * x_ref.norm().max(1.0),
                    "pivoted complex {precision:?} lane {lane} row {r}"
                );
            }
        }
    }

    // 2. Zero-copy Unified-Memory split factor_buffers_dsc + solve_buffers_dsc (nrhs = 4).
    if let Some(arena) = SharedMetalArena::global() {
        let total_s = tape.num_slots() * stride;
        let total_r = nr * stride;
        let mut s_buf = arena.lease::<DsComplex2>(total_s).unwrap();
        let mut r_buf = arena.lease::<DsComplex2>(total_r).unwrap();
        let mut status = arena.lease::<u32>(batch_size).unwrap();

        {
            let dst = s_buf.as_mut_slice::<DsComplex2>(total_s);
            for i in 0..total_s {
                dst[i] = DsComplex2::new(f64_to_ds(slots_re[i]), f64_to_ds(slots_im[i]));
            }
        }
        {
            let dst = r_buf.as_mut_slice::<DsComplex2>(total_r);
            let row_perm = tape.row_perm();
            for lane in 0..batch_size {
                for col in 0..nrhs {
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        dst[(col * n + piv_r) * stride + lane] = DsComplex2::from_complex64(
                            rhs_multi[lane * nr + col * n + orig_r as usize],
                        );
                    }
                }
            }
        }

        solver
            .factor_buffers_dsc(&mut s_buf, &mut status, batch_size, stride, 1e-12)
            .unwrap();
        solver
            .solve_buffers_dsc(
                &s_buf,
                &mut r_buf,
                &mut status,
                nrhs,
                batch_size,
                stride,
                1e-12,
            )
            .unwrap();

        let st = status.as_slice::<u32>(batch_size);
        let r_soa = r_buf.as_slice::<DsComplex2>(total_r);
        let col_perm = tape.col_perm();

        for lane in 0..batch_size {
            assert_eq!(st[lane] == 1, ok_cpu[lane]);
            if !ok_cpu[lane] {
                continue;
            }
            for col in 0..nrhs {
                for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                    let got = r_soa[(col * n + piv_c) * stride + lane].to_complex64();
                    let expected = cpu_sols[lane * nr + col * n + orig_c as usize];
                    assert!(
                        (got - expected).norm() <= 1e-12 * expected.norm().max(1.0),
                        "buffer DSC split lane {lane} col {col} orig_c {orig_c}"
                    );
                }
            }
        }
    }
}

#[test]
fn batched_taped_lu_edge_sizes_n1_batch1_nrhs1() {
    let mut coo_real = Coo::<f64, u32>::new(1, 1);
    coo_real.push(0, 0, 5.0);
    let (mat_real, _) = coo_real.compile_csc().unwrap();
    let tape_real = BatchRefactorTape::compile_from_sparse(mat_real.as_view()).unwrap();
    let solver_real = BatchedTapedLu::new(tape_real);

    for precision in [
        BatchedTapedPrecision::Fp32,
        BatchedTapedPrecision::DoubleSingle,
    ] {
        let slots = [5.0_f64];
        let mut rhs = [12.5_f64];
        let mut ok = [false];

        let rep = solver_real
            .solve_batch_multi_rhs(&slots, &mut rhs, 1, 1, 1, precision, 1e-12, &mut ok)
            .unwrap();

        assert_eq!(rep.stable_lanes, 1);
        assert_eq!(rep.nrhs, 1);
        assert!(ok[0]);
        assert!((rhs[0] - 2.5).abs() < 1e-13);
    }

    let mut coo_cplx = Coo::<Complex<f64>, u32>::new(1, 1);
    coo_cplx.push(0, 0, Complex::new(3.0, -4.0));
    let (mat_cplx, _) = coo_cplx.compile_csc().unwrap();
    let tape_cplx = BatchRefactorTape::compile_from_sparse(mat_cplx.as_view()).unwrap();
    let solver_cplx = BatchedTapedLu::new(tape_cplx);

    for precision in [
        BatchedTapedComplexPrecision::Complex32,
        BatchedTapedComplexPrecision::DoubleSingleComplex,
    ] {
        let slots_re = [3.0_f64];
        let slots_im = [-4.0_f64];
        let mut rhs = [Complex::new(11.0_f64, -2.0)];
        let mut ok = [false];

        let rep = solver_cplx
            .solve_batch_complex(
                &slots_re, &slots_im, &mut rhs, 1, 1, precision, 1e-12, &mut ok,
            )
            .unwrap();

        assert_eq!(rep.stable_lanes, 1);
        assert!(ok[0]);
        let expected = Complex::new(11.0_f64, -2.0) / Complex::new(3.0_f64, -4.0);
        assert!((rhs[0] - expected).norm() < 1e-13);
    }
}
