//! Integration tests for `MetalContext::upload_shared` and GPU-accelerated
//! batched taped LU factorization and solve (`BatchedTapedLu`) in FP32 and
//! Double-Single precision against CPU FP64 references.

#![cfg(feature = "sparse")]
use cauldrun_metal::{MetalContext, SharedMetalArena, ds_to_f64, f64_to_ds};
use gemmstone_core::{Accum, ConjTrans, VectorView, VectorViewMut};
use gemmstone_metal::{BatchedTapedLu, BatchedTapedPrecision};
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
