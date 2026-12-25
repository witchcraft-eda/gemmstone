use gemmstone_core::{Accum, ConjTrans, SolveError, VectorView, VectorViewMut};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedMat, Coo, DEFAULT_TAPE_MIN_PIVOT, LuOptions, Mat, Ordering,
    SparseLu, spmv,
};

fn build_unsymmetric_btf_circuit(n_chain: usize, perturbation: f64) -> CompressedMat<f64, u32> {
    // Mixes singleton diagonal rows, a coupled unsymmetric BTF block with off-diagonal pivoting
    // (including zero diagonals), and upper-triangular cross-block coupling.
    let n = n_chain + 4;
    let mut coo = Coo::<f64, u32>::new(n, n);
    // Block 1 (rows 0..n_chain): unsymmetric tridiagonal + feedback loop.
    for i in 0..n_chain {
        coo.push(
            i,
            i,
            4.0 + 0.1 * (i as f64) + perturbation * (i as f64 + 1.0),
        );
        if i + 1 < n_chain {
            coo.push(i, i + 1, -1.2 + 0.05 * perturbation);
            coo.push(i + 1, i, -0.7 - 0.03 * perturbation);
        }
    }
    if n_chain >= 4 {
        coo.push(0, n_chain - 1, 0.35 + 0.02 * perturbation);
        coo.push(n_chain - 1, 0, -0.45);
    }
    // Block 2 (rows n_chain..n_chain+3): saddle-like 3x3 block with zero diagonal requiring pivoting.
    let b = n_chain;
    coo.push(b, b, 2.0 + perturbation);
    coo.push(b, b + 1, -1.0);
    coo.push(b, b + 2, 1.0);
    coo.push(b + 1, b, -1.0);
    coo.push(b + 1, b + 1, 3.0 + 0.5 * perturbation);
    coo.push(b + 1, b + 2, -0.5);
    coo.push(b + 2, b, 1.0);
    coo.push(b + 2, b + 1, -0.5);
    // Explicit 0.0 diagonal entry so pattern stays structurally fixed.
    coo.push(b + 2, b + 2, 0.0);

    // Block 3 (row n-1): singleton row with upper coupling into Block 1 & Block 2.
    coo.push(n - 1, n - 1, 5.0 - 0.2 * perturbation);
    coo.push(0, n - 1, 0.25);
    coo.push(b, n - 1, -0.4);
    coo.push(1, b, 0.3);

    coo.compile_csc().unwrap().0
}

fn max_rel_residual(mat: &CompressedMat<f64, u32>, rhs: &[f64], x: &[f64]) -> f64 {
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
fn batch_refactor_tape_matches_sparse_lu_across_simd_and_tail_lanes() {
    let nominal = build_unsymmetric_btf_circuit(12, 0.0);
    let n = nominal.nrows();

    // Compile from CSC, CSR, pattern-only SparseLu, and matrix-analyzed SparseLu.
    let tape_csc = BatchRefactorTape::compile_from_sparse(nominal.as_view()).unwrap();
    let nominal_csr = nominal.as_view().to_csr().unwrap();
    let tape_csr = BatchRefactorTape::compile_from_sparse_with_options(
        nominal_csr.as_view(),
        LuOptions::new(Ordering::Colamd, true),
    )
    .unwrap();
    let lu_pat = SparseLu::new(nominal.as_view()).unwrap();
    let tape_lu_pat = BatchRefactorTape::compile_from_lu(&lu_pat).unwrap();

    // Test 27 lanes (3 full 8-wide SIMD tiles + 3 scalar tail lanes) with stride 32 (padded).
    let batch_size = 27usize;
    let stride = 32usize;

    for (tape, pattern) in [
        (&tape_csc, nominal.pattern()),
        (&tape_lu_pat, nominal.pattern()),
        (&tape_csr, nominal_csr.pattern()),
    ] {
        let pattern_slots = tape.map_pattern_slots(pattern).unwrap();
        let mut mats = Vec::with_capacity(batch_size);
        let mut rhs_orig = vec![0.0_f64; n * stride];
        for lane in 0..batch_size {
            let pert = -0.3 + 0.025 * (lane as f64);
            let m_csc = build_unsymmetric_btf_circuit(12, pert);
            let m = if pattern.major() == gemmstone_sparse::Major::Row {
                m_csc.as_view().to_csr().unwrap()
            } else {
                m_csc
            };
            for r in 0..n {
                rhs_orig[r * stride + lane] =
                    ((r * 7 + lane * 3) as f64 * 0.19).sin() + 0.25 * (lane as f64 + 1.0);
            }
            mats.push(m);
        }

        let val_refs: Vec<&[f64]> = mats.iter().map(|m| m.values()).collect();
        let mut slots = vec![0.0_f64; tape.num_slots() * stride];
        tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots, stride)
            .unwrap();

        let mut rhs_piv = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv, batch_size, stride)
            .unwrap();

        let mut ok_lanes = vec![false; batch_size];
        let stable = tape
            .factor_and_solve_pivoted_soa(
                &mut slots,
                &mut rhs_piv,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_lanes,
            )
            .unwrap();
        assert_eq!(stable, batch_size);
        assert!(ok_lanes.iter().all(|&v| v));

        let mut sol_orig = vec![0.0_f64; n * stride];
        tape.unpermute_sol_soa(&rhs_piv, &mut sol_orig, batch_size, stride)
            .unwrap();

        for (lane, m) in mats.iter().enumerate() {
            let rhs_lane: Vec<f64> = (0..n).map(|r| rhs_orig[r * stride + lane]).collect();
            let sol_lane: Vec<f64> = (0..n).map(|r| sol_orig[r * stride + lane]).collect();
            let res = max_rel_residual(m, &rhs_lane, &sol_lane);
            assert!(res < 1e-13, "lane {lane} residual too large: {res:.3e}");
        }

        // Verify separate `factor_soa` + `solve_pivoted_soa` matches fused path bit-for-bit.
        let mut slots2 = vec![0.0_f64; tape.num_slots() * stride];
        tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots2, stride)
            .unwrap();
        let mut rhs_piv2 = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv2, batch_size, stride)
            .unwrap();
        let mut ok2 = vec![false; batch_size];
        assert_eq!(
            tape.factor_soa(
                &mut slots2,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok2
            )
            .unwrap(),
            batch_size
        );
        assert_eq!(
            tape.solve_pivoted_soa(
                &slots2,
                &mut rhs_piv2,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok2,
            )
            .unwrap(),
            batch_size
        );
        assert_eq!(rhs_piv, rhs_piv2);
    }
}

#[test]
fn batch_refactor_tape_flags_unstable_lanes_without_corrupting_healthy_neighbors() {
    // 4x4 dense matrix compiled via `compile_from_dense` with row pivoting.
    let mut a = Mat::<f64>::zeros(4, 4);
    a[(0, 0)] = 0.0;
    a[(0, 1)] = 2.0;
    a[(0, 2)] = -1.0;
    a[(1, 0)] = 3.0;
    a[(1, 1)] = 1.0;
    a[(1, 3)] = 0.5;
    a[(2, 1)] = -1.0;
    a[(2, 2)] = 4.0;
    a[(2, 3)] = -1.0;
    a[(3, 0)] = 0.5;
    a[(3, 2)] = -1.0;
    a[(3, 3)] = 5.0;

    let tape = BatchRefactorTape::compile_from_dense(a.view()).unwrap();
    let n = tape.nrows();
    assert_eq!(n, 4);

    // 11 lanes (one full 8-wide tile + 3 tail lanes): make lane 3 (in tile) and lane 9 (in tail)
    // singular by zeroing their entire column 0!
    let batch_size = 11usize;
    let stride = 16usize;
    let mut slots = vec![0.0_f64; tape.num_slots() * stride];
    let mut rhs_orig = vec![0.0_f64; n * stride];

    for lane in 0..batch_size {
        let singular = lane == 3 || lane == 9;
        let scale = 1.0 + 0.1 * (lane as f64);
        for r in 0..n {
            rhs_orig[r * stride + lane] = (r as f64 + 1.0) * scale;
            for c in 0..n {
                let mut v = a[(r, c)];
                if v != 0.0 {
                    if singular && c == 0 {
                        v = 0.0;
                    } else if r == c {
                        v *= scale;
                    }
                    let slot = tape.slot_for_orig(r, c).unwrap() as usize;
                    slots[slot * stride + lane] = v;
                }
            }
        }
    }

    let mut rhs_piv = vec![0.0_f64; n * stride];
    tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv, batch_size, stride)
        .unwrap();
    let mut ok = vec![false; batch_size];
    let stable = tape
        .factor_and_solve_pivoted_soa(&mut slots, &mut rhs_piv, batch_size, stride, 1e-12, &mut ok)
        .unwrap();
    assert_eq!(stable, batch_size - 2);
    for (lane, &is_ok) in ok.iter().enumerate() {
        assert_eq!(
            is_ok,
            lane != 3 && lane != 9,
            "unexpected status at lane {lane}"
        );
    }

    let mut sol_orig = vec![0.0_f64; n * stride];
    tape.unpermute_sol_soa(&rhs_piv, &mut sol_orig, batch_size, stride)
        .unwrap();
    for lane in 0..batch_size {
        if lane == 3 || lane == 9 {
            continue;
        }
        let scale = 1.0 + 0.1 * (lane as f64);
        for r in 0..n {
            let mut ax_r = 0.0;
            for c in 0..n {
                let mut v = a[(r, c)];
                if v != 0.0 && r == c {
                    v *= scale;
                }
                ax_r += v * sol_orig[c * stride + lane];
            }
            let err = (ax_r - rhs_orig[r * stride + lane]).abs();
            assert!(
                err < 1e-13,
                "healthy lane {lane} row {r} corrupted: err={err:.3e}"
            );
        }
    }

    // Single-lane API sanity check.
    let mut single_slots = vec![0.0_f64; tape.num_slots()];
    for r in 0..n {
        for c in 0..n {
            if a[(r, c)] != 0.0 {
                single_slots[tape.slot_for_orig(r, c).unwrap() as usize] = a[(r, c)];
            }
        }
    }
    assert!(tape.factor_single(&mut single_slots, 1e-12).unwrap());
    let b_single = [1.0, 2.0, 3.0, 4.0];
    let mut x_single = [0.0; 4];
    assert!(
        tape.solve_single(&single_slots, &b_single, &mut x_single, 1e-12)
            .unwrap()
    );
    for r in 0..n {
        let ax_r: f64 = (0..n).map(|c| a[(r, c)] * x_single[c]).sum();
        assert!((ax_r - b_single[r]).abs() < 1e-13);
    }
}

#[test]
fn batch_refactor_tape_handles_empty_and_validation_errors() {
    let empty_mat = Mat::<f64>::zeros(0, 0);
    let tape = BatchRefactorTape::compile_from_dense(empty_mat.view()).unwrap();
    assert_eq!(tape.nrows(), 0);
    assert_eq!(tape.num_slots(), 0);
    let mut ok = [false; 4];
    assert_eq!(
        tape.factor_and_solve_pivoted_soa(&mut [], &mut [], 4, 4, 1e-12, &mut ok)
            .unwrap(),
        4
    );
    assert!(ok.iter().all(|&v| v));

    // Non-square & invalid min_pivot rejected.
    let rect = Mat::<f64>::zeros(2, 3);
    assert_eq!(
        BatchRefactorTape::compile_from_dense(rect.view()).unwrap_err(),
        SolveError::NonSquare
    );
    let mut singular = Mat::<f64>::zeros(2, 2);
    singular[(0, 0)] = 1.0;
    assert!(matches!(
        BatchRefactorTape::compile_from_dense(singular.view()).unwrap_err(),
        SolveError::Numeric(_)
    ));
    assert!(matches!(
        tape.factor_soa(&mut [], 0, 0, -1.0, &mut []).unwrap_err(),
        SolveError::InvalidOption { .. }
    ));
}
