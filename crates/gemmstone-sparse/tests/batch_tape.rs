//! Integration tests for `BatchRefactorTape` real and planar-complex `SoA`/slabbed batched LU
//! factorization and solves.

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Accum, Complex, ConjTrans, MemBuffer, MemStack, SolveError, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedMat, Coo, DEFAULT_TAPE_MIN_PIVOT, LuOptions, Mat, Ordering,
    SOA_SLAB_WIDTH, SparseLu, spmv,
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

#[test]
fn batch_refactor_tape_parallel_and_slabs_match_serial_bit_for_bit() {
    let nominal = build_unsymmetric_btf_circuit(12, 0.0);
    let n = nominal.nrows();
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view()).unwrap();
    let pat_slots = tape.map_pattern_slots(nominal.pattern()).unwrap();
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    // Test both non-multiple-of-16 tail batch (75) and aligned multi-slab batch (96).
    for (batch_size, stride) in [(75usize, 80usize), (96usize, 96usize)] {
        let mut init_slots = vec![0.0_f64; tape.num_slots() * stride];
        let mut init_slabs = vec![0.0_f64; tape.slab_slots_len(batch_size)];
        let mut rhs_orig = vec![0.0_f64; n * stride];

        for lane in 0..batch_size {
            let pert = -0.25 + 0.005 * (lane as f64);
            let m = build_unsymmetric_btf_circuit(12, pert);
            tape.scatter_compressed_lane(&pat_slots, m.values(), &mut init_slots, lane, stride)
                .unwrap();
            tape.scatter_compressed_slab_lane(
                &pat_slots,
                m.values(),
                &mut init_slabs,
                lane,
                batch_size,
            )
            .unwrap();

            for r in 0..n {
                rhs_orig[r * stride + lane] =
                    ((r * 13 + lane * 5) as f64 * 0.17).cos() + 0.1 * (lane as f64 + 1.0);
            }
        }

        let mut rhs_piv_init = vec![0.0_f64; n * stride];
        tape.permute_rhs_soa(&rhs_orig, &mut rhs_piv_init, batch_size, stride)
            .unwrap();

        // Serial reference
        let mut slots_seq = init_slots.clone();
        let mut rhs_seq = rhs_piv_init.clone();
        let mut ok_seq = vec![false; batch_size];
        let cnt_seq = tape
            .factor_and_solve_pivoted_soa(
                &mut slots_seq,
                &mut rhs_seq,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_seq,
            )
            .unwrap();
        assert_eq!(cnt_seq, batch_size);

        // Parallel flat-SoA (separate factor + solve)
        let mut slots_par = init_slots.clone();
        let mut rhs_par = rhs_piv_init.clone();
        let mut ok_par_f = vec![false; batch_size];
        let mut ok_par_s = vec![false; batch_size];
        let req = tape
            .factor_and_solve_soa_scratch_req(batch_size, exec)
            .or(tape.factor_soa_scratch_req(batch_size, exec))
            .or(tape.solve_soa_scratch_req(batch_size, exec));
        let mut buf = MemBuffer::new(req);

        let cnt_f = tape
            .factor_soa_with_executor(
                &mut slots_par,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_par_f,
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        let cnt_s = tape
            .solve_pivoted_soa_with_executor(
                &slots_par,
                &mut rhs_par,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_par_s,
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        assert_eq!(cnt_f, batch_size);
        assert_eq!(cnt_s, batch_size);
        assert_eq!(ok_par_f, ok_seq);
        assert_eq!(ok_par_s, ok_seq);
        assert_eq!(slots_par, slots_seq);
        assert_eq!(rhs_par, rhs_seq);

        // Parallel flat-SoA fused
        let mut slots_fused = init_slots.clone();
        let mut rhs_fused = rhs_piv_init.clone();
        let mut ok_fused = vec![false; batch_size];
        let cnt_fused = tape
            .factor_and_solve_pivoted_soa_with_executor(
                &mut slots_fused,
                &mut rhs_fused,
                batch_size,
                stride,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_fused,
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();
        assert_eq!(cnt_fused, batch_size);
        assert_eq!(ok_fused, ok_seq);
        assert_eq!(slots_fused, slots_seq);
        assert_eq!(rhs_fused, rhs_seq);

        // Zero-copy L1-slabbed parallel fused
        let mut rhs_slabs = vec![0.0_f64; tape.slab_rhs_len(batch_size)];
        for lane in 0..batch_size {
            let s = lane / SOA_SLAB_WIDTH;
            let l = lane % SOA_SLAB_WIDTH;
            for r in 0..n {
                rhs_slabs[s * n * SOA_SLAB_WIDTH + r * SOA_SLAB_WIDTH + l] =
                    rhs_piv_init[r * stride + lane];
            }
        }
        let mut ok_slabs = vec![false; batch_size];
        let cnt_slabs = tape
            .factor_and_solve_slabs_with_executor(
                &mut init_slabs,
                &mut rhs_slabs,
                batch_size,
                DEFAULT_TAPE_MIN_PIVOT,
                &mut ok_slabs,
                exec,
            )
            .unwrap();
        assert_eq!(cnt_slabs, batch_size);
        assert_eq!(ok_slabs, ok_seq);
        for lane in 0..batch_size {
            let s = lane / SOA_SLAB_WIDTH;
            let l = lane % SOA_SLAB_WIDTH;
            for r in 0..n {
                assert_eq!(
                    rhs_slabs[s * n * SOA_SLAB_WIDTH + r * SOA_SLAB_WIDTH + l],
                    rhs_seq[r * stride + lane]
                );
            }
        }
    }
}

#[test]
fn batch_refactor_tape_planar_complex_serial_parallel_and_slabs_match_sparse_lu() {
    let real_nom = build_unsymmetric_btf_circuit(12, 0.0);
    let n = real_nom.nrows();

    let make_complex = |omega: f64, pert: f64| -> CompressedMat<Complex<f64>, u32> {
        let rm = build_unsymmetric_btf_circuit(12, pert);
        let mut vals = Vec::with_capacity(rm.nnz());
        for col in 0..n {
            let (rows, rvals) = rm.as_view().lane(col);
            for (&r, &g) in rows.iter().zip(rvals) {
                let im = if (r as usize) == col {
                    omega * (1.0 + 0.1 * (col % 4) as f64)
                } else {
                    -0.1 * omega * g.signum()
                };
                vals.push(Complex::from_cartesian(g, im));
            }
        }
        CompressedMat::from_pattern_and_values(rm.pattern().clone(), vals).unwrap()
    };

    let nom_c = make_complex(0.4, 0.0);
    let tape = BatchRefactorTape::compile_from_sparse(nom_c.as_view()).unwrap();
    let pat_slots = tape.map_pattern_slots(nom_c.pattern()).unwrap();

    let batch_size = 75usize;
    let stride = 80usize;
    let mut slots_re_init = vec![0.0_f64; tape.num_slots() * stride];
    let mut slots_im_init = vec![0.0_f64; tape.num_slots() * stride];
    let mut slabs_re = vec![0.0_f64; tape.slab_slots_len(batch_size)];
    let mut slabs_im = vec![0.0_f64; tape.slab_slots_len(batch_size)];
    let mut rhs_orig_re = vec![0.0_f64; n * stride];
    let mut rhs_orig_im = vec![0.0_f64; n * stride];
    let mut mats = Vec::with_capacity(batch_size);

    for lane in 0..batch_size {
        let omega = 0.2 + 0.03 * (lane as f64);
        let pert = -0.2 + 0.004 * (lane as f64);
        let mc = make_complex(omega, pert);
        tape.scatter_compressed_lane_complex(
            &pat_slots,
            mc.values(),
            &mut slots_re_init,
            &mut slots_im_init,
            lane,
            stride,
        )
        .unwrap();
        tape.scatter_compressed_slab_lane_complex(
            &pat_slots,
            mc.values(),
            &mut slabs_re,
            &mut slabs_im,
            lane,
            batch_size,
        )
        .unwrap();

        for r in 0..n {
            rhs_orig_re[r * stride + lane] = ((r * 5 + lane) as f64 * 0.21).sin() + 0.3;
            rhs_orig_im[r * stride + lane] = ((r * 9 + lane * 3) as f64 * 0.13).cos() - 0.2;
        }
        mats.push(mc);
    }

    // Corrupt lane 19 with a zero pivot to verify unstable-lane isolation in complex mode.
    let bad_lane = 19usize;
    let d0 = tape.diag_slots()[0] as usize;
    slots_re_init[d0 * stride + bad_lane] = 0.0;
    slots_im_init[d0 * stride + bad_lane] = 0.0;
    let bad_s = bad_lane / SOA_SLAB_WIDTH;
    let bad_l = bad_lane % SOA_SLAB_WIDTH;
    slabs_re[bad_s * tape.num_slots() * SOA_SLAB_WIDTH + d0 * SOA_SLAB_WIDTH + bad_l] = 0.0;
    slabs_im[bad_s * tape.num_slots() * SOA_SLAB_WIDTH + d0 * SOA_SLAB_WIDTH + bad_l] = 0.0;

    let mut rhs_piv_re_init = vec![0.0_f64; n * stride];
    let mut rhs_piv_im_init = vec![0.0_f64; n * stride];
    tape.permute_rhs_soa_complex(
        &rhs_orig_re,
        &rhs_orig_im,
        &mut rhs_piv_re_init,
        &mut rhs_piv_im_init,
        batch_size,
        stride,
    )
    .unwrap();

    // 1. Serial planar-complex fused
    let mut sre_seq = slots_re_init.clone();
    let mut sim_seq = slots_im_init.clone();
    let mut rre_seq = rhs_piv_re_init.clone();
    let mut rim_seq = rhs_piv_im_init.clone();
    let mut ok_seq = vec![false; batch_size];
    let cnt_seq = tape
        .factor_and_solve_pivoted_soa_complex(
            &mut sre_seq,
            &mut sim_seq,
            &mut rre_seq,
            &mut rim_seq,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_seq,
        )
        .unwrap();
    assert_eq!(cnt_seq, batch_size - 1);
    assert!(!ok_seq[bad_lane]);

    // Unpermute and verify residual against SparseLu<Complex<f64>, u32> on healthy lanes.
    let mut sol_re = vec![0.0_f64; n * stride];
    let mut sol_im = vec![0.0_f64; n * stride];
    tape.unpermute_sol_soa_complex(
        &rre_seq,
        &rim_seq,
        &mut sol_re,
        &mut sol_im,
        batch_size,
        stride,
    )
    .unwrap();

    for (lane, mat) in mats.iter().enumerate() {
        if lane == bad_lane {
            continue;
        }
        assert!(ok_seq[lane]);
        let x: Vec<_> = (0..n)
            .map(|r| Complex::from_cartesian(sol_re[r * stride + lane], sol_im[r * stride + lane]))
            .collect();
        let b: Vec<_> = (0..n)
            .map(|r| {
                Complex::from_cartesian(
                    rhs_orig_re[r * stride + lane],
                    rhs_orig_im[r * stride + lane],
                )
            })
            .collect();
        let mut ax = vec![Complex::from_cartesian(0.0, 0.0); n];
        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x),
            VectorViewMut::from_slice(&mut ax),
            Accum::Replace,
            Complex::from_cartesian(1.0, 0.0),
        )
        .unwrap();
        let r_inf = b
            .iter()
            .zip(&ax)
            .map(|(bi, yi)| (*bi - *yi).norm())
            .fold(0.0_f64, f64::max);
        let b_inf = b
            .iter()
            .map(|bi| bi.norm())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        assert!(
            r_inf / b_inf < 1e-13,
            "complex lane {lane} rel residual too high: {}",
            r_inf / b_inf
        );
    }

    // 2. Parallel flat-SoA complex matches serial bit-identically on all healthy lanes.
    let pool = ThreadPool::new(4);
    let exec = pool.executor();
    let req = tape.factor_and_solve_soa_complex_scratch_req(batch_size, exec);
    let mut buf = MemBuffer::new(req);
    let mut sre_par = slots_re_init.clone();
    let mut sim_par = slots_im_init.clone();
    let mut rre_par = rhs_piv_re_init.clone();
    let mut rim_par = rhs_piv_im_init.clone();
    let mut ok_par = vec![false; batch_size];
    let cnt_par = tape
        .factor_and_solve_pivoted_soa_complex_with_executor(
            &mut sre_par,
            &mut sim_par,
            &mut rre_par,
            &mut rim_par,
            batch_size,
            stride,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_par,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
    assert_eq!(cnt_par, batch_size - 1);
    assert_eq!(ok_par, ok_seq);
    for lane in 0..batch_size {
        if lane == bad_lane {
            continue;
        }
        for r in 0..n {
            assert_eq!(rre_par[r * stride + lane], rre_seq[r * stride + lane]);
            assert_eq!(rim_par[r * stride + lane], rim_seq[r * stride + lane]);
        }
    }

    // 3. Zero-copy L1-slabbed parallel complex matches serial bit-identically on all healthy lanes.
    let mut rhs_slabs_re = vec![0.0_f64; tape.slab_rhs_len(batch_size)];
    let mut rhs_slabs_im = vec![0.0_f64; tape.slab_rhs_len(batch_size)];
    for lane in 0..batch_size {
        let s = lane / SOA_SLAB_WIDTH;
        let l = lane % SOA_SLAB_WIDTH;
        for r in 0..n {
            rhs_slabs_re[s * n * SOA_SLAB_WIDTH + r * SOA_SLAB_WIDTH + l] =
                rhs_piv_re_init[r * stride + lane];
            rhs_slabs_im[s * n * SOA_SLAB_WIDTH + r * SOA_SLAB_WIDTH + l] =
                rhs_piv_im_init[r * stride + lane];
        }
    }
    let mut ok_slabs = vec![false; batch_size];
    let cnt_slabs = tape
        .factor_and_solve_slabs_complex_with_executor(
            &mut slabs_re,
            &mut slabs_im,
            &mut rhs_slabs_re,
            &mut rhs_slabs_im,
            batch_size,
            DEFAULT_TAPE_MIN_PIVOT,
            &mut ok_slabs,
            exec,
        )
        .unwrap();
    assert_eq!(cnt_slabs, batch_size - 1);
    assert_eq!(ok_slabs, ok_seq);
    for lane in 0..batch_size {
        if lane == bad_lane {
            continue;
        }
        let s = lane / SOA_SLAB_WIDTH;
        let l = lane % SOA_SLAB_WIDTH;
        for r in 0..n {
            assert_eq!(
                rhs_slabs_re[s * n * SOA_SLAB_WIDTH + r * SOA_SLAB_WIDTH + l],
                rre_seq[r * stride + lane]
            );
            assert_eq!(
                rhs_slabs_im[s * n * SOA_SLAB_WIDTH + r * SOA_SLAB_WIDTH + l],
                rim_seq[r * stride + lane]
            );
        }
    }
}
