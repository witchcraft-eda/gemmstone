//! Integration tests for `GM27` randomized & parallel tensor decompositions:
//! - `tt_rand_round` (Al Daas–Ballard–Grigori–Kumar–Rouse, $O(d n r^2 r_{\text{out}})$) across
//!   `Rademacher` and `Gaussian` sketches, adaptive tolerance, fixed rank, and `Complex64`.
//! - `randomized_st_hosvd` across explicit ranks, adaptive tolerance, and `Complex64`.
//! - Parallel `contract` / `contract_into`, `unfold_par` / `fold_par`, `mode_product_par` /
//!   `mode_product_into`, and `contract_tt_cores_par` / `contract_tt_cores_into`.

use gemmstone_core::{Complex64, Executor};
use gemmstone_matrix::Mat;
use gemmstone_tensor::{
    RandomizedTuckerOptions, Tensor, TensorContractWorkspace, TensorTrain, TtOptions,
    TtRandRoundOptions, TtSketchKind, contract, contract_into, contract_tt_cores_into,
    contract_tt_cores_par, fold_par, mode_product_into, mode_product_par, randomized_st_hosvd,
    st_hosvd, tt_rand_round, unfold_par,
};

/// Construct a smooth rank-`r` Tensor-Train of order `d` and mode size `n` with exact low rank.
fn build_smooth_tt(d: usize, n: usize, r: usize, phase: f64) -> TensorTrain<f64> {
    let mut cores = Vec::with_capacity(d);

    for k in 0..d {
        let rl = if k == 0 { 1 } else { r };
        let rr = if k + 1 == d { 1 } else { r };
        let core = Tensor::from_fn(&[rl, n, rr], |idx| {
            let a = idx[0] as f64;
            let i = idx[1] as f64;
            let b = idx[2] as f64;
            let decay = 1.0 / (1.0 + 0.35 * (a + b));
            let arg = phase + (k as f64 + 1.0) * 0.27 * (i + 1.0) + 0.41 * a - 0.19 * b;
            decay * arg.sin() / ((n as f64).sqrt())
        });
        cores.push(core);
    }

    TensorTrain::from_cores(cores).unwrap()
}

/// Compute exact relative Frobenius error `||a - b||_F / ||a||_F` in TT format via `add` +
/// `frobenius_norm` without materializing the dense `n^d` tensor.
fn tt_relative_error(exact: &TensorTrain<f64>, approx: &TensorTrain<f64>) -> f64 {
    let diff = exact.add(&approx.scale(-1.0)).unwrap();
    let diff_norm = diff.frobenius_norm().unwrap();
    let ref_norm = exact.frobenius_norm().unwrap();

    if ref_norm == 0.0 {
        diff_norm
    } else {
        diff_norm / ref_norm
    }
}

#[test]
fn tt_rand_round_matches_exact_tt_sum_to_1e_10_across_sketches_and_complex() {
    // Sum 12 shifted copies of a rank-4 TT (total inflated bond rank = 48, true rank = 4) across
    // order d = 6, mode dimension n = 12 (dense size = 2,985,984 entries — never materialized!).
    let d = 6usize;
    let n = 12usize;
    let base = build_smooth_tt(d, n, 4, 0.3);
    let mut sum_tt = base.scale(1.0);

    for m in 1..12usize {
        let coeff = 1.0 / ((m + 1) as f64);
        sum_tt = sum_tt.add(&base.scale(coeff)).unwrap();
    }

    assert_eq!(sum_tt.internal_ranks(), vec![48; d - 1]);

    let exec = Executor::Seq;

    // 1. Rademacher sketch with tolerance only (adaptive sketch width!).
    let rr_rad = tt_rand_round(
        &sum_tt,
        TtRandRoundOptions::default()
            .with_tolerance(1e-11)
            .with_sketch(TtSketchKind::Rademacher)
            .with_oversampling(8)
            .with_initial_sketch_rank(10),
        exec,
    )
    .unwrap();
    let err_rad = tt_relative_error(&sum_tt, &rr_rad);
    assert!(
        err_rad <= 1e-10,
        "Rademacher adaptive tt_rand_round error {err_rad:e} > 1e-10 (ranks={:?})",
        rr_rad.internal_ranks()
    );
    assert!(
        rr_rad.internal_ranks().iter().all(|&r| r <= 6),
        "Expected compressed ranks <= 6, got {:?}",
        rr_rad.internal_ranks()
    );

    // 2. Gaussian sketch with explicit max_rank + tolerance.
    let rr_gauss = sum_tt
        .rand_round(
            TtRandRoundOptions::default()
                .with_max_rank(6)
                .with_tolerance(1e-11)
                .with_sketch(TtSketchKind::Gaussian)
                .with_oversampling(8),
            exec,
        )
        .unwrap();
    let err_gauss = tt_relative_error(&sum_tt, &rr_gauss);
    assert!(
        err_gauss <= 1e-10,
        "Gaussian tt_rand_round error {err_gauss:e} > 1e-10"
    );

    // 3. Compare directly against deterministic TT-round on a sum of 4 distinct rank-3 TTs
    //    (true rank = 12, inflated = 36 by summing 3 copies of each).
    let t1 = build_smooth_tt(5, 10, 3, 0.1);
    let t2 = build_smooth_tt(5, 10, 3, 1.3);
    let t3 = build_smooth_tt(5, 10, 3, 2.7);
    let distinct = t1.add(&t2).unwrap().add(&t3).unwrap();
    let inflated = distinct
        .add(&distinct.scale(0.5))
        .unwrap()
        .add(&distinct.scale(-0.25))
        .unwrap();
    assert_eq!(inflated.internal_ranks(), vec![27; 4]);

    let det = inflated
        .round(TtOptions::default().with_tolerance(1e-11))
        .unwrap();
    let rnd = tt_rand_round(
        &inflated,
        TtRandRoundOptions::default()
            .with_tolerance(1e-11)
            .with_oversampling(8),
        exec,
    )
    .unwrap();
    let err_rnd = tt_relative_error(&inflated, &rnd);
    assert!(
        err_rnd <= 1e-10,
        "Multi-component tt_rand_round error {err_rnd:e} > 1e-10 (det_ranks={:?}, rnd_ranks={:?})",
        det.internal_ranks(),
        rnd.internal_ranks()
    );
    assert_eq!(rnd.internal_ranks(), det.internal_ranks());

    // 4. Complex64 randomized TT rounding.
    let c_cores: Vec<Tensor<Complex64>> = (0..4)
        .map(|k| {
            let rl = if k == 0 { 1 } else { 3 };
            let rr = if k == 3 { 1 } else { 3 };
            Tensor::from_fn(&[rl, 6, rr], |idx| {
                let re = ((idx[0] + idx[1] * 2 + k) as f64 * 0.37).cos();
                let im = ((idx[2] + idx[1] + 2 * k) as f64 * 0.29).sin();
                Complex64::new(re, im)
            })
        })
        .collect();
    let c_tt = TensorTrain::from_cores(c_cores).unwrap();
    let c_sum = c_tt
        .add(&c_tt.scale(Complex64::new(0.5, -0.3)))
        .unwrap()
        .add(&c_tt.scale(Complex64::new(-0.2, 0.7)))
        .unwrap();
    let c_rr = tt_rand_round(
        &c_sum,
        TtRandRoundOptions::default()
            .with_tolerance(1e-11)
            .with_oversampling(6),
        exec,
    )
    .unwrap();
    let c_dense_ref = c_sum.to_tensor().unwrap();
    let c_dense_rnd = c_rr.to_tensor().unwrap();
    assert!(c_dense_ref.relative_error(&c_dense_rnd).unwrap() <= 1e-10);
    assert!(c_rr.internal_ranks().iter().all(|&r| r <= 4));
}

#[test]
fn randomized_st_hosvd_achieves_1e_10_accuracy_on_real_and_complex_tensors() {
    // Construct an exact multilinear rank-(4, 5, 4) 3-way tensor of shape [28, 32, 26].
    let core_true = Tensor::from_fn(&[4, 5, 4], |idx| {
        let a = (idx[0] + 1) as f64;
        let b = (idx[1] + 1) as f64;
        let c = (idx[2] + 1) as f64;
        (a * b * 0.73).sin() + (b * c * 0.51).cos() + 1.5 / (1.0 + a * c + 0.3 * b * b)
    });
    let u0 = Mat::from_fn(28, 4, |r, c| {
        (((r + 1) as f64) * ((c + 1) as f64) * 0.17 + 0.3 * (c as f64)).cos()
    });
    let u1 = Mat::from_fn(32, 5, |r, c| {
        (((r + 1) as f64) * ((c + 1) as f64) * 0.13 + 0.5 * (c as f64)).sin()
    });
    let u2 = Mat::from_fn(26, 4, |r, c| {
        (((r + 1) as f64) * ((c + 1) as f64) * 0.19 + 0.7 * (c as f64)).cos()
    });
    let tensor = core_true
        .multi_mode_product(&[u0.view(), u1.view(), u2.view()])
        .unwrap();

    let exec = Executor::Seq;

    // 1. Fixed multilinear ranks.
    let rand_fixed = randomized_st_hosvd(
        &tensor,
        RandomizedTuckerOptions::default()
            .with_ranks(vec![4, 5, 4])
            .with_oversampling(6)
            .with_power_iters(1),
        exec,
    )
    .unwrap();
    let err_fixed = tensor
        .relative_error(&rand_fixed.reconstruct().unwrap())
        .unwrap();
    assert!(
        err_fixed <= 1e-10,
        "randomized_st_hosvd fixed-rank error {err_fixed:e} > 1e-10"
    );
    assert_eq!(rand_fixed.ranks(), &[4, 5, 4]);

    // 2. Adaptive tolerance without explicit ranks.
    let rand_tol = randomized_st_hosvd(
        &tensor,
        RandomizedTuckerOptions::default()
            .with_tolerance(1e-11)
            .with_oversampling(6)
            .with_power_iters(1)
            .with_initial_sketch_rank(6),
        exec,
    )
    .unwrap();
    let err_tol = tensor
        .relative_error(&rand_tol.reconstruct().unwrap())
        .unwrap();
    assert!(
        err_tol <= 1e-10,
        "randomized_st_hosvd adaptive-tolerance error {err_tol:e} > 1e-10"
    );
    assert_eq!(rand_tol.ranks(), &[4, 5, 4]);

    // Compare with deterministic st_hosvd.
    let det = st_hosvd(
        &tensor,
        gemmstone_tensor::TuckerOptions::default().with_tolerance(1e-11),
    )
    .unwrap();
    assert_eq!(rand_tol.ranks(), det.ranks());

    // Verify factor orthonormality U^(k)^T U^(k) = I.
    for f in rand_tol.factors() {
        let r = f.ncols();
        let m = f.nrows();

        for j in 0..r {
            for i in 0..r {
                let mut dot = 0.0_f64;

                for row in 0..m {
                    dot += f[(row, i)] * f[(row, j)];
                }

                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() <= 1e-11);
            }
        }
    }

    // 3. Complex64 3-way tensor with smooth decay.
    let c_core = Tensor::from_fn(&[3, 4, 3], |idx| {
        Complex64::new(
            ((idx[0] + 2 * idx[1] + idx[2] + 1) as f64 * 0.31).cos(),
            ((idx[0] * 3 + idx[2] + 1) as f64 * 0.27).sin(),
        )
    });
    let cu0 = Mat::from_fn(16, 3, |r, c| {
        Complex64::new(
            ((r + c) as f64 * 0.2).cos(),
            ((r * 2 + c) as f64 * 0.15).sin(),
        )
    });
    let cu1 = Mat::from_fn(18, 4, |r, c| {
        Complex64::new(
            ((r + c * 3) as f64 * 0.17).sin(),
            ((r + c) as f64 * 0.23).cos(),
        )
    });
    let cu2 = Mat::from_fn(14, 3, |r, c| {
        Complex64::new(
            ((r * 2 + c) as f64 * 0.19).cos(),
            ((r + c * 2) as f64 * 0.11).sin(),
        )
    });
    let c_tensor = c_core
        .multi_mode_product(&[cu0.view(), cu1.view(), cu2.view()])
        .unwrap();

    let c_rand = randomized_st_hosvd(
        &c_tensor,
        RandomizedTuckerOptions::default()
            .with_tolerance(1e-11)
            .with_oversampling(6)
            .with_power_iters(1)
            .with_initial_sketch_rank(5),
        exec,
    )
    .unwrap();
    assert!(
        c_tensor
            .relative_error(&c_rand.reconstruct().unwrap())
            .unwrap()
            <= 1e-10
    );
}

#[test]
fn parallel_contractions_unfold_fold_mode_products_and_tt_cores_match_exact() {
    let exec = Executor::Seq;

    // 1. Unfold / fold round-trip & agreement with Tensor::unfold / Tensor::fold across all modes.
    let shape = [5usize, 7, 6, 4];
    let x = Tensor::from_fn(&shape, |idx| {
        ((idx[0] * 13 + idx[1] * 7 + idx[2] * 3 + idx[3] + 1) as f64 * 0.19).sin()
    });

    for mode in 0..shape.len() {
        let u_seq = x.unfold(mode).unwrap();
        let u_par = unfold_par(&x, mode, exec).unwrap();
        assert_eq!(u_seq, u_par);

        let f_par = fold_par(u_par.view(), mode, &shape, exec).unwrap();
        assert_eq!(x, f_par);
    }

    // 2. Slab-batched mode_product_par / mode_product_into vs Tensor::mode_product on leading,
    //    interior, and trailing modes!
    for mode in 0..shape.len() {
        let r = 4usize;
        let factor = Mat::from_fn(r, shape[mode], |i, j| {
            ((i * 5 + j * 3 + 1) as f64 * 0.27).cos()
        });
        let y_ref = x.mode_product(mode, factor.view()).unwrap();
        let y_par = mode_product_par(&x, mode, factor.view(), exec).unwrap();
        assert!(
            y_ref.relative_error(&y_par).unwrap() <= 1e-13,
            "mode_product_par mismatch on mode {mode}"
        );

        let mut y_into = Tensor::zeros(y_ref.shape());
        let mut ws = TensorContractWorkspace::for_mode_product(&shape, mode, r, exec).unwrap();
        mode_product_into(&x, mode, factor.view(), &mut y_into, &mut ws, exec).unwrap();
        assert!(y_ref.relative_error(&y_into).unwrap() <= 1e-13);
    }

    // 3. General multi-axis tensor contraction (both direct zero-copy AND permuted axes!).
    let a = Tensor::from_fn(&[4, 5, 6, 3], |idx| {
        ((idx[0] + 2 * idx[1] + 3 * idx[2] + 5 * idx[3]) as f64 * 0.17).sin()
    });
    let b = Tensor::from_fn(&[6, 3, 7, 2], |idx| {
        ((idx[0] * 3 + idx[1] + 2 * idx[2] + idx[3]) as f64 * 0.23).cos()
    });

    // Direct zero-copy fast path: axes_a = [2, 3], axes_b = [0, 1].
    let c_direct = contract(&a, &[2, 3], &b, &[0, 1], exec).unwrap();
    assert_eq!(c_direct.shape(), &[4, 5, 7, 2]);

    // Naive reference check for direct contraction.
    let c_ref = Tensor::from_fn(&[4, 5, 7, 2], |idx| {
        let mut acc = 0.0_f64;

        for k0 in 0..6 {
            for k1 in 0..3 {
                acc += a[&[idx[0], idx[1], k0, k1][..]] * b[&[k0, k1, idx[2], idx[3]][..]];
            }
        }

        acc
    });
    assert!(c_ref.relative_error(&c_direct).unwrap() <= 1e-13);

    // Permuted contraction path: contract axes_a = [1, 3] (dims 5, 3) with axes_b = [2, 0] of b2.
    let b2 = Tensor::from_fn(&[3, 4, 5, 2], |idx| {
        ((idx[0] + 5 * idx[1] + 2 * idx[2] + idx[3]) as f64 * 0.31).sin()
    });
    let c_perm = contract(&a, &[1, 3], &b2, &[2, 0], exec).unwrap();
    assert_eq!(c_perm.shape(), &[4, 6, 4, 2]);

    let c_perm_ref = Tensor::from_fn(&[4, 6, 4, 2], |idx| {
        let mut acc = 0.0_f64;

        for k0 in 0..5 {
            for k1 in 0..3 {
                acc += a[&[idx[0], k0, idx[1], k1][..]] * b2[&[k1, idx[2], k0, idx[3]][..]];
            }
        }

        acc
    });
    assert!(c_perm_ref.relative_error(&c_perm).unwrap() <= 1e-13);

    let mut c_into = Tensor::zeros(c_perm.shape());
    let mut ws =
        TensorContractWorkspace::for_contraction(a.shape(), &[1, 3], b2.shape(), &[2, 0], exec)
            .unwrap();
    contract_into(&a, &[1, 3], &b2, &[2, 0], &mut c_into, &mut ws, exec).unwrap();
    assert!(c_perm_ref.relative_error(&c_into).unwrap() <= 1e-13);

    // 4. Batched TT core contraction.
    let g_a = Tensor::from_fn(&[4, 6, 5], |idx| {
        ((idx[0] + idx[1] * 2 + idx[2]) as f64 * 0.2).sin()
    });
    let g_b = Tensor::from_fn(&[5, 7, 3], |idx| {
        ((idx[0] * 3 + idx[1] + idx[2]) as f64 * 0.3).cos()
    });
    let merged = contract_tt_cores_par(&g_a, &g_b, exec).unwrap();
    let merged_ref = contract(&g_a, &[2], &g_b, &[0], exec).unwrap();
    assert!(merged_ref.relative_error(&merged).unwrap() <= 1e-13);

    let mut merged_into = Tensor::zeros(&[4, 6, 7, 3]);
    let mut tt_ws =
        TensorContractWorkspace::for_tt_core_contraction([4, 6, 5], [5, 7, 3], exec).unwrap();
    contract_tt_cores_into(&g_a, &g_b, &mut merged_into, &mut tt_ws, exec).unwrap();
    assert!(merged_ref.relative_error(&merged_into).unwrap() <= 1e-13);
}
