//! Sprint GM20 integration tests for cluster-tree tiled Block Low-Rank (`BlrMatrix`),
//! one-pass panel compression (`BlrBuilder`), ECO formatted-addition rounding
//! (`blr_add_lowrank`), derived `FP16`/`FP32` tile classification (`0.037` threshold),
//! and strict `FP32`-accumulated batched apply (`apply_batch_f32` / `apply_batch_f64`).

use gemmstone_core::{MemBuffer, MemStack};
use gemmstone_lowrank::{
    Admissibility, BlrBuilder, BlrOptions, BlrTilePrecision, ClusterTree,
    FP32_TILE_RATIO_THRESHOLD, blr_add_lowrank, classify_blr_tile_precision, f16_bits_to_f32,
    f32_to_f16_bits,
};
use gemmstone_matrix::Mat;

/// 3D point cloud along two separated slabs so near-field tiles have `S_k / S_ref >= 0.037`
/// (`FP32`) while far-field smooth kernel tiles have `S_k / S_ref < 0.037` (`ScaledFp16`).
fn build_3d_points(n: usize, x_shift: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let t = (i as f64) / (n.max(1) as f64);
            let x = x_shift + 40.0 * t;
            let y = 0.4 * (t * 19.0).sin();
            let z = 0.4 * (t * 13.0).cos();
            [x, y, z]
        })
        .collect()
}

#[inline]
fn eval_laplace_kernel(p: [f64; 3], q: [f64; 3]) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    1.0 / (0.25 + r2).sqrt()
}

fn matmul_dense_f64(a: &Mat<f64>, x: &Mat<f64>) -> Mat<f64> {
    let (m, k) = a.shape();
    let n = x.ncols();
    let mut y = Mat::zeros(m, n);

    for j in 0..n {
        for i in 0..m {
            let mut acc = 0.0_f64;

            for q in 0..k {
                acc = a[(i, q)].mul_add(x[(q, j)], acc);
            }

            y[(i, j)] = acc;
        }
    }

    y
}

fn rel_frob_error_f64(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let (m, n) = a.shape();
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for j in 0..n {
        for i in 0..m {
            let d = a[(i, j)] - b[(i, j)];
            diff_sq += d * d;
            ref_sq += b[(i, j)] * b[(i, j)];
        }
    }

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / ref_sq.sqrt()
    }
}

fn rel_frob_error_f32_vs_f64(a: &Mat<f32>, b: &Mat<f64>) -> f64 {
    let (m, n) = a.shape();
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for j in 0..n {
        for i in 0..m {
            let d = f64::from(a[(i, j)]) - b[(i, j)];
            diff_sq += d * d;
            ref_sq += b[(i, j)] * b[(i, j)];
        }
    }

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / ref_sq.sqrt()
    }
}

#[test]
fn blr_derived_precision_threshold_and_ieee_fp16_roundtrip() {
    let s_ref = 100.0;

    assert_eq!(
        classify_blr_tile_precision(s_ref * FP32_TILE_RATIO_THRESHOLD, s_ref),
        BlrTilePrecision::Fp32
    );
    assert_eq!(
        classify_blr_tile_precision(s_ref * (FP32_TILE_RATIO_THRESHOLD + 1e-6), s_ref),
        BlrTilePrecision::Fp32
    );
    assert_eq!(
        classify_blr_tile_precision(s_ref * (FP32_TILE_RATIO_THRESHOLD - 1e-6), s_ref),
        BlrTilePrecision::ScaledFp16
    );
    assert_eq!(
        classify_blr_tile_precision(0.0, s_ref),
        BlrTilePrecision::ScaledFp16
    );

    // IEEE-754 binary16 edge cases and precision checks.
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(0.0)), 0.0);
    assert_eq!(
        f16_bits_to_f32(f32_to_f16_bits(-0.0)).to_bits(),
        (-0.0_f32).to_bits()
    );
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1.0)), 1.0);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(-2.5)), -2.5);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(1e10)), 65504.0);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(-1e10)), -65504.0);
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
    assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());

    // Subnormal binary16 (`< 2^-14`): absolute error bounded by 0.5 * 2^-24.
    let sub_val = 1e-5_f32;
    let sub_rt = f16_bits_to_f32(f32_to_f16_bits(sub_val));
    assert!(
        (sub_rt - sub_val).abs() <= 0.5 * 2.0_f32.powi(-24) + 1e-12,
        "subnormal f16 roundtrip for {sub_val}: got {sub_rt}"
    );

    // Normal binary16 (`>= 2^-14`): relative error bounded by 2^-11 (~4.88e-4).
    for &val in &[1e-4_f32, 3e-4, 0.1234, -0.9876, 42.25, 1024.0] {
        let rt = f16_bits_to_f32(f32_to_f16_bits(val));
        let rel = (rt - val).abs() / val.abs();
        assert!(
            rel <= 5e-4,
            "normal f16 roundtrip for {val}: got {rt} (rel={rel:e})"
        );
    }
}

#[test]
fn blr_one_pass_panel_compression_mixed_precision_and_eco_addition() {
    let m = 192usize;
    let j = 160usize;
    let row_pts = build_3d_points(m, 0.0);
    let col_pts = build_3d_points(j, 0.15);

    let row_tree = ClusterTree::from_points_3d(&row_pts, 24).expect("row ClusterTree");
    let col_tree = ClusterTree::from_points_3d(&col_pts, 24).expect("col ClusterTree");

    let eps = 1e-4;
    let opts = BlrOptions::default()
        .with_tile_size(24)
        .with_tolerance(eps)
        .with_admissibility(Admissibility::Strong { eta: 1.0 });

    // One-pass panel-streaming build via lazy kernel evaluator (never materializes M x J).
    let blr = BlrBuilder::from_cluster_trees(&row_tree, &col_tree, opts)
        .expect("BlrBuilder")
        .build_from_kernel(|r, c| eval_laplace_kernel(row_pts[r], col_pts[c]))
        .expect("one-pass BLR compression");

    let st = blr.stats();
    assert_eq!(st.nrows, m);
    assert_eq!(st.ncols, j);
    assert!(
        st.low_rank_tiles > 0,
        "expected compressed low-rank tiles: {st:?}"
    );
    assert!(st.fp32_tiles > 0, "expected FP32 tiles: {st:?}");
    assert!(st.fp16_tiles > 0, "expected ScaledFp16 tiles: {st:?}");
    assert!(
        st.compression_ratio > 1.5,
        "expected compression > 1.5x: {st:?}"
    );

    // Dense FP64 ground truth for verification.
    let dense_ref = Mat::from_fn(m, j, |r, c| eval_laplace_kernel(row_pts[r], col_pts[c]));
    let approx_dense = blr.to_dense_f64();
    let mat_err = rel_frob_error_f64(&approx_dense, &dense_ref);
    assert!(
        mat_err <= 20.0 * eps,
        "BLR matrix approximation error {mat_err:e} exceeded bound"
    );

    // Verify zero-alloc batched apply in both FP64 and derived FP16/FP32 -> FP32 accumulation.
    let batch = 7usize;
    let x_f64 = Mat::from_fn(j, batch, |r, b| {
        ((r * 13 + b * 7) as f64 * 0.17).sin() + 0.25 * ((r + b) as f64 * 0.09).cos()
    });
    let x_f32 = Mat::from_fn(j, batch, |r, b| x_f64[(r, b)] as f32);
    let y_ref = matmul_dense_f64(&dense_ref, &x_f64);

    let mut y_f64 = Mat::zeros(m, batch);
    let mut buf_f64 = MemBuffer::new(blr.apply_batch_scratch_req_f64(batch));
    blr.apply_batch_f64(x_f64.view(), y_f64.view_mut(), MemStack::new(&mut buf_f64))
        .expect("apply_batch_f64");
    let err_f64 = rel_frob_error_f64(&y_f64, &y_ref);
    assert!(err_f64 <= 15.0 * eps, "apply_batch_f64 error {err_f64:e}");

    let mut y_f32 = Mat::zeros(m, batch);
    let mut buf_f32 = MemBuffer::new(blr.apply_batch_scratch_req_f32(batch));
    blr.apply_batch_f32(x_f32.view(), y_f32.view_mut(), MemStack::new(&mut buf_f32))
        .expect("apply_batch_f32");
    let err_f32 = rel_frob_error_f32_vs_f64(&y_f32, &y_ref);
    assert!(
        err_f32 <= 20.0 * eps,
        "apply_batch_f32 (derived FP16/FP32 -> strict FP32) error {err_f32:e}"
    );

    // ECO formatted-addition rounding: `blr <- blr + U * V^T` maintaining tolerance `eps`.
    let eco_rank = 4usize;
    let u_eco = Mat::from_fn(m, eco_rank, |r, q| {
        0.15 * (((r + 1) * (q + 2)) as f64 * 0.05).sin()
    });
    let v_eco = Mat::from_fn(j, eco_rank, |c, q| {
        0.15 * (((c + 3) * (q + 1)) as f64 * 0.07).cos()
    });

    let mut blr_eco = blr.clone();
    blr_add_lowrank(&mut blr_eco, u_eco.view(), v_eco.view(), None).expect("blr_add_lowrank");

    let mut dense_eco_ref = dense_ref.clone();

    for r in 0..m {
        for c in 0..j {
            let mut delta = 0.0_f64;

            for q in 0..eco_rank {
                delta += u_eco[(r, q)] * v_eco[(c, q)];
            }

            dense_eco_ref[(r, c)] += delta;
        }
    }

    let y_eco_ref = matmul_dense_f64(&dense_eco_ref, &x_f64);
    let mut y_eco_f32 = Mat::zeros(m, batch);
    let mut buf_eco = MemBuffer::new(blr_eco.apply_batch_scratch_req_f32(batch));
    blr_eco
        .apply_batch_f32(
            x_f32.view(),
            y_eco_f32.view_mut(),
            MemStack::new(&mut buf_eco),
        )
        .expect("ECO apply_batch_f32");

    let err_eco = rel_frob_error_f32_vs_f64(&y_eco_f32, &y_eco_ref);
    assert!(
        err_eco <= 25.0 * eps,
        "ECO formatted-addition apply_batch_f32 error {err_eco:e}"
    );
}
