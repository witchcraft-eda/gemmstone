//! Sprint GM20 live Apple Silicon Metal tests for [`MetalBlrApply`] (zero-copy UMA batched apply
//! of cluster-tree tiled `BlrMatrix` with derived `FP16`/`FP32` tiles and strict IEEE `FP32`
//! accumulation, verified under `MTL_DEBUG_LAYER=1` against `FP64` dense reference).

#![cfg(feature = "lowrank")]

use cauldrun_metal::MetalContext;
use gemmstone_core::{MatrixView, MatrixViewMut, MemBuffer, MemStack};
use gemmstone_lowrank::{Admissibility, BlrBuilder, BlrOptions, ClusterTree, blr_add_lowrank};
use gemmstone_metal::MetalBlrApply;

fn build_3d_points(n: usize, x_shift: f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let t = (i as f64) / (n.max(1) as f64);
            let x = x_shift + 45.0 * t;
            let y = 0.35 * (t * 17.0).sin();
            let z = 0.35 * (t * 11.0).cos();
            [x, y, z]
        })
        .collect()
}

#[inline]
fn eval_kernel(p: [f64; 3], q: [f64; 3]) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    1.0 / (0.20 + dx * dx + dy * dy + dz * dz).sqrt()
}

fn rel_frob_f32_vs_f64(got: &[f32], expected: &[f64]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&g, &e) in got.iter().zip(expected.iter()) {
        let d = f64::from(g) - e;
        diff_sq += d * d;
        ref_sq += e * e;
    }

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / ref_sq.sqrt()
    }
}

#[test]
fn metal_blr_apply_uma_mixed_fp16_fp32_strict_fp32_accum_vs_fp64_reference() {
    let m = 256usize;
    let j = 224usize;
    let row_pts = build_3d_points(m, 0.0);
    let col_pts = build_3d_points(j, 0.12);

    let row_tree = ClusterTree::from_points_3d(&row_pts, 32).expect("row ClusterTree");
    let col_tree = ClusterTree::from_points_3d(&col_pts, 32).expect("col ClusterTree");
    let eps = 1e-4;
    let opts = BlrOptions::default()
        .with_tile_size(32)
        .with_tolerance(eps)
        .with_admissibility(Admissibility::Strong { eta: 1.0 });

    let mut blr = BlrBuilder::from_cluster_trees(&row_tree, &col_tree, opts)
        .expect("BlrBuilder")
        .build_from_kernel(|r, c| eval_kernel(row_pts[r], col_pts[c]))
        .expect("one-pass BLR compression");

    // Also fold a rank-3 ECO update before uploading to Metal UMA.
    let eco_rank = 3usize;
    let mut u_eco = vec![0.0_f64; m * eco_rank];
    let mut v_eco = vec![0.0_f64; j * eco_rank];

    for q in 0..eco_rank {
        for r in 0..m {
            u_eco[q * m + r] = 0.12 * (((r + 1) * (q + 2)) as f64 * 0.04).sin();
        }

        for c in 0..j {
            v_eco[q * j + c] = 0.12 * (((c + 3) * (q + 1)) as f64 * 0.06).cos();
        }
    }

    let u_view = MatrixView::from_col_major(&u_eco, m, eco_rank).expect("u_view");
    let v_view = MatrixView::from_col_major(&v_eco, j, eco_rank).expect("v_view");
    blr_add_lowrank(&mut blr, u_view, v_view, None).expect("ECO update");

    let blr_stats = blr.stats();
    assert!(
        blr_stats.fp32_tiles > 0 && blr_stats.fp16_tiles > 0,
        "expected both FP32 and ScaledFp16 tiles: {blr_stats:?}"
    );

    let mut engine = MetalBlrApply::new(&blr).expect("MetalBlrApply::new");
    let metal_available = MetalContext::global().is_some();
    assert_eq!(engine.is_using_metal(), metal_available);

    // Dense FP64 ground truth (kernel + ECO rank-3 update).
    let mut dense_ref = vec![0.0_f64; m * j];

    for c in 0..j {
        for r in 0..m {
            let mut val = eval_kernel(row_pts[r], col_pts[c]);

            for q in 0..eco_rank {
                val += u_eco[q * m + r] * v_eco[q * j + c];
            }

            dense_ref[c * m + r] = val;
        }
    }

    for &batch in &[1usize, 8, 17] {
        let mut x_f64 = vec![0.0_f64; j * batch];
        let mut x_f32 = vec![0.0_f32; j * batch];

        for b in 0..batch {
            for c in 0..j {
                let v = ((c * 11 + b * 7) as f64 * 0.13).sin()
                    + 0.3 * ((c + b * 3) as f64 * 0.07).cos();
                x_f64[b * j + c] = v;
                x_f32[b * j + c] = v as f32;
            }
        }

        // Exact FP64 reference `Y_ref = A * X`.
        let mut y_ref = vec![0.0_f64; m * batch];

        for b in 0..batch {
            for c in 0..j {
                let xc = x_f64[b * j + c];

                for r in 0..m {
                    y_ref[b * m + r] = dense_ref[c * m + r].mul_add(xc, y_ref[b * m + r]);
                }
            }
        }

        let x_view = MatrixView::from_col_major(&x_f32, j, batch).expect("x_view");
        let mut y_gpu = vec![0.0_f32; m * batch];
        let y_gpu_view = MatrixViewMut::from_col_major(&mut y_gpu, m, batch).expect("y_gpu_view");

        let stats = engine
            .apply_batch_f32(x_view, y_gpu_view)
            .expect("MetalBlrApply::apply_batch_f32");

        assert_eq!(stats.nrows, m);
        assert_eq!(stats.ncols, j);
        assert_eq!(stats.batch, batch);
        assert_eq!(stats.used_gpu, metal_available);
        assert!(stats.fp32_tiles > 0 && stats.fp16_tiles > 0);

        // Verify strict FP32 accumulation matches FP64 reference within prescribed tolerance.
        let err_vs_f64 = rel_frob_f32_vs_f64(&y_gpu, &y_ref);
        assert!(
            err_vs_f64 <= 25.0 * eps,
            "MetalBlrApply batch={batch} error vs FP64 {err_vs_f64:e} exceeded 25*eps"
        );

        // Verify bit-level near-exact parity between GPU Metal and CPU `BlrMatrix::apply_batch_f32`.
        let mut y_cpu = vec![0.0_f32; m * batch];
        let mut cpu_buf = MemBuffer::new(blr.apply_batch_scratch_req_f32(batch));
        blr.apply_batch_f32(
            x_view,
            MatrixViewMut::from_col_major(&mut y_cpu, m, batch).expect("y_cpu_view"),
            MemStack::new(&mut cpu_buf),
        )
        .expect("CPU apply_batch_f32");

        let y_cpu_f64: Vec<f64> = y_cpu.iter().map(|&v| f64::from(v)).collect();
        let gpu_vs_cpu = rel_frob_f32_vs_f64(&y_gpu, &y_cpu_f64);
        assert!(
            gpu_vs_cpu < 1e-5,
            "MetalBlrApply vs CPU apply_batch_f32 parity diff {gpu_vs_cpu:e}"
        );
    }
}
