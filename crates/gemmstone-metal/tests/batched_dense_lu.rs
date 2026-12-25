//! Tests for `MetalBatchedDenseLu` in both `Fp32` and `DoubleSingle` (~48-bit) precision,
//! covering partial pivoting, multi-RHS solves, singular lane detection, and GPU/CPU parity.

use gemmstone_metal::{BatchedDensePrecision, MetalBatchedDenseLu};

#[test]
fn batched_dense_lu_pivoted_multi_rhs_fp32_ds_and_singular_lane_detection() {
    let engine = MetalBatchedDenseLu::new();
    let n = 8usize;
    let nrhs = 3usize;
    let batch = 64usize;
    let nn = n * n;
    let nr = n * nrhs;

    let mut matrices_f64 = vec![0.0_f64; batch * nn];
    let mut x_true_f64 = vec![0.0_f64; batch * nr];
    let mut rhs_f64 = vec![0.0_f64; batch * nr];

    let singular_lane = 17usize;
    for t in 0..batch {
        // Build non-diagonally-dominant systems requiring partial row pivoting (zero diagonals!).
        for r in 0..n {
            for c in 0..n {
                let val = if t == singular_lane && r == 3 {
                    0.0
                } else if (r + 1) % n == c {
                    // Shifted permutation-like dominant off-diagonal forcing pivoting on every step!
                    4.0 + 0.03 * (t as f64) + 0.1 * (r as f64)
                } else if r == c && r % 2 == 0 {
                    0.0
                } else {
                    (((t * 5 + r * 7 + c * 3) % 13) as f64 - 6.0) * 0.15
                };
                matrices_f64[t * nn + r * n + c] = val;
            }
        }

        for col in 0..nrhs {
            for r in 0..n {
                x_true_f64[t * nr + col * n + r] =
                    ((t * 3 + col * 5 + r * 11) as f64 * 0.31).sin() + 0.25;
            }
            for r in 0..n {
                let mut sum = 0.0_f64;
                for c in 0..n {
                    sum += matrices_f64[t * nn + r * n + c] * x_true_f64[t * nr + col * n + c];
                }
                rhs_f64[t * nr + col * n + r] = sum;
            }
        }
    }

    // 1. DoubleSingle (~48-bit) f64 batch solve.
    let mut rhs_ds = rhs_f64.clone();
    let mut ok_ds = vec![false; batch];
    let rep_ds = engine
        .factor_and_solve_f64(
            n,
            nrhs,
            batch,
            &matrices_f64,
            &mut rhs_ds,
            BatchedDensePrecision::DoubleSingle,
            1e-12,
            &mut ok_ds,
        )
        .unwrap();

    assert_eq!(rep_ds.stable_lanes, batch - 1);
    assert_eq!(rep_ds.precision, BatchedDensePrecision::DoubleSingle);
    assert!(!ok_ds[singular_lane]);

    for t in 0..batch {
        if t == singular_lane {
            continue;
        }
        assert!(ok_ds[t], "DS lane {t} unexpectedly failed");
        for idx in 0..nr {
            let err = (rhs_ds[t * nr + idx] - x_true_f64[t * nr + idx]).abs();
            assert!(
                err < 1e-11,
                "DS lane {t} idx {idx} err={err:e} (used_metal={})",
                rep_ds.used_metal
            );
        }
    }

    // 2. Fp32 batch solve.
    let matrices_f32: Vec<f32> = matrices_f64.iter().map(|&v| v as f32).collect();
    let mut rhs_f32: Vec<f32> = rhs_f64.iter().map(|&v| v as f32).collect();
    let mut ok_f32 = vec![false; batch];
    let rep_f32 = engine
        .factor_and_solve_f32(
            n,
            nrhs,
            batch,
            &matrices_f32,
            &mut rhs_f32,
            1e-6,
            &mut ok_f32,
        )
        .unwrap();

    assert_eq!(rep_f32.stable_lanes, batch - 1);
    assert_eq!(rep_f32.precision, BatchedDensePrecision::Fp32);
    assert!(!ok_f32[singular_lane]);

    for t in 0..batch {
        if t == singular_lane {
            continue;
        }
        assert!(ok_f32[t], "FP32 lane {t} unexpectedly failed");
        for idx in 0..nr {
            let err = (rhs_f32[t * nr + idx] as f64 - x_true_f64[t * nr + idx]).abs();
            assert!(
                err < 1e-4,
                "FP32 lane {t} idx {idx} err={err:e} (used_metal={})",
                rep_f32.used_metal
            );
        }
    }

    // 3. When Metal GPU is active, also exercise zero-copy SharedMetalBuffer factor + solve split.
    if engine.is_using_metal() {
        assert!(rep_ds.used_metal);
        assert!(rep_f32.used_metal);

        let ctx = gemmstone_metal::MetalContext::global().expect("metal context");
        let stride = batch.next_multiple_of(32);
        let mut a_buf = ctx.alloc_shared_bytes(nn * stride * 4).unwrap();
        let mut piv_buf = ctx.alloc_shared_bytes(n * stride * 4).unwrap();
        let mut rhs_buf = ctx.alloc_shared_bytes(nr * stride * 4).unwrap();
        let mut status_buf = ctx.alloc_shared_bytes(batch * 4).unwrap();

        {
            let a_soa = a_buf.as_mut_slice::<f32>(nn * stride);
            for t in 0..batch {
                for idx in 0..nn {
                    a_soa[idx * stride + t] = matrices_f32[t * nn + idx];
                }
            }
            let r_soa = rhs_buf.as_mut_slice::<f32>(nr * stride);
            for t in 0..batch {
                for idx in 0..nr {
                    r_soa[idx * stride + t] = rhs_f64[t * nr + idx] as f32;
                }
            }
        }

        engine
            .factor_buffers_f32(
                &mut a_buf,
                &mut piv_buf,
                &mut status_buf,
                n,
                batch,
                stride,
                1e-6,
            )
            .unwrap();
        engine
            .solve_buffers_f32(
                &a_buf,
                &piv_buf,
                &mut rhs_buf,
                &mut status_buf,
                n,
                nrhs,
                batch,
                stride,
                1e-6,
            )
            .unwrap();

        let status = status_buf.as_slice::<u32>(batch);
        let r_soa = rhs_buf.as_slice::<f32>(nr * stride);
        assert_eq!(status[singular_lane], 0);
        for t in 0..batch {
            if t == singular_lane {
                continue;
            }
            assert_eq!(status[t], 1);
            for idx in 0..nr {
                let err = (r_soa[idx * stride + t] as f64 - x_true_f64[t * nr + idx]).abs();
                assert!(err < 1e-4, "split buffer lane {t} idx {idx} err={err:e}");
            }
        }
    }
}
