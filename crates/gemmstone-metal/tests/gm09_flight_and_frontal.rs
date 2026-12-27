//! Sprint GM09 verification tests for:
//! 1. Async double-buffered `MetalFlight` CPU↔GPU pipelining across:
//!    - `MetalBatchedDenseLu` (`factor_and_solve_pipelined_f64`, `factor_and_solve_pipelined_complex64`)
//!    - `BatchedTapedLu` (`factor_and_solve_pipelined_f64`, `factor_and_solve_pipelined_complex64`)
//!    - `MetalAmgHierarchy` & `MetalSpdSolver::solve_batch_pipelined`
//! 2. Supernodal Frontal GPU Offload (`MetalFrontalOffload`):
//!    - `N_front = 512` SPD `potrf_lower_in_place` (`DoubleSingle` & `Fp32`)
//!    - `N_front = 512` general partial-pivoted `lu_in_place` (`DoubleSingle`)
//!    - Non-multiple dimensions (`m = 517, n = 523, k = 67`) for `frontal_gemm`,
//!      `frontal_syrk_lower`, and `frontal_trsm_right_lower_trans` under `MTL_DEBUG_LAYER=1`
//!    - Seamless CPU fallback below threshold and under `CAULDRUN_DISABLE_METAL=1`.

use cauldrun_metal::MetalContext;
use gemmstone_core::{Complex, MatrixView, MatrixViewMut, ProductAccumulator};
use gemmstone_metal::{
    BatchedDenseComplexPrecision, BatchedDensePrecision, MetalBatchedDenseLu, MetalFrontalOffload,
    MetalFrontalOptions, MetalFrontalPrecision,
};

fn cpu_reference_dense_real_solve(n: usize, a_row_major: &[f64], b: &[f64]) -> Vec<f64> {
    let mut lu = a_row_major.to_vec();
    let mut x = b.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();

    for k in 0..n {
        let mut pr = k;
        let mut max_abs = lu[k * n + k].abs();
        for r in (k + 1)..n {
            let cand = lu[r * n + k].abs();
            if cand > max_abs {
                max_abs = cand;
                pr = r;
            }
        }
        piv[k] = pr;
        if pr != k {
            for c in 0..n {
                lu.swap(k * n + c, pr * n + c);
            }
        }
        let inv = 1.0 / lu[k * n + k];
        for r in (k + 1)..n {
            let l_rk = lu[r * n + k] * inv;
            lu[r * n + k] = l_rk;
            for c in (k + 1)..n {
                let u_kc = lu[k * n + c];
                lu[r * n + c] -= l_rk * u_kc;
            }
        }
    }

    for (k, &pr) in piv.iter().enumerate() {
        if pr != k {
            x.swap(k, pr);
        }
    }

    for r in 1..n {
        let mut sum = x[r];
        for c in 0..r {
            sum -= lu[r * n + c] * x[c];
        }
        x[r] = sum;
    }

    for k in (0..n).rev() {
        let mut sum = x[k];
        for c in (k + 1)..n {
            sum -= lu[k * n + c] * x[c];
        }
        x[k] = sum / lu[k * n + k];
    }

    x
}

fn cpu_reference_dense_complex_solve(
    n: usize,
    a_row_major: &[Complex<f64>],
    b: &[Complex<f64>],
) -> Vec<Complex<f64>> {
    let mut lu = a_row_major.to_vec();
    let mut x = b.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();

    for k in 0..n {
        let mut pr = k;
        let mut max_abs = lu[k * n + k].norm();
        for r in (k + 1)..n {
            let cand = lu[r * n + k].norm();
            if cand > max_abs {
                max_abs = cand;
                pr = r;
            }
        }
        piv[k] = pr;
        if pr != k {
            for c in 0..n {
                lu.swap(k * n + c, pr * n + c);
            }
        }
        let diag = lu[k * n + k];
        for r in (k + 1)..n {
            let l_rk = lu[r * n + k] / diag;
            lu[r * n + k] = l_rk;
            for c in (k + 1)..n {
                let u_kc = lu[k * n + c];
                lu[r * n + c] -= l_rk * u_kc;
            }
        }
    }

    for (k, &pr) in piv.iter().enumerate() {
        if pr != k {
            x.swap(k, pr);
        }
    }

    for r in 1..n {
        let mut sum = x[r];
        for c in 0..r {
            sum -= lu[r * n + c] * x[c];
        }
        x[r] = sum;
    }

    for k in (0..n).rev() {
        let mut sum = x[k];
        for c in (k + 1)..n {
            sum -= lu[k * n + c] * x[c];
        }
        x[k] = sum / lu[k * n + k];
    }

    x
}

#[test]
fn batched_dense_lu_pipelined_f64_overlaps_flights_and_matches_cpu_within_1e12() {
    let engine = MetalBatchedDenseLu::new();
    let n = 16usize;
    let nrhs = 3usize;
    let batch = 64usize;
    let chunk_size = 16usize;
    let nn = n * n;
    let nr = n * nrhs;
    let singular_lanes = [7usize, 39usize];

    let mut matrices = vec![0.0_f64; batch * nn];
    let mut rhs_orig = vec![0.0_f64; batch * nr];

    for t in 0..batch {
        let is_singular = singular_lanes.contains(&t);
        for r in 0..n {
            for c in 0..n {
                let val = if is_singular && r == 5 {
                    0.0
                } else if (r + 1) % n == c {
                    // Dominant shifted off-diagonal forces partial row pivoting on every step.
                    5.0 + 0.04 * (t as f64) + 0.15 * (r as f64)
                } else if r == c && r % 2 == 0 {
                    0.0
                } else {
                    (((t * 7 + r * 11 + c * 5) % 19) as f64 - 9.0) * 0.12
                };
                matrices[t * nn + r * n + c] = val;
            }
        }

        for col in 0..nrhs {
            for r in 0..n {
                rhs_orig[t * nr + col * n + r] =
                    ((t * 3 + col * 13 + r * 7) as f64 * 0.19).sin() + 0.4;
            }
        }
    }

    for precision in [
        BatchedDensePrecision::Fp32,
        BatchedDensePrecision::DoubleSingle,
    ] {
        let mut rhs = rhs_orig.clone();
        let mut ok_lanes = vec![false; batch];

        let report = engine
            .factor_and_solve_pipelined_f64(
                n,
                nrhs,
                batch,
                chunk_size,
                &matrices,
                &mut rhs,
                precision,
                1e-12,
                &mut ok_lanes,
            )
            .expect("pipelined real batched dense LU");

        assert_eq!(report.chunks_executed, 4);
        assert_eq!(report.stable_lanes, batch - singular_lanes.len());
        assert_eq!(report.total_singular_lanes, singular_lanes.len());
        assert!(
            report.max_backward_error < 1e-12,
            "precision={precision:?} max_berr={:e}",
            report.max_backward_error
        );

        if MetalContext::is_available() {
            assert!(report.used_gpu, "expected Metal GPU active");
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
        }

        for t in 0..batch {
            let expected_ok = !singular_lanes.contains(&t);
            assert_eq!(ok_lanes[t], expected_ok, "lane {t} ok mismatch");
            if !expected_ok {
                continue;
            }

            let a_t = &matrices[t * nn..(t + 1) * nn];
            for col in 0..nrhs {
                let b_col = &rhs_orig[t * nr + col * n..t * nr + (col + 1) * n];
                let x_got = &rhs[t * nr + col * n..t * nr + (col + 1) * n];
                let x_ref = cpu_reference_dense_real_solve(n, a_t, b_col);

                let ref_inf = x_ref
                    .iter()
                    .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
                    .max(1.0);
                let diff_inf = x_got
                    .iter()
                    .zip(&x_ref)
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).abs()));
                assert!(
                    diff_inf / ref_inf < 1e-12,
                    "precision={precision:?} lane {t} col {col} rel_err={:e}",
                    diff_inf / ref_inf
                );
            }
        }
    }
}

#[test]
fn batched_dense_lu_pipelined_complex64_overlaps_flights_and_matches_cpu_within_1e12() {
    let engine = MetalBatchedDenseLu::new();
    let n = 16usize;
    let nrhs = 2usize;
    let batch = 64usize;
    let chunk_size = 16usize;
    let nn = n * n;
    let nr = n * nrhs;
    let singular_lane = 23usize;

    let mut matrices = vec![Complex::<f64>::ZERO; batch * nn];
    let mut rhs_orig = vec![Complex::<f64>::ZERO; batch * nr];

    for t in 0..batch {
        for r in 0..n {
            for c in 0..n {
                let val = if t == singular_lane && r == 4 {
                    Complex::ZERO
                } else if (r + 1) % n == c {
                    Complex::new(
                        4.5 + 0.03 * (t as f64) + 0.1 * (r as f64),
                        1.2 - 0.02 * (r as f64),
                    )
                } else if r == c {
                    Complex::new(0.25 * ((r % 3) as f64), -0.5)
                } else {
                    let re = (((t * 5 + r * 7 + c * 3) % 13) as f64 - 6.0) * 0.08;
                    let im = (((t * 3 + r * 11 + c * 5) % 17) as f64 - 8.0) * 0.07;
                    Complex::new(re, im)
                };
                matrices[t * nn + r * n + c] = val;
            }
        }

        for col in 0..nrhs {
            for r in 0..n {
                let re = ((t * 5 + col * 7 + r * 13) as f64 * 0.17).cos();
                let im = ((t * 11 + col * 3 + r * 5) as f64 * 0.23).sin();
                rhs_orig[t * nr + col * n + r] = Complex::new(re, im);
            }
        }
    }

    for precision in [
        BatchedDenseComplexPrecision::Complex32,
        BatchedDenseComplexPrecision::DoubleSingleComplex,
    ] {
        let mut rhs = rhs_orig.clone();
        let mut ok_lanes = vec![false; batch];

        let report = engine
            .factor_and_solve_pipelined_complex64(
                n,
                nrhs,
                batch,
                chunk_size,
                &matrices,
                &mut rhs,
                precision,
                1e-12,
                &mut ok_lanes,
            )
            .expect("pipelined complex batched dense LU");

        assert_eq!(report.chunks_executed, 4);
        assert_eq!(report.stable_lanes, batch - 1);
        assert_eq!(report.total_singular_lanes, 1);
        assert!(!ok_lanes[singular_lane]);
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

        for t in 0..batch {
            if t == singular_lane {
                continue;
            }
            assert!(ok_lanes[t], "lane {t} unexpectedly failed");
            let a_t = &matrices[t * nn..(t + 1) * nn];

            for col in 0..nrhs {
                let b_col = &rhs_orig[t * nr + col * n..t * nr + (col + 1) * n];
                let x_got = &rhs[t * nr + col * n..t * nr + (col + 1) * n];
                let x_ref = cpu_reference_dense_complex_solve(n, a_t, b_col);

                let ref_inf = x_ref
                    .iter()
                    .fold(0.0_f64, |acc, v| acc.max(v.norm()))
                    .max(1.0);
                let diff_inf = x_got
                    .iter()
                    .zip(&x_ref)
                    .fold(0.0_f64, |acc, (&a, &b)| acc.max((a - b).norm()));
                assert!(
                    diff_inf / ref_inf < 1e-12,
                    "precision={precision:?} lane {t} col {col} rel_err={:e}",
                    diff_inf / ref_inf
                );
            }
        }
    }
}

fn build_spd_front(n: usize) -> Vec<f64> {
    // Build well-conditioned SPD front `A = D + B * B^T` with strong diagonal dominance.
    let k = 24usize;
    let mut b = vec![0.0_f64; n * k];
    for r in 0..n {
        for c in 0..k {
            let phase = ((r * 13 + c * 29 + 7) as f64) * 0.173;
            b[r * k + c] = phase.sin() * 0.35;
        }
    }

    let mut a = vec![0.0_f64; n * n];
    for r in 0..n {
        let br = &b[r * k..(r + 1) * k];
        for c in 0..=r {
            let bc = &b[c * k..(c + 1) * k];
            let mut dot = 0.0_f64;
            for p in 0..k {
                dot = br[p].mul_add(bc[p], dot);
            }
            let val = if r == c {
                dot + 12.0 + 0.01 * ((r % 17) as f64)
            } else {
                dot
            };
            a[r * n + c] = val;
            a[c * n + r] = val;
        }
    }

    a
}

fn build_general_front(n: usize) -> Vec<f64> {
    let mut a = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            // Shifted diagonal dominance (`c == (r + 3) % n`) forces real row pivoting.
            let val = if c == (r + 3) % n {
                14.0 + 0.02 * ((r % 19) as f64)
            } else {
                (((r * 17 + c * 31 + 5) % 97) as f64 - 48.0) * 0.004
            };
            a[r * n + c] = val;
        }
    }
    a
}

#[test]
fn metal_frontal_potrf_512_double_single_and_fp32_accuracy_and_gpu_offload() {
    let n = 512usize;
    let a_orig = build_spd_front(n);
    let a_frob = a_orig.iter().map(|&v| v * v).sum::<f64>().sqrt();

    for (precision, tol) in [
        (MetalFrontalPrecision::DoubleSingle, 1e-11_f64),
        (MetalFrontalPrecision::Fp32, 1e-5_f64),
    ] {
        let mut offload =
            MetalFrontalOffload::new(MetalFrontalOptions::default().with_precision(precision))
                .expect("create MetalFrontalOffload");
        let mut front = a_orig.clone();
        let view = MatrixViewMut::from_row_major(&mut front, n, n).expect("front view");

        let stats = offload
            .potrf_lower_in_place(view)
            .expect("potrf_lower_in_place");

        assert_eq!(stats.front_dim, n);
        if MetalContext::is_available() {
            assert!(
                stats.used_gpu,
                "expected GPU offload at N_front=512 for {precision:?}: {stats:?}"
            );
            assert!(stats.gpu_dispatches >= 1);
            // Sub-fronts below 512 after the first panel drop cleanly onto CPU fallback.
            assert!(stats.cpu_fallbacks >= 1);
        } else {
            assert!(!stats.used_gpu);
            assert_eq!(stats.gpu_dispatches, 0);
            assert!(stats.cpu_fallbacks >= 1);
        }

        // Verify `||L L^T - A||_F / ||A||_F < tol`.
        let mut diff_sq = 0.0_f64;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0_f64;
                for p in 0..=j {
                    sum = front[i * n + p].mul_add(front[j * n + p], sum);
                }
                let d = sum - a_orig[i * n + j];
                diff_sq += if i == j { d * d } else { 2.0 * d * d };
            }
        }
        let rel_frob = diff_sq.sqrt() / a_frob;

        assert!(
            rel_frob < tol,
            "potrf N=512 precision={precision:?} rel_frob={rel_frob:e} >= {tol:e} (stats={stats:?})"
        );
    }
}

#[test]
fn metal_frontal_lu_512_double_single_matches_pa_eq_lu_within_1e11() {
    let n = 512usize;
    let a_orig = build_general_front(n);
    let a_frob = a_orig.iter().map(|&v| v * v).sum::<f64>().sqrt();

    let mut offload = MetalFrontalOffload::default();
    let mut lu = a_orig.clone();
    let mut piv = vec![0usize; n];
    let view = MatrixViewMut::from_row_major(&mut lu, n, n).expect("front view");

    let stats = offload.lu_in_place(view, &mut piv).expect("lu_in_place");

    assert_eq!(stats.front_dim, n);
    if MetalContext::is_available() {
        assert!(
            stats.used_gpu,
            "expected GPU offload for N=512 LU: {stats:?}"
        );
        assert!(stats.gpu_dispatches >= 1);
    } else {
        assert!(!stats.used_gpu);
        assert_eq!(stats.gpu_dispatches, 0);
    }

    // Build P * A by applying the recorded pivot swaps in order.
    let mut pa = a_orig;
    for (k, &pr) in piv.iter().enumerate() {
        if pr != k {
            for c in 0..n {
                pa.swap(k * n + c, pr * n + c);
            }
        }
    }

    // Verify `||P A - L U||_F / ||A||_F < 1e-11`.
    let mut diff_sq = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let k_lim = i.min(j);
            let mut sum = 0.0_f64;
            for p in 0..k_lim {
                sum = lu[i * n + p].mul_add(lu[p * n + j], sum);
            }
            if i <= j {
                sum += lu[i * n + j];
            } else {
                sum = lu[i * n + j].mul_add(lu[j * n + j], sum);
            }
            let d = pa[i * n + j] - sum;
            diff_sq += d * d;
        }
    }
    let rel_frob = diff_sq.sqrt() / a_frob;

    assert!(
        rel_frob < 1e-11,
        "lu N=512 DoubleSingle rel_frob={rel_frob:e} (stats={stats:?})"
    );
}

#[test]
fn metal_frontal_gemm_syrk_trsm_non_multiple_dimensions_bounds_safe_and_accurate() {
    let m = 517usize;
    let n = 523usize;
    let k = 67usize;

    let mut a = vec![0.0_f64; m * k];
    let mut b = vec![0.0_f64; k * n];
    let mut c_init = vec![0.0_f64; m * n];
    for (idx, v) in a.iter_mut().enumerate() {
        *v = ((idx as f64) * 0.037).sin() * 0.8 + 0.1;
    }
    for (idx, v) in b.iter_mut().enumerate() {
        *v = ((idx as f64) * 0.053).cos() * 0.7 - 0.05;
    }
    for (idx, v) in c_init.iter_mut().enumerate() {
        *v = ((idx as f64) * 0.019).sin() * 0.3;
    }

    let alpha = -1.25_f64;
    let beta = 0.75_f64;

    // 1. frontal_gemm (m = 517, n = 523, k = 67)
    let mut offload = MetalFrontalOffload::default();
    let mut c_gpu = c_init.clone();
    let gemm_stats = offload
        .frontal_gemm(
            alpha,
            MatrixView::from_row_major(&a, m, k).unwrap(),
            MatrixView::from_row_major(&b, k, n).unwrap(),
            beta,
            MatrixViewMut::from_row_major(&mut c_gpu, m, n).unwrap(),
        )
        .expect("frontal_gemm");

    assert_eq!(gemm_stats.used_gpu, MetalContext::is_available());

    let mut max_gemm_err = 0.0_f64;
    let mut max_gemm_ref = 1.0_f64;
    for r in 0..m {
        for col in 0..n {
            let mut acc = ProductAccumulator::<f64>::new();
            for p in 0..k {
                acc.add_product(a[r * k + p], b[p * n + col]);
            }
            let expected = alpha * acc.rounded() + beta * c_init[r * n + col];
            max_gemm_ref = max_gemm_ref.max(expected.abs());
            max_gemm_err = max_gemm_err.max((c_gpu[r * n + col] - expected).abs());
        }
    }
    assert!(
        max_gemm_err / max_gemm_ref < 1e-12,
        "frontal_gemm rel_err={:e}",
        max_gemm_err / max_gemm_ref
    );

    // 2. frontal_syrk_lower (m = 517, k = 67), verifying strictly upper entries remain untouched!
    let mut c_syrk_init = vec![0.0_f64; m * m];
    for r in 0..m {
        for col in 0..m {
            c_syrk_init[r * m + col] = if r >= col {
                ((r * 7 + col * 11) as f64 * 0.029).cos()
            } else {
                999.25 // sentinel in strictly upper triangle
            };
        }
    }
    let mut c_syrk = c_syrk_init.clone();
    let syrk_stats = offload
        .frontal_syrk_lower(
            -1.0,
            MatrixView::from_row_major(&a, m, k).unwrap(),
            1.0,
            MatrixViewMut::from_row_major(&mut c_syrk, m, m).unwrap(),
        )
        .expect("frontal_syrk_lower");

    assert_eq!(syrk_stats.used_gpu, MetalContext::is_available());

    let mut max_syrk_err = 0.0_f64;
    let mut max_syrk_ref = 1.0_f64;
    for r in 0..m {
        for col in 0..m {
            if col > r {
                assert_eq!(
                    c_syrk[r * m + col],
                    999.25,
                    "upper triangle corrupted at ({r}, {col})"
                );
                continue;
            }
            let mut acc = ProductAccumulator::<f64>::new();
            for p in 0..k {
                acc.add_product(a[r * k + p], a[col * k + p]);
            }
            let expected = c_syrk_init[r * m + col] - acc.rounded();
            max_syrk_ref = max_syrk_ref.max(expected.abs());
            max_syrk_err = max_syrk_err.max((c_syrk[r * m + col] - expected).abs());
        }
    }
    assert!(
        max_syrk_err / max_syrk_ref < 1e-12,
        "frontal_syrk_lower rel_err={:e}",
        max_syrk_err / max_syrk_ref
    );

    // 3. frontal_trsm_right_lower_trans (m = 517, k = 67)
    let mut l_mat = vec![0.0_f64; k * k];
    for r in 0..k {
        l_mat[r * k + r] = 4.0 + 0.05 * (r as f64);
        for col in 0..r {
            l_mat[r * k + col] = (((r * 13 + col * 5) % 11) as f64 - 5.0) * 0.04;
        }
    }
    let mut b_trsm = a.clone();
    let trsm_stats = offload
        .frontal_trsm_right_lower_trans(
            MatrixView::from_row_major(&l_mat, k, k).unwrap(),
            MatrixViewMut::from_row_major(&mut b_trsm, m, k).unwrap(),
        )
        .expect("frontal_trsm_right_lower_trans");

    assert_eq!(trsm_stats.used_gpu, MetalContext::is_available());

    // Check `||X * L^T - A||_inf / ||A||_inf < 1e-12`.
    let mut max_trsm_err = 0.0_f64;
    let a_inf = a.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())).max(1.0);
    for r in 0..m {
        for j in 0..k {
            let mut prod = 0.0_f64;
            for q in 0..=j {
                prod = b_trsm[r * k + q].mul_add(l_mat[j * k + q], prod);
            }
            max_trsm_err = max_trsm_err.max((prod - a[r * k + j]).abs());
        }
    }
    assert!(
        max_trsm_err / a_inf < 1e-12,
        "frontal_trsm_right_lower_trans rel_err={:e}",
        max_trsm_err / a_inf
    );

    // 4. Verify small front below min_front_dim stays on CPU path (`used_gpu == false`).
    let n_small = 128usize;
    let mut small = build_spd_front(n_small);
    let small_stats = offload
        .potrf_lower_in_place(MatrixViewMut::from_row_major(&mut small, n_small, n_small).unwrap())
        .expect("small potrf");
    assert!(!small_stats.used_gpu);
    assert_eq!(small_stats.gpu_dispatches, 0);
    assert!(small_stats.cpu_fallbacks >= 1);
}

#[test]
fn metal_frontal_fp32_and_ds_tiny_and_non_multiple_edge_bounds_safe() {
    // Exercise non-multiple tile sizes both smaller than one 32x32 tile (`37x41x29`, `13x17x7`)
    // and larger (`513x525x67`) in BOTH Fp32 (`simdgroup_float8x8`) and DoubleSingle (`4x4`),
    // including `beta = 0.0` with NaN sentinels in `C` and upper-triangle sentinels in SYRK.
    for (precision, tol) in [
        (MetalFrontalPrecision::DoubleSingle, 1e-12_f64),
        (MetalFrontalPrecision::Fp32, 1e-5_f64),
    ] {
        let mut offload = MetalFrontalOffload::new(
            MetalFrontalOptions::default()
                .with_min_front_dim(1)
                .with_precision(precision),
        )
        .expect("create offload");

        for &(m, n, k, beta) in &[
            (13usize, 17usize, 7usize, 0.0_f64),
            (37, 41, 29, 0.65),
            (513, 525, 67, -0.4),
        ] {
            let mut a = vec![0.0_f64; m * k];
            let mut b = vec![0.0_f64; k * n];
            let mut c_init = vec![0.0_f64; m * n];
            for (i, v) in a.iter_mut().enumerate() {
                *v = ((i as f64) * 0.041).sin() * 0.6 + 0.15;
            }
            for (i, v) in b.iter_mut().enumerate() {
                *v = ((i as f64) * 0.059).cos() * 0.5 - 0.1;
            }
            for (i, v) in c_init.iter_mut().enumerate() {
                *v = if beta == 0.0 {
                    f64::NAN
                } else {
                    ((i as f64) * 0.023).sin() * 0.25
                };
            }

            let alpha = -1.15_f64;
            let mut c_gpu = c_init.clone();
            let stats = offload
                .frontal_gemm(
                    alpha,
                    MatrixView::from_row_major(&a, m, k).unwrap(),
                    MatrixView::from_row_major(&b, k, n).unwrap(),
                    beta,
                    MatrixViewMut::from_row_major(&mut c_gpu, m, n).unwrap(),
                )
                .expect("edge frontal_gemm");
            assert_eq!(stats.used_gpu, MetalContext::is_available());

            let mut max_err = 0.0_f64;
            let mut max_ref = 1.0_f64;
            for r in 0..m {
                for col in 0..n {
                    let mut acc = ProductAccumulator::<f64>::new();
                    for p in 0..k {
                        acc.add_product(a[r * k + p], b[p * n + col]);
                    }
                    let expected = if beta == 0.0 {
                        alpha * acc.rounded()
                    } else {
                        alpha * acc.rounded() + beta * c_init[r * n + col]
                    };
                    let got = c_gpu[r * n + col];
                    assert!(
                        got.is_finite(),
                        "non-finite gemm output at ({r},{col}) for {precision:?} ({m}x{n}x{k})"
                    );
                    max_ref = max_ref.max(expected.abs());
                    max_err = max_err.max((got - expected).abs());
                }
            }
            assert!(
                max_err / max_ref < tol,
                "edge gemm ({m}x{n}x{k}) {precision:?} rel_err={:e}",
                max_err / max_ref
            );

            // Lower-triangle SYRK on `(m, k)` with upper sentinel verification.
            let mut c_syrk_init = vec![0.0_f64; m * m];
            for r in 0..m {
                for col in 0..m {
                    c_syrk_init[r * m + col] = if r >= col {
                        if beta == 0.0 {
                            f64::NAN
                        } else {
                            ((r * 11 + col * 7) as f64 * 0.031).cos()
                        }
                    } else {
                        777.5
                    };
                }
            }
            let mut c_syrk = c_syrk_init.clone();
            let syrk_stats = offload
                .frontal_syrk_lower(
                    alpha,
                    MatrixView::from_row_major(&a, m, k).unwrap(),
                    beta,
                    MatrixViewMut::from_row_major(&mut c_syrk, m, m).unwrap(),
                )
                .expect("edge frontal_syrk_lower");
            assert_eq!(syrk_stats.used_gpu, MetalContext::is_available());

            let mut max_syrk_err = 0.0_f64;
            let mut max_syrk_ref = 1.0_f64;
            for r in 0..m {
                for col in 0..m {
                    if col > r {
                        assert_eq!(
                            c_syrk[r * m + col],
                            777.5,
                            "SYRK upper triangle corrupted at ({r},{col}) {precision:?}"
                        );
                        continue;
                    }
                    let mut acc = ProductAccumulator::<f64>::new();
                    for p in 0..k {
                        acc.add_product(a[r * k + p], a[col * k + p]);
                    }
                    let expected = if beta == 0.0 {
                        alpha * acc.rounded()
                    } else {
                        alpha * acc.rounded() + beta * c_syrk_init[r * m + col]
                    };
                    let got = c_syrk[r * m + col];
                    assert!(
                        got.is_finite(),
                        "non-finite syrk output at ({r},{col}) for {precision:?}"
                    );
                    max_syrk_ref = max_syrk_ref.max(expected.abs());
                    max_syrk_err = max_syrk_err.max((got - expected).abs());
                }
            }
            assert!(
                max_syrk_err / max_syrk_ref < tol,
                "edge syrk ({m}x{k}) {precision:?} rel_err={:e}",
                max_syrk_err / max_syrk_ref
            );
        }
    }
}

#[test]
fn metal_frontal_uma_potrf_and_lu_512_and_1024_accuracy_and_timing() {
    use std::time::Instant;

    let sizes: &[usize] = if cfg!(debug_assertions) {
        &[512, 525]
    } else {
        &[512, 1024]
    };

    for &n in sizes {
        let spd_orig = build_spd_front(n);
        let spd_frob = spd_orig.iter().map(|&v| v * v).sum::<f64>().sqrt();

        let gen_orig = build_general_front(n);
        let gen_frob = gen_orig.iter().map(|&v| v * v).sum::<f64>().sqrt();

        for (precision, potrf_tol, lu_tol) in [
            (MetalFrontalPrecision::DoubleSingle, 1e-11_f64, 1e-11_f64),
            (MetalFrontalPrecision::Fp32, 1e-4_f64, 1e-4_f64),
        ] {
            let mut offload =
                MetalFrontalOffload::new(MetalFrontalOptions::default().with_precision(precision))
                    .expect("create offload");

            // Warmup once in release to stabilize GPU clocks and arena buffer pooling.
            if !cfg!(debug_assertions) {
                let mut warm = spd_orig.clone();
                let _ = offload
                    .potrf_lower_in_place(MatrixViewMut::from_row_major(&mut warm, n, n).unwrap())
                    .expect("warmup potrf");
            }

            let mut front_spd = spd_orig.clone();
            let t0 = Instant::now();
            let potrf_stats = offload
                .potrf_lower_in_place(MatrixViewMut::from_row_major(&mut front_spd, n, n).unwrap())
                .expect("potrf_lower_in_place");
            let potrf_ms = t0.elapsed().as_secs_f64() * 1e3;

            assert_eq!(potrf_stats.used_gpu, MetalContext::is_available());

            // Verify `||L L^T - A||_F / ||A||_F < potrf_tol`.
            let mut diff_sq = 0.0_f64;
            for i in 0..n {
                for j in 0..=i {
                    let mut sum = 0.0_f64;
                    for p in 0..=j {
                        sum = front_spd[i * n + p].mul_add(front_spd[j * n + p], sum);
                    }
                    let d = sum - spd_orig[i * n + j];
                    diff_sq += if i == j { d * d } else { 2.0 * d * d };
                }
            }
            let potrf_rel = diff_sq.sqrt() / spd_frob;
            assert!(
                potrf_rel < potrf_tol,
                "UMA potrf N={n} {precision:?} rel_frob={potrf_rel:e} >= {potrf_tol:e}"
            );

            // General partial-pivoted LU `P A = L U`.
            if !cfg!(debug_assertions) {
                let mut warm = gen_orig.clone();
                let mut wpiv = vec![0usize; n];
                let _ = offload
                    .lu_in_place(
                        MatrixViewMut::from_row_major(&mut warm, n, n).unwrap(),
                        &mut wpiv,
                    )
                    .expect("warmup lu");
            }

            let mut front_lu = gen_orig.clone();
            let mut piv = vec![0usize; n];
            let t1 = Instant::now();
            let lu_stats = offload
                .lu_in_place(
                    MatrixViewMut::from_row_major(&mut front_lu, n, n).unwrap(),
                    &mut piv,
                )
                .expect("lu_in_place");
            let lu_ms = t1.elapsed().as_secs_f64() * 1e3;

            assert_eq!(lu_stats.used_gpu, MetalContext::is_available());

            let mut pa = gen_orig.clone();
            for (k, &pr) in piv.iter().enumerate() {
                if pr != k {
                    let (top, bot) = pa.split_at_mut(pr * n);
                    top[k * n..(k + 1) * n].swap_with_slice(&mut bot[..n]);
                }
            }

            let mut lu_diff_sq = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let k_lim = i.min(j);
                    let mut sum = 0.0_f64;
                    for p in 0..k_lim {
                        sum = front_lu[i * n + p].mul_add(front_lu[p * n + j], sum);
                    }
                    if i <= j {
                        sum += front_lu[i * n + j];
                    } else {
                        sum = front_lu[i * n + j].mul_add(front_lu[j * n + j], sum);
                    }
                    let d = pa[i * n + j] - sum;
                    lu_diff_sq += d * d;
                }
            }
            let lu_rel = lu_diff_sq.sqrt() / gen_frob;
            assert!(
                lu_rel < lu_tol,
                "UMA lu N={n} {precision:?} rel_frob={lu_rel:e} >= {lu_tol:e}"
            );

            println!(
                "[MetalFrontalOffload UMA N={n} {precision:?}] \
                 potrf: {potrf_ms:.3} ms (gpu_us={} dispatches={} rel={potrf_rel:.2e}) | \
                 lu: {lu_ms:.3} ms (gpu_us={} dispatches={} rel={lu_rel:.2e})",
                potrf_stats.total_gpu_us,
                potrf_stats.gpu_dispatches,
                lu_stats.total_gpu_us,
                lu_stats.gpu_dispatches,
            );
        }
    }
}

#[cfg(feature = "sparse")]
mod sparse_gm09_tests {
    use cauldrun_metal::MetalContext;
    use gemmstone_core::{
        Accum, Complex, ConjTrans, Executor, MemStack, VectorView, VectorViewMut,
    };
    use gemmstone_krylov::IterativeOptions;
    use gemmstone_metal::{
        BatchedTapedComplexPrecision, BatchedTapedLu, BatchedTapedPrecision, MetalAmgHierarchy,
        MetalAmgLevel, MetalFrontalOffload, MetalFrontalOptions, MetalSpdSolver,
    };
    use gemmstone_sparse::{
        BatchRefactorTape, CholeskyOptions, CompressedMat, Coo, SpdMethod, SpdSolverOptions,
        SymbolicCholesky, equilibrate_spd_fp32, spmv,
    };

    fn build_taped_real_matrix(n: usize, pert: f64, singular: bool) -> CompressedMat<f64, u32> {
        let mut coo = Coo::<f64, u32>::new(n, n);
        for i in 0..n {
            let diag = if singular && i == 3 {
                0.0
            } else {
                4.8 + 0.1 * (i as f64) + pert * (1.0 + 0.15 * (i as f64))
            };
            coo.push(i, i, diag);
            if i + 1 < n {
                coo.push(
                    i,
                    i + 1,
                    if singular && i == 3 {
                        0.0
                    } else {
                        -1.05 + 0.03 * pert
                    },
                );
                coo.push(
                    i + 1,
                    i,
                    if singular && i + 1 == 3 {
                        0.0
                    } else {
                        -0.85 - 0.02 * pert
                    },
                );
            }
        }
        if n >= 6 {
            coo.push(0, n - 1, 0.3);
            coo.push(n - 1, 0, -0.4);
            coo.push(1, n - 2, -0.2 + 0.02 * pert);
        }
        coo.compile_csc().unwrap().0
    }

    fn build_taped_complex_matrix(
        n: usize,
        pert: f64,
        singular: bool,
    ) -> CompressedMat<Complex<f64>, u32> {
        let mut coo = Coo::<Complex<f64>, u32>::new(n, n);
        for i in 0..n {
            let diag = if singular && i == 3 {
                Complex::ZERO
            } else {
                Complex::new(
                    5.0 + 0.12 * (i as f64) + pert,
                    1.1 + 0.08 * (i as f64) - 0.3 * pert,
                )
            };
            coo.push(i, i, diag);
            if i + 1 < n {
                let u_val = if singular && i == 3 {
                    Complex::ZERO
                } else {
                    Complex::new(-0.95 + 0.02 * pert, 0.25)
                };
                let l_val = if singular && i + 1 == 3 {
                    Complex::ZERO
                } else {
                    Complex::new(-0.8 - 0.02 * pert, -0.3)
                };
                coo.push(i, i + 1, u_val);
                coo.push(i + 1, i, l_val);
            }
        }
        if n >= 6 {
            coo.push(0, n - 1, Complex::new(0.25, -0.15));
            coo.push(n - 1, 0, Complex::new(-0.35, 0.2));
            coo.push(1, n - 2, Complex::new(-0.2 + 0.02 * pert, 0.1));
        }
        coo.compile_csc().unwrap().0
    }

    fn build_3d_spd_grid(nx: usize, ny: usize, nz: usize) -> CompressedMat<f64, u32> {
        let n = nx * ny * nz;
        let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 7);
        let id = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = id(x, y, z);
                    let mut diag = 0.05;
                    if x == 0 && y == 0 && z == 0 {
                        diag += 10.0;
                    }
                    if x + 1 < nx {
                        let g = 2.0;
                        diag += g;
                        coo.push(u, id(x + 1, y, z), -g);
                        coo.push(id(x + 1, y, z), u, -g);
                    }
                    if x > 0 {
                        diag += 2.0;
                    }
                    if y + 1 < ny {
                        let g = 1.5;
                        diag += g;
                        coo.push(u, id(x, y + 1, z), -g);
                        coo.push(id(x, y + 1, z), u, -g);
                    }
                    if y > 0 {
                        diag += 1.5;
                    }
                    if z + 1 < nz {
                        let g = 1.2;
                        diag += g;
                        coo.push(u, id(x, y, z + 1), -g);
                        coo.push(id(x, y, z + 1), u, -g);
                    }
                    if z > 0 {
                        diag += 1.2;
                    }
                    coo.push(u, u, diag);
                }
            }
        }

        coo.compile_csr().expect("3D SPD grid CSR").0
    }

    #[test]
    fn batched_taped_lu_pipelined_f64_and_complex64_overlap_flights_and_reach_1e12_berr() {
        let n = 16usize;
        let nrhs = 3usize;
        let batch = 64usize;
        let stride = 64usize;
        let chunk_size = 16usize;
        let singular_lane = 19usize;

        let nominal = build_taped_real_matrix(n, 0.0, false);
        let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view()).unwrap();
        let pattern_slots = tape.map_pattern_slots(nominal.pattern()).unwrap();
        let engine = BatchedTapedLu::new(tape.clone());

        // 1. Real pipelined batch solve (`Fp32` and `DoubleSingle`).
        let mut real_mats = Vec::with_capacity(batch);
        let mut real_rhs_orig = vec![0.0_f64; batch * nrhs * n];
        for lane in 0..batch {
            let pert = -0.2 + 0.008 * (lane as f64);
            real_mats.push(build_taped_real_matrix(n, pert, lane == singular_lane));
            for col in 0..nrhs {
                for r in 0..n {
                    real_rhs_orig[(lane * nrhs + col) * n + r] =
                        ((lane * 7 + col * 11 + r * 5) as f64 * 0.17).cos() + 0.35;
                }
            }
        }
        let val_refs: Vec<&[f64]> = real_mats.iter().map(|m| m.values()).collect();
        let mut slots_real = vec![0.0_f64; tape.num_slots() * stride];
        tape.scatter_compressed_batch(&pattern_slots, &val_refs, &mut slots_real, stride)
            .unwrap();

        for precision in [
            BatchedTapedPrecision::Fp32,
            BatchedTapedPrecision::DoubleSingle,
        ] {
            let mut rhs = real_rhs_orig.clone();
            let mut ok_lanes = vec![false; batch];

            let report = engine
                .factor_and_solve_pipelined_f64(
                    &slots_real,
                    &mut rhs,
                    batch,
                    stride,
                    nrhs,
                    chunk_size,
                    precision,
                    1e-12,
                    &mut ok_lanes,
                )
                .expect("taped pipelined f64");

            assert_eq!(report.chunks_executed, 4);
            assert_eq!(report.stable_lanes, batch - 1);
            assert_eq!(report.total_singular_lanes, 1);
            assert!(!ok_lanes[singular_lane]);
            assert!(
                report.max_backward_error < 1e-12,
                "taped real {precision:?} max_berr={:e}",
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

            // Independently verify residual `||b - A x||_inf / ||b||_inf < 1e-12`.
            let mut ax = vec![0.0_f64; n];
            for (lane, mat) in real_mats.iter().enumerate() {
                if lane == singular_lane {
                    continue;
                }
                assert!(ok_lanes[lane]);
                for col in 0..nrhs {
                    let b = &real_rhs_orig[(lane * nrhs + col) * n..(lane * nrhs + col + 1) * n];
                    let x = &rhs[(lane * nrhs + col) * n..(lane * nrhs + col + 1) * n];
                    spmv(
                        mat.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(x),
                        VectorViewMut::from_slice(&mut ax),
                        Accum::Replace,
                        1.0,
                    )
                    .unwrap();
                    let r_inf = b
                        .iter()
                        .zip(&ax)
                        .fold(0.0_f64, |acc, (&bi, &yi)| acc.max((bi - yi).abs()));
                    let b_inf = b
                        .iter()
                        .fold(0.0_f64, |acc, &bi| acc.max(bi.abs()))
                        .max(1.0);
                    assert!(
                        r_inf / b_inf < 1e-12,
                        "taped real {precision:?} lane {lane} col {col} rel_res={:e}",
                        r_inf / b_inf
                    );
                }
            }
        }

        // 2. Complex pipelined batch solve (`Complex32` and `DoubleSingleComplex`).
        let mut cplx_mats = Vec::with_capacity(batch);
        let mut cplx_rhs_orig = vec![Complex::<f64>::ZERO; batch * nrhs * n];
        for lane in 0..batch {
            let pert = -0.2 + 0.008 * (lane as f64);
            cplx_mats.push(build_taped_complex_matrix(n, pert, lane == singular_lane));
            for col in 0..nrhs {
                for r in 0..n {
                    let re = ((lane * 5 + col * 13 + r * 7) as f64 * 0.19).sin();
                    let im = ((lane * 9 + col * 3 + r * 11) as f64 * 0.23).cos();
                    cplx_rhs_orig[(lane * nrhs + col) * n + r] = Complex::new(re, im);
                }
            }
        }
        let cplx_val_refs: Vec<&[Complex<f64>]> = cplx_mats.iter().map(|m| m.values()).collect();
        let mut slots_re = vec![0.0_f64; tape.num_slots() * stride];
        let mut slots_im = vec![0.0_f64; tape.num_slots() * stride];
        tape.scatter_compressed_batch_complex(
            &pattern_slots,
            &cplx_val_refs,
            &mut slots_re,
            &mut slots_im,
            stride,
        )
        .unwrap();

        for precision in [
            BatchedTapedComplexPrecision::Complex32,
            BatchedTapedComplexPrecision::DoubleSingleComplex,
        ] {
            let mut rhs = cplx_rhs_orig.clone();
            let mut ok_lanes = vec![false; batch];

            let report = engine
                .factor_and_solve_pipelined_complex64(
                    &slots_re,
                    &slots_im,
                    &mut rhs,
                    batch,
                    stride,
                    nrhs,
                    chunk_size,
                    precision,
                    1e-12,
                    &mut ok_lanes,
                )
                .expect("taped pipelined complex64");

            assert_eq!(report.chunks_executed, 4);
            assert_eq!(report.stable_lanes, batch - 1);
            assert_eq!(report.total_singular_lanes, 1);
            assert!(!ok_lanes[singular_lane]);
            assert!(
                report.max_backward_error < 1e-12,
                "taped complex {precision:?} max_berr={:e}",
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

            let mut ax = vec![Complex::<f64>::ZERO; n];
            for (lane, mat) in cplx_mats.iter().enumerate() {
                if lane == singular_lane {
                    continue;
                }
                assert!(ok_lanes[lane]);
                for col in 0..nrhs {
                    let b = &cplx_rhs_orig[(lane * nrhs + col) * n..(lane * nrhs + col + 1) * n];
                    let x = &rhs[(lane * nrhs + col) * n..(lane * nrhs + col + 1) * n];
                    spmv(
                        mat.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(x),
                        VectorViewMut::from_slice(&mut ax),
                        Accum::Replace,
                        Complex::new(1.0, 0.0),
                    )
                    .unwrap();
                    let r_inf = b
                        .iter()
                        .zip(&ax)
                        .fold(0.0_f64, |acc, (&bi, &yi)| acc.max((bi - yi).norm()));
                    let b_inf = b
                        .iter()
                        .fold(0.0_f64, |acc, &bi| acc.max(bi.norm()))
                        .max(1.0);
                    assert!(
                        r_inf / b_inf < 1e-12,
                        "taped complex {precision:?} lane {lane} col {col} rel_res={:e}",
                        r_inf / b_inf
                    );
                }
            }
        }
    }

    #[test]
    fn metal_spd_solver_solve_batch_pipelined_8_rhs_3d_grid_under_1e10_residual() {
        // 16 × 16 × 16 = 4,096-node 3D SPD diffusion grid across 8 right-hand sides.
        let mat = build_3d_spd_grid(16, 16, 16);
        let n = mat.nrows();
        let nrhs = 8usize;

        let mut rhs_batch = vec![0.0_f64; nrhs * n];
        for k in 0..nrhs {
            for i in 0..n {
                rhs_batch[k * n + i] =
                    ((i as f64) * (0.03 + 0.01 * (k as f64))).sin() + 0.25 * ((k as f64) - 3.5);
            }
        }
        let mut x_batch = vec![0.0_f64; nrhs * n];

        let opts = SpdSolverOptions::default()
            .with_method(SpdMethod::MixedPcgAmg)
            .with_iterative(IterativeOptions {
                max_iterations: 200,
                rtol: 1e-11,
                atol: 1e-14,
                restart: 0,
                ..IterativeOptions::default()
            });

        let mut solver =
            MetalSpdSolver::prepare_with_metal_cutoff(mat.as_view(), opts, 1024).expect("prepare");
        let report = solver
            .solve_batch_pipelined(&rhs_batch, &mut x_batch, nrhs)
            .expect("solve_batch_pipelined");

        assert_eq!(report.nrhs, nrhs);
        assert_eq!(
            report.converged_rhs, nrhs,
            "all 8 RHS must converge: {report:?}"
        );
        assert!(
            report.max_relative_residual < 1e-10,
            "max_relative_residual={:e}",
            report.max_relative_residual
        );

        if MetalContext::is_available() {
            assert!(report.used_gpu, "expected Metal GPU active: {report:?}");
            assert!(report.gpu_flights_submitted >= 4);
            assert!(
                report.overlapped_flights > 0,
                "expected overlapped_flights > 0: {report:?}"
            );
            assert!(solver.gpu_vcycles_executed() >= nrhs);
        } else {
            assert!(!report.used_gpu);
            assert_eq!(report.gpu_flights_submitted, 0);
            assert_eq!(report.overlapped_flights, 0);
        }

        // Independently verify exact FP64 residual for every RHS.
        let mut ax = vec![0.0_f64; n];
        for k in 0..nrhs {
            let b_k = &rhs_batch[k * n..(k + 1) * n];
            let x_k = &x_batch[k * n..(k + 1) * n];
            spmv(
                mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x_k),
                VectorViewMut::from_slice(&mut ax),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            let r_norm = b_k
                .iter()
                .zip(&ax)
                .map(|(&b, &y)| (b - y) * (b - y))
                .sum::<f64>()
                .sqrt();
            let b_norm = b_k.iter().map(|&b| b * b).sum::<f64>().sqrt().max(1.0);
            assert!(
                r_norm / b_norm < 1e-10,
                "RHS {k} exact rel_res={:e}",
                r_norm / b_norm
            );
        }
    }

    #[test]
    fn metal_amg_hierarchy_apply_batch_pipelined_matches_sync_apply() {
        let Some(ctx) = MetalContext::global() else {
            return;
        };
        if !ctx.has_unified_memory() {
            return;
        }

        let mat = build_3d_spd_grid(8, 8, 8); // 512 nodes
        let n = mat.nrows();
        let (csr32, _) = equilibrate_spd_fp32(mat.as_view()).unwrap();
        let inv_diag: Vec<f32> = (0..n)
            .map(|i| 1.0_f32 / csr32.get(i, i).copied().unwrap_or(1.0))
            .collect();
        let agg_of: Vec<u32> = (0..n).map(|i| (i / 4) as u32).collect();
        let n_coarse = n / 4;

        let mut hier = MetalAmgHierarchy::upload([MetalAmgLevel {
            row_ptr: csr32.pattern().ptrs(),
            col_idx: csr32.pattern().indices(),
            values: csr32.values(),
            inv_diag: &inv_diag,
            agg_of: &agg_of,
            n_coarse,
        }])
        .expect("upload 1-level AMG hierarchy");

        let nrhs = 5usize;
        let mut rhs_batch = vec![0.0_f32; nrhs * n];
        for (idx, v) in rhs_batch.iter_mut().enumerate() {
            *v = ((idx as f32) * 0.07).sin();
        }

        let mut z_sync = vec![0.0_f32; nrhs * n];
        for k in 0..nrhs {
            hier.apply(
                &rhs_batch[k * n..(k + 1) * n],
                &mut z_sync[k * n..(k + 1) * n],
                |_, cr, cx| {
                    for (d, &s) in cx.iter_mut().zip(cr) {
                        *d = 0.25 * s;
                    }
                },
            )
            .expect("sync apply");
        }

        let mut z_piped = vec![0.0_f32; nrhs * n];
        let (flights, overlapped) = hier
            .apply_batch_pipelined(&rhs_batch, &mut z_piped, nrhs, |_, cr, cx| {
                for (d, &s) in cx.iter_mut().zip(cr) {
                    *d = 0.25 * s;
                }
                Ok(())
            })
            .expect("metal batch")
            .expect("coarse ok");

        assert_eq!(flights, nrhs * 2);
        assert!(overlapped >= 4);

        for i in 0..z_sync.len() {
            assert!(
                (z_sync[i] - z_piped[i]).abs() <= 1e-6,
                "mismatch at {i}: sync={} piped={}",
                z_sync[i],
                z_piped[i]
            );
        }
    }

    #[test]
    fn metal_frontal_sparse_integration_helper_factors_extracted_front() {
        let mat = build_3d_spd_grid(8, 8, 8); // 512 nodes
        let symbolic = SymbolicCholesky::analyze(
            mat.pattern(),
            CholeskyOptions::default(),
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .expect("symbolic cholesky");

        let mut offload =
            MetalFrontalOffload::new(MetalFrontalOptions::default().with_min_front_dim(64))
                .expect("frontal offload");
        let _can_offload = offload.should_offload_symbolic_cholesky(&symbolic);

        // Extract a 64-node dense SPD front from the sparse grid and factor via helper.
        let front_nodes: Vec<usize> = (0..64).collect();
        let mut front_buf = vec![0.0_f64; 64 * 64];
        let stats = offload
            .assemble_and_factor_sparse_front(mat.as_view(), &front_nodes, &mut front_buf)
            .expect("assemble_and_factor_sparse_front");

        assert_eq!(stats.front_dim, 64);
        for i in 0..64 {
            assert!(
                front_buf[i * 64 + i] > 0.0 && front_buf[i * 64 + i].is_finite(),
                "invalid diagonal at {i}"
            );
        }
    }
}
