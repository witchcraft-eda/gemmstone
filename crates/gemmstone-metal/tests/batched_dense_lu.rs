//! Tests for `MetalBatchedDenseLu` in real (`Fp32`, ~48-bit `DoubleSingle`) and complex
//! (`Complex32`, ~48-bit `DoubleSingleComplex`) precisions, covering partial pivoting, multi-RHS
//! solves, ill-conditioned complex RF/AC systems (`kappa ~ 1e8`), singular lane detection,
//! edge dimensions, and GPU/CPU parity.

use cauldrun_metal::MetalContext;
use gemmstone_core::{Complex, ProductAccumulator};
use gemmstone_metal::{
    BatchedDenseComplexPrecision, BatchedDensePrecision, Complex32Pod, DsComplex2,
    MetalBatchedDenseLu,
};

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

        let ctx = cauldrun_metal::MetalContext::global().expect("metal context");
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

fn complex_normwise_backward_error(
    n: usize,
    a_row_major: &[Complex<f64>],
    b: &[Complex<f64>],
    x: &[Complex<f64>],
) -> (f64, f64) {
    let mut a_inf = 0.0_f64;
    for r in 0..n {
        let mut row_sum = 0.0_f64;
        for c in 0..n {
            row_sum += a_row_major[r * n + c].norm();
        }
        a_inf = a_inf.max(row_sum);
    }

    let x_inf = x.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
    let b_inf = b.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
    let mut r_inf = 0.0_f64;

    for r in 0..n {
        let mut acc = ProductAccumulator::<Complex<f64>>::new();
        acc.add_term(b[r]);
        for c in 0..n {
            acc.sub_product(a_row_major[r * n + c], x[c]);
        }
        r_inf = r_inf.max(acc.rounded().norm());
    }

    let denom = (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE);
    let berr = r_inf / denom;
    let rel_res = r_inf / b_inf.max(1.0);
    (berr, rel_res)
}

fn cpu_reference_dense_complex_solve(
    n: usize,
    a_row_major: &[Complex<f64>],
    b: &[Complex<f64>],
) -> Vec<Complex<f64>> {
    let mut lu = a_row_major.to_vec();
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

    let mut x = b.to_vec();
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
fn batched_dense_lu_complex32_and_double_single_complex_multi_rhs_and_singular_lanes() {
    let engine = MetalBatchedDenseLu::new();
    let n = 8usize;
    let nrhs = 3usize;
    let batch = 48usize;
    let nn = n * n;
    let nr = n * nrhs;
    let singular_lane = 11usize;

    let mut matrices = vec![Complex::<f64>::ZERO; batch * nn];
    let mut x_true = vec![Complex::<f64>::ZERO; batch * nr];
    let mut rhs = vec![Complex::<f64>::ZERO; batch * nr];

    for t in 0..batch {
        for r in 0..n {
            for c in 0..n {
                let val = if t == singular_lane && r == 4 {
                    Complex::<f64>::ZERO
                } else if (r + 1) % n == c {
                    // Shifted off-diagonal complex dominant entries force partial pivoting every step.
                    Complex::new(
                        3.5 + 0.04 * (t as f64) + 0.1 * (r as f64),
                        -1.25 + 0.02 * (t as f64) - 0.08 * (c as f64),
                    )
                } else if r == c && r.is_multiple_of(2) {
                    Complex::<f64>::ZERO
                } else {
                    let re = (((t * 5 + r * 7 + c * 3) % 13) as f64 - 6.0) * 0.12;
                    let im = (((t * 3 + r * 11 + c * 5) % 11) as f64 - 5.0) * 0.14;
                    Complex::new(re, im)
                };
                matrices[t * nn + r * n + c] = val;
            }
        }

        for col in 0..nrhs {
            for r in 0..n {
                x_true[t * nr + col * n + r] = Complex::new(
                    ((t * 3 + col * 5 + r * 7) as f64 * 0.27).sin() + 0.35,
                    ((t * 2 + col * 9 + r * 5) as f64 * 0.19).cos() - 0.25,
                );
            }

            for r in 0..n {
                let mut acc = ProductAccumulator::<Complex<f64>>::new();
                for c in 0..n {
                    acc.add_product(matrices[t * nn + r * n + c], x_true[t * nr + col * n + c]);
                }
                rhs[t * nr + col * n + r] = acc.rounded();
            }
        }
    }

    // 1. Both Complex32 and DoubleSingleComplex + CPU Complex<f64> IR polish reach < 1e-12.
    for precision in [
        BatchedDenseComplexPrecision::Complex32,
        BatchedDenseComplexPrecision::DoubleSingleComplex,
    ] {
        let mut rhs_sol = rhs.clone();
        let mut ok_lanes = vec![false; batch];

        let report = engine
            .solve_batch_complex_with_precision(
                n,
                nrhs,
                batch,
                &matrices,
                &mut rhs_sol,
                precision,
                1e-12,
                &mut ok_lanes,
            )
            .unwrap();

        assert_eq!(report.stable_lanes, batch - 1);
        assert_eq!(report.precision, precision);
        assert_eq!(report.used_metal, MetalContext::is_available());
        assert!(!ok_lanes[singular_lane]);
        if report.used_metal {
            assert_eq!(
                report.fallback_lanes, 0,
                "well-conditioned {precision:?} batch should not require CPU LU fallback"
            );
        }

        for t in 0..batch {
            if t == singular_lane {
                continue;
            }
            assert!(ok_lanes[t], "{precision:?} lane {t} unexpectedly failed");

            let a_t = &matrices[t * nn..(t + 1) * nn];
            for col in 0..nrhs {
                let b_col = &rhs[t * nr + col * n..t * nr + (col + 1) * n];
                let x_col = &rhs_sol[t * nr + col * n..t * nr + (col + 1) * n];
                let x_ref = &x_true[t * nr + col * n..t * nr + (col + 1) * n];
                let (berr, rel_res) = complex_normwise_backward_error(n, a_t, b_col, x_col);

                assert!(
                    berr < 1e-12 && rel_res < 1e-12,
                    "{precision:?} lane {t} col {col} berr={berr:e} rel_res={rel_res:e}"
                );

                for r in 0..n {
                    let err = (x_col[r] - x_ref[r]).norm();
                    assert!(
                        err < 1e-11,
                        "{precision:?} lane {t} col {col} row {r} err={err:e}"
                    );
                }
            }
        }
    }

    // 2. Pure Complex<f32> API.
    let matrices_c32: Vec<Complex<f32>> = matrices
        .iter()
        .map(|z| Complex::new(z.re as f32, z.im as f32))
        .collect();
    let mut rhs_c32: Vec<Complex<f32>> = rhs
        .iter()
        .map(|z| Complex::new(z.re as f32, z.im as f32))
        .collect();
    let mut ok_c32 = vec![false; batch];

    let rep_c32 = engine
        .factor_and_solve_complex32(
            n,
            nrhs,
            batch,
            &matrices_c32,
            &mut rhs_c32,
            1e-6,
            &mut ok_c32,
        )
        .unwrap();

    assert_eq!(rep_c32.stable_lanes, batch - 1);
    assert_eq!(rep_c32.used_metal, MetalContext::is_available());
    assert!(!ok_c32[singular_lane]);

    for t in 0..batch {
        if t == singular_lane {
            continue;
        }
        assert!(ok_c32[t]);
        for idx in 0..nr {
            let got = Complex::new(
                f64::from(rhs_c32[t * nr + idx].re),
                f64::from(rhs_c32[t * nr + idx].im),
            );
            let err = (got - x_true[t * nr + idx]).norm();
            assert!(err < 1e-4, "Complex32 lane {t} idx {idx} err={err:e}");
        }
    }

    // 3. Zero-copy Unified-Memory factor + solve split for both Complex32Pod and DsComplex2.
    if engine.is_using_metal() {
        let ctx = MetalContext::global().expect("metal context");
        let stride = batch.next_multiple_of(32);

        let mut a_c32 = ctx.alloc_shared::<Complex32Pod>(nn * stride).unwrap();
        let mut piv_c32 = ctx.alloc_shared::<u32>(n * stride).unwrap();
        let mut r_c32 = ctx.alloc_shared::<Complex32Pod>(nr * stride).unwrap();
        let mut st_c32 = ctx.alloc_shared::<u32>(batch).unwrap();

        {
            let a_soa = a_c32.as_mut_slice::<Complex32Pod>(nn * stride);
            let r_soa = r_c32.as_mut_slice::<Complex32Pod>(nr * stride);
            for t in 0..batch {
                for idx in 0..nn {
                    a_soa[idx * stride + t] = Complex32Pod::from_complex64(matrices[t * nn + idx]);
                }
                for idx in 0..nr {
                    r_soa[idx * stride + t] = Complex32Pod::from_complex64(rhs[t * nr + idx]);
                }
            }
        }

        engine
            .factor_buffers_complex32(
                &mut a_c32,
                &mut piv_c32,
                &mut st_c32,
                n,
                batch,
                stride,
                1e-6,
            )
            .unwrap();
        engine
            .solve_buffers_complex32(
                &a_c32,
                &piv_c32,
                &mut r_c32,
                &mut st_c32,
                n,
                nrhs,
                batch,
                stride,
                1e-6,
            )
            .unwrap();

        let status = st_c32.as_slice::<u32>(batch);
        let r_soa = r_c32.as_slice::<Complex32Pod>(nr * stride);
        assert_eq!(status[singular_lane], 0);
        for t in 0..batch {
            if t == singular_lane {
                continue;
            }
            assert_eq!(status[t], 1);
            for idx in 0..nr {
                let err = (r_soa[idx * stride + t].to_complex64() - x_true[t * nr + idx]).norm();
                assert!(err < 1e-4, "split c32 lane {t} idx {idx} err={err:e}");
            }
        }

        let mut a_dsc = ctx.alloc_shared::<DsComplex2>(nn * stride).unwrap();
        let mut piv_dsc = ctx.alloc_shared::<u32>(n * stride).unwrap();
        let mut r_dsc = ctx.alloc_shared::<DsComplex2>(nr * stride).unwrap();
        let mut st_dsc = ctx.alloc_shared::<u32>(batch).unwrap();

        {
            let a_soa = a_dsc.as_mut_slice::<DsComplex2>(nn * stride);
            let r_soa = r_dsc.as_mut_slice::<DsComplex2>(nr * stride);
            for t in 0..batch {
                for idx in 0..nn {
                    a_soa[idx * stride + t] = DsComplex2::from_complex64(matrices[t * nn + idx]);
                }
                for idx in 0..nr {
                    r_soa[idx * stride + t] = DsComplex2::from_complex64(rhs[t * nr + idx]);
                }
            }
        }

        engine
            .factor_buffers_dsc(
                &mut a_dsc,
                &mut piv_dsc,
                &mut st_dsc,
                n,
                batch,
                stride,
                1e-12,
            )
            .unwrap();
        engine
            .solve_buffers_dsc(
                &a_dsc,
                &piv_dsc,
                &mut r_dsc,
                &mut st_dsc,
                n,
                nrhs,
                batch,
                stride,
                1e-12,
            )
            .unwrap();

        let status_dsc = st_dsc.as_slice::<u32>(batch);
        let r_soa_dsc = r_dsc.as_slice::<DsComplex2>(nr * stride);
        assert_eq!(status_dsc[singular_lane], 0);
        for t in 0..batch {
            if t == singular_lane {
                continue;
            }
            assert_eq!(status_dsc[t], 1);
            for idx in 0..nr {
                let err =
                    (r_soa_dsc[idx * stride + t].to_complex64() - x_true[t * nr + idx]).norm();
                assert!(err < 1e-11, "split dsc lane {t} idx {idx} err={err:e}");
            }
        }
    }
}

#[test]
fn batched_dense_lu_complex_ill_conditioned_rf_ac_kappa_1e8() {
    let engine = MetalBatchedDenseLu::new();
    let n = 12usize;
    let nrhs = 2usize;
    let batch = 16usize;
    let nn = n * n;
    let nr = n * nrhs;
    let inv_sqrt_n = 1.0 / (n as f64).sqrt();

    let mut matrices = vec![Complex::<f64>::ZERO; batch * nn];
    let mut x_true = vec![Complex::<f64>::ZERO; batch * nr];
    let mut rhs = vec![Complex::<f64>::ZERO; batch * nr];

    // Build A^(t) = U^(t) * diag(1 .. 1e-8) * (V^(t))^H using exact unitary phase-shifted DFT
    // factors, giving exact 2-norm condition number kappa = 1e8 for every RF frequency lane.
    for t in 0..batch {
        let freq_shift = 0.17 * (t as f64);
        let mut u = vec![Complex::<f64>::ZERO; nn];
        let mut vh = vec![Complex::<f64>::ZERO; nn];

        for r in 0..n {
            let phi = 0.31 * (r as f64) + freq_shift;
            let psi = -0.23 * (r as f64) + 0.11 * (t as f64);
            for c in 0..n {
                let angle_u = 2.0 * std::f64::consts::PI * ((r * c) as f64) / (n as f64) + phi;
                let angle_v = -2.0 * std::f64::consts::PI * ((r * c) as f64) / (n as f64) + psi;
                u[r * n + c] = Complex::cis(angle_u) * inv_sqrt_n;
                vh[r * n + c] = Complex::cis(angle_v) * inv_sqrt_n;
            }
        }

        let lane_scale = 1.0 + 0.04 * (t as f64);
        let mut sigma = vec![0.0_f64; n];
        for (m, slot) in sigma.iter_mut().enumerate() {
            let frac = (m as f64) / ((n - 1) as f64);
            *slot = lane_scale * 10.0_f64.powf(-8.0 * frac);
        }

        for r in 0..n {
            for c in 0..n {
                let mut acc = ProductAccumulator::<Complex<f64>>::new();
                for m in 0..n {
                    acc.add_product(u[r * n + m] * sigma[m], vh[m * n + c]);
                }
                matrices[t * nn + r * n + c] = acc.rounded();
            }
        }

        for col in 0..nrhs {
            for r in 0..n {
                x_true[t * nr + col * n + r] = Complex::new(
                    0.7 * ((t * 5 + col * 3 + r) as f64 * 0.41).cos() + 0.15,
                    0.6 * ((t * 7 + col * 11 + r) as f64 * 0.29).sin() - 0.2,
                );
            }
            for r in 0..n {
                let mut acc = ProductAccumulator::<Complex<f64>>::new();
                for c in 0..n {
                    acc.add_product(matrices[t * nn + r * n + c], x_true[t * nr + col * n + c]);
                }
                rhs[t * nr + col * n + r] = acc.rounded();
            }
        }
    }

    // 1. DoubleSingleComplex (~48-bit) + CPU Complex<f64> IR polish solves kappa = 1e8 directly
    //    on GPU without falling back to CPU LU, achieving < 1e-12 backward error.
    let mut rhs_dsc = rhs.clone();
    let mut ok_dsc = vec![false; batch];

    let rep_dsc = engine
        .solve_batch_complex(n, nrhs, batch, &matrices, &mut rhs_dsc, 1e-14, &mut ok_dsc)
        .unwrap();

    assert_eq!(rep_dsc.stable_lanes, batch);
    assert_eq!(
        rep_dsc.precision,
        BatchedDenseComplexPrecision::DoubleSingleComplex
    );
    assert_eq!(rep_dsc.used_metal, MetalContext::is_available());
    if rep_dsc.used_metal {
        assert_eq!(
            rep_dsc.fallback_lanes, 0,
            "~48-bit DoubleSingleComplex + polish must solve kappa=1e8 on GPU without CPU LU fallback"
        );
    }

    for t in 0..batch {
        assert!(ok_dsc[t]);
        let a_t = &matrices[t * nn..(t + 1) * nn];
        for col in 0..nrhs {
            let b_col = &rhs[t * nr + col * n..t * nr + (col + 1) * n];
            let x_col = &rhs_dsc[t * nr + col * n..t * nr + (col + 1) * n];
            let x_ref = cpu_reference_dense_complex_solve(n, a_t, b_col);
            let (berr, rel_res) = complex_normwise_backward_error(n, a_t, b_col, x_col);

            assert!(
                berr < 1e-12 && rel_res < 1e-12,
                "DSC kappa=1e8 lane {t} col {col} berr={berr:e} rel_res={rel_res:e}"
            );

            let ref_diff = x_col
                .iter()
                .zip(&x_ref)
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0_f64, f64::max);
            let ref_norm = x_ref
                .iter()
                .map(|v| v.norm())
                .fold(0.0_f64, f64::max)
                .max(1.0);
            assert!(
                ref_diff / ref_norm < 1e-6,
                "DSC kappa=1e8 lane {t} col {col} forward diff vs CPU ref={:e}",
                ref_diff / ref_norm
            );
        }
    }

    // 2. Complex32 on kappa = 1e8 automatically engages CPU Complex<f64> fallback when 24-bit
    //    factors cannot converge IR, still delivering < 1e-12 backward error on every lane.
    let mut rhs_c32 = rhs.clone();
    let mut ok_c32 = vec![false; batch];

    let rep_c32 = engine
        .solve_batch_complex_with_precision(
            n,
            nrhs,
            batch,
            &matrices,
            &mut rhs_c32,
            BatchedDenseComplexPrecision::Complex32,
            1e-14,
            &mut ok_c32,
        )
        .unwrap();

    assert_eq!(rep_c32.stable_lanes, batch);
    assert_eq!(rep_c32.used_metal, MetalContext::is_available());

    for t in 0..batch {
        assert!(ok_c32[t]);
        let a_t = &matrices[t * nn..(t + 1) * nn];
        for col in 0..nrhs {
            let b_col = &rhs[t * nr + col * n..t * nr + (col + 1) * n];
            let x_col = &rhs_c32[t * nr + col * n..t * nr + (col + 1) * n];
            let (berr, rel_res) = complex_normwise_backward_error(n, a_t, b_col, x_col);

            assert!(
                berr < 1e-12 && rel_res < 1e-12,
                "C32+fallback kappa=1e8 lane {t} col {col} berr={berr:e} rel_res={rel_res:e}"
            );
        }
    }
}

#[test]
fn batched_dense_lu_complex_minimal_edge_sizes() {
    let engine = MetalBatchedDenseLu::new();

    for precision in [
        BatchedDenseComplexPrecision::Complex32,
        BatchedDenseComplexPrecision::DoubleSingleComplex,
    ] {
        // n = 1, nrhs = 1, batch = 1.
        let a1 = [Complex::new(2.0_f64, -3.0)];
        let mut b1 = [Complex::new(11.0_f64, -3.5)];
        let mut ok1 = [false];

        let rep1 = engine
            .solve_batch_complex_with_precision(1, 1, 1, &a1, &mut b1, precision, 1e-12, &mut ok1)
            .unwrap();

        assert_eq!(rep1.stable_lanes, 1);
        assert!(ok1[0]);
        let expected = Complex::new(11.0_f64, -3.5) / Complex::new(2.0_f64, -3.0);
        assert!((b1[0] - expected).norm() < 1e-13);

        // n = 2, nrhs = 0, batch = 2 (factor-only validation).
        let a2 = [
            Complex::new(1.0, 1.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
            Complex::new(2.0, -1.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::ZERO,
            Complex::ZERO,
        ];
        let mut b_empty: [Complex<f64>; 0] = [];
        let mut ok2 = [false, false];

        let rep2 = engine
            .solve_batch_complex_with_precision(
                2,
                0,
                2,
                &a2,
                &mut b_empty,
                precision,
                1e-12,
                &mut ok2,
            )
            .unwrap();

        assert_eq!(rep2.stable_lanes, 1);
        assert_eq!(ok2, [true, false]);

        // batch = 0.
        let mut ok0: [bool; 0] = [];
        let rep0 = engine
            .solve_batch_complex_with_precision(2, 1, 0, &[], &mut [], precision, 1e-12, &mut ok0)
            .unwrap();
        assert_eq!(rep0.stable_lanes, 0);
    }
}
