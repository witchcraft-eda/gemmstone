use gemmstone_core::{MatrixView, VectorView};
use gemmstone_dense::componentwise_backward_error;
use gemmstone_kernels::panel::dot_conj_contiguous;
use gemmstone_matrix::Mat;

use super::equilibration::{
    FP16_THETA_MAX, compute_higham_scale, pivot_perturbation_thresholds,
    ruiz_equilibrate_row_major_f64_into, unscale_and_widen_lu32_into,
};
use super::refine::{dgks_orthogonalize_column, refine_equilibrated_gmres_ir_into};
use super::{
    HipWmmaGmresIrOptions, HipWmmaGmresIrReport, HipWmmaGmresIrWorkspace, HipWmmaGmresMode,
    HipWmmaPrecision, f32_to_fp8_e4m3, fp8_e4m3_to_f32,
};

fn ruiz_equilibrate_row_major_f64(
    a: MatrixView<'_, f64>,
    sweeps: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = a.nrows();
    let mut ws = HipWmmaGmresIrWorkspace::new_stateless();
    ws.ensure_host_capacity(n, 1);
    if !ruiz_equilibrate_row_major_f64_into(a, sweeps, &mut ws) {
        return None;
    }
    Some((
        ws.a_hat_rm[..n * n].to_vec(),
        ws.row_scales[..n].to_vec(),
        ws.col_scales[..n].to_vec(),
    ))
}

fn unscale_and_widen_lu32(
    lu32: &[f32],
    n: usize,
    factor_scale: f64,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut lu64 = vec![0.0_f64; n * n];
    let mut inv_diag = vec![0.0_f64; n];
    if !unscale_and_widen_lu32_into(lu32, n, factor_scale, &mut lu64, &mut inv_diag) {
        return None;
    }
    Some((lu64, inv_diag))
}

#[allow(clippy::too_many_arguments)]
fn refine_equilibrated_gmres_ir(
    a: MatrixView<'_, f64>,
    b: &[f64],
    a_hat_rm: &[f64],
    col_scales: &[f64],
    b_hat: &[f64],
    lu64: &[f64],
    piv: &[usize],
    inv_diag: &[f64],
    options: HipWmmaGmresIrOptions,
    target_tol: f64,
    used_wmma: bool,
) -> Option<(Vec<f64>, HipWmmaGmresIrReport)> {
    let n = b.len();
    let m_sub = options.gmres_subspace.clamp(1, n);
    let mut ws = HipWmmaGmresIrWorkspace::new_stateless();
    ws.ensure_host_capacity(n, m_sub);
    ws.a_hat_rm[..n * n].copy_from_slice(a_hat_rm);
    ws.col_scales[..n].copy_from_slice(col_scales);
    ws.b_hat[..n].copy_from_slice(b_hat);
    ws.lu64[..n * n].copy_from_slice(lu64);
    ws.piv[..n].copy_from_slice(piv);
    ws.inv_diag[..n].copy_from_slice(inv_diag);
    let mut x = vec![0.0_f64; n];
    let rep =
        refine_equilibrated_gmres_ir_into(a, b, &mut x, &mut ws, options, target_tol, used_wmma)?;
    Some((x, rep))
}

/// Quantize an `f32` value to IEEE-754 binary16 range & 10-bit mantissa (returns `f32::INFINITY`
/// on FP16 overflow and flushes tiny subnormals just like hardware FP16 WMMA inputs).
fn quantize_f16_sim(x: f32) -> f32 {
    let bits = gemmstone_kernels::f32_to_f16_bits(x);
    gemmstone_kernels::f16_bits_to_f32(bits)
}

/// Quantize an `f32` value to BF16 (7-bit mantissa, full FP32 exponent).
fn quantize_bf16_sim(x: f32) -> f32 {
    let bits = gemmstone_kernels::f32_to_bf16_bits(x);
    gemmstone_kernels::bf16_bits_to_f32(bits)
}

/// CPU low-precision blocked LU simulator mirroring `lu_factor_panel_f32` (including safe
/// diagonal perturbation) and `FP16`/`BF16`/`FP8` quantized Schur complement updates.
fn factor_lowprec_cpu_sim(
    a_scaled: &[f32],
    n: usize,
    precision: HipWmmaPrecision,
    max_abs_scaled: f64,
    allow_pivot_perturbation: bool,
) -> Option<(Vec<f32>, Vec<usize>, usize)> {
    let mut a = a_scaled.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    let (tiny_piv, tiny_pert) = pivot_perturbation_thresholds(max_abs_scaled);
    let mut perturbed_pivots = 0usize;
    let q = |v: f32| match precision {
        HipWmmaPrecision::Fp16 => quantize_f16_sim(v),
        HipWmmaPrecision::Bf16 => quantize_bf16_sim(v),
        HipWmmaPrecision::Fp8E4m3 => fp8_e4m3_to_f32(f32_to_fp8_e4m3(v)),
    };

    for k in 0..n {
        let mut best_v = -1.0_f32;
        let mut best_r = k;

        for r in k..n {
            let v = a[r * n + k].abs();

            if !v.is_finite() {
                return None;
            }

            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }

        if !best_v.is_finite() || best_v == 0.0 {
            return None;
        }

        let mut piv_val = a[best_r * n + k];

        if best_v < tiny_piv {
            if allow_pivot_perturbation && tiny_pert > 0.0 {
                piv_val = tiny_pert.copysign(piv_val);
                a[best_r * n + k] = piv_val;
                perturbed_pivots += 1;
            } else {
                return None;
            }
        }

        let inv_p = 1.0_f32 / piv_val;

        if !inv_p.is_finite() || inv_p == 0.0 {
            return None;
        }

        if best_r != k {
            piv.swap(k, best_r);

            for c in 0..n {
                a.swap(k * n + c, best_r * n + c);
            }
        }

        for r in (k + 1)..n {
            let mult = q(a[r * n + k] * inv_p);

            if !mult.is_finite() {
                return None;
            }

            a[r * n + k] = mult;

            for c in (k + 1)..n {
                let ukc = q(a[k * n + c]);
                let updated = (-mult).mul_add(ukc, a[r * n + c]);

                if !updated.is_finite() {
                    return None;
                }

                a[r * n + c] = updated;
            }
        }
    }

    Some((a, piv, perturbed_pivots))
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

#[test]
fn higham_theta_fp16_scaling_prevents_overflow_and_underflow() {
    let n = 32usize;
    let target_tol = 64.0 * (n as f64) * f64::EPSILON;
    let mut seed = 0x1122_3344_5566_7788_u64;

    // Test both overflow-prone (`1e6`, well above FP16_MAX = 65504) and underflow-prone
    // (`1e-6`, deep in FP16 subnormal range) un-equilibrated matrices!
    for &global_scale in &[1.0e6_f64, 1.0e-6_f64] {
        let mut a = Mat::<f64>::zeros(n, n);

        for r in 0..n {
            for c in 0..n {
                a[(r, c)] = lcg(&mut seed) * 0.1 * global_scale;
            }

            a[(r, r)] += 4.0 * global_scale;
        }

        let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed) * global_scale).collect();
        let (a_hat_rm, row_scales, col_scales) =
            ruiz_equilibrate_row_major_f64(a.view(), 0).expect("no-ruiz copy");
        let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();

        let (scale_f16, max_abs) =
            compute_higham_scale(HipWmmaPrecision::Fp16, &a_hat_rm).expect("higham scale");
        assert!(
            (max_abs * scale_f16 - FP16_THETA_MAX).abs() <= 1e-6 * FP16_THETA_MAX,
            "expected Higham theta=0.1 scaling to map max_abs to {FP16_THETA_MAX}, got {}",
            max_abs * scale_f16
        );

        let a_scaled: Vec<f32> = a_hat_rm.iter().map(|&v| (v * scale_f16) as f32).collect();
        let (lu32, piv, _) = factor_lowprec_cpu_sim(
            &a_scaled,
            n,
            HipWmmaPrecision::Fp16,
            max_abs * scale_f16,
            true,
        )
        .expect("FP16 scaled LU must succeed without overflow or underflow");
        let (lu64, inv_diag) = unscale_and_widen_lu32(&lu32, n, scale_f16).expect("unscale LU");

        let opts = HipWmmaGmresIrOptions {
            wmma_precision: HipWmmaPrecision::Fp16,
            ruiz_sweeps: 0,
            ..Default::default()
        };
        let (x, rep) = refine_equilibrated_gmres_ir(
            a.view(),
            &b,
            &a_hat_rm,
            &col_scales,
            &b_hat,
            &lu64,
            &piv,
            &inv_diag,
            opts,
            target_tol,
            false,
        )
        .expect("GMRES-IR must converge after Higham FP16 scaling");

        assert!(rep.converged && rep.backward_error <= target_tol);
        let verified = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .expect("verified berr");
        assert!(
            verified <= target_tol,
            "global_scale={global_scale:.1e}: verified berr={verified:.3e} > {target_tol:.3e}"
        );
    }
}

#[test]
fn safe_diagonal_perturbation_recovers_near_zero_pivot_but_rejects_singular_zero_column() {
    let n = 16usize;
    let target_tol = 64.0 * (n as f64) * f64::EPSILON;
    let mut seed = 0xAABB_CCDD_EEFF_0011_u64;

    // 1. Truly singular matrix with an exact zero column MUST be rejected even when
    //    `allow_pivot_perturbation = true`.
    let mut singular = vec![0.0_f32; n * n];

    for r in 0..n {
        if r != 5 {
            singular[r * n + r] = 2.0;
        }
    }

    assert!(
        factor_lowprec_cpu_sim(&singular, n, HipWmmaPrecision::Bf16, 2.0, true).is_none(),
        "truly singular zero column must still be rejected"
    );

    // 2. Non-singular matrix with one tiny 1e-12 diagonal entry (< tiny_piv = 1e-10):
    //    rejected when perturbation disabled, recovered via GMRES-IR when enabled!
    let mut a = Mat::<f64>::zeros(n, n);

    for r in 0..n {
        for c in 0..n {
            a[(r, c)] = lcg(&mut seed) * 0.02;
        }

        a[(r, r)] = if r == 7 { 1.0e-12 } else { 3.0 };
    }

    // Zero out off-diagonals in column 7 so partial pivoting picks the 1e-12 diagonal pivot.
    for r in 0..n {
        if r != 7 {
            a[(r, 7)] = 0.0;
        }
    }

    let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
    let (a_hat_rm, row_scales, col_scales) =
        ruiz_equilibrate_row_major_f64(a.view(), 0).expect("copy");
    let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();
    let a32: Vec<f32> = a_hat_rm.iter().map(|&v| v as f32).collect();

    assert!(
        factor_lowprec_cpu_sim(&a32, n, HipWmmaPrecision::Bf16, 3.0, false).is_none(),
        "tiny 1e-12 pivot should fail without safe diagonal perturbation"
    );

    let (lu32, piv, perturbed) = factor_lowprec_cpu_sim(&a32, n, HipWmmaPrecision::Bf16, 3.0, true)
        .expect("safe diagonal perturbation should rescue tiny pivot");
    assert!(perturbed >= 1, "expected at least one perturbed pivot");

    let (lu64, inv_diag) = unscale_and_widen_lu32(&lu32, n, 1.0).expect("widen");
    let opts = HipWmmaGmresIrOptions {
        wmma_precision: HipWmmaPrecision::Bf16,
        ruiz_sweeps: 0,
        max_gmres_restarts: 4,
        gmres_subspace: 16,
        ..Default::default()
    };
    let (x, rep) = refine_equilibrated_gmres_ir(
        a.view(),
        &b,
        &a_hat_rm,
        &col_scales,
        &b_hat,
        &lu64,
        &piv,
        &inv_diag,
        opts,
        target_tol,
        false,
    )
    .expect("GMRES-IR must recover full FP64 accuracy from perturbed low-prec preconditioner");

    assert!(rep.converged && rep.backward_error <= target_tol);
    let verified = componentwise_backward_error(
        a.view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .expect("verified berr");
    assert!(verified <= target_tol, "verified={verified:.3e}");
}

#[test]
fn overshoot_reset_to_zero_recovers_when_initial_preconditioner_blows_up() {
    let n = 24usize;
    let target_tol = 64.0 * (n as f64) * f64::EPSILON;
    let mut seed = 0x5566_7788_99AA_BBCC_u64;

    let mut a = Mat::<f64>::zeros(n, n);

    for r in 0..n {
        for c in 0..n {
            a[(r, c)] = lcg(&mut seed) * 0.1;
        }

        a[(r, r)] += 5.0;
    }

    let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
    let (a_hat_rm, row_scales, col_scales) =
        ruiz_equilibrate_row_major_f64(a.view(), 3).expect("ruiz");
    let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();

    // Build a grossly mis-scaled diagonal preconditioner (`inv_diag = 1000 * diag^-1`)
    // whose first solve `x_hat = M^{-1} b_hat` massively overshoots `||r|| > 2 * ||b_hat||`!
    let mut lu64 = vec![0.0_f64; n * n];
    let mut inv_diag = vec![0.0_f64; n];
    let piv: Vec<usize> = (0..n).collect();

    for i in 0..n {
        let d = a_hat_rm[i * n + i] * 1.0e-3;
        lu64[i * n + i] = d;
        inv_diag[i] = 1.0 / d;
    }

    let opts = HipWmmaGmresIrOptions {
        wmma_precision: HipWmmaPrecision::Fp16,
        max_ir_steps: 4,
        max_gmres_restarts: 4,
        gmres_subspace: n,
        ..Default::default()
    };
    let (x, rep) = refine_equilibrated_gmres_ir(
        a.view(),
        &b,
        &a_hat_rm,
        &col_scales,
        &b_hat,
        &lu64,
        &piv,
        &inv_diag,
        opts,
        target_tol,
        false,
    )
    .expect("x_hat = 0 overshoot reset + GMRES-IR must recover full FP64 accuracy");

    assert_eq!(rep.mode, HipWmmaGmresMode::WmmaGmresIr);
    assert_eq!(
        rep.ir_iterations, 0,
        "first-step blowup should reset x_hat=0 and go directly to GMRES-IR"
    );
    assert!(rep.gmres_iterations > 0);
    assert!(rep.converged && rep.backward_error <= target_tol);

    let verified = componentwise_backward_error(
        a.view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .expect("verified berr");
    assert!(verified <= target_tol, "verified={verified:.3e}");
}

#[test]
fn dgks_two_pass_preserves_machine_orthogonality_on_near_collinear_vectors() {
    let n = 64usize;
    let m_sub = 16usize;
    let mut v_buf = vec![0.0_f64; n * (m_sub + 1)];
    let mut h = vec![0.0_f64; (m_sub + 1) * m_sub];
    let mut dgks_corr = vec![0.0_f64; m_sub + 1];

    // Start with normalized `v_0` and feed nearly collinear vectors (`v_0 + 1e-7 * e_k`)
    // that cause severe single-pass CGS orthogonality loss without DGKS pass 2.
    v_buf[..n].fill(1.0 / (n as f64).sqrt());

    for j in 0..m_sub {
        let (v_prev, v_rest) = v_buf.split_at_mut((j + 1) * n);
        let w = &mut v_rest[..n];
        w.copy_from_slice(&v_prev[..n]);
        w[j + 1] += 1.0e-7;
        let h_next = dgks_orthogonalize_column(v_prev, n, j, m_sub, w, &mut h, &mut dgks_corr)
            .expect("dgks");
        assert!(h_next > 0.0);
    }

    let mut max_orth_err = 0.0_f64;

    for i in 0..=m_sub {
        let vi = &v_buf[i * n..(i + 1) * n];

        for k in 0..=m_sub {
            let vk = &v_buf[k * n..(k + 1) * n];
            let dot = dot_conj_contiguous(vi, vk);
            let expected = if i == k { 1.0 } else { 0.0 };
            max_orth_err = max_orth_err.max((dot - expected).abs());
        }
    }

    assert!(
        max_orth_err < 1.0e-13,
        "DGKS orthogonality loss too large: ||V^T V - I||_inf = {max_orth_err:.3e}"
    );
}

#[test]
fn ill_conditioned_kappa_1e8_converges_via_dgks_gmres_ir() {
    let n = 48usize;
    let target_tol = 64.0 * (n as f64) * f64::EPSILON;
    let mut seed = 0xFEED_FACE_CAFE_1234_u64;

    // Build graded ill-conditioned matrix with kappa ~ 1e8.
    let mut a = Mat::<f64>::zeros(n, n);

    for r in 0..n {
        let s = 10.0_f64.powf(-8.0 * (r as f64) / ((n - 1) as f64));

        for c in 0..n {
            a[(r, c)] = lcg(&mut seed) * 0.05 * s;
        }

        a[(r, r)] += 2.0 * s;
    }

    // Mix rows/columns with a well-conditioned orthogonal-like shear so Ruiz alone cannot
    // completely remove the 1e8 conditioning gap.
    let mut a_mixed = Mat::<f64>::zeros(n, n);

    for r in 0..n {
        for c in 0..n {
            let mut acc = a[(r, c)];

            if r + 1 < n {
                acc += 0.35 * a[(r + 1, c)];
            }

            if c > 0 {
                acc += 0.25 * a[(r, c - 1)];
            }

            a_mixed[(r, c)] = acc;
        }
    }

    let b: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
    let (a_hat_rm, row_scales, col_scales) =
        ruiz_equilibrate_row_major_f64(a_mixed.view(), 5).expect("ruiz");
    let b_hat: Vec<f64> = b.iter().zip(&row_scales).map(|(&bi, &s)| bi / s).collect();
    let (scale_f16, max_abs) =
        compute_higham_scale(HipWmmaPrecision::Fp16, &a_hat_rm).expect("scale");
    let a_scaled: Vec<f32> = a_hat_rm.iter().map(|&v| (v * scale_f16) as f32).collect();

    let (lu32, piv, _) = factor_lowprec_cpu_sim(
        &a_scaled,
        n,
        HipWmmaPrecision::Fp16,
        max_abs * scale_f16,
        true,
    )
    .expect("lowprec LU");
    let (lu64, inv_diag) = unscale_and_widen_lu32(&lu32, n, scale_f16).expect("widen");
    let opts = HipWmmaGmresIrOptions {
        wmma_precision: HipWmmaPrecision::Fp16,
        max_ir_steps: 4,
        max_gmres_restarts: 4,
        gmres_subspace: 24,
        ..Default::default()
    };

    let (x, rep) = refine_equilibrated_gmres_ir(
        a_mixed.view(),
        &b,
        &a_hat_rm,
        &col_scales,
        &b_hat,
        &lu64,
        &piv,
        &inv_diag,
        opts,
        target_tol,
        false,
    )
    .expect("DGKS GMRES-IR should converge on kappa ~ 1e8 system");

    assert!(rep.converged && rep.backward_error <= target_tol);
    let verified = componentwise_backward_error(
        a_mixed.view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .expect("verified berr");
    assert!(verified <= target_tol, "verified={verified:.3e}");
}
