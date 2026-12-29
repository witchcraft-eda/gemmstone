//! Grivet-Talocia (2004) first-order Hamiltonian & direct eigenvalue sensitivity passivity
//! enforcement via minimum-Frobenius-norm `ΔC` perturbation.
#![forbid(unsafe_code)]

use super::{
    ImagHamMode, PassivityEnforcementResult, PassivityForm, PassivityOptions, PassivityReport,
    check_hamiltonian_internal, eval_passivity_at_omega, mat_mul_real, mat_transpose_real,
    validate_state_space,
};
use crate::error::SolveError;
use crate::lu::Lu;
use crate::mat::Mat;
use crate::spectral::svd::{Svd, SvdJob};
use alloc::{vec, vec::Vec};
use gemmstone_core::{Arithmetic, Complex, Magnitude, MatrixView};

/// Compute first-order sensitivity row `g = ∂ω / ∂vec(C)` (`len = p * n`, col-major `C`) for a
/// purely imaginary Hamiltonian eigenmode `(ω, [x; y])` (Grivet-Talocia 2004).
///
/// Returns `None` if the symplectic inner product `Im(yᴴ x)` is degenerate (`|Im(yᴴ x)| <= 1e-12`).
fn hamiltonian_omega_sensitivity(
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    form: PassivityForm,
    mode: &ImagHamMode,
) -> Result<Option<Vec<f64>>, SolveError> {
    let n = b.nrows();
    let p = d.nrows();
    let x = &mode.eigvec[0..n];
    let y = &mode.eigvec[n..(2 * n)];

    let mut yh_x = Complex::ZERO;
    for i in 0..n {
        yh_x = Arithmetic::mul_add(y[i].conj(), x[i], yh_x);
    }

    let denom = yh_x.im;
    if !denom.is_finite() || Magnitude::abs(denom) <= 1e-12 {
        return Ok(None);
    }

    // Compute `rhs_p = C x + Bᵀ y` (Immittance) or `C x + D Bᵀ y` (Scattering).
    let mut bty = vec![Complex::ZERO; p];
    for j in 0..p {
        let mut s = Complex::ZERO;
        for i in 0..n {
            s = Arithmetic::mul_add(Complex::from_cartesian(b[(i, j)], 0.0), y[i], s);
        }
        bty[j] = s;
    }

    let mut cx = vec![Complex::ZERO; p];
    for i in 0..p {
        let mut s = Complex::ZERO;
        for j in 0..n {
            s = Arithmetic::mul_add(Complex::from_cartesian(c[(i, j)], 0.0), x[j], s);
        }
        cx[i] = s;
    }

    let (v_vec, sign) = match form {
        PassivityForm::Immittance => {
            let r_d = Mat::try_from_fn(p, p, |i, j| {
                Complex::from_cartesian(d[(i, j)] + d[(j, i)], 0.0)
            })?;
            let lu_rd = Lu::new(r_d.view())?;
            let mut rhs = Mat::<Complex<f64>>::try_zeros(p, 1)?;
            for i in 0..p {
                rhs[(i, 0)] = cx[i] + bty[i];
            }
            let sol = lu_rd.solve(rhs.view())?;
            let v: Vec<Complex<f64>> = (0..p).map(|i| sol[(i, 0)]).collect();
            (v, 1.0_f64)
        }
        PassivityForm::Scattering => {
            let d_t = mat_transpose_real(d)?;
            let ddt = mat_mul_real(d, d_t.view())?;
            let r2 = Mat::try_from_fn(p, p, |i, j| {
                Complex::from_cartesian(if i == j { 1.0 } else { 0.0 } - ddt[(i, j)], 0.0)
            })?;
            let lu_r2 = Lu::new(r2.view())?;
            let mut rhs = Mat::<Complex<f64>>::try_zeros(p, 1)?;
            for i in 0..p {
                let mut dbty_i = Complex::ZERO;
                for j in 0..p {
                    dbty_i = Arithmetic::mul_add(
                        Complex::from_cartesian(d[(i, j)], 0.0),
                        bty[j],
                        dbty_i,
                    );
                }
                rhs[(i, 0)] = cx[i] + dbty_i;
            }
            let sol = lu_r2.solve(rhs.view())?;
            let v: Vec<Complex<f64>> = (0..p).map(|i| sol[(i, 0)]).collect();
            (v, -1.0_f64)
        }
    };

    let inv_denom = sign / denom;
    let mut grad = vec![0.0_f64; p * n];

    for col in 0..n {
        let x_conj = x[col].conj();
        for row in 0..p {
            // `Re(v_row * conj(x_col))`
            let z = v_vec[row] * x_conj;
            grad[col * p + row] = z.re * inv_denom;
        }
    }

    Ok(Some(grad))
}

/// Compute first-order sensitivity row `g = ∂λ_min(Ψ(ω)) / ∂vec(C)` (`len = p * n`, col-major `C`)
/// directly at frequency `ω`.
fn direct_eigenvalue_sensitivity(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    form: PassivityForm,
    omega: f64,
) -> Result<(f64, Vec<f64>), SolveError> {
    let n = a.nrows();
    let p = d.nrows();
    let (min_eig, q, h_jw, g_s) = eval_passivity_at_omega(a, b, c, d, form, omega)?;

    let mut g_q = vec![Complex::ZERO; n];
    for r in 0..n {
        let mut s = Complex::ZERO;
        for j in 0..p {
            s = Arithmetic::mul_add(g_s[(r, j)], q[j], s);
        }
        g_q[r] = s;
    }

    let (left_p, coeff) = match form {
        PassivityForm::Immittance => (q, 2.0_f64),
        PassivityForm::Scattering => {
            let mut h_q = vec![Complex::ZERO; p];
            for i in 0..p {
                let mut s = Complex::ZERO;
                for j in 0..p {
                    s = Arithmetic::mul_add(h_jw[(i, j)], q[j], s);
                }
                h_q[i] = s;
            }
            (h_q, -2.0_f64)
        }
    };

    let mut grad = vec![0.0_f64; p * n];

    for col in 0..n {
        let gq_conj = g_q[col].conj();
        for row in 0..p {
            let z = left_p[row] * gq_conj;
            grad[col * p + row] = coeff * z.re;
        }
    }

    Ok((min_eig, grad))
}

fn find_nearest_mode(modes: &[ImagHamMode], target_omega: f64) -> Option<&ImagHamMode> {
    let mut best: Option<&ImagHamMode> = None;
    let mut best_dist = f64::INFINITY;

    for mode in modes {
        let dist = Magnitude::abs(mode.omega - target_omega);
        if dist < best_dist {
            best_dist = dist;
            best = Some(mode);
        }
    }

    let tol = 1e-4 * target_omega.max(1.0);
    best.filter(|_| best_dist <= tol)
}

fn total_violation_score(report: &PassivityReport) -> f64 {
    let mut score = 0.0_f64;

    for band in &report.violation_bands {
        if band.min_eigenvalue < 0.0 {
            score += -band.min_eigenvalue;
        }
    }

    score
}

/// Enforce strict passivity on a real state-space macromodel `(A, B, C, D)` by computing a
/// minimum-Frobenius-norm first-order perturbation `ΔC` to the output/residue matrix `C`
/// (Grivet-Talocia 2004).
///
/// # Errors
///
/// Propagates [`SolveError`] from [`enforce_passivity_perturbation_with_options`].
pub fn enforce_passivity_perturbation(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    form: PassivityForm,
) -> Result<PassivityEnforcementResult, SolveError> {
    enforce_passivity_perturbation_with_options(a, b, c, d, PassivityOptions::new(form))
}

/// Enforce strict passivity on a real state-space macromodel `(A, B, C, D)` with explicit
/// [`PassivityOptions`].
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `options` is invalid or if `D` itself is not
/// asymptotically passive (since perturbing `C` alone cannot fix `ω → ∞` passivity),
/// [`SolveError::NonSquare`] or [`SolveError::DimensionMismatch`] on incompatible shapes,
/// [`SolveError::NonFinite`] if any input is non-finite, or [`SolveError::ConvergenceFailure`] if
/// passivity could not be restored within `options.max_iterations`.
pub fn enforce_passivity_perturbation_with_options(
    a: MatrixView<'_, f64>,
    b: MatrixView<'_, f64>,
    c: MatrixView<'_, f64>,
    d: MatrixView<'_, f64>,
    options: PassivityOptions,
) -> Result<PassivityEnforcementResult, SolveError> {
    options.validate()?;
    let (n, p) = validate_state_space(a, b, c, d)?;

    let (initial_report, mut modes) = check_hamiltonian_internal(a, b, c, d, options)?;

    if !initial_report.asymptotically_passive {
        return Err(SolveError::InvalidOption {
            name: "D",
            requirement: "strictly asymptotically passive (D + D^T > 0 or I - D^T D > 0)",
        });
    }

    let mut c_cur = Mat::try_from_view(c)?;

    if initial_report.is_passive {
        let delta_c = Mat::<f64>::try_zeros(p, n)?;
        return Ok(PassivityEnforcementResult {
            c_perturbed: c_cur,
            delta_c,
            delta_c_frobenius_norm: 0.0,
            iterations: 0,
            final_report: initial_report.clone(),
            initial_report,
        });
    }

    let mut cur_report = initial_report.clone();
    let num_vars = p * n;
    let mut iterations = 0usize;

    for _iter in 0..options.max_iterations {
        if cur_report.is_passive {
            break;
        }

        iterations += 1;

        let mut rows_z: Vec<Vec<f64>> = Vec::new();
        let mut rhs_delta: Vec<f64> = Vec::new();

        for band in &cur_report.violation_bands {
            let mut added_ham = false;

            if band.omega_low > 1e-10 && band.omega_high.is_finite() {
                let hw = 0.5 * (band.omega_high - band.omega_low);

                if let (Some(m_lo), Some(m_hi)) = (
                    find_nearest_mode(&modes, band.omega_low),
                    find_nearest_mode(&modes, band.omega_high),
                ) && let (Some(g_lo), Some(g_hi)) = (
                    hamiltonian_omega_sensitivity(b, c_cur.view(), d, options.form, m_lo)?,
                    hamiltonian_omega_sensitivity(b, c_cur.view(), d, options.form, m_hi)?,
                ) {
                    let shift_mag =
                        0.55 * hw + 0.1 * options.safety_margin * band.omega_low.max(1.0);
                    rows_z.push(g_lo);
                    rhs_delta.push(shift_mag);
                    rows_z.push(g_hi);
                    rhs_delta.push(-shift_mag);
                    added_ham = true;
                }
            }

            if !added_ham {
                let (min_e, grad) = direct_eigenvalue_sensitivity(
                    a,
                    b,
                    c_cur.view(),
                    d,
                    options.form,
                    band.peak_omega,
                )?;
                let target_shift = (-min_e).max(0.0) + options.safety_margin;
                rows_z.push(grad);
                rhs_delta.push(target_shift);
            }
        }

        if rows_z.is_empty() {
            break;
        }

        let m_c = rows_z.len();
        let z_mat = Mat::try_from_fn(m_c, num_vars, |i, j| rows_z[i][j])?;
        let rhs_mat = Mat::try_from_fn(m_c, 1, |i, _| rhs_delta[i])?;

        // Solve minimum-Frobenius-norm `min ||ΔC||_F` subject to `Z vec(ΔC) = δ` via SVD.
        let svd = Svd::new(z_mat.view(), SvdJob::Thin)?;
        let step_vec = svd.solve_min_norm(rhs_mat.view(), None)?;

        // Backtracking line search to guarantee passivity progress without overshoot.
        let cur_score = total_violation_score(&cur_report);
        let mut accepted = false;
        let mut best_cand: Option<(Mat<f64>, PassivityReport, Vec<ImagHamMode>, f64)> = None;

        for &alpha in &[1.0_f64, 0.5, 0.25, 0.1] {
            let cand_c = Mat::try_from_fn(p, n, |r, col| {
                c_cur[(r, col)] + alpha * step_vec[(col * p + r, 0)]
            })?;
            let (cand_rep, cand_modes) =
                check_hamiltonian_internal(a, b, cand_c.view(), d, options)?;

            if cand_rep.is_passive {
                c_cur = cand_c;
                cur_report = cand_rep;
                modes = cand_modes;
                accepted = true;
                break;
            }

            let cand_score = total_violation_score(&cand_rep);

            if cand_score < cur_score {
                c_cur = cand_c;
                cur_report = cand_rep;
                modes = cand_modes;
                accepted = true;
                break;
            }

            let better_fallback = match &best_cand {
                None => true,
                Some((_, _, _, bs)) => cand_score < *bs,
            };

            if better_fallback {
                best_cand = Some((cand_c, cand_rep, cand_modes, cand_score));
            }
        }

        if !accepted {
            // Fallback to direct peak-eigenvalue constraints when Hamiltonian steps stalled.
            let mut fb_rows: Vec<Vec<f64>> = Vec::new();
            let mut fb_rhs: Vec<f64> = Vec::new();

            for band in &cur_report.violation_bands {
                let (min_e, grad) = direct_eigenvalue_sensitivity(
                    a,
                    b,
                    c_cur.view(),
                    d,
                    options.form,
                    band.peak_omega,
                )?;
                fb_rows.push(grad);
                fb_rhs.push((-min_e).max(0.0) + options.safety_margin);
            }

            let m_fb = fb_rows.len();
            let z_fb = Mat::try_from_fn(m_fb, num_vars, |i, j| fb_rows[i][j])?;
            let r_fb = Mat::try_from_fn(m_fb, 1, |i, _| fb_rhs[i])?;
            let svd_fb = Svd::new(z_fb.view(), SvdJob::Thin)?;
            let step_fb = svd_fb.solve_min_norm(r_fb.view(), None)?;

            let mut fb_accepted = false;

            for &alpha in &[1.0_f64, 0.5, 0.25] {
                let cand_c = Mat::try_from_fn(p, n, |r, col| {
                    c_cur[(r, col)] + alpha * step_fb[(col * p + r, 0)]
                })?;
                let (cand_rep, cand_modes) =
                    check_hamiltonian_internal(a, b, cand_c.view(), d, options)?;

                if cand_rep.is_passive || total_violation_score(&cand_rep) < cur_score {
                    c_cur = cand_c;
                    cur_report = cand_rep;
                    modes = cand_modes;
                    fb_accepted = true;
                    break;
                }
            }

            if !fb_accepted && let Some((cand_c, cand_rep, cand_modes, _)) = best_cand {
                c_cur = cand_c;
                cur_report = cand_rep;
                modes = cand_modes;
            }
        }
    }

    if !cur_report.is_passive {
        return Err(SolveError::ConvergenceFailure);
    }

    let delta_c = Mat::try_from_fn(p, n, |r, col| c_cur[(r, col)] - c[(r, col)])?;
    let delta_c_frobenius_norm = delta_c.norm_frobenius();

    Ok(PassivityEnforcementResult {
        c_perturbed: c_cur,
        delta_c,
        delta_c_frobenius_norm,
        iterations,
        initial_report,
        final_report: cur_report,
    })
}
