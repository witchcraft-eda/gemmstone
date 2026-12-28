use super::{CompIntervalAcc, VerifiedComplexDisk, VerifiedGeneralSpectrum};
use crate::error::SolveError;
use crate::lu::Lu;
use crate::mat::Mat;
use crate::spectral::schur::Schur;
use crate::spectral::sylvester::schur_blocks;
use alloc::{vec, vec::Vec};
use broomstick_interval::Interval;
use gemmstone_core::MatrixView;

/// Certify complex Gershgorin disks for `A` via a real candidate similarity pair `(x_mat, y_mat)`
/// (`y_mat ≈ x_mat⁻¹`), a block partition `blocks` (`size ∈ {1, 2}`), and positive per-block
/// diagonal similarity weights `block_weights`.
fn certify_similarity_gershgorin(
    a: MatrixView<'_, f64>,
    x_mat: MatrixView<'_, f64>,
    y_mat: MatrixView<'_, f64>,
    blocks: &[(usize, usize)],
    block_weights: &[f64],
) -> Result<VerifiedGeneralSpectrum, SolveError> {
    let n = a.nrows();

    // Expand per-block weights into length-n diagonal entries so D commutes with block-unitary U.
    let mut d_vec = vec![1.0_f64; n];

    for (&(start, size), &w) in blocks.iter().zip(block_weights) {
        if !w.is_finite() || w <= 0.0 {
            return Err(SolveError::OutOfRange);
        }

        for slot in d_vec.iter_mut().skip(start).take(size) {
            *slot = w;
        }
    }

    // Rigorous [F] ∋ Y X - I and scaled ||D⁻¹ F D||_∞.
    let mut f_scaled_max = 0.0_f64;

    for i in 0..n {
        let di = Interval::point(d_vec[i]).map_err(|_| SolveError::NonFinite)?;
        let mut row_sum = Interval::ZERO;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(-1.0);
            }

            for k in 0..n {
                acc.add_prod(y_mat[(i, k)], x_mat[(k, j)]);
            }

            let f_ij = acc.finish();

            if !f_ij.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            let dj = Interval::point(d_vec[j]).map_err(|_| SolveError::NonFinite)?;
            let ratio = dj.checked_div(di).map_err(|_| SolveError::OutOfRange)?;
            let term = (f_ij * ratio).abs();
            row_sum += term;
        }

        let hi = row_sum.upper().ok_or(SolveError::OutOfRange)?;

        if !hi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if hi > f_scaled_max {
            f_scaled_max = hi;
        }
    }

    if f_scaled_max >= 1.0 {
        return Err(SolveError::Inaccurate);
    }

    // Rigorous [P] ∋ A X.
    let mut p_mid = vec![0.0_f64; n * n];
    let mut p_del = vec![Interval::ZERO; n * n];

    for i in 0..n {
        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                acc.add_prod(a[(i, k)], x_mat[(k, j)]);
            }

            let pij = acc.finish();
            let mid = pij.midpoint().ok_or(SolveError::OutOfRange)?;
            p_mid[i * n + j] = mid;
            p_del[i * n + j] = pij - Interval::point(mid).map_err(|_| SolveError::NonFinite)?;
        }
    }

    // Rigorous [M_tilde] ∋ D⁻¹ (Y A X) D = D⁻¹ (Y P) D, plus ||M_tilde||_∞.
    let mut m_tilde = vec![Interval::ZERO; n * n];
    let mut m_norm_inf = 0.0_f64;

    for i in 0..n {
        let di = Interval::point(d_vec[i]).map_err(|_| SolveError::NonFinite)?;
        let mut row_sum = Interval::ZERO;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                let yik = y_mat[(i, k)];
                acc.add_prod(yik, p_mid[k * n + j]);

                let del = p_del[k * n + j];

                if del != Interval::ZERO {
                    let y_iv = Interval::point(yik).map_err(|_| SolveError::NonFinite)?;
                    acc.add_interval(y_iv * del);
                }
            }

            let m_ij = acc.finish();

            if !m_ij.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            let dj = Interval::point(d_vec[j]).map_err(|_| SolveError::NonFinite)?;
            let ratio = dj.checked_div(di).map_err(|_| SolveError::OutOfRange)?;
            let scaled = m_ij * ratio;

            if !scaled.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            m_tilde[i * n + j] = scaled;
            row_sum += scaled.abs();
        }

        let hi = row_sum.upper().ok_or(SolveError::OutOfRange)?;

        if !hi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if hi > m_norm_inf {
            m_norm_inf = hi;
        }
    }

    let has_2x2 = blocks.iter().any(|&(_, sz)| sz == 2);
    let u_factor = if has_2x2 {
        Interval::point(2.0).map_err(|_| SolveError::NonFinite)?
    } else {
        Interval::ONE
    };

    let phi_iv = Interval::from_bounds(0.0, f_scaled_max).map_err(|_| SolveError::NonFinite)?;
    let one_minus_phi = Interval::ONE - phi_iv;
    let m_norm_iv = Interval::from_bounds(0.0, m_norm_inf).map_err(|_| SolveError::NonFinite)?;
    let eta_sim_iv = (u_factor * phi_iv * m_norm_iv)
        .checked_div(one_minus_phi)
        .map_err(|_| SolveError::Inaccurate)?;

    let half = Interval::point(0.5).map_err(|_| SolveError::NonFinite)?;
    let sqrt2 = Interval::point(2.0)
        .map_err(|_| SolveError::NonFinite)?
        .sqrt()
        .map_err(|_| SolveError::NonFinite)?;
    let inv_sqrt2 = Interval::ONE
        .checked_div(sqrt2)
        .map_err(|_| SolveError::NonFinite)?;

    let mut disks = Vec::with_capacity(n);
    let mut max_radius = 0.0_f64;

    for &(r_start, r_size) in blocks {
        if r_size == 1 {
            let diag = m_tilde[r_start * n + r_start];
            let center_re = diag.midpoint().ok_or(SolveError::OutOfRange)?;
            let mut rad_iv =
                (diag - Interval::point(center_re).map_err(|_| SolveError::NonFinite)?).abs()
                    + eta_sim_iv;

            for &(c_start, c_size) in blocks {
                if c_start == r_start {
                    continue;
                }

                if c_size == 1 {
                    rad_iv += m_tilde[r_start * n + c_start].abs();
                } else {
                    let a0 = m_tilde[r_start * n + c_start];
                    let a1 = m_tilde[r_start * n + c_start + 1];
                    rad_iv += a0.hypot(a1) * sqrt2;
                }
            }

            let radius = rad_iv.upper().ok_or(SolveError::OutOfRange)?;

            if !radius.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if radius > max_radius {
                max_radius = radius;
            }

            disks.push(VerifiedComplexDisk {
                center_re,
                center_im: 0.0,
                radius,
            });
        } else {
            // Unitary 2x2 transformation U_2^* M_bb U_2 diagonalizes normal 2x2 real blocks.
            let a00 = m_tilde[r_start * n + r_start];
            let a01 = m_tilde[r_start * n + r_start + 1];
            let a10 = m_tilde[(r_start + 1) * n + r_start];
            let a11 = m_tilde[(r_start + 1) * n + r_start + 1];

            let re_iv = (a00 + a11) * half;
            let im_iv = (a01 - a10) * half;
            let off_re_iv = (a00 - a11) * half;
            let off_im_iv = (a01 + a10) * half;

            let center_re = re_iv.midpoint().ok_or(SolveError::OutOfRange)?;
            let center_im = im_iv.midpoint().ok_or(SolveError::OutOfRange)?;

            let center_err = (re_iv
                - Interval::point(center_re).map_err(|_| SolveError::NonFinite)?)
            .hypot(im_iv - Interval::point(center_im).map_err(|_| SolveError::NonFinite)?);
            let intra_off = off_re_iv.hypot(off_im_iv);
            let mut rad_iv = center_err + intra_off + eta_sim_iv;

            for &(c_start, c_size) in blocks {
                if c_start == r_start {
                    continue;
                }

                if c_size == 1 {
                    let b0 = m_tilde[r_start * n + c_start];
                    let b1 = m_tilde[(r_start + 1) * n + c_start];
                    rad_iv += b0.hypot(b1) * inv_sqrt2;
                } else {
                    let p = m_tilde[r_start * n + c_start];
                    let q = m_tilde[r_start * n + c_start + 1];
                    let s = m_tilde[(r_start + 1) * n + c_start];
                    let t = m_tilde[(r_start + 1) * n + c_start + 1];

                    let t1 = ((p + t) * half).hypot((q - s) * half);
                    let t2 = ((p - t) * half).hypot((q + s) * half);
                    rad_iv += t1 + t2;
                }
            }

            let radius = rad_iv.upper().ok_or(SolveError::OutOfRange)?;

            if !radius.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if radius > max_radius {
                max_radius = radius;
            }

            disks.push(VerifiedComplexDisk {
                center_re,
                center_im,
                radius,
            });
            disks.push(VerifiedComplexDisk {
                center_re,
                center_im: -center_im,
                radius,
            });
        }
    }

    Ok(VerifiedGeneralSpectrum { disks, max_radius })
}

/// Compute mathematically certified complex Gershgorin disks enclosing every eigenvalue of a
/// general (possibly non-symmetric or defective) real square matrix `A`.
///
/// Computes the real Schur decomposition `A ≈ Q T Qᵀ`, verifies similarity residuals and
/// orthogonality/invertibility defects in outward-rounded [`Interval<f64>`] arithmetic, and
/// certifies Gershgorin disks for both `1 × 1` real and `2 × 2` complex-conjugate blocks.
/// When a well-conditioned real eigenvector basis exists, block-diagonal similarity achieves
/// near-machine-precision disks; otherwise, diagonally scaled Schur-Gershgorin certification
/// still yields guaranteed enclosures even for defective Jordan blocks.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if any
/// entry is non-finite, or a numeric [`SolveError`] if the Schur decomposition fails or no
/// certified similarity bound with defect `< 1` can be established.
pub fn verify_general_eigenvalues(
    a: MatrixView<'_, f64>,
) -> Result<VerifiedGeneralSpectrum, SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if n == 0 {
        return Ok(VerifiedGeneralSpectrum {
            disks: Vec::new(),
            max_radius: 0.0,
        });
    }

    for i in 0..n {
        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    if n == 1 {
        return Ok(VerifiedGeneralSpectrum {
            disks: vec![VerifiedComplexDisk {
                center_re: a[(0, 0)],
                center_im: 0.0,
                radius: 0.0,
            }],
            max_radius: 0.0,
        });
    }

    let schur = Schur::new(a)?;
    let q = schur.q();
    let t = schur.t();
    let blocks = schur_blocks(t);
    let num_blocks = blocks.len();
    let mut best: Option<VerifiedGeneralSpectrum> = None;

    // Strategy 1: real block-diagonalization from Schur right eigenvectors (tight ~1e-14 disks
    // whenever A has a well-conditioned eigenvector basis).
    if let Ok(vecs) = schur.right_eigenvectors() {
        let mut x_eig = Mat::<f64>::try_zeros(n, n)?;

        for &(start, size) in &blocks {
            if size == 1 {
                for r in 0..n {
                    x_eig[(r, start)] = vecs[(r, start)].re;
                }
            } else {
                for r in 0..n {
                    x_eig[(r, start)] = vecs[(r, start)].re;
                    x_eig[(r, start + 1)] = vecs[(r, start)].im;
                }
            }
        }

        if let Ok(lu_x) = Lu::new(x_eig.view())
            && let Ok(y_eig) = lu_x.inverse()
        {
            let unit_weights = vec![1.0_f64; num_blocks];

            if let Ok(spec) =
                certify_similarity_gershgorin(a, x_eig.view(), y_eig.view(), &blocks, &unit_weights)
            {
                best = Some(spec);
            }
        }
    }

    // Strategy 2: balanced real Schur similarity Q S with geometric block diagonal scaling
    // (always works, including on defective Jordan blocks).
    let mut x_schur = Mat::<f64>::try_zeros(n, n)?;
    let mut y_schur = Mat::<f64>::try_zeros(n, n)?;
    let mut s_diag = vec![1.0_f64; n];

    for &(start, size) in &blocks {
        if size == 2 {
            let b_val = t[(start, start + 1)].abs();
            let c_val = t[(start + 1, start)].abs();

            if b_val > 0.0 && c_val > 0.0 {
                let ratio = c_val / b_val;

                if ratio.is_finite() && ratio > 0.0 {
                    let s = gemmstone_core::Elementary::sqrt(ratio);

                    if s.is_finite() && s > 1e-100 && s < 1e100 {
                        s_diag[start + 1] = s;
                    }
                }
            }
        }
    }

    for i in 0..n {
        for j in 0..n {
            x_schur[(i, j)] = q[(i, j)] * s_diag[j];
            y_schur[(i, j)] = q[(j, i)] / s_diag[i];
        }
    }

    let step_shifts: &[i32] = if best.is_some() {
        &[0]
    } else {
        &[0, 1, 2, 4, 8, 12, 16, 20, 24]
    };

    for &shift in step_shifts {
        let mut weights = Vec::with_capacity(num_blocks);
        let mut ok_weights = true;
        let step_factor = if shift == 0 {
            1.0
        } else {
            let mut f = 1.0_f64;

            for _ in 0..shift {
                f *= 0.5;
            }

            f
        };
        let mut cur = 1.0_f64;

        for _ in 0..num_blocks {
            if cur < 1e-150 || !cur.is_finite() {
                ok_weights = false;
                break;
            }

            weights.push(cur);
            cur *= step_factor;
        }

        if !ok_weights {
            continue;
        }

        if let Ok(spec) =
            certify_similarity_gershgorin(a, x_schur.view(), y_schur.view(), &blocks, &weights)
        {
            let replace = match &best {
                None => true,
                Some(prev) => spec.max_radius < prev.max_radius,
            };

            if replace {
                best = Some(spec);
            }
        }
    }

    best.ok_or(SolveError::Inaccurate)
}
