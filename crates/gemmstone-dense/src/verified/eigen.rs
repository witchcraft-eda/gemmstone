use super::{
    CompIntervalAcc, VerifiedEigenpair, VerifiedOptions, VerifiedSymmetricSpectrum,
    inflate_interval, mul_point_mat_interval_vec, strict_subset_of,
};
use crate::error::{Side, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::spectral::hermitian_eigen::HermitianEigen;
use alloc::{vec, vec::Vec};
use broomstick_interval::Interval;
use gemmstone_core::{MatrixView, VectorView};

fn build_eigen_jacobian(
    a: MatrixView<'_, f64>,
    lambda_tilde: f64,
    v_tilde: &[f64],
    m: usize,
) -> Result<Mat<f64>, SolveError> {
    let n = a.nrows();
    let mut jac = Mat::<f64>::try_zeros(n, n)?;

    for i in 0..n {
        for j in 0..n {
            if j == m {
                jac[(i, m)] = -v_tilde[i];
            } else if i == j {
                jac[(i, j)] = a[(i, j)] - lambda_tilde;
            } else {
                jac[(i, j)] = a[(i, j)];
            }
        }
    }

    Ok(jac)
}

fn check_eigen_jacobian_contraction(
    c_mat: &[Interval<f64>],
    r: MatrixView<'_, f64>,
    box_w: &[Interval<f64>],
    m: usize,
) -> Result<bool, SolveError> {
    let n = box_w.len();
    let wm = box_w[m];
    let mut weights = vec![0.0_f64; n];
    let mut weights_valid = true;

    for i in 0..n {
        let rad = box_w[i].radius().ok_or(SolveError::NonFinite)?;

        if rad > 0.0 && rad.is_finite() {
            weights[i] = rad;
        } else {
            weights_valid = false;
        }
    }

    let mut unweighted_max = 0.0_f64;
    let mut weighted_max = 0.0_f64;

    for i in 0..n {
        let row_off = i * n;
        let mut row_unweighted = Interval::ZERO;
        let mut row_weighted = Interval::ZERO;

        for j in 0..n {
            let entry = if j != m {
                let rij = Interval::point(r[(i, j)]).map_err(|_| SolveError::NonFinite)?;
                c_mat[row_off + j] + rij * wm
            } else {
                let mut col_m = c_mat[row_off + m];

                for k in 0..n {
                    if k != m {
                        let rik = Interval::point(r[(i, k)]).map_err(|_| SolveError::NonFinite)?;
                        col_m += rik * box_w[k];
                    }
                }

                col_m
            };

            let mag = entry.magnitude().ok_or(SolveError::NonFinite)?;

            if !mag.is_finite() {
                return Ok(false);
            }

            let mag_iv = Interval::point(mag).map_err(|_| SolveError::NonFinite)?;
            row_unweighted += mag_iv;

            if weights_valid {
                let wj = Interval::point(weights[j]).map_err(|_| SolveError::NonFinite)?;
                row_weighted += mag_iv * wj;
            }
        }

        if let Some(u) = row_unweighted.upper() {
            if u > unweighted_max {
                unweighted_max = u;
            }
        } else {
            unweighted_max = f64::INFINITY;
        }

        if weights_valid {
            let wi = Interval::point(weights[i]).map_err(|_| SolveError::NonFinite)?;

            match row_weighted.checked_div(wi) {
                Ok(q) => {
                    if let Some(u) = q.upper() {
                        if u > weighted_max {
                            weighted_max = u;
                        }
                    } else {
                        weighted_max = f64::INFINITY;
                    }
                }
                Err(_) => {
                    weighted_max = f64::INFINITY;
                }
            }
        }
    }

    Ok((unweighted_max.is_finite() && unweighted_max < 1.0)
        || (weights_valid && weighted_max.is_finite() && weighted_max < 1.0))
}

/// Certify a simple real eigenpair `(λ*, v*)` of a general (symmetric or non-symmetric)
/// real matrix `A` near `(approx_lambda, approx_vec)` via Rump's `verifyeig` Krawczyk
/// interval Newton operator.
///
/// Fixing the largest-magnitude coordinate `v_m = approx_vec[m]`, this solves the exact
/// `n × n` nonlinear system `F(u, μ) = A (ṽ + u) - (λ̃ + μ)(ṽ + u) = 0` (`u_m = 0`) and
/// proves both strict interior inclusion `G([Y]) ⊂ int([Y])` and Jacobian contraction
/// `ρ(I - R F'(w)) < 1` on `[Y]`, certifying both exact containment and algebraic simplicity
/// of `λ*`.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid or `approx_vec` is the zero
/// vector, [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`]
/// if `approx_vec.len() != a.nrows()`, [`SolveError::NonFinite`] if any input is non-finite,
/// or a numeric [`SolveError`] if the eigenpair is defective, multiple, or fails Krawczyk
/// verification within `opts.max_krawczyk_iters`.
pub fn verify_eigenpair(
    a: MatrixView<'_, f64>,
    approx_lambda: f64,
    approx_vec: VectorView<'_, f64>,
    opts: VerifiedOptions,
) -> Result<VerifiedEigenpair, SolveError> {
    opts.validate()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if approx_vec.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (approx_vec.len(), 1),
        });
    }

    if n == 0 {
        return Err(SolveError::DimensionMismatch {
            expected: (1, 1),
            actual: (0, 0),
        });
    }

    if !approx_lambda.is_finite() {
        return Err(SolveError::NonFinite);
    }

    for i in 0..n {
        if !approx_vec[i].is_finite() {
            return Err(SolveError::NonFinite);
        }

        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let mut m = 0usize;
    let mut v_max = 0.0_f64;

    for i in 0..n {
        let av = approx_vec[i].abs();

        if av > v_max {
            v_max = av;
            m = i;
        }
    }

    if v_max == 0.0 {
        return Err(SolveError::InvalidOption {
            name: "approx_vec",
            requirement: "non-zero vector",
        });
    }

    let mut lambda_tilde = approx_lambda;
    let mut v_tilde: Vec<f64> = (0..n).map(|i| approx_vec[i]).collect();

    // Polish (lambda_tilde, v_tilde) with compensated Newton steps while keeping v_tilde[m] fixed.
    for _ in 0..opts.refine_steps {
        let Ok(jac) = build_eigen_jacobian(a, lambda_tilde, &v_tilde, m) else {
            break;
        };

        let Ok(lu) = Lu::new(jac.view()) else {
            break;
        };

        let mut f0 = vec![0.0_f64; n];
        let mut max_f0 = 0.0_f64;

        for i in 0..n {
            let mut acc = CompIntervalAcc::new();

            for j in 0..n {
                acc.add_prod(a[(i, j)], v_tilde[j]);
            }

            acc.add_prod(-lambda_tilde, v_tilde[i]);

            let Some(mid) = acc.finish().midpoint() else {
                break;
            };

            f0[i] = mid;
            let fa = mid.abs();

            if fa > max_f0 {
                max_f0 = fa;
            }
        }

        if max_f0 == 0.0 {
            break;
        }

        let Ok(step) = lu.solve_vec(VectorView::from_slice(&f0)) else {
            break;
        };

        let mut max_step = 0.0_f64;
        let mut valid_step = true;

        for i in 0..n {
            let s = step[i];

            if !s.is_finite() {
                valid_step = false;
                break;
            }

            let sa = s.abs();

            if sa > max_step {
                max_step = sa;
            }
        }

        if !valid_step {
            break;
        }

        let scale = lambda_tilde.abs().max(v_max).max(1.0);

        if max_step > 0.5 * scale {
            break;
        }

        let new_lam = lambda_tilde - step[m];

        if !new_lam.is_finite() {
            break;
        }

        lambda_tilde = new_lam;

        for j in 0..n {
            if j != m {
                let nv = v_tilde[j] - step[j];

                if nv.is_finite() {
                    v_tilde[j] = nv;
                }
            }
        }

        if max_step <= 1e-16 * scale {
            break;
        }
    }

    let jac = build_eigen_jacobian(a, lambda_tilde, &v_tilde, m)?;
    let lu = Lu::new(jac.view())?;
    let r = lu.inverse()?;

    // Certified residual [f0] ∋ A ṽ - λ̃ ṽ.
    let mut f0_iv = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();

        for j in 0..n {
            acc.add_prod(a[(i, j)], v_tilde[j]);
        }

        acc.add_prod(-lambda_tilde, v_tilde[i]);

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        f0_iv[i] = res;
    }

    // Certified [neg_z] ∋ -R F(0).
    let z_pos = mul_point_mat_interval_vec(r.view(), &f0_iv)?;
    let neg_z: Vec<Interval<f64>> = z_pos.into_iter().map(|iv| -iv).collect();

    // Certified [C] ∋ I - R J using the exact algebraic definition of J without rounding A_jj - λ̃.
    let mut c_mat = vec![Interval::ZERO; n * n];

    for i in 0..n {
        let row_off = i * n;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            if j != m {
                for k in 0..n {
                    acc.add_prod(-r[(i, k)], a[(k, j)]);
                }

                acc.add_prod(r[(i, j)], lambda_tilde);
            } else {
                for k in 0..n {
                    acc.add_prod(r[(i, k)], v_tilde[k]);
                }
            }

            let entry = acc.finish();

            if !entry.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            c_mat[row_off + j] = entry;
        }
    }

    // Krawczyk epsilon-inflation loop on G(w) = -R F(0) + (I - R J) w + R (μ u).
    let mut x = neg_z.clone();
    let mut y = vec![Interval::ZERO; n];
    let mut q_vec = vec![Interval::ZERO; n];
    let mut z_out = vec![Interval::ZERO; n];

    for iter in 0..opts.max_krawczyk_iters {
        for i in 0..n {
            y[i] = inflate_interval(x[i], opts.inflation_eps, opts.inflation_eta)?;
        }

        let ym = y[m];

        for j in 0..n {
            q_vec[j] = if j == m { Interval::ZERO } else { ym * y[j] };
        }

        let rq = mul_point_mat_interval_vec(r.view(), &q_vec)?;
        let mut all_strict = true;

        for i in 0..n {
            let row_off = i * n;
            let mut acc = neg_z[i] + rq[i];

            for j in 0..n {
                acc += c_mat[row_off + j] * y[j];
            }

            if !acc.is_bounded() {
                return Err(SolveError::Inaccurate);
            }

            z_out[i] = acc;

            if !strict_subset_of(acc, y[i]) {
                all_strict = false;
            }
        }

        if all_strict && check_eigen_jacobian_contraction(&c_mat, r.view(), &y, m)? {
            // One sound tightening pass: fixed point w* ∈ z_out satisfies w* = G(w*).
            let zm = z_out[m];

            for j in 0..n {
                q_vec[j] = if j == m {
                    Interval::ZERO
                } else {
                    zm * z_out[j]
                };
            }

            if let Ok(rq_tight) = mul_point_mat_interval_vec(r.view(), &q_vec) {
                let mut z_next = vec![Interval::ZERO; n];

                for i in 0..n {
                    let row_off = i * n;
                    let mut acc = neg_z[i] + rq_tight[i];

                    for j in 0..n {
                        acc += c_mat[row_off + j] * z_out[j];
                    }

                    let inter = z_out[i].intersection(acc);
                    z_next[i] = if !inter.is_empty() && inter.is_bounded() {
                        inter
                    } else {
                        z_out[i]
                    };
                }

                z_out = z_next;
            }

            let eigenvalue =
                Interval::point(lambda_tilde).map_err(|_| SolveError::NonFinite)? + z_out[m];

            if !eigenvalue.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            let mut eigenvector = Vec::with_capacity(n);

            for j in 0..n {
                let vj = if j == m {
                    Interval::point(v_tilde[m]).map_err(|_| SolveError::NonFinite)?
                } else {
                    Interval::point(v_tilde[j]).map_err(|_| SolveError::NonFinite)? + z_out[j]
                };

                if !vj.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                eigenvector.push(vj);
            }

            return Ok(VerifiedEigenpair {
                eigenvalue,
                eigenvector,
                iterations: iter + 1,
            });
        }

        x.copy_from_slice(&z_out);
    }

    Err(SolveError::ConvergenceFailure)
}

/// Compute mathematically certified enclosures for all `n` ordered real eigenvalues of a
/// real symmetric matrix `A = Aᵀ`.
///
/// Combines a rigorous global Weyl/polar-factor perturbation theorem (which holds for
/// arbitrary clustered or multiple eigenvalues, including Wilkinson matrices) with Rump
/// [`verify_eigenpair`] tightening on provably separated clusters and Krylov–Bogoliubov
/// per-column Rayleigh-quotient disks.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if any
/// entry is non-finite, [`SolveError::NotHermitian`] if `a[(i, j)] != a[(j, i)]`, or a
/// numeric [`SolveError`] if the underlying symmetric eigensolver fails or orthogonality
/// cannot be certified (`||Vᵀ V - I||_F >= 1`).
pub fn verify_symmetric_eigen(
    a: MatrixView<'_, f64>,
) -> Result<VerifiedSymmetricSpectrum, SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if n == 0 {
        return Ok(VerifiedSymmetricSpectrum {
            eigenvalues: Vec::new(),
            max_radius: 0.0,
        });
    }

    for i in 0..n {
        if !a[(i, i)].is_finite() {
            return Err(SolveError::NonFinite);
        }

        for j in (i + 1)..n {
            let aij = a[(i, j)];
            let aji = a[(j, i)];

            if !aij.is_finite() || !aji.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if aij != aji {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    if n == 1 {
        let ev = Interval::point(a[(0, 0)]).map_err(|_| SolveError::NonFinite)?;

        return Ok(VerifiedSymmetricSpectrum {
            eigenvalues: vec![ev],
            max_radius: 0.0,
        });
    }

    let eig = HermitianEigen::new(a, Side::Lower)?;
    let lambdas = eig.eigenvalues();
    let v = eig.eigenvectors();

    // Rigorously bound ||A V - V Λ||_F and per-column residuals ||A v_j - λ_j v_j||_2.
    let mut res_sq_total = Interval::ZERO;
    let mut col_res_sq = vec![Interval::ZERO; n];

    for j in 0..n {
        let lam_j = lambdas[j];
        let mut col_sum = Interval::ZERO;

        for i in 0..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                acc.add_prod(a[(i, k)], v[(k, j)]);
            }

            acc.add_prod(-v[(i, j)], lam_j);

            let r_ij = acc.finish();

            if !r_ij.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            col_sum += r_ij.square();
        }

        col_res_sq[j] = col_sum;
        res_sq_total += col_sum;
    }

    // Rigorously bound ||Vᵀ V - I||_F and per-column norms ||v_j||_2.
    let mut orth_sq_total = Interval::ZERO;
    let mut col_norm_sq = vec![Interval::ZERO; n];

    for i in 0..n {
        for j in i..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                acc.add_prod(v[(k, i)], v[(k, j)]);
            }

            if i == j {
                let n2 = acc.finish();

                if !n2.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                col_norm_sq[i] = n2;
                acc.add_point(-1.0);
                let e_ii = acc.finish();

                if !e_ii.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                orth_sq_total += e_ii.square();
            } else {
                let e_ij = acc.finish();

                if !e_ij.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                let sq = e_ij.square();
                orth_sq_total += sq + sq;
            }
        }
    }

    let rho_iv = res_sq_total.sqrt().map_err(|_| SolveError::NonFinite)?;
    let eps_iv = orth_sq_total.sqrt().map_err(|_| SolveError::NonFinite)?;
    let eps_hi = eps_iv.upper().ok_or(SolveError::NonFinite)?;

    if !eps_hi.is_finite() || eps_hi >= 1.0 {
        return Err(SolveError::Inaccurate);
    }

    // Exact Weyl bound on Qᵀ A Q - Λ where Q = V (I + E)^(-1/2) is exactly orthogonal:
    //   ||Qᵀ A Q - Λ||_2 <= ρ / sqrt(1 - ε) + sqrt(1 + ε) * (λ_max - λ_min) * ((1 - ε)^(-1/2) - 1).
    let eps_bound = Interval::from_bounds(0.0, eps_hi).map_err(|_| SolveError::NonFinite)?;
    let sqrt_one_minus = (Interval::ONE - eps_bound)
        .sqrt()
        .map_err(|_| SolveError::Inaccurate)?;
    let sqrt_one_plus = (Interval::ONE + eps_bound)
        .sqrt()
        .map_err(|_| SolveError::OutOfRange)?;
    let inv_sqrt_one_minus = Interval::ONE
        .checked_div(sqrt_one_minus)
        .map_err(|_| SolveError::Inaccurate)?;
    let t_norm = inv_sqrt_one_minus - Interval::ONE;

    let spread = Interval::point(lambdas[n - 1]).map_err(|_| SolveError::NonFinite)?
        - Interval::point(lambdas[0]).map_err(|_| SolveError::NonFinite)?;
    let term1 = rho_iv
        .checked_div(sqrt_one_minus)
        .map_err(|_| SolveError::Inaccurate)?;
    let term2 = sqrt_one_plus * spread * t_norm;
    let delta_hi = (term1 + term2).upper().ok_or(SolveError::OutOfRange)?;

    if !delta_hi.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let delta_sym =
        Interval::from_bounds(-delta_hi, delta_hi).map_err(|_| SolveError::OutOfRange)?;
    let mut weyl = Vec::with_capacity(n);

    for &lam in lambdas {
        let iv = Interval::point(lam).map_err(|_| SolveError::NonFinite)? + delta_sym;

        if !iv.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        weyl.push(iv);
    }

    // Partition indices into maximal overlapping Weyl clusters so any tightening respects
    // exact eigenvalue counts and ordering by the pigeonhole principle.
    let mut enclosures = weyl.clone();
    let eigenpair_opts = VerifiedOptions::default();
    let mut col_buf = vec![0.0_f64; n];
    let mut start = 0usize;

    while start < n {
        let mut end = start;

        while end + 1 < n {
            let hi = weyl[end].upper().ok_or(SolveError::NonFinite)?;
            let next_lo = weyl[end + 1].lower().ok_or(SolveError::NonFinite)?;

            if hi >= next_lo {
                end += 1;
            } else {
                break;
            }
        }

        let left_bound = if start > 0 {
            weyl[start - 1].upper()
        } else {
            None
        };
        let right_bound = if end + 1 < n {
            weyl[end + 1].lower()
        } else {
            None
        };

        // For an isolated singleton cluster, Krylov-Bogoliubov gives an O(n^2) certified
        // tightening before attempting full Krawczyk verify_eigenpair.
        if start == end
            && let (Ok(r_norm), Ok(v_norm)) = (col_res_sq[start].sqrt(), col_norm_sq[start].sqrt())
            && let Ok(kb_rad_iv) = r_norm.checked_div(v_norm)
            && let Some(kb_hi) = kb_rad_iv.upper()
            && kb_hi.is_finite()
            && let Ok(kb_sym) = Interval::from_bounds(-kb_hi, kb_hi)
            && let Ok(lam_pt) = Interval::point(lambdas[start])
        {
            let kb_iv = lam_pt + kb_sym;
            let strictly_inside_gap = left_bound
                .is_none_or(|lb| kb_iv.lower().is_some_and(|lo| lo > lb))
                && right_bound.is_none_or(|rb| kb_iv.upper().is_some_and(|hi| hi < rb));

            if strictly_inside_gap {
                let inter = enclosures[start].intersection(kb_iv);

                if !inter.is_empty() && inter.is_bounded() {
                    enclosures[start] = inter;
                }
            }
        }

        // Attempt Rump verify_eigenpair on every member of the cluster (for tractable sizes).
        let cluster_len = end - start + 1;

        if n <= 64 {
            let mut verified_cluster: Vec<Interval<f64>> = Vec::with_capacity(cluster_len);
            let mut all_ok = true;

            for k in start..=end {
                for r_idx in 0..n {
                    col_buf[r_idx] = v[(r_idx, k)];
                }

                match verify_eigenpair(
                    a,
                    lambdas[k],
                    VectorView::from_slice(&col_buf),
                    eigenpair_opts,
                ) {
                    Ok(pair) => verified_cluster.push(pair.eigenvalue),
                    Err(_) => {
                        all_ok = false;
                        break;
                    }
                }
            }

            if all_ok {
                verified_cluster.sort_by(|x, y| {
                    let xl = x.lower().unwrap_or(f64::NAN);
                    let yl = y.lower().unwrap_or(f64::NAN);
                    xl.total_cmp(&yl)
                });

                let mut disjoint_and_separated = left_bound
                    .is_none_or(|lb| verified_cluster[0].lower().is_some_and(|lo| lo > lb))
                    && right_bound.is_none_or(|rb| {
                        verified_cluster[cluster_len - 1]
                            .upper()
                            .is_some_and(|hi| hi < rb)
                    });

                if disjoint_and_separated {
                    for t in 0..(cluster_len - 1) {
                        let t_hi = verified_cluster[t].upper();
                        let next_lo = verified_cluster[t + 1].lower();

                        if !matches!((t_hi, next_lo), (Some(h), Some(l)) if h < l) {
                            disjoint_and_separated = false;
                            break;
                        }
                    }
                }

                if disjoint_and_separated {
                    let mut tightened = Vec::with_capacity(cluster_len);
                    let mut all_nonempty = true;

                    for t in 0..cluster_len {
                        let inter = enclosures[start + t].intersection(verified_cluster[t]);

                        if inter.is_empty() || !inter.is_bounded() {
                            all_nonempty = false;
                            break;
                        }

                        tightened.push(inter);
                    }

                    if all_nonempty {
                        for (t, iv) in tightened.into_iter().enumerate() {
                            enclosures[start + t] = iv;
                        }
                    }
                }
            }
        }

        start = end + 1;
    }

    let mut max_radius = 0.0_f64;

    for &iv in &enclosures {
        let rad = iv.radius().ok_or(SolveError::NonFinite)?;

        if rad > max_radius {
            max_radius = rad;
        }
    }

    Ok(VerifiedSymmetricSpectrum {
        eigenvalues: enclosures,
        max_radius,
    })
}
