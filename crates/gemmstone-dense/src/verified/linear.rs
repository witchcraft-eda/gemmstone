use super::{
    CompIntervalAcc, VerifiedLinearSolution, VerifiedOptions, inflate_interval,
    mul_point_mat_interval_vec, strict_subset_of,
};
use crate::error::{ConjTrans, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use alloc::{vec, vec::Vec};
use broomstick_interval::Interval;
use gemmstone_core::{Executor, MatrixView, VectorView};

fn matrix_inf_norm_upper(c_mat: &[Interval<f64>], n: usize) -> Result<f64, SolveError> {
    let mut max_row = 0.0_f64;

    for i in 0..n {
        let mut row_sum = Interval::ZERO;

        for j in 0..n {
            let mag = c_mat[i * n + j].magnitude().ok_or(SolveError::NonFinite)?;

            if !mag.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            row_sum += Interval::point(mag).map_err(|_| SolveError::NonFinite)?;
        }

        let hi = row_sum.upper().ok_or(SolveError::NonFinite)?;

        if !hi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if hi > max_row {
            max_row = hi;
        }
    }

    Ok(max_row)
}

fn build_verified_linear_solution(
    enclosures: Vec<Interval<f64>>,
    approximate: Vec<f64>,
    iterations: usize,
    contraction_norm_inf: f64,
) -> Result<VerifiedLinearSolution, SolveError> {
    let mut max_radius = 0.0_f64;
    let mut max_relative_radius = 0.0_f64;

    for &iv in &enclosures {
        if !iv.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        let rad = iv.radius().ok_or(SolveError::NonFinite)?;

        if !rad.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if rad > max_radius {
            max_radius = rad;
        }

        let mig = iv.mignitude().ok_or(SolveError::NonFinite)?;
        let rel = if mig > 0.0 {
            let q = Interval::point(rad)
                .map_err(|_| SolveError::NonFinite)?
                .checked_div(Interval::point(mig).map_err(|_| SolveError::NonFinite)?)
                .map_err(|_| SolveError::NonFinite)?;

            q.upper().ok_or(SolveError::NonFinite)?
        } else {
            rad
        };

        if !rel.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if rel > max_relative_radius {
            max_relative_radius = rel;
        }
    }

    Ok(VerifiedLinearSolution {
        enclosures,
        approximate,
        iterations,
        max_radius,
        max_relative_radius,
        contraction_norm_inf,
    })
}

/// Run Rump's Gauss–Seidel Krawczyk epsilon-inflation proof on `y = z + C y`, returning
/// `(certified_correction, iterations)`.
fn krawczyk_linear_loop(
    z_rhs: &[Interval<f64>],
    c_mat: &[Interval<f64>],
    opts: VerifiedOptions,
) -> Result<(Vec<Interval<f64>>, usize), SolveError> {
    let n = z_rhs.len();

    for &zi in z_rhs {
        if !zi.is_bounded() {
            return Err(SolveError::OutOfRange);
        }
    }

    let mut x = z_rhs.to_vec();
    let mut y = vec![Interval::ZERO; n];
    let mut work = vec![Interval::ZERO; n];
    let mut z_out = vec![Interval::ZERO; n];

    for iter in 0..opts.max_krawczyk_iters {
        for i in 0..n {
            y[i] = inflate_interval(x[i], opts.inflation_eps, opts.inflation_eta)?;
            work[i] = y[i];
        }

        let mut all_strict = true;

        for i in 0..n {
            let row_off = i * n;
            let mut acc = z_rhs[i];

            for j in 0..n {
                acc += c_mat[row_off + j] * work[j];
            }

            if !acc.is_bounded() {
                return Err(SolveError::Inaccurate);
            }

            z_out[i] = acc;

            if strict_subset_of(acc, y[i]) {
                work[i] = acc;
            } else {
                all_strict = false;
            }
        }

        if all_strict {
            // Certified strict interior inclusion holds for the Gauss-Seidel map F_GS(Y) ⊂ int(Y).
            // Perform one sound tightening pass: every fixed point y* ∈ Z satisfies y* ∈ z + C Z.
            for i in 0..n {
                let row_off = i * n;
                let mut acc = z_rhs[i];

                for j in 0..n {
                    acc += c_mat[row_off + j] * z_out[j];
                }

                let inter = z_out[i].intersection(acc);

                if !inter.is_empty() && inter.is_bounded() {
                    z_out[i] = inter;
                }
            }

            return Ok((z_out, iter + 1));
        }

        x.copy_from_slice(&z_out);
    }

    Err(SolveError::ConvergenceFailure)
}

fn polish_point_solution(
    a: MatrixView<'_, f64>,
    b: VectorView<'_, f64>,
    lu: &Lu<f64>,
    x_tilde: &mut [f64],
    refine_steps: usize,
) {
    let n = x_tilde.len();
    let mut res = vec![0.0_f64; n];

    for _ in 0..refine_steps {
        let mut max_res = 0.0_f64;

        for i in 0..n {
            let mut acc = CompIntervalAcc::new();
            acc.add_point(b[i]);

            for j in 0..n {
                acc.add_prod(-a[(i, j)], x_tilde[j]);
            }

            let Some(mid) = acc.finish().midpoint() else {
                return;
            };

            res[i] = mid;
            let ra = mid.abs();

            if ra > max_res {
                max_res = ra;
            }
        }

        if max_res == 0.0 {
            break;
        }

        let Ok(delta) = lu.solve_vec(VectorView::from_slice(&res)) else {
            break;
        };

        let mut max_delta = 0.0_f64;

        for i in 0..n {
            let d = delta[i];

            if !d.is_finite() {
                return;
            }

            let updated = x_tilde[i] + d;

            if !updated.is_finite() {
                return;
            }

            x_tilde[i] = updated;
            let da = d.abs();

            if da > max_delta {
                max_delta = da;
            }
        }

        if max_delta == 0.0 {
            break;
        }
    }
}

fn compute_point_c_matrix(r: MatrixView<'_, f64>, a: MatrixView<'_, f64>) -> Vec<Interval<f64>> {
    let n = a.nrows();
    let mut c_mat = vec![Interval::ZERO; n * n];

    for i in 0..n {
        let row_off = i * n;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            for k in 0..n {
                acc.add_prod(-r[(i, k)], a[(k, j)]);
            }

            c_mat[row_off + j] = acc.finish();
        }
    }

    c_mat
}

fn refine_inverse_once(
    a: MatrixView<'_, f64>,
    lu: &Lu<f64>,
    r: &Mat<f64>,
) -> Result<Mat<f64>, SolveError> {
    let n = a.nrows();
    let mut delta = Mat::<f64>::try_zeros(n, n)?;

    for i in 0..n {
        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            for k in 0..n {
                acc.add_prod(-a[(i, k)], r[(k, j)]);
            }

            let mid = acc.finish().midpoint().ok_or(SolveError::NonFinite)?;
            delta[(i, j)] = mid;
        }
    }

    lu.solve_in_place(
        delta.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    let mut r_new = Mat::<f64>::try_zeros(n, n)?;

    for i in 0..n {
        for j in 0..n {
            let val = r[(i, j)] + delta[(i, j)];

            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            r_new[(i, j)] = val;
        }
    }

    Ok(r_new)
}

/// Compute a mathematically certified enclosure of the exact solution `x* = A⁻¹ b` for a
/// dense point linear system `A x = b` using default [`VerifiedOptions`].
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`]
/// if `b.len() != a.nrows()`, [`SolveError::NonFinite`] if any input entry is NaN or infinite,
/// [`SolveError::Numeric`] (singular, inaccurate, out-of-range, or convergence failure) if
/// nonsingularity and strict Krawczyk enclosure cannot be rigorously certified.
pub fn verify_linear_system(
    a: MatrixView<'_, f64>,
    b: VectorView<'_, f64>,
) -> Result<VerifiedLinearSolution, SolveError> {
    verify_linear_system_with_options(a, b, VerifiedOptions::default())
}

/// Compute a mathematically certified enclosure of the exact solution `x* = A⁻¹ b` for a
/// dense point linear system `A x = b` with explicit [`VerifiedOptions`].
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid, [`SolveError::NonSquare`] if
/// `a` is not square, [`SolveError::DimensionMismatch`] if `b.len() != a.nrows()`,
/// [`SolveError::NonFinite`] if any input entry is NaN or infinite, or a numeric
/// [`SolveError`] if `A` is singular or strict Krawczyk fixed-point inclusion fails within
/// `opts.max_krawczyk_iters`.
pub fn verify_linear_system_with_options(
    a: MatrixView<'_, f64>,
    b: VectorView<'_, f64>,
    opts: VerifiedOptions,
) -> Result<VerifiedLinearSolution, SolveError> {
    opts.validate()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if b.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (b.len(), 1),
        });
    }

    if n == 0 {
        return Ok(VerifiedLinearSolution {
            enclosures: Vec::new(),
            approximate: Vec::new(),
            iterations: 0,
            max_radius: 0.0,
            max_relative_radius: 0.0,
            contraction_norm_inf: 0.0,
        });
    }

    for i in 0..n {
        if !b[i].is_finite() {
            return Err(SolveError::NonFinite);
        }

        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let lu = Lu::new(a)?;
    let mut r = lu.inverse()?;
    let x_col = lu.solve_vec(b)?;
    let mut x_tilde: Vec<f64> = (0..n).map(|i| x_col[i]).collect();

    polish_point_solution(a, b, &lu, &mut x_tilde, opts.refine_steps);

    let mut c_mat = compute_point_c_matrix(r.view(), a);
    let mut contraction_norm_inf = matrix_inf_norm_upper(&c_mat, n)?;

    if contraction_norm_inf >= 0.25 && opts.refine_steps > 0 {
        for _ in 0..2 {
            let Ok(r_cand) = refine_inverse_once(a, &lu, &r) else {
                break;
            };

            let c_cand = compute_point_c_matrix(r_cand.view(), a);

            let Ok(norm_cand) = matrix_inf_norm_upper(&c_cand, n) else {
                break;
            };

            if norm_cand < contraction_norm_inf {
                r = r_cand;
                c_mat = c_cand;
                contraction_norm_inf = norm_cand;
            } else {
                break;
            }
        }
    }

    let mut r_iv = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();
        acc.add_point(b[i]);

        for j in 0..n {
            acc.add_prod(-a[(i, j)], x_tilde[j]);
        }

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        r_iv[i] = res;
    }

    let z_rhs = mul_point_mat_interval_vec(r.view(), &r_iv)?;
    let (z_cert, iterations) = krawczyk_linear_loop(&z_rhs, &c_mat, opts)?;

    let mut enclosures = Vec::with_capacity(n);

    for i in 0..n {
        let enc = Interval::point(x_tilde[i]).map_err(|_| SolveError::NonFinite)? + z_cert[i];

        if !enc.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        enclosures.push(enc);
    }

    build_verified_linear_solution(enclosures, x_tilde, iterations, contraction_norm_inf)
}

/// Compute a mathematically certified enclosure containing the exact solution `x* = A⁻¹ b`
/// simultaneously for **every** matrix `A ∈ [A]` and **every** right-hand side `b ∈ [b]`.
///
/// Returning `Ok(sol)` proves that every matrix `A ∈ [A]` is nonsingular.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid, [`SolveError::NonSquare`] if
/// `a` is not square, [`SolveError::DimensionMismatch`] if `b.len() != a.nrows()`,
/// [`SolveError::NonFinite`] if any input interval is empty or unbounded, or a numeric
/// [`SolveError`] if the midpoint matrix is singular or strict Krawczyk fixed-point inclusion
/// fails within `opts.max_krawczyk_iters`.
pub fn verify_linear_system_interval(
    a: MatrixView<'_, Interval<f64>>,
    b: VectorView<'_, Interval<f64>>,
    opts: VerifiedOptions,
) -> Result<VerifiedLinearSolution, SolveError> {
    opts.validate()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if b.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (b.len(), 1),
        });
    }

    if n == 0 {
        return Ok(VerifiedLinearSolution {
            enclosures: Vec::new(),
            approximate: Vec::new(),
            iterations: 0,
            max_radius: 0.0,
            max_relative_radius: 0.0,
            contraction_norm_inf: 0.0,
        });
    }

    let mut a_mid = Mat::<f64>::try_zeros(n, n)?;
    let mut b_mid = vec![0.0_f64; n];
    let mut a_del = vec![Interval::ZERO; n * n];
    let mut b_del = vec![Interval::ZERO; n];

    for i in 0..n {
        let bi = b[i];

        if !bi.is_bounded() {
            return Err(SolveError::NonFinite);
        }

        let bm = bi.midpoint().ok_or(SolveError::NonFinite)?;
        b_mid[i] = bm;
        b_del[i] = bi - Interval::point(bm).map_err(|_| SolveError::NonFinite)?;

        for j in 0..n {
            let aij = a[(i, j)];

            if !aij.is_bounded() {
                return Err(SolveError::NonFinite);
            }

            let am = aij.midpoint().ok_or(SolveError::NonFinite)?;
            a_mid[(i, j)] = am;
            a_del[i * n + j] = aij - Interval::point(am).map_err(|_| SolveError::NonFinite)?;
        }
    }

    let lu = Lu::new(a_mid.view())?;
    let r = lu.inverse()?;
    let b_mid_view = VectorView::from_slice(&b_mid);
    let x_col = lu.solve_vec(b_mid_view)?;
    let mut x_tilde: Vec<f64> = (0..n).map(|i| x_col[i]).collect();

    polish_point_solution(
        a_mid.view(),
        b_mid_view,
        &lu,
        &mut x_tilde,
        opts.refine_steps,
    );

    let mut r_iv = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();
        acc.add_point(b_mid[i]);
        acc.add_interval(b_del[i]);

        for j in 0..n {
            acc.add_prod(-a_mid[(i, j)], x_tilde[j]);

            let del = a_del[i * n + j];

            if del != Interval::ZERO {
                let neg_x = Interval::point(-x_tilde[j]).map_err(|_| SolveError::NonFinite)?;
                acc.add_interval(del * neg_x);
            }
        }

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        r_iv[i] = res;
    }

    let mut c_mat = vec![Interval::ZERO; n * n];

    for i in 0..n {
        let row_off = i * n;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            for k in 0..n {
                let rik = r[(i, k)];
                acc.add_prod(-rik, a_mid[(k, j)]);

                let del = a_del[k * n + j];

                if del != Interval::ZERO {
                    let neg_r = Interval::point(-rik).map_err(|_| SolveError::NonFinite)?;
                    acc.add_interval(neg_r * del);
                }
            }

            let entry = acc.finish();

            if !entry.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            c_mat[row_off + j] = entry;
        }
    }

    let contraction_norm_inf = matrix_inf_norm_upper(&c_mat, n)?;
    let z_rhs = mul_point_mat_interval_vec(r.view(), &r_iv)?;
    let (z_cert, iterations) = krawczyk_linear_loop(&z_rhs, &c_mat, opts)?;

    let mut enclosures = Vec::with_capacity(n);

    for i in 0..n {
        let enc = Interval::point(x_tilde[i]).map_err(|_| SolveError::NonFinite)? + z_cert[i];

        if !enc.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        enclosures.push(enc);
    }

    build_verified_linear_solution(enclosures, x_tilde, iterations, contraction_norm_inf)
}
