//! Dense singularity localization and approximate-nullspace witness diagnostics.
//!
//! Computes unit-norm approximate right (`A v ≈ 0`) and left (`Aᴴ u ≈ 0`) nullspace vectors for a
//! singular or numerically rank-deficient square dense matrix via shifted inverse iteration on
//! `A + σ I`, with automatic thin [`Svd`] refinement fallback for small/defective systems
//! (`n <= 256`).
#![forbid(unsafe_code)]

use crate::lu::{Lu, LuOptions};
use crate::mat::Mat;
use crate::spectral::svd::{Svd, SvdJob};
use alloc::{vec, vec::Vec};
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Arithmetic, ConjTrans, Elementary, Executor, Float, KernelReal, KernelScalar, Magnitude,
    MatrixView, MemBuffer, ProductAccumulator, SolveError, VectorViewMut, Zero,
    rank_vector_indices,
};

pub use gemmstone_core::{OffendingIndex, SingularityOptions, SingularityWitness};

const SVD_FALLBACK_MAX_DIM: usize = 256;

/// Diagnose why a square dense matrix `a` is singular or nearly rank-deficient using default
/// [`SingularityOptions`] on [`Executor::Seq`].
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
/// `a` is empty (`0 × 0`), [`SolveError::InvalidOption`] if `failing_pivot` is `>= a.nrows()`,
/// [`SolveError::NonFinite`] if `a` contains NaN or infinity, or propagates any numerical or
/// allocation [`SolveError`] encountered during shifted LU or SVD refinement.
pub fn diagnose_singularity<T: KernelScalar>(
    a: MatrixView<'_, T>,
    failing_pivot: Option<usize>,
) -> Result<SingularityWitness<T>, SolveError> {
    diagnose_singularity_with_options(
        a,
        failing_pivot,
        SingularityOptions::default(),
        Executor::Seq,
    )
}

/// Diagnose why a square dense matrix `a` is singular or nearly rank-deficient with configurable
/// [`SingularityOptions`] and [`Executor`].
///
/// Handles exact zero matrices, zero columns, and zero rows directly as structural singularities
/// (`structurally_singular = true`, exact `0` residual). Otherwise applies shifted inverse
/// iteration on `A + σ I` (reusing one LU factorization for both `NoTrans` and `ConjTrans`
/// solves) and falls back to thin [`Svd`] when `n <= 256` and the residual ratio exceeds `1e-4`.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`] if
/// `options` or `failing_pivot` is invalid, [`SolveError::NonSquare`] if `a` is not square,
/// [`SolveError::DimensionMismatch`] if `a` is empty (`0 × 0`), [`SolveError::NonFinite`] if `a`
/// contains NaN or infinity, or propagates any numerical or allocation [`SolveError`] if
/// factorization fails across all regularization shifts.
pub fn diagnose_singularity_with_options<T: KernelScalar>(
    a: MatrixView<'_, T>,
    failing_pivot: Option<usize>,
    options: SingularityOptions,
    exec: Executor<'_>,
) -> Result<SingularityWitness<T>, SolveError> {
    exec.check_cancelled()?;
    validate_options(options)?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();
    if n == 0 {
        return Err(SolveError::DimensionMismatch {
            expected: (1, 1),
            actual: (0, 0),
        });
    }

    if failing_pivot.is_some_and(|p| p >= n) {
        return Err(SolveError::InvalidOption {
            name: "failing_pivot",
            requirement: "less than matrix dimension",
        });
    }

    // Pass 1: validate finiteness, detect exact zero columns/rows, and find max entry magnitude.
    let mut col_nonzero = vec![false; n];
    let mut row_nonzero = vec![false; n];
    let mut max_abs = T::Real::ZERO;

    for j in 0..n {
        if j % 64 == 0 {
            exec.check_cancelled()?;
        }

        for i in 0..n {
            let v = a[(i, j)];
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if v != T::ZERO {
                col_nonzero[j] = true;
                row_nonzero[i] = true;
                let mag = Magnitude::abs(v);
                if mag > max_abs {
                    max_abs = mag;
                }
            }
        }
    }

    let threshold = T::Real::from_f64(options.support_threshold);

    // Exact zero matrix: canonical basis witness with zero residual.
    if max_abs == T::Real::ZERO {
        let pivot = failing_pivot.unwrap_or(0);
        let basis = canonical_basis_vec::<T>(n, pivot);
        let top_columns = rank_vector_indices(&basis, options.max_ranked, threshold);
        let top_rows = rank_vector_indices(&basis, options.max_ranked, threshold);

        return Ok(SingularityWitness {
            failing_pivot: pivot,
            right_nullspace: basis.clone(),
            left_nullspace: basis,
            right_residual_ratio: T::Real::ZERO,
            left_residual_ratio: T::Real::ZERO,
            structurally_singular: true,
            top_columns,
            top_rows,
        });
    }

    // Pass 2: overflow-safe Frobenius norm ||A||_F.
    let norm_f = compute_frobenius_norm(a, max_abs);

    let zero_col = select_zero_line(&col_nonzero, failing_pivot);
    let zero_row = select_zero_line(&row_nonzero, failing_pivot);
    let structurally_singular = zero_col.is_some() || zero_row.is_some();

    let mut right_nullspace: Option<Vec<T>> = zero_col.map(|j| canonical_basis_vec(n, j));
    let mut left_nullspace: Option<Vec<T>> = zero_row.map(|i| canonical_basis_vec(n, i));
    let mut right_residual_ratio = if zero_col.is_some() {
        T::Real::ZERO
    } else {
        T::Real::INFINITY
    };
    let mut left_residual_ratio = if zero_row.is_some() {
        T::Real::ZERO
    } else {
        T::Real::INFINITY
    };

    // Fast path when both a zero column and a zero row were found directly.
    if let (Some(v), Some(u)) = (&right_nullspace, &left_nullspace) {
        let top_columns = rank_vector_indices(v, options.max_ranked, threshold);
        let top_rows = rank_vector_indices(u, options.max_ranked, threshold);
        let pivot = failing_pivot.or(zero_col).or(zero_row).unwrap_or(0);

        return Ok(SingularityWitness {
            failing_pivot: pivot,
            right_nullspace: v.clone(),
            left_nullspace: u.clone(),
            right_residual_ratio: T::Real::ZERO,
            left_residual_ratio: T::Real::ZERO,
            structurally_singular: true,
            top_columns,
            top_rows,
        });
    }

    // Shifted inverse iteration on A + sigma * I.
    let mut last_lu_err: Option<SolveError> = None;

    if let Some(lu) =
        factor_shifted_dense(a, norm_f, options.relative_shift, exec, &mut last_lu_err)?
    {
        let mut solve_buf = MemBuffer::new(lu.solve_scratch_req(1, exec));

        if right_nullspace.is_none() {
            let mut v = build_seed_vector::<T>(n, failing_pivot, 0x9e37_79b9_7f4a_7c15);

            if let Some(prev_v) = run_inverse_iteration(
                &lu,
                ConjTrans::NoTrans,
                options.inverse_iterations,
                &mut v,
                exec,
                &mut solve_buf,
            )? {
                let res = refine_two_vector_dense(
                    a,
                    ConjTrans::NoTrans,
                    &mut v,
                    prev_v.as_deref(),
                    norm_f,
                );
                right_nullspace = Some(v);
                right_residual_ratio = res;
            }
        }

        if left_nullspace.is_none() {
            let mut u = build_seed_vector::<T>(n, failing_pivot, 0xbf58_476d_1ce4_e5b9);

            if let Some(prev_u) = run_inverse_iteration(
                &lu,
                ConjTrans::ConjTrans,
                options.inverse_iterations,
                &mut u,
                exec,
                &mut solve_buf,
            )? {
                let res = refine_two_vector_dense(
                    a,
                    ConjTrans::ConjTrans,
                    &mut u,
                    prev_u.as_deref(),
                    norm_f,
                );
                left_nullspace = Some(u);
                left_residual_ratio = res;
            }
        }
    }

    // Exact thin-SVD refinement fallback for small or defective matrices when residual is still large.
    let svd_cutoff = T::Real::from_f64(if T::Real::IS_F32 { 1e-5 } else { 1e-12 });
    let needs_svd = right_nullspace.is_none()
        || left_nullspace.is_none()
        || right_residual_ratio > svd_cutoff
        || left_residual_ratio > svd_cutoff;

    if needs_svd && n <= SVD_FALLBACK_MAX_DIM {
        let mut svd_buf = MemBuffer::new(Svd::<T>::compute_scratch_req(n, n, SvdJob::Thin, exec));
        let svd = Svd::compute(a, SvdJob::Thin, exec, &mut svd_buf)?;
        let last = n - 1;

        if zero_col.is_none() {
            let v_view = svd.v();
            let mut v_svd = Vec::with_capacity(n);
            for i in 0..n {
                v_svd.push(v_view[(i, last)]);
            }

            if normalize_l2(&mut v_svd) {
                let res = dense_residual_ratio(a, ConjTrans::NoTrans, &v_svd, norm_f);
                if right_nullspace.is_none() || res < right_residual_ratio {
                    right_nullspace = Some(v_svd);
                    right_residual_ratio = res;
                }
            }
        }

        if zero_row.is_none() {
            let u_view = svd.u();
            let mut u_svd = Vec::with_capacity(n);
            for i in 0..n {
                u_svd.push(u_view[(i, last)]);
            }

            if normalize_l2(&mut u_svd) {
                let res = dense_residual_ratio(a, ConjTrans::ConjTrans, &u_svd, norm_f);
                if left_nullspace.is_none() || res < left_residual_ratio {
                    left_nullspace = Some(u_svd);
                    left_residual_ratio = res;
                }
            }
        }
    }

    let right_vec = match right_nullspace {
        Some(v) => v,
        None => return Err(last_lu_err.unwrap_or(SolveError::ConvergenceFailure)),
    };

    let left_vec = match left_nullspace {
        Some(u) => u,
        None => return Err(last_lu_err.unwrap_or(SolveError::ConvergenceFailure)),
    };

    let top_columns = rank_vector_indices(&right_vec, options.max_ranked, threshold);
    let top_rows = rank_vector_indices(&left_vec, options.max_ranked, threshold);
    let resolved_pivot = failing_pivot
        .or(zero_col)
        .or_else(|| top_columns.first().map(|entry| entry.index))
        .or_else(|| top_rows.first().map(|entry| entry.index))
        .unwrap_or(0);

    Ok(SingularityWitness {
        failing_pivot: resolved_pivot,
        right_nullspace: right_vec,
        left_nullspace: left_vec,
        right_residual_ratio,
        left_residual_ratio,
        structurally_singular,
        top_columns,
        top_rows,
    })
}

fn validate_options(options: SingularityOptions) -> Result<(), SolveError> {
    if options.inverse_iterations == 0 {
        return Err(SolveError::InvalidOption {
            name: "inverse_iterations",
            requirement: "at least 1",
        });
    }

    if let Some(shift) = options.relative_shift
        && (!shift.is_finite() || shift <= 0.0)
    {
        return Err(SolveError::InvalidOption {
            name: "relative_shift",
            requirement: "finite and strictly positive",
        });
    }

    if !options.support_threshold.is_finite()
        || options.support_threshold < 0.0
        || options.support_threshold > 1.0
    {
        return Err(SolveError::InvalidOption {
            name: "support_threshold",
            requirement: "finite and in [0.0, 1.0]",
        });
    }

    Ok(())
}

fn select_zero_line(nonzero: &[bool], preferred: Option<usize>) -> Option<usize> {
    if let Some(p) = preferred
        && p < nonzero.len()
        && !nonzero[p]
    {
        return Some(p);
    }

    nonzero.iter().position(|&nz| !nz)
}

fn canonical_basis_vec<T: KernelScalar>(n: usize, index: usize) -> Vec<T> {
    let mut v = vec![T::ZERO; n];
    v[index] = T::ONE;
    v
}

fn compute_frobenius_norm<T: KernelScalar>(
    a: MatrixView<'_, T>,
    max_abs: T::Real,
) -> Scaled<T::Real> {
    let (m, n) = a.shape();
    let max_t = T::from_real(max_abs);
    let mut sum_sq = T::Real::ZERO;

    for j in 0..n {
        for i in 0..m {
            let v = a[(i, j)];
            if v != T::ZERO {
                let s = KernelScalar::div_fast(v, max_t);
                sum_sq += s.abs_sq();
            }
        }
    }

    Scaled::new(max_abs).product(Scaled::new(Elementary::sqrt(sum_sq)))
}

fn factor_shifted_dense<T: KernelScalar>(
    a: MatrixView<'_, T>,
    norm_f: Scaled<T::Real>,
    relative_shift: Option<f64>,
    exec: Executor<'_>,
    last_err: &mut Option<SolveError>,
) -> Result<Option<Lu<T>>, SolveError> {
    let n = a.nrows();
    let default_rel = if T::Real::IS_F32 { 1e-5 } else { 1e-11 };
    let rel = relative_shift.unwrap_or(default_rel);
    let floor = if T::Real::IS_F32 { 1e-15 } else { 1e-30 };
    let norm_val = norm_f.rounded().to_f64();
    let rms = if norm_val.is_finite() {
        let denom = Elementary::sqrt(n as f64);
        let scaled = norm_val / denom;
        if scaled > floor { scaled } else { floor }
    } else {
        floor
    };
    let sigma_base = rel * rms;

    let mut shifts: Vec<T> = Vec::with_capacity(7);
    let mults = [1.0_f64, 10.0, -3.0, 1e3, -1e3];

    for &mult in &mults {
        let s = T::Real::from_f64(sigma_base * mult);
        if s.is_finite() && s != T::Real::ZERO {
            shifts.push(T::from_real(s));
        }
    }

    if !T::IS_REAL {
        let im_s = T::Real::from_f64(sigma_base);
        if im_s.is_finite() && im_s != T::Real::ZERO {
            shifts.insert(2.min(shifts.len()), T::from_real_imag(T::Real::ZERO, im_s));
        }
    }

    let mut shifted = Mat::<T>::try_zeros(n, n)?;
    let mut factor_buf = MemBuffer::new(Lu::<T>::factor_scratch_req(n, exec));

    for &shift in &shifts {
        exec.check_cancelled()?;

        for j in 0..n {
            for i in 0..n {
                shifted[(i, j)] = a[(i, j)];
            }
            shifted[(j, j)] += shift;
        }

        for equilibrate in [true, false] {
            let opts = LuOptions::default()
                .equilibrate(equilibrate)
                .pivot_tolerance(T::Real::ZERO);

            match Lu::factor_with_scratch(shifted.view(), opts, exec, &mut factor_buf) {
                Ok(lu) => return Ok(Some(lu)),
                Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
                Err(err) => *last_err = Some(err),
            }
        }
    }

    Ok(None)
}

fn run_inverse_iteration<T: KernelScalar>(
    lu: &Lu<T>,
    mode: ConjTrans,
    iterations: usize,
    vec_buf: &mut [T],
    exec: Executor<'_>,
    solve_buf: &mut MemBuffer,
) -> Result<Option<Option<Vec<T>>>, SolveError> {
    if !normalize_l2(vec_buf) {
        return Ok(None);
    }

    let mut prev: Option<Vec<T>> = None;

    for step in 0..iterations {
        exec.check_cancelled()?;

        if step + 1 == iterations && iterations >= 2 {
            prev = Some(vec_buf.to_vec());
        }

        match lu.solve_vec_in_place(
            VectorViewMut::from_slice(vec_buf),
            mode,
            exec,
            &mut *solve_buf,
        ) {
            Ok(()) => {}
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(_) => return Ok(None),
        }

        if !normalize_l2(vec_buf) {
            return Ok(None);
        }
    }

    Ok(Some(prev))
}

fn refine_two_vector_dense<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    curr: &mut [T],
    prev: Option<&[T]>,
    norm_f: Scaled<T::Real>,
) -> T::Real {
    let w1 = dense_matvec(a, mode, curr);
    let best_res = scaled_l2_norm(&w1).ratio(norm_f);
    let refine_tol = T::Real::from_f64(if T::Real::IS_F32 { 1e-6 } else { 1e-14 });

    let Some(prev_vec) = prev else {
        return best_res;
    };

    if best_res <= refine_tol {
        return best_res;
    }

    let Some(q2) = orthogonalize_against_unit(curr, prev_vec) else {
        return best_res;
    };

    let w2 = dense_matvec(a, mode, &q2);
    let Some((c1, c2)) = min_residual_2x2_coeffs(&w1, &w2) else {
        return best_res;
    };

    let mut cand = Vec::with_capacity(curr.len());
    for (&x1, &x2) in curr.iter().zip(&q2) {
        cand.push(Arithmetic::mul_add(c1, x1, KernelScalar::mul_fast(c2, x2)));
    }

    if !normalize_l2(&mut cand) {
        return best_res;
    }

    let cand_res = dense_residual_ratio(a, mode, &cand, norm_f);
    if cand_res < best_res {
        curr.copy_from_slice(&cand);
        cand_res
    } else {
        best_res
    }
}

fn orthogonalize_against_unit<T: KernelScalar>(q1: &[T], raw: &[T]) -> Option<Vec<T>> {
    let mut dot = ProductAccumulator::<T>::new();

    for (&a, &b) in q1.iter().zip(raw) {
        dot.add_product(a.conj(), b);
    }

    let alpha = dot.rounded();
    if !alpha.is_finite() {
        return None;
    }

    let mut q2 = Vec::with_capacity(q1.len());
    for (&a, &b) in q1.iter().zip(raw) {
        q2.push(b - KernelScalar::mul_fast(alpha, a));
    }

    let norm_before = scaled_l2_norm(&q2).rounded();
    let min_orth = T::Real::EPSILON * T::Real::from_f64(4.0);
    if !norm_before.is_finite() || norm_before <= min_orth {
        return None;
    }

    if normalize_l2(&mut q2) {
        Some(q2)
    } else {
        None
    }
}

/// Closed-form unit minimizer `(c1, c2)` of `||c1 * w1 + c2 * w2||_2^2`.
fn min_residual_2x2_coeffs<T: KernelScalar>(w1: &[T], w2: &[T]) -> Option<(T, T)> {
    let mut max_abs = T::Real::ZERO;

    for &x in w1.iter().chain(w2.iter()) {
        if !x.is_finite() {
            return None;
        }
        let m = Magnitude::abs(x);
        if m > max_abs {
            max_abs = m;
        }
    }

    if !max_abs.is_finite() || max_abs <= T::Real::ZERO {
        return None;
    }

    let scale_t = T::from_real(max_abs);
    let mut g11 = T::Real::ZERO;
    let mut g22 = T::Real::ZERO;
    let mut g12 = ProductAccumulator::<T>::new();

    for (&x1, &x2) in w1.iter().zip(w2) {
        let s1 = KernelScalar::div_fast(x1, scale_t);
        let s2 = KernelScalar::div_fast(x2, scale_t);
        g11 += s1.abs_sq();
        g22 += s2.abs_sq();
        g12.add_product(s1.conj(), s2);
    }

    let b = g12.rounded();
    if !g11.is_finite() || !g22.is_finite() || !b.is_finite() {
        return None;
    }

    let r = Magnitude::abs(b);
    if !r.is_finite() || r <= T::Real::ZERO {
        return if g11 <= g22 {
            Some((T::ONE, T::ZERO))
        } else {
            Some((T::ZERO, T::ONE))
        };
    }

    let half = T::Real::from_f64(0.5);
    let delta = (g22 - g11) * half;
    let h = Elementary::sqrt(delta * delta + r * r);

    let (c1_r, s2_r) = if delta >= T::Real::ZERO {
        (h + delta, -r)
    } else {
        let tau = -delta;
        (-r, h + tau)
    };

    let c_norm = Elementary::sqrt(c1_r * c1_r + s2_r * s2_r);
    if !c_norm.is_finite() || c_norm <= T::Real::ZERO {
        return None;
    }

    let c1 = T::from_real(c1_r / c_norm);
    let phase_conj = KernelScalar::div_fast(b.conj(), T::from_real(r));
    let c2 = KernelScalar::mul_fast(T::from_real(s2_r / c_norm), phase_conj);

    if c1.is_finite() && c2.is_finite() {
        Some((c1, c2))
    } else {
        None
    }
}

fn build_seed_vector<T: KernelScalar>(n: usize, boost_index: Option<usize>, salt: u64) -> Vec<T> {
    let mut v = Vec::with_capacity(n);

    for i in 0..n {
        let re_u = splitmix_unit((i as u64).wrapping_add(salt));
        let re = 0.25 + 0.75 * re_u;

        let entry = if T::IS_REAL {
            T::from_real(T::Real::from_f64(re))
        } else {
            let im_u = splitmix_unit(((i as u64) << 1).wrapping_add(salt ^ 0x94d0_49bb_1331_11eb));
            let im = 0.15 + 0.65 * im_u;
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        };

        v.push(entry);
    }

    if let Some(p) = boost_index
        && p < n
    {
        v[p] += T::from_real(T::Real::from_f64(1.5));
    }

    v
}

#[inline]
fn splitmix_unit(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let frac = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * frac - 1.0
}

fn normalize_l2<T: KernelScalar>(v: &mut [T]) -> bool {
    let mut max_abs = T::Real::ZERO;

    for &x in v.iter() {
        if !x.is_finite() {
            return false;
        }

        let a = Magnitude::abs(x);
        if a > max_abs {
            max_abs = a;
        }
    }

    if !max_abs.is_finite() || max_abs <= T::Real::ZERO {
        return false;
    }

    let max_t = T::from_real(max_abs);
    let mut sum_sq = T::Real::ZERO;

    for x in v.iter_mut() {
        let s = KernelScalar::div_fast(*x, max_t);
        if !s.is_finite() {
            return false;
        }
        sum_sq += s.abs_sq();
        *x = s;
    }

    let norm_scaled = Elementary::sqrt(sum_sq);
    if !norm_scaled.is_finite() || norm_scaled <= T::Real::ZERO {
        return false;
    }

    let norm_t = T::from_real(norm_scaled);
    for x in v.iter_mut() {
        let q = KernelScalar::div_fast(*x, norm_t);
        if !q.is_finite() {
            return false;
        }
        *x = q;
    }

    true
}

fn dense_matvec<T: KernelScalar>(a: MatrixView<'_, T>, mode: ConjTrans, vec_x: &[T]) -> Vec<T> {
    let n = a.nrows();
    let mut res = Vec::with_capacity(n);

    for i in 0..n {
        let mut acc = ProductAccumulator::<T>::new();

        for (j, &xj) in vec_x.iter().enumerate() {
            let a_ij = match mode {
                ConjTrans::NoTrans => a[(i, j)],
                ConjTrans::Trans => a[(j, i)],
                ConjTrans::ConjTrans => a[(j, i)].conj(),
            };
            acc.add_product(a_ij, xj);
        }

        res.push(acc.rounded());
    }

    res
}

fn dense_residual_ratio<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    vec_x: &[T],
    norm_f: Scaled<T::Real>,
) -> T::Real {
    let res = dense_matvec(a, mode, vec_x);
    scaled_l2_norm(&res).ratio(norm_f)
}

fn scaled_l2_norm<T: KernelScalar>(v: &[T]) -> Scaled<T::Real> {
    let mut max_abs = T::Real::ZERO;

    for &x in v {
        if !x.is_finite() {
            return Scaled::new(T::Real::INFINITY);
        }

        let a = Magnitude::abs(x);
        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs == T::Real::ZERO {
        return Scaled::new(T::Real::ZERO);
    }

    let max_t = T::from_real(max_abs);
    let mut sum_sq = T::Real::ZERO;

    for &x in v {
        if x != T::ZERO {
            let s = KernelScalar::div_fast(x, max_t);
            sum_sq += s.abs_sq();
        }
    }

    Scaled::new(max_abs).product(Scaled::new(Elementary::sqrt(sum_sq)))
}
