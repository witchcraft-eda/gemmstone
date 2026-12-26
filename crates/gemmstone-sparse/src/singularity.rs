//! Sparse singularity localization and approximate-nullspace witness diagnostics.
//!
//! Diagnoses singular and numerically rank-deficient sparse linear systems (`CSC` or `CSR`) by
//! combining structural maximum-transversal rank checks (`max_transversal`) with diagonal-shifted
//! sparse inverse iteration (`(A + σ I)⁻¹` and `(A + σ I)⁻ᴴ`) backed by a single [`SparseLu`]
//! factorization.
//!
//! For circuit MNA systems, the right nullspace vector `v` isolates floating high-impedance
//! subnetworks, while the left nullspace vector `u` isolates redundant KCL equations or
//! conflicting ideal voltage-source loops.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{
    LuOptions, NumericLuOptions, Ordering, SparseLu, SymbolicLu, SymbolicLuOptions, max_transversal,
};
use crate::spmv::spmv_with_executor;
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Elementary, Executor, Factorization, Float, KernelReal,
    KernelScalar, Magnitude, MemBuffer, NumericError, ProductAccumulator, SolveError, StackReq,
    VectorView, VectorViewMut, Zero, rank_vector_indices,
};

pub use gemmstone_core::{OffendingIndex, SingularityOptions, SingularityWitness};

/// Diagnose why a square sparse matrix `a` (`CSC` or `CSR`) is singular or nearly rank-deficient
/// using default [`SingularityOptions`] on [`Executor::Seq`].
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
/// `a` is empty (`0 × 0`), [`SolveError::InvalidOption`] if `failing_pivot` is `>= a.nrows()`,
/// [`SolveError::NonFinite`] if `a` contains NaN or infinity, [`SolveError::Structure`] if CSR-to-CSC
/// conversion or diagonal insertion overflows `I`, or propagates any [`SolveError`] if regularized
/// sparse factorization fails across all shifts.
pub fn diagnose_sparse_singularity<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    failing_pivot: Option<usize>,
) -> Result<SingularityWitness<T>, SolveError> {
    diagnose_sparse_singularity_with_options(
        a,
        failing_pivot,
        SingularityOptions::default(),
        Executor::Seq,
    )
}

/// Diagnose why a square sparse matrix `a` (`CSC` or `CSR`) is singular or nearly rank-deficient
/// with configurable [`SingularityOptions`] and [`Executor`].
///
/// Checks exact zero columns/rows and computes a structural maximum transversal to set
/// [`SingularityWitness::structurally_singular`], then forms a single diagonal-regularized
/// `A + σ I` [`SparseLu`] factor to isolate unit-norm right (`A v ≈ 0`) and left (`Aᴴ u ≈ 0`)
/// approximate nullspace vectors via sparse inverse iteration.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`] if
/// `options` or `failing_pivot` is invalid, [`SolveError::NonSquare`] if `a` is not square,
/// [`SolveError::DimensionMismatch`] if `a` is empty (`0 × 0`), [`SolveError::NonFinite`] if `a`
/// contains NaN or infinity, [`SolveError::Structure`] if CSR-to-CSC conversion or diagonal
/// insertion overflows `I`, or propagates any [`SolveError`] if regularized sparse factorization
/// fails across all shifts.
pub fn diagnose_sparse_singularity_with_options<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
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

    let owned_csc;
    let csc = match a.major() {
        Major::Col => a,
        Major::Row => {
            owned_csc = a.to_csc()?;
            owned_csc.as_view()
        }
    };

    // Pass 1: validate finiteness, detect exact zero columns/rows, and find max magnitude.
    let mut col_nonzero = vec![false; n];
    let mut row_nonzero = vec![false; n];
    let mut max_abs = T::Real::ZERO;

    for (col, col_nz) in col_nonzero.iter_mut().enumerate() {
        if col % 256 == 0 {
            exec.check_cancelled()?;
        }

        let (rows, vals) = csc.lane(col);
        for (&row_i, &val) in rows.iter().zip(vals) {
            if !val.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if val != T::ZERO {
                *col_nz = true;
                row_nonzero[row_i.to_usize()] = true;
                let mag = Magnitude::abs(val);
                if mag > max_abs {
                    max_abs = mag;
                }
            }
        }
    }

    let threshold = T::Real::from_f64(options.support_threshold);

    // Exact zero matrix: immediate structural singularity witness.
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
    let norm_f = compute_sparse_frobenius_norm(csc, max_abs);

    let zero_col = select_zero_line(&col_nonzero, failing_pivot);
    let zero_row = select_zero_line(&row_nonzero, failing_pivot);

    // Structural rank analysis via maximum transversal on the CSC pattern.
    let pattern = csc.to_pattern();
    let (row_match, col_match, structural_rank) = max_transversal(&pattern)?;
    let structurally_singular = zero_col.is_some() || zero_row.is_some() || structural_rank < n;

    let first_unmatched_col = col_match.iter().position(|&m| m == usize::MAX);
    let first_unmatched_row = row_match.iter().position(|&m| m == usize::MAX);

    let mut right_nullspace: Option<Vec<T>> = zero_col.map(|j| canonical_basis_vec(n, j));
    let mut left_nullspace: Option<Vec<T>> = zero_row.map(|i| canonical_basis_vec(n, i));

    // Fast path when both a zero column and a zero row were detected directly.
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

    // Factor regularized sparse matrix A + sigma * I once with AMD + BTF.
    let lu = factor_shifted_sparse(csc, norm_f, options.relative_shift, exec)?;
    let mut solve_buf = MemBuffer::new(lu.solve_scratch_req(1, exec));

    let mut right_prev: Option<Vec<T>> = None;
    let mut left_prev: Option<Vec<T>> = None;

    if right_nullspace.is_none() {
        let boost = failing_pivot.or(first_unmatched_col);
        let mut v = build_seed_vector::<T>(n, boost, 0x9e37_79b9_7f4a_7c15);
        right_prev = run_sparse_inverse_iteration(
            &lu,
            ConjTrans::NoTrans,
            options.inverse_iterations,
            &mut v,
            exec,
            &mut solve_buf,
        )?;
        right_nullspace = Some(v);
    }

    if left_nullspace.is_none() {
        let boost = failing_pivot.or(first_unmatched_row);
        let mut u = build_seed_vector::<T>(n, boost, 0xbf58_476d_1ce4_e5b9);
        left_prev = run_sparse_inverse_iteration(
            &lu,
            ConjTrans::ConjTrans,
            options.inverse_iterations,
            &mut u,
            exec,
            &mut solve_buf,
        )?;
        left_nullspace = Some(u);
    }

    let mut right_vec = right_nullspace.expect("right nullspace populated");
    let mut left_vec = left_nullspace.expect("left nullspace populated");

    let right_residual_ratio = if zero_col.is_some() {
        T::Real::ZERO
    } else {
        refine_two_vector_sparse(
            csc,
            ConjTrans::NoTrans,
            &mut right_vec,
            right_prev.as_deref(),
            norm_f,
            exec,
        )?
    };

    let left_residual_ratio = if zero_row.is_some() {
        T::Real::ZERO
    } else {
        refine_two_vector_sparse(
            csc,
            ConjTrans::ConjTrans,
            &mut left_vec,
            left_prev.as_deref(),
            norm_f,
            exec,
        )?
    };

    let top_columns = rank_vector_indices(&right_vec, options.max_ranked, threshold);
    let top_rows = rank_vector_indices(&left_vec, options.max_ranked, threshold);
    let resolved_pivot = failing_pivot
        .or(zero_col)
        .or(first_unmatched_col)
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

/// Attempt sparse LU factorization of `a` (`CSC` or `CSR`), automatically returning a
/// [`SingularityWitness`] on numerical singularity (`Ok(Err(witness))`) instead of failing.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`] if
/// `lu_options.numeric` or `sing_options` is invalid, [`SolveError::NonSquare`] if `a` is not
/// square, [`SolveError::NonFinite`] if `a` contains NaN or infinity, [`SolveError::Structure`]
/// if CSR-to-CSC conversion overflows `I`, or propagates any non-singular [`SolveError`] from
/// symbolic analysis, factorization, or witness diagnosis.
pub fn factor_or_diagnose<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    lu_options: LuOptions,
    sing_options: SingularityOptions,
    exec: Executor<'_>,
) -> Result<Result<SparseLu<T, I>, SingularityWitness<T>>, SolveError> {
    exec.check_cancelled()?;
    lu_options.numeric.validate()?;
    validate_options(sing_options)?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let owned_csc;
    let csc = match a.major() {
        Major::Col => a,
        Major::Row => {
            owned_csc = a.to_csc()?;
            owned_csc.as_view()
        }
    };

    let mut scratch = MemBuffer::new(StackReq::EMPTY);
    let symbolic = SymbolicLu::analyze(&csc.to_pattern(), lu_options.symbolic, exec, &mut scratch)?;

    match SparseLu::factor(csc, &symbolic, lu_options.numeric, exec, &mut scratch) {
        Ok(lu) => Ok(Ok(lu)),
        Err(SolveError::Numeric(NumericError::Singular { pivot })) => {
            let witness =
                diagnose_sparse_singularity_with_options(csc, Some(pivot), sing_options, exec)?;
            Ok(Err(witness))
        }
        Err(other) => Err(other),
    }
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

fn compute_sparse_frobenius_norm<T: KernelScalar, I: SparseIndex>(
    csc: CompressedView<'_, T, I>,
    max_abs: T::Real,
) -> Scaled<T::Real> {
    let max_t = T::from_real(max_abs);
    let mut sum_sq = T::Real::ZERO;

    for &val in csc.values() {
        if val != T::ZERO {
            let s = KernelScalar::div_fast(val, max_t);
            sum_sq += s.abs_sq();
        }
    }

    Scaled::new(max_abs).product(Scaled::new(Elementary::sqrt(sum_sq)))
}

fn factor_shifted_sparse<T: KernelScalar, I: SparseIndex>(
    csc: CompressedView<'_, T, I>,
    norm_f: Scaled<T::Real>,
    relative_shift: Option<f64>,
    exec: Executor<'_>,
) -> Result<SparseLu<T, I>, SolveError> {
    let n = csc.nrows();
    let default_rel = if T::Real::IS_F32 { 1e-5 } else { 1e-11 };
    let rel = relative_shift.unwrap_or(default_rel);
    let floor = if T::Real::IS_F32 { 1e-15 } else { 1e-30 };
    let norm_val = norm_f.rounded().to_f64();
    let rms = if norm_val.is_finite() {
        (norm_val / (n as f64).sqrt()).max(floor)
    } else {
        floor
    };
    let sigma_base = rel * rms;
    let fallback_rel = if T::Real::IS_F32 { 1e-3 } else { 1e-8 };

    let mut shifts: Vec<T> = Vec::with_capacity(6);
    let candidates = [
        sigma_base,
        10.0 * sigma_base,
        -3.0 * sigma_base,
        fallback_rel * rms,
        -fallback_rel * rms,
    ];

    for &cand in &candidates {
        let s = T::Real::from_f64(cand);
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

    let sym_opts = SymbolicLuOptions {
        ordering: Ordering::Amd,
        use_btf: true,
    };
    let num_opts = NumericLuOptions {
        pivot_tolerance: 0.01,
        refactor_pivot_tolerance: 1e-12,
        min_pivot_abs: 0.0,
    };

    let mut scratch = MemBuffer::new(StackReq::EMPTY);
    let mut cached_symbolic: Option<SymbolicLu<I>> = None;
    let mut last_err: Option<SolveError> = None;

    for &shift in &shifts {
        exec.check_cancelled()?;
        let shifted = csc.add_diag(shift)?;

        let symbolic = match &cached_symbolic {
            Some(sym) => sym,
            None => {
                let sym = SymbolicLu::analyze(shifted.pattern(), sym_opts, exec, &mut scratch)?;
                cached_symbolic.insert(sym)
            }
        };

        match SparseLu::factor(shifted.as_view(), symbolic, num_opts, exec, &mut scratch) {
            Ok(lu) => return Ok(lu),
            Err(SolveError::Cancelled) => return Err(SolveError::Cancelled),
            Err(err) => last_err = Some(err),
        }
    }

    Err(last_err.unwrap_or(SolveError::ConvergenceFailure))
}

fn run_sparse_inverse_iteration<T: KernelScalar, I: SparseIndex>(
    lu: &SparseLu<T, I>,
    mode: ConjTrans,
    iterations: usize,
    vec_buf: &mut [T],
    exec: Executor<'_>,
    solve_buf: &mut MemBuffer,
) -> Result<Option<Vec<T>>, SolveError> {
    if !normalize_l2(vec_buf) {
        return Err(SolveError::ConvergenceFailure);
    }

    let mut prev: Option<Vec<T>> = None;

    for step in 0..iterations {
        exec.check_cancelled()?;

        if step + 1 == iterations && iterations >= 2 {
            prev = Some(vec_buf.to_vec());
        }

        lu.solve_vec_in_place(
            VectorViewMut::from_slice(vec_buf),
            mode,
            exec,
            &mut *solve_buf,
        )?;

        if !normalize_l2(vec_buf) {
            return Err(SolveError::ConvergenceFailure);
        }
    }

    Ok(prev)
}

fn refine_two_vector_sparse<T: KernelScalar, I: SparseIndex>(
    csc: CompressedView<'_, T, I>,
    mode: ConjTrans,
    curr: &mut [T],
    prev: Option<&[T]>,
    norm_f: Scaled<T::Real>,
    exec: Executor<'_>,
) -> Result<T::Real, SolveError> {
    let w1 = sparse_matvec(csc, mode, curr, exec)?;
    let best_res = scaled_l2_norm(&w1).ratio(norm_f);
    let refine_tol = T::Real::from_f64(if T::Real::IS_F32 { 1e-6 } else { 1e-14 });

    let Some(prev_vec) = prev else {
        return Ok(best_res);
    };

    if best_res <= refine_tol {
        return Ok(best_res);
    }

    let Some(q2) = orthogonalize_against_unit(curr, prev_vec) else {
        return Ok(best_res);
    };

    let w2 = sparse_matvec(csc, mode, &q2, exec)?;
    let Some((c1, c2)) = min_residual_2x2_coeffs(&w1, &w2) else {
        return Ok(best_res);
    };

    let mut cand = Vec::with_capacity(curr.len());
    for (&x1, &x2) in curr.iter().zip(&q2) {
        cand.push(Arithmetic::mul_add(c1, x1, KernelScalar::mul_fast(c2, x2)));
    }

    if !normalize_l2(&mut cand) {
        return Ok(best_res);
    }

    let w_cand = sparse_matvec(csc, mode, &cand, exec)?;
    let cand_res = scaled_l2_norm(&w_cand).ratio(norm_f);

    if cand_res < best_res {
        curr.copy_from_slice(&cand);
        Ok(cand_res)
    } else {
        Ok(best_res)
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

fn sparse_matvec<T: KernelScalar, I: SparseIndex>(
    csc: CompressedView<'_, T, I>,
    mode: ConjTrans,
    vec_x: &[T],
    exec: Executor<'_>,
) -> Result<Vec<T>, SolveError> {
    let mut res = vec![T::ZERO; csc.nrows()];
    spmv_with_executor(
        csc,
        mode,
        VectorView::from_slice(vec_x),
        VectorViewMut::from_slice(&mut res),
        Accum::Replace,
        T::ONE,
        exec,
    )?;

    Ok(res)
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
