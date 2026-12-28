//! Dense reduced-pencil solvers, subspace orthogonalization, and utilities for FEAST.

use super::*;

pub(super) fn solve_reduced_hermitian_pencil(
    a_q: MatrixView<'_, Complex<f64>>,
    b_q: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Result<(Vec<f64>, Mat<Complex<f64>>), SolveError> {
    match GeneralizedHermitianEigen::new(a_q, b_q, Side::Lower) {
        Ok(geig) => Ok(geig.into_parts()),
        Err(SolveError::Numeric(NumericError::NotPositiveDefinite { .. })) => {
            // Fall back to eigendecomposition of `B_Q` to distinguish genuine indefiniteness from
            // numerical semidefiniteness caused by overestimated subspace dimension `m_0`.
            let b_eig = HermitianEigen::new(b_q, Side::Lower)?;
            let b_vals = b_eig.eigenvalues();
            let b_vecs = b_eig.eigenvectors();
            let r = b_vals.len();

            if r == 0 {
                return Ok((Vec::new(), Mat::zeros(0, 0)));
            }

            let max_eig = b_vals[r - 1];
            let min_eig = b_vals[0];

            if max_eig <= 0.0 || min_eig < -1e-9 * max_eig {
                return Err(SolveError::not_positive_definite(0));
            }

            let cutoff = 1e-13 * max_eig;
            let keep: Vec<usize> = (0..r).filter(|&idx| b_vals[idx] > cutoff).collect();

            if keep.is_empty() {
                return Err(SolveError::not_positive_definite(0));
            }

            let k = keep.len();
            let mut s_mat = Mat::<Complex<f64>>::zeros(r, k);

            for (col_idx, &eig_idx) in keep.iter().enumerate() {
                let inv_sqrt = 1.0 / b_vals[eig_idx].sqrt();

                for row in 0..r {
                    s_mat[(row, col_idx)] = b_vecs[(row, eig_idx)].scale(inv_sqrt);
                }
            }

            let a_s = dense_mul(a_q, s_mat.view(), exec);
            let mut reduced = dense_conj_trans_mul(s_mat.view(), a_s.view(), exec);
            symmetrize_hermitian_in_place(&mut reduced);

            let eig = HermitianEigen::new(reduced.view(), Side::Lower)?;
            let (vals, z_vecs) = eig.into_parts();
            let w_vecs = dense_mul(s_mat.view(), z_vecs.view(), exec);
            Ok((vals, w_vecs))
        }
        Err(err) => Err(err),
    }
}

pub(super) fn hermitian_gram(
    left: MatrixView<'_, Complex<f64>>,
    right: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Mat<Complex<f64>> {
    let mut out = dense_conj_trans_mul(left, right, exec);
    symmetrize_hermitian_in_place(&mut out);
    out
}

pub(super) fn symmetrize_hermitian_in_place(mat: &mut Mat<Complex<f64>>) {
    let n = mat.nrows();

    for i in 0..n {
        mat[(i, i)] = Complex::new(mat[(i, i)].re, 0.0);

        for j in 0..i {
            let avg = (mat[(i, j)] + mat[(j, i)].conj()).scale(0.5);
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
}

/// Compute `leftᴴ * right` via BLAS-3 [`gemm_conj`].
pub(super) fn dense_conj_trans_mul(
    left: MatrixView<'_, Complex<f64>>,
    right: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Mat<Complex<f64>> {
    let m = left.ncols();
    let k = left.nrows();
    let n = right.ncols();
    let mut out = Mat::<Complex<f64>>::zeros(m, n);

    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let left_t = left.transpose();
    let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, exec));
    gemm_conj(
        left_t,
        Conj::Yes,
        right,
        Conj::No,
        out.view_mut(),
        Accum::Replace,
        Complex::ONE,
        exec,
        MemStack::new(&mut buf),
    )
    .expect("gemm_conj dimensions verified");

    out
}

/// Compute `left * right` via BLAS-3 [`gemm`].
pub(super) fn dense_mul(
    left: MatrixView<'_, Complex<f64>>,
    right: MatrixView<'_, Complex<f64>>,
    exec: Executor<'_>,
) -> Mat<Complex<f64>> {
    let m = left.nrows();
    let k = left.ncols();
    let n = right.ncols();
    let mut out = Mat::<Complex<f64>>::zeros(m, n);

    if m == 0 || n == 0 || k == 0 {
        return out;
    }

    let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, exec));
    gemm(
        left,
        right,
        out.view_mut(),
        Accum::Replace,
        Complex::ONE,
        exec,
        MemStack::new(&mut buf),
    )
    .expect("gemm dimensions verified");

    out
}

/// Expand orthonormal basis `u_r` (`n × cur`) up to `target_dim <= n` by appending random
/// probe columns orthogonalized via twice-is-enough BLAS-3 DGKS projection and thin SVD.
pub(super) fn expand_subspace_orthogonal(
    u_r: MatrixView<'_, Complex<f64>>,
    target_dim: usize,
    prng_state: &mut u64,
    exec: Executor<'_>,
) -> Result<Mat<Complex<f64>>, SolveError> {
    let n = u_r.nrows();
    let cur = u_r.ncols();
    let target = target_dim.min(n);

    if target <= cur {
        return Ok(copy_mat(u_r));
    }

    if target >= n {
        return Ok(Mat::<Complex<f64>>::identity(n));
    }

    let extra = target - cur;
    let mut raw = Mat::<Complex<f64>>::zeros(n, extra);

    for j in 0..extra {
        for i in 0..n {
            let re = splitmix_signed(prng_state);
            let im = splitmix_signed(prng_state);
            raw[(i, j)] = Complex::new(re, im);
        }
    }

    if cur > 0 {
        let mut gemm_buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, cur, extra, exec));

        for _ in 0..2 {
            let proj = dense_conj_trans_mul(u_r, raw.view(), exec);
            gemm(
                u_r,
                proj.view(),
                raw.view_mut(),
                Accum::Add,
                -Complex::<f64>::ONE,
                exec,
                MemStack::new(&mut gemm_buf),
            )
            .expect("gemm projection dimensions verified");
        }
    }

    let svd = Svd::new(raw.view(), SvdJob::Thin)?;
    let add_rank = truncated_rank(svd.singular_values(), 1.0, 1e-13, 1e-15).min(extra);
    let mut out = Mat::<Complex<f64>>::zeros(n, cur + add_rank);

    for i in 0..n {
        for j in 0..cur {
            out[(i, j)] = u_r[(i, j)];
        }

        for j in 0..add_rank {
            out[(i, cur + j)] = svd.u()[(i, j)];
        }
    }

    Ok(out)
}

pub(super) fn gather_cols(
    src: MatrixView<'_, Complex<f64>>,
    selected: &[(usize, Complex<f64>)],
) -> Mat<Complex<f64>> {
    let nrows = src.nrows();
    let mut out = Mat::<Complex<f64>>::zeros(nrows, selected.len());

    for (dst_col, &(src_col, _)) in selected.iter().enumerate() {
        for row in 0..nrows {
            out[(row, dst_col)] = src[(row, src_col)];
        }
    }

    out
}

pub(super) fn col_norm_2(mat: MatrixView<'_, Complex<f64>>, col: usize) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for row in 0..mat.nrows() {
        let mag = mat[(row, col)].abs();

        if mag == 0.0 {
            continue;
        }

        if scale < mag {
            let ratio = scale / mag;
            ssq = 1.0 + ssq * ratio * ratio;
            scale = mag;
        } else {
            let ratio = mag / scale;
            ssq += ratio * ratio;
        }
    }

    if scale == 0.0 {
        0.0
    } else {
        scale * ssq.sqrt()
    }
}

pub(super) fn extract_normalized_col(
    mat: MatrixView<'_, Complex<f64>>,
    col: usize,
) -> Vec<Complex<f64>> {
    let n = mat.nrows();
    let norm = col_norm_2(mat, col);

    if norm == 0.0 || !norm.is_finite() {
        let mut out = vec![Complex::<f64>::ZERO; n];

        if !out.is_empty() {
            out[0] = Complex::ONE;
        }

        return out;
    }

    let inv = 1.0 / norm;
    (0..n).map(|row| mat[(row, col)].scale(inv)).collect()
}

pub(super) fn truncated_rank(
    sigmas: &[f64],
    quad_scale: f64,
    rel_tol: f64,
    scale_floor: f64,
) -> usize {
    let Some(&sigma_max) = sigmas.first() else {
        return 0;
    };

    let abs_floor = scale_floor * quad_scale;

    if sigma_max == 0.0 || !sigma_max.is_finite() || sigma_max <= abs_floor {
        return 0;
    }

    let cutoff = (rel_tol * sigma_max).max(abs_floor);
    let mut rank = 0usize;

    for &s in sigmas {
        if s > cutoff {
            rank += 1;
        } else {
            break;
        }
    }

    rank
}

pub(super) fn extract_leading_cols(
    mat: MatrixView<'_, Complex<f64>>,
    cols: usize,
) -> Mat<Complex<f64>> {
    let nrows = mat.nrows();
    let mut out = Mat::<Complex<f64>>::zeros(nrows, cols);

    for i in 0..nrows {
        for j in 0..cols {
            out[(i, j)] = mat[(i, j)];
        }
    }

    out
}

pub(super) fn orthogonalize_block_against(
    w: &Mat<Complex<f64>>,
    basis: &[Vec<Complex<f64>>],
    max_new: usize,
) -> Vec<Vec<Complex<f64>>> {
    let n = w.nrows();
    let mut accepted: Vec<Vec<Complex<f64>>> = Vec::new();

    for c in 0..w.ncols() {
        if accepted.len() >= max_new {
            break;
        }

        let mut v: Vec<Complex<f64>> = (0..n).map(|r| w[(r, c)]).collect();
        let orig_norm = vec_norm_2(&v);

        if orig_norm == 0.0 || !orig_norm.is_finite() {
            continue;
        }

        // Twice-is-enough DGKS Modified Gram–Schmidt against `basis` and `accepted`.
        for _ in 0..2 {
            for q in basis.iter().chain(accepted.iter()) {
                let h = dot_conj(q, &v);

                for i in 0..n {
                    v[i] = Arithmetic::mul_add(-h, q[i], v[i]);
                }
            }
        }

        let new_norm = vec_norm_2(&v);

        if new_norm > 1e-13 * orig_norm && new_norm.is_finite() {
            let inv = 1.0 / new_norm;

            for entry in &mut v {
                *entry = entry.scale(inv);
            }

            accepted.push(v);
        }
    }

    accepted
}

pub(super) fn cols_to_mat(n: usize, cols: &[Vec<Complex<f64>>]) -> Mat<Complex<f64>> {
    let mut out = Mat::<Complex<f64>>::zeros(n, cols.len());

    for (j, col) in cols.iter().enumerate() {
        for (i, &val) in col.iter().enumerate() {
            out[(i, j)] = val;
        }
    }

    out
}

pub(super) fn build_initial_subspace(
    n: usize,
    m: usize,
    seed: u64,
) -> Result<Mat<Complex<f64>>, SolveError> {
    if m == n {
        return Ok(Mat::<Complex<f64>>::identity(n));
    }

    let mut state = seed;
    let mut raw = Mat::<Complex<f64>>::zeros(n, m);

    for j in 0..m {
        for i in 0..n {
            let re = splitmix_signed(&mut state);
            let im = splitmix_signed(&mut state);
            raw[(i, j)] = Complex::new(re, im);
        }
    }

    let svd = Svd::new(raw.view(), SvdJob::Thin)?;
    Ok(extract_leading_cols(svd.u(), m))
}

pub(super) fn empty_feast_result(
    n: usize,
    iterations: usize,
    converged: bool,
    total_linear_solves: usize,
) -> FeastResult {
    FeastResult {
        eigenvalues: Vec::new(),
        eigenvectors: Mat::zeros(n, 0),
        residuals: Vec::new(),
        iterations,
        converged,
        total_linear_solves,
    }
}

pub(super) fn assemble_feast_result(
    n: usize,
    pairs: Vec<(Complex<f64>, Vec<Complex<f64>>, f64)>,
    iterations: usize,
    converged: bool,
    total_linear_solves: usize,
) -> FeastResult {
    let k = pairs.len();
    let mut eigenvalues = Vec::with_capacity(k);
    let mut eigenvectors = Mat::<Complex<f64>>::zeros(n, k);
    let mut residuals = Vec::with_capacity(k);

    for (col_idx, (lam, vec_unit, res)) in pairs.into_iter().enumerate() {
        eigenvalues.push(lam);
        residuals.push(res);

        for (row_idx, &entry) in vec_unit.iter().enumerate() {
            eigenvectors[(row_idx, col_idx)] = entry;
        }
    }

    FeastResult {
        eigenvalues,
        eigenvectors,
        residuals,
        iterations,
        converged,
        total_linear_solves,
    }
}

pub(super) fn copy_mat(src: MatrixView<'_, Complex<f64>>) -> Mat<Complex<f64>> {
    let (m, n) = src.shape();
    let mut out = Mat::<Complex<f64>>::zeros(m, n);

    for i in 0..m {
        for j in 0..n {
            out[(i, j)] = src[(i, j)];
        }
    }

    out
}

pub(super) fn mat_frobenius_norm(mat: MatrixView<'_, Complex<f64>>) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for i in 0..mat.nrows() {
        for j in 0..mat.ncols() {
            let mag = mat[(i, j)].abs();

            if mag == 0.0 {
                continue;
            }

            if scale < mag {
                let ratio = scale / mag;
                ssq = 1.0 + ssq * ratio * ratio;
                scale = mag;
            } else {
                let ratio = mag / scale;
                ssq += ratio * ratio;
            }
        }
    }

    if scale == 0.0 {
        0.0
    } else {
        scale * ssq.sqrt()
    }
}

pub(super) fn dot_conj(a: &[Complex<f64>], b: &[Complex<f64>]) -> Complex<f64> {
    let mut sum = Complex::<f64>::ZERO;

    for (&ai, &bi) in a.iter().zip(b) {
        sum = Arithmetic::mul_add(ai.conj(), bi, sum);
    }

    sum
}

pub(super) fn vec_norm_2(v: &[Complex<f64>]) -> f64 {
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;

    for &z in v {
        let mag = z.abs();

        if mag == 0.0 {
            continue;
        }

        if scale < mag {
            let ratio = scale / mag;
            ssq = 1.0 + ssq * ratio * ratio;
            scale = mag;
        } else {
            let ratio = mag / scale;
            ssq += ratio * ratio;
        }
    }

    if scale == 0.0 {
        0.0
    } else {
        scale * ssq.sqrt()
    }
}

#[inline]
pub(super) fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
pub(super) fn splitmix_signed(state: &mut u64) -> f64 {
    let bits = splitmix64_next(state) >> 11;
    let unit = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * unit - 1.0
}

#[inline]
pub(super) fn to_c64<T: KernelScalar>(v: T) -> Complex<f64> {
    Complex::new(v.real().to_f64(), v.imag().to_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gauss_legendre_quadrature_exact_on_polynomials() {
        for n in [2usize, 3, 4, 8, 16, 32] {
            let gl = gauss_legendre_nodes_weights(n);
            assert_eq!(gl.len(), n);

            let weight_sum: f64 = gl.iter().map(|&(_, w)| w).sum();
            assert!(
                (weight_sum - 2.0).abs() < 1e-14,
                "n={n}: weight sum {weight_sum}"
            );

            for deg in (0..=(2 * n - 1)).step_by(2) {
                let approx: f64 = gl.iter().map(|&(x, w)| w * x.powi(deg as i32)).sum();
                let exact = 2.0 / ((deg + 1) as f64);
                assert!(
                    (approx - exact).abs() < 1e-13,
                    "n={n}, deg={deg}: approx={approx}, exact={exact}"
                );
            }
        }
    }
}
