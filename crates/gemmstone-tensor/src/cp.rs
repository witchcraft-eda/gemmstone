//! Canonical Polyadic decomposition via Alternating Least Squares (`CP-ALS`).
#![forbid(unsafe_code)]

use crate::tensor::Tensor;
use crate::util::{
    DEFAULT_SEED, SplitMix64, check_slice_finite, checked_product, gemm_alloc, gemm_conj_into,
    solve_gram_right, validate_tol, zeroed_vec,
};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Accuracy, Arithmetic, Conj, ConjTrans, Elementary, Float, KernelScalar, MatrixView,
    MatrixViewMut, One, SolveError, Zero, reduction,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_matrix::Mat;

/// Configuration options for [`cp_als`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpAlsOptions {
    /// Target CP rank `R`.
    pub rank: usize,
    /// Maximum number of ALS sweeps across all modes (default `200`).
    pub max_iters: usize,
    /// Relative stopping tolerance on reconstruction error or relative fit change (default `1e-8`).
    pub rtol: f64,
    /// Deterministic PRNG seed for padding columns when `rank` exceeds the numerical mode rank
    /// (default `0x9E37_79B9_7F4A_7C15`).
    pub seed: u64,
    /// Tikhonov ridge added to the Hadamard Gram diagonal for numerical stability (default `1e-12`).
    pub regularization: f64,
}

impl Default for CpAlsOptions {
    fn default() -> Self {
        Self {
            rank: 1,
            max_iters: 200,
            rtol: 1e-8,
            seed: DEFAULT_SEED,
            regularization: 1e-12,
        }
    }
}

impl CpAlsOptions {
    /// Construct CP-ALS options for target rank `rank` with default iteration budget, tolerance,
    /// deterministic seed, and Tikhonov ridge.
    #[inline]
    pub const fn new(rank: usize) -> Self {
        Self {
            rank,
            max_iters: 200,
            rtol: 1e-8,
            seed: DEFAULT_SEED,
            regularization: 1e-12,
        }
    }

    /// Set the maximum number of ALS sweeps.
    #[inline]
    pub const fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// Set the relative stopping tolerance.
    #[inline]
    pub const fn with_rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Set the deterministic PRNG seed.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the Tikhonov diagonal ridge added to the Hadamard Gram matrix.
    #[inline]
    pub const fn with_regularization(mut self, regularization: f64) -> Self {
        self.regularization = regularization;
        self
    }

    fn validate(self) -> Result<(), SolveError> {
        validate_tol("rtol", self.rtol)?;
        validate_tol("regularization", self.regularization)?;

        Ok(())
    }
}

/// Convergence diagnostics returned by [`cp_als`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CpAlsReport {
    /// Number of completed ALS sweeps.
    pub iterations: usize,
    /// Exact relative Frobenius reconstruction error `‖X - X_hat‖_F / ‖X‖_F`.
    pub relative_error: f64,
    /// `true` if the stopping tolerance was met within `max_iters`.
    pub converged: bool,
}

/// Canonical Polyadic (Kruskal) decomposition
/// `X ≈ sum_{r=0}^{R-1} weights[r] * (a_r^(0) ∘ a_r^(1) ∘ ... ∘ a_r^(d-1))`
/// with unit-norm factor columns.
#[derive(Clone, Debug, PartialEq)]
pub struct CpDecomp<T: KernelScalar> {
    weights: Vec<T::Real>,
    factors: Vec<Mat<T>>,
}

impl<T: KernelScalar> CpDecomp<T> {
    /// Construct a [`CpDecomp`] from explicit `weights` (length `R`) and mode `factors`
    /// (each `n_k × R`).
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if any factor column count does not equal
    /// `weights.len()`.
    pub fn from_parts(weights: Vec<T::Real>, factors: Vec<Mat<T>>) -> Result<Self, SolveError> {
        let r = weights.len();

        for fac in &factors {
            if fac.ncols() != r {
                return Err(SolveError::DimensionMismatch {
                    expected: (fac.nrows(), r),
                    actual: fac.shape(),
                });
            }
        }

        Ok(Self { weights, factors })
    }

    /// Borrow the `R` nonnegative component weights.
    #[inline]
    pub fn weights(&self) -> &[T::Real] {
        &self.weights
    }

    /// Borrow the mode factor matrices `[A^(0), ..., A^(d-1)]` (each `n_k × R`).
    #[inline]
    pub fn factors(&self) -> &[Mat<T>] {
        &self.factors
    }

    /// Decomposition rank `R`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.weights.len()
    }

    /// Ambient tensor shape `(n_0, ..., n_{d-1})`.
    pub fn shape(&self) -> Vec<usize> {
        self.factors.iter().map(Mat::nrows).collect()
    }

    /// Reconstruct the dense `d`-way tensor represented by this CP decomposition.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the shape overflows `usize` or allocation/GEMM fails.
    pub fn reconstruct(&self) -> Result<Tensor<T>, SolveError> {
        let d = self.factors.len();
        let shape = self.shape();
        let r = self.rank();

        if d == 0 {
            let mut sum = T::Real::ZERO;

            for &w in &self.weights {
                sum += w;
            }

            return Tensor::from_vec(Vec::new(), vec![T::from_real(sum)]);
        }

        let total = checked_product(&shape)?;

        if r == 0 || total == 0 {
            return Tensor::try_zeros(&shape);
        }

        if d == 1 {
            let n0 = shape[0];
            let a0 = &self.factors[0];
            let mut data = zeroed_vec::<T>(n0)?;

            for i in 0..n0 {
                let mut acc = T::ZERO;

                for col in 0..r {
                    acc = Arithmetic::mul_add(T::from_real(self.weights[col]), a0[(i, col)], acc);
                }

                data[i] = acc;
            }

            return Tensor::from_vec(shape, data);
        }

        // Scale `A^(0)` columns by `weights`: `n_0 × R`.
        let n0 = shape[0];
        let a0_scaled = Mat::try_from_fn(n0, r, |i, col| {
            self.factors[0][(i, col)] * T::from_real(self.weights[col])
        })?;

        // Build row-major Khatri–Rao product `K_row = A^(1) ⊙ A^(2) ⊙ ... ⊙ A^(d-1)` (`P × R`),
        // where `P = prod_{k=1}^{d-1} n_k` with the last mode varying fastest so that
        // `A^(0)_scaled * K_row^T` lands directly in contiguous row-major tensor layout.
        let suffix_len = total / n0;
        let k_row = build_row_major_khatri_rao(&self.factors[1..], suffix_len, r)?;

        let mut data = zeroed_vec::<T>(total)?;
        let out_view = MatrixViewMut::from_row_major(&mut data, n0, suffix_len)?;
        gemm_conj_into(
            a0_scaled.view(),
            Conj::No,
            k_row.view().transpose(),
            Conj::No,
            out_view,
            Accum::Replace,
            T::ONE,
        )?;

        Tensor::from_vec(shape, data)
    }

    /// Total number of scalar entries stored (`R` weights plus all factor entries).
    pub fn storage_entries(&self) -> usize {
        let factor_entries: usize = self
            .factors
            .iter()
            .map(|f| f.nrows().saturating_mul(f.ncols()))
            .sum();

        self.weights.len().saturating_add(factor_entries)
    }

    /// Storage ratio `storage_entries() / dense_entries` (`0.0` for empty tensors).
    pub fn compression_ratio(&self) -> f64 {
        let dense_total = self
            .factors
            .iter()
            .fold(1usize, |acc, f| acc.saturating_mul(f.nrows()));

        if dense_total == 0 {
            return 0.0;
        }

        (self.storage_entries() as f64) / (dense_total as f64)
    }
}

/// Compute a rank-`options.rank` Canonical Polyadic decomposition of `tensor` via Alternating
/// Least Squares (`CP-ALS`).
///
/// Factor matrices are initialized from the leading left singular vectors of each mode unfolding
/// (HOSVD initialization), padded with deterministic Gaussian unit vectors whenever `rank` exceeds
/// a mode's numerical rank.
///
/// # Errors
/// Returns [`SolveError::InvalidOption`] if `tensor.order() == 0` or `options` contains invalid
/// parameters, [`SolveError::NonFinite`] if `tensor` contains non-finite values, or any
/// SVD/solve/allocation error.
pub fn cp_als<T: KernelScalar>(
    tensor: &Tensor<T>,
    options: CpAlsOptions,
) -> Result<(CpDecomp<T>, CpAlsReport), SolveError> {
    options.validate()?;
    check_slice_finite(tensor.as_slice())?;

    let d = tensor.order();

    if d == 0 {
        return Err(SolveError::InvalidOption {
            name: "tensor",
            requirement: "tensor order must be at least 1",
        });
    }

    let r = options.rank;
    let x_norm = tensor.frobenius_norm().to_f64();

    if r == 0 {
        let mut factors = Vec::with_capacity(d);

        for &nk in tensor.shape() {
            factors.push(Mat::try_zeros(nk, 0)?);
        }

        let rel_err = if x_norm == 0.0 { 0.0 } else { 1.0 };

        return Ok((
            CpDecomp {
                weights: Vec::new(),
                factors,
            },
            CpAlsReport {
                iterations: 0,
                relative_error: rel_err,
                converged: rel_err <= options.rtol,
            },
        ));
    }

    if tensor.is_empty() || x_norm == 0.0 {
        let mut factors = Vec::with_capacity(d);

        for &nk in tensor.shape() {
            factors.push(Mat::try_zeros(nk, r)?);
        }

        return Ok((
            CpDecomp {
                weights: vec![T::Real::ZERO; r],
                factors,
            },
            CpAlsReport {
                iterations: 0,
                relative_error: 0.0,
                converged: true,
            },
        ));
    }

    if d == 1 {
        let n0 = tensor.shape()[0];
        let norm_real = tensor.frobenius_norm();
        let inv_norm = T::from_real(T::Real::ONE / norm_real);
        let mut f0 = Mat::try_zeros(n0, r)?;

        for i in 0..n0 {
            f0[(i, 0)] = tensor.as_slice()[i] * inv_norm;
        }

        let mut weights = vec![T::Real::ZERO; r];
        weights[0] = norm_real;

        return Ok((
            CpDecomp {
                weights,
                factors: vec![f0],
            },
            CpAlsReport {
                iterations: 1,
                relative_error: 0.0,
                converged: true,
            },
        ));
    }

    let mut rng = SplitMix64::new(options.seed);
    let mut factors = initialize_factors(tensor, r, &mut rng)?;
    let mut grams = Vec::with_capacity(d);

    for fac in &factors {
        grams.push(gram_matrix(fac.view())?);
    }

    let mut weights = vec![T::Real::ONE; r];
    let x_norm_sq = x_norm * x_norm;
    let reg = T::Real::from_f64(options.regularization);

    let mut prev_rel_err = f64::INFINITY;
    let mut prev_factors = factors.clone();
    let mut prev_weights = weights.clone();
    let mut stagnation_count = 0usize;
    let mut converged = false;
    let mut iterations = 0usize;

    for iter in 1..=options.max_iters {
        iterations = iter;
        let mut fast_rel_err = f64::INFINITY;

        for mode in 0..d {
            let views: Vec<MatrixView<'_, T>> = factors.iter().map(Mat::view).collect();
            let m = tensor.mttkrp_conj(mode, &views)?;

            let g_other = hadamard_gram_except(&grams, mode, r)?;
            let mut g_reg = g_other.clone();

            for i in 0..r {
                g_reg[(i, i)] = T::from_real(g_reg[(i, i)].real().max(T::Real::ZERO) + reg);
            }

            let mut a_new = solve_gram_right(g_reg.view(), m.view())?;

            if mode + 1 == d {
                fast_rel_err = estimate_relative_error(
                    x_norm,
                    x_norm_sq,
                    a_new.view(),
                    m.view(),
                    g_other.view(),
                )?;
            }

            normalize_factor_columns(&mut a_new, &mut weights);
            grams[mode] = gram_matrix(a_new.view())?;
            factors[mode] = a_new;
        }

        // Near or below `sqrt(eps)` the Gram residual suffers cancellation, so switch to exact
        // reconstruction error once close to convergence (or if step change looks small).
        let need_exact = fast_rel_err <= 1e-4
            || !fast_rel_err.is_finite()
            || (prev_rel_err - fast_rel_err).abs() <= options.rtol;

        let mut rel_err = if need_exact {
            let probe = CpDecomp {
                weights: weights.clone(),
                factors: factors.clone(),
            };
            let recon = probe.reconstruct()?;

            tensor.relative_error(&recon)?.to_f64()
        } else {
            fast_rel_err
        };

        // Safeguarded line-search extrapolation to escape slow CP-ALS swamps without risking
        // divergence: only accepted when exact reconstruction error strictly improves.
        if iter >= 4
            && iter % 2 == 0
            && rel_err > options.rtol
            && prev_rel_err.is_finite()
            && (prev_rel_err - rel_err) < 0.1 * rel_err
            && let Some((cand_weights, cand_factors, cand_err)) = try_extrapolate(
                tensor,
                &prev_weights,
                &prev_factors,
                &weights,
                &factors,
                rel_err,
            )?
        {
            weights = cand_weights;
            factors = cand_factors;

            for mode in 0..d {
                grams[mode] = gram_matrix(factors[mode].view())?;
            }

            rel_err = cand_err;
        }

        if rel_err <= options.rtol {
            converged = true;
            break;
        }

        if iter >= 2 && (prev_rel_err - rel_err).abs() <= options.rtol {
            stagnation_count += 1;

            if stagnation_count >= 2 {
                converged = true;
                break;
            }
        } else {
            stagnation_count = 0;
        }

        prev_rel_err = rel_err;
        prev_factors.clone_from(&factors);
        prev_weights.clone_from(&weights);
    }

    let decomp = CpDecomp { weights, factors };
    let recon = decomp.reconstruct()?;
    let final_rel_err = tensor.relative_error(&recon)?.to_f64();

    if final_rel_err <= options.rtol {
        converged = true;
    }

    let report = CpAlsReport {
        iterations,
        relative_error: final_rel_err,
        converged,
    };

    Ok((decomp, report))
}

fn initialize_factors<T: KernelScalar>(
    tensor: &Tensor<T>,
    rank: usize,
    rng: &mut SplitMix64,
) -> Result<Vec<Mat<T>>, SolveError> {
    let d = tensor.order();
    let mut factors = Vec::with_capacity(d);

    for mode in 0..d {
        let nk = tensor.shape()[mode];
        let unfolded = tensor.unfold(mode)?;
        let svd = Svd::new(unfolded.view(), SvdJob::Thin)?;
        let sv = svd.singular_values();
        let s0 = sv.first().copied().map(Float::to_f64).unwrap_or(0.0);
        let sv_tol = s0 * 1e-14;

        let mut fac = Mat::try_zeros(nk, rank)?;
        let mut taken = 0usize;

        while taken < rank && taken < sv.len() && sv[taken].to_f64() > sv_tol {
            for row in 0..nk {
                fac[(row, taken)] = svd.u()[(row, taken)];
            }

            taken += 1;
        }

        for col in taken..rank {
            for row in 0..nk {
                fac[(row, col)] = rng.next_gaussian::<T>();
            }
        }

        let mut dummy_weights = vec![T::Real::ONE; rank];
        normalize_factor_columns(&mut fac, &mut dummy_weights);
        factors.push(fac);
    }

    Ok(factors)
}

fn gram_matrix<T: KernelScalar>(factor: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    let mut g = gemm_alloc(
        factor,
        ConjTrans::ConjTrans,
        factor,
        ConjTrans::NoTrans,
        T::ONE,
    )?;
    enforce_hermitian(&mut g);

    Ok(g)
}

fn enforce_hermitian<T: KernelScalar>(mat: &mut Mat<T>) {
    let n = mat.nrows();

    for i in 0..n {
        mat[(i, i)] = T::from_real(mat[(i, i)].real());

        for j in (i + 1)..n {
            let avg = (mat[(i, j)] + mat[(j, i)].conj()) * T::from_real(T::Real::from_f64(0.5));
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
}

fn hadamard_gram_except<T: KernelScalar>(
    grams: &[Mat<T>],
    skip_mode: usize,
    rank: usize,
) -> Result<Mat<T>, SolveError> {
    let mut out = Mat::try_ones(rank, rank)?;

    for (mode, g) in grams.iter().enumerate() {
        if mode == skip_mode {
            continue;
        }

        for col in 0..rank {
            for row in 0..rank {
                out[(row, col)] *= g[(row, col)];
            }
        }
    }

    enforce_hermitian(&mut out);

    Ok(out)
}

fn normalize_factor_columns<T: KernelScalar>(factor: &mut Mat<T>, weights: &mut [T::Real]) {
    let (rows, cols) = factor.shape();

    for col in 0..cols {
        let norm = reduction::norm2_iter(
            || (0..rows).map(|row| factor[(row, col)]),
            Accuracy::Extended,
        );

        weights[col] = norm;

        if norm > T::Real::ZERO {
            let inv = T::from_real(T::Real::ONE / norm);

            for row in 0..rows {
                factor[(row, col)] *= inv;
            }
        }
    }
}

fn estimate_relative_error<T: KernelScalar>(
    x_norm: f64,
    x_norm_sq: f64,
    a_unnorm: MatrixView<'_, T>,
    m: MatrixView<'_, T>,
    g_other: MatrixView<'_, T>,
) -> Result<f64, SolveError> {
    let (rows, rank) = a_unnorm.shape();
    let mut inner_re = 0.0_f64;

    for col in 0..rank {
        for row in 0..rows {
            inner_re += (a_unnorm[(row, col)].conj() * m[(row, col)])
                .real()
                .to_f64();
        }
    }

    let a_gram = gram_matrix(a_unnorm)?;
    let mut approx_norm_sq = 0.0_f64;

    for col in 0..rank {
        for row in 0..rank {
            approx_norm_sq += (a_gram[(row, col)] * g_other[(row, col)]).real().to_f64();
        }
    }

    let diff_sq = (x_norm_sq - 2.0 * inner_re + approx_norm_sq).max(0.0);

    Ok(Elementary::sqrt(diff_sq) / x_norm)
}

fn build_row_major_khatri_rao<T: KernelScalar>(
    factors: &[Mat<T>],
    total_rows: usize,
    rank: usize,
) -> Result<Mat<T>, SolveError> {
    let mut current = factors[0].clone();

    for fac in &factors[1..] {
        let prev_rows = current.nrows();
        let next_rows = fac.nrows();
        let out_rows = checked_product(&[prev_rows, next_rows])?;
        let mut next = Mat::try_zeros(out_rows, rank)?;

        for col in 0..rank {
            for p in 0..prev_rows {
                let c_val = current[(p, col)];
                let base = p * next_rows;

                for j in 0..next_rows {
                    next[(base + j, col)] = c_val * fac[(j, col)];
                }
            }
        }

        current = next;
    }

    debug_assert_eq!(current.nrows(), total_rows);

    Ok(current)
}

#[allow(clippy::type_complexity)]
fn try_extrapolate<T: KernelScalar>(
    tensor: &Tensor<T>,
    prev_weights: &[T::Real],
    prev_factors: &[Mat<T>],
    weights: &[T::Real],
    factors: &[Mat<T>],
    current_err: f64,
) -> Result<Option<(Vec<T::Real>, Vec<Mat<T>>, f64)>, SolveError> {
    let r = weights.len();

    for &step_f64 in &[16.0_f64, 6.0, 2.0, 0.8] {
        let step = T::Real::from_f64(step_f64);
        let step_t = T::from_real(step);

        let mut cand_weights = Vec::with_capacity(r);

        for i in 0..r {
            let w = weights[i] + step * (weights[i] - prev_weights[i]);
            cand_weights.push(w.max(T::Real::ZERO));
        }

        let mut cand_factors = Vec::with_capacity(factors.len());

        for (cur, prev) in factors.iter().zip(prev_factors) {
            let (rows, cols) = cur.shape();
            let mut mat = Mat::try_from_fn(rows, cols, |i, j| {
                cur[(i, j)] + step_t * (cur[(i, j)] - prev[(i, j)])
            })?;
            let mut norms = vec![T::Real::ONE; cols];
            normalize_factor_columns(&mut mat, &mut norms);

            for (cw, &n) in cand_weights.iter_mut().zip(&norms) {
                *cw *= n;
            }

            cand_factors.push(mat);
        }

        let probe = CpDecomp {
            weights: cand_weights,
            factors: cand_factors,
        };
        let recon = probe.reconstruct()?;
        let cand_err = tensor.relative_error(&recon)?.to_f64();

        if cand_err.is_finite() && cand_err < current_err {
            return Ok(Some((probe.weights, probe.factors, cand_err)));
        }
    }

    Ok(None)
}
