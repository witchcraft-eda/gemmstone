//! Tucker decompositions: classic HOSVD, Sequentially Truncated HOSVD (ST-HOSVD),
//! and Higher-Order Orthogonal Iteration (HOOI).
#![forbid(unsafe_code)]

use crate::contract::{fold_par, unfold_par};
use crate::tensor::Tensor;
use crate::util::{
    DEFAULT_SEED, SplitMix64, adjoint_mat, check_slice_finite, gemm_conj_into_exec,
    thin_lq_l_and_q, thin_qr_q_exec, truncated_rank_tail_sq, validate_tol,
};
use alloc::vec::Vec;
use gemmstone_core::{
    Accum, Conj, Elementary, Executor, Float, KernelScalar, MatrixView, SolveError,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_matrix::Mat;

/// Configuration options for [`TuckerDecomp::compute`], [`hosvd`], and [`st_hosvd`].
#[derive(Clone, Debug, PartialEq)]
pub struct TuckerOptions {
    /// Optional explicit multilinear ranks `(r_0, ..., r_{d-1})`.
    ///
    /// When specified without [`Self::tolerance`], each mode is truncated to exactly `ranks[k]`.
    /// When combined with [`Self::tolerance`], `ranks[k]` acts as an upper cap on mode `k`.
    pub ranks: Option<Vec<usize>>,
    /// Optional relative Frobenius error target `eps`.
    ///
    /// Distributed as `eps / sqrt(d)` per mode so `‖X - X_hat‖_F <= eps * ‖X‖_F` is guaranteed
    /// mathematically for both classic HOSVD and ST-HOSVD.
    pub tolerance: Option<f64>,
    /// Use Sequentially Truncated HOSVD (`true`, default) instead of classic HOSVD (`false`).
    pub sequential: bool,
    /// Number of Higher-Order Orthogonal Iteration (HOOI) refinement sweeps (`0` by default).
    pub hooi_iters: usize,
    /// Relative core-norm convergence tolerance used when `hooi_iters > 0` (default `1e-10`).
    pub hooi_rtol: f64,
}

impl Default for TuckerOptions {
    fn default() -> Self {
        Self {
            ranks: None,
            tolerance: None,
            sequential: true,
            hooi_iters: 0,
            hooi_rtol: 1e-10,
        }
    }
}

impl TuckerOptions {
    /// Set explicit multilinear ranks `(r_0, ..., r_{d-1})`.
    #[inline]
    pub fn with_ranks(mut self, ranks: Vec<usize>) -> Self {
        self.ranks = Some(ranks);
        self
    }

    /// Set the relative Frobenius error tolerance `eps`.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance);
        self
    }

    /// Select ST-HOSVD (`true`) or classic HOSVD (`false`).
    #[inline]
    pub const fn with_sequential(mut self, sequential: bool) -> Self {
        self.sequential = sequential;
        self
    }

    /// Set the number of HOOI alternating refinement iterations after HOSVD/ST-HOSVD.
    #[inline]
    pub const fn with_hooi_iters(mut self, hooi_iters: usize) -> Self {
        self.hooi_iters = hooi_iters;
        self
    }

    /// Set the relative core-norm stopping tolerance for HOOI refinement.
    #[inline]
    pub const fn with_hooi_rtol(mut self, hooi_rtol: f64) -> Self {
        self.hooi_rtol = hooi_rtol;
        self
    }

    fn validate(&self, shape: &[usize]) -> Result<(), SolveError> {
        if let Some(tol) = self.tolerance {
            validate_tol("tolerance", tol)?;
        }

        validate_tol("hooi_rtol", self.hooi_rtol)?;

        if let Some(ref ranks) = self.ranks {
            if ranks.len() != shape.len() {
                return Err(SolveError::DimensionMismatch {
                    expected: (shape.len(), 1),
                    actual: (ranks.len(), 1),
                });
            }

            for (&rk, &nk) in ranks.iter().zip(shape) {
                if rk > nk {
                    return Err(SolveError::InvalidOption {
                        name: "ranks",
                        requirement: "each rank must satisfy ranks[k] <= tensor.shape()[k]",
                    });
                }
            }
        }

        Ok(())
    }
}

/// Configuration options for [`randomized_st_hosvd`] / [`TuckerDecomp::randomized_st_hosvd`].
#[derive(Clone, Debug, PartialEq)]
pub struct RandomizedTuckerOptions {
    /// Optional explicit multilinear ranks `(r_0, ..., r_{d-1})`.
    pub ranks: Option<Vec<usize>>,
    /// Optional relative Frobenius error target `eps` (distributed as `eps / sqrt(d)` per mode).
    pub tolerance: Option<f64>,
    /// Sketch oversampling parameter `p` added to target rank per mode (`default = 8`).
    pub oversampling: usize,
    /// Number of randomized subspace power iterations `q` (`default = 1`, boosts spectral accuracy
    /// to machine precision even for gradual singular value decay).
    pub power_iters: usize,
    /// Initial sketch rank per mode when `tolerance` is set without `ranks` (`default = 16`,
    /// doubling automatically if a mode saturates).
    pub initial_sketch_rank: usize,
    /// Deterministic PRNG seed for reproducible sketches.
    pub seed: u64,
}

impl Default for RandomizedTuckerOptions {
    fn default() -> Self {
        Self {
            ranks: None,
            tolerance: None,
            oversampling: 8,
            power_iters: 1,
            initial_sketch_rank: 16,
            seed: DEFAULT_SEED,
        }
    }
}

impl RandomizedTuckerOptions {
    /// Set explicit multilinear ranks `(r_0, ..., r_{d-1})`.
    #[inline]
    pub fn with_ranks(mut self, ranks: Vec<usize>) -> Self {
        self.ranks = Some(ranks);
        self
    }

    /// Set the relative Frobenius error tolerance `eps`.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance);
        self
    }

    /// Set the oversampling parameter `p`.
    #[inline]
    pub const fn with_oversampling(mut self, oversampling: usize) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Set the number of subspace power iterations `q`.
    #[inline]
    pub const fn with_power_iters(mut self, power_iters: usize) -> Self {
        self.power_iters = power_iters;
        self
    }

    /// Set the initial adaptive sketch rank per mode when only `tolerance` is given.
    #[inline]
    pub const fn with_initial_sketch_rank(mut self, initial_sketch_rank: usize) -> Self {
        self.initial_sketch_rank = initial_sketch_rank;
        self
    }

    /// Set the deterministic PRNG seed.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    fn validate(&self, shape: &[usize]) -> Result<(), SolveError> {
        if let Some(tol) = self.tolerance {
            validate_tol("tolerance", tol)?;
        }

        if self.initial_sketch_rank == 0 {
            return Err(SolveError::InvalidOption {
                name: "initial_sketch_rank",
                requirement: "at least 1",
            });
        }

        if let Some(ref ranks) = self.ranks {
            if ranks.len() != shape.len() {
                return Err(SolveError::DimensionMismatch {
                    expected: (shape.len(), 1),
                    actual: (ranks.len(), 1),
                });
            }

            for (&rk, &nk) in ranks.iter().zip(shape) {
                if rk > nk {
                    return Err(SolveError::InvalidOption {
                        name: "ranks",
                        requirement: "each rank must satisfy ranks[k] <= tensor.shape()[k]",
                    });
                }
            }
        }

        Ok(())
    }
}

/// Tucker decomposition `X ≈ G ×_0 U^(0) ×_1 U^(1) ... ×_{d-1} U^(d-1)` with orthonormal
/// factor columns `U^(k)ᴴ U^(k) = I`.
#[derive(Clone, Debug, PartialEq)]
pub struct TuckerDecomp<T: KernelScalar> {
    core: Tensor<T>,
    factors: Vec<Mat<T>>,
}

impl<T: KernelScalar> TuckerDecomp<T> {
    /// Compute a Tucker decomposition of `tensor` according to `options` (ST-HOSVD or classic
    /// HOSVD, optionally refined via HOOI when `options.hooi_iters > 0`).
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] or [`SolveError::DimensionMismatch`] if `options`
    /// are invalid for `tensor.shape()`, [`SolveError::NonFinite`] if `tensor` contains non-finite
    /// entries, or any SVD/allocation error.
    pub fn compute(tensor: &Tensor<T>, options: TuckerOptions) -> Result<Self, SolveError> {
        options.validate(tensor.shape())?;
        check_slice_finite(tensor.as_slice())?;

        let d = tensor.order();

        if d == 0 {
            return Ok(Self {
                core: tensor.clone(),
                factors: Vec::new(),
            });
        }

        let initial = if options.sequential {
            compute_st_hosvd(tensor, options.ranks.as_deref(), options.tolerance)?
        } else {
            compute_classic_hosvd(tensor, options.ranks.as_deref(), options.tolerance)?
        };

        if options.hooi_iters == 0 {
            return Ok(initial);
        }

        refine_hooi(tensor, initial, options.hooi_iters, options.hooi_rtol)
    }

    /// Compute a fast randomized Sequentially Truncated HOSVD (`randomized_st_hosvd`) using
    /// parallel mode unfoldings, randomized range finding with optional subspace power iterations,
    /// and BLAS-3 GEMM projections via `exec`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `options` are invalid, `tensor` contains non-finite entries,
    /// cancellation occurs, or any GEMM/QR/SVD/allocation fails.
    pub fn randomized_st_hosvd(
        tensor: &Tensor<T>,
        options: RandomizedTuckerOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        randomized_st_hosvd(tensor, options, exec)
    }

    /// Borrow the Tucker core tensor `G` of shape `(r_0, ..., r_{d-1})`.
    #[inline]
    pub fn core(&self) -> &Tensor<T> {
        &self.core
    }

    /// Borrow the orthonormal mode factor matrices `[U^(0), ..., U^(d-1)]`.
    #[inline]
    pub fn factors(&self) -> &[Mat<T>] {
        &self.factors
    }

    /// Multilinear Tucker ranks `(r_0, ..., r_{d-1})`.
    #[inline]
    pub fn ranks(&self) -> &[usize] {
        self.core.shape()
    }

    /// Ambient tensor shape `(n_0, ..., n_{d-1})`.
    pub fn shape(&self) -> Vec<usize> {
        self.factors.iter().map(Mat::nrows).collect()
    }

    /// Reconstruct the dense approximation `G ×_0 U^(0) ... ×_{d-1} U^(d-1)`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if any mode product or allocation fails.
    pub fn reconstruct(&self) -> Result<Tensor<T>, SolveError> {
        let views: Vec<MatrixView<'_, T>> = self.factors.iter().map(Mat::view).collect();

        self.core.multi_mode_product(&views)
    }

    /// Total number of scalar entries stored in the core tensor and all factor matrices.
    pub fn storage_entries(&self) -> usize {
        let factor_entries: usize = self
            .factors
            .iter()
            .map(|f| f.nrows().saturating_mul(f.ncols()))
            .sum();

        self.core.len().saturating_add(factor_entries)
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

/// Compute a classic Higher-Order SVD (HOSVD) of `tensor` (forces `options.sequential = false`).
///
/// # Errors
/// Returns [`SolveError`] under the same conditions as [`TuckerDecomp::compute`].
pub fn hosvd<T: KernelScalar>(
    tensor: &Tensor<T>,
    options: TuckerOptions,
) -> Result<TuckerDecomp<T>, SolveError> {
    TuckerDecomp::compute(tensor, options.with_sequential(false))
}

/// Compute a Sequentially Truncated HOSVD (ST-HOSVD) of `tensor` (forces
/// `options.sequential = true`).
///
/// # Errors
/// Returns [`SolveError`] under the same conditions as [`TuckerDecomp::compute`].
pub fn st_hosvd<T: KernelScalar>(
    tensor: &Tensor<T>,
    options: TuckerOptions,
) -> Result<TuckerDecomp<T>, SolveError> {
    TuckerDecomp::compute(tensor, options.with_sequential(true))
}

/// Compute a best multilinear rank-`ranks` Tucker approximation via Higher-Order Orthogonal
/// Iteration (HOOI), initialized from ST-HOSVD.
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `ranks.len() != tensor.order()`,
/// [`SolveError::InvalidOption`] if any `ranks[k] > tensor.shape()[k]` or `rtol` is invalid,
/// [`SolveError::NonFinite`] if `tensor` contains non-finite values, or any SVD/allocation error.
pub fn hooi<T: KernelScalar>(
    tensor: &Tensor<T>,
    ranks: &[usize],
    max_iters: usize,
    rtol: f64,
) -> Result<TuckerDecomp<T>, SolveError> {
    let options = TuckerOptions::default()
        .with_ranks(ranks.to_vec())
        .with_sequential(true)
        .with_hooi_iters(max_iters)
        .with_hooi_rtol(rtol);

    TuckerDecomp::compute(tensor, options)
}

fn select_mode_rank<R: Float>(
    singular_values: &[R],
    explicit_rank: Option<usize>,
    mode_delta_sq: Option<f64>,
) -> usize {
    match (explicit_rank, mode_delta_sq) {
        (Some(rk), None) => rk,
        (None, Some(delta_sq)) => {
            truncated_rank_tail_sq(singular_values, delta_sq, singular_values.len())
        }
        (Some(rk), Some(delta_sq)) => truncated_rank_tail_sq(singular_values, delta_sq, rk),
        (None, None) => singular_values.len(),
    }
}

fn compute_classic_hosvd<T: KernelScalar>(
    tensor: &Tensor<T>,
    ranks: Option<&[usize]>,
    tolerance: Option<f64>,
) -> Result<TuckerDecomp<T>, SolveError> {
    let d = tensor.order();
    let x_norm = tensor.frobenius_norm().to_f64();
    let mode_delta_sq = tolerance.map(|tol| (tol * tol) * (x_norm * x_norm) / (d as f64));

    let mut factors = Vec::with_capacity(d);
    let mut adjoints = Vec::with_capacity(d);

    for mode in 0..d {
        let unfolded = tensor.unfold(mode)?;
        let (rows, cols) = unfolded.shape();
        let explicit_rk = ranks.map(|r| r[mode]);
        let need_full = explicit_rk.is_some_and(|rk| rk > cols);
        let job = if need_full {
            SvdJob::Full
        } else {
            SvdJob::Thin
        };

        let svd = Svd::new(unfolded.view(), job)?;
        let rk = select_mode_rank(svd.singular_values(), explicit_rk, mode_delta_sq);
        let u_trunc = Mat::try_from_view(svd.u().slice(0..rows, 0..rk)?)?;
        let u_adj = adjoint_mat(u_trunc.view())?;

        factors.push(u_trunc);
        adjoints.push(u_adj);
    }

    let adj_views: Vec<MatrixView<'_, T>> = adjoints.iter().map(Mat::view).collect();
    let core = tensor.multi_mode_product(&adj_views)?;

    Ok(TuckerDecomp { core, factors })
}

fn compute_st_hosvd<T: KernelScalar>(
    tensor: &Tensor<T>,
    ranks: Option<&[usize]>,
    tolerance: Option<f64>,
) -> Result<TuckerDecomp<T>, SolveError> {
    let d = tensor.order();
    let x_norm = tensor.frobenius_norm().to_f64();
    let mode_delta_sq = tolerance.map(|tol| (tol * tol) * (x_norm * x_norm) / (d as f64));

    let mut core = tensor.clone();
    let mut factors = Vec::with_capacity(d);

    for mode in 0..d {
        let unfolded = core.unfold(mode)?;
        let (rows, cols) = unfolded.shape();
        let explicit_rk = ranks.map(|r| r[mode]);
        let need_full = explicit_rk.is_some_and(|rk| rk > cols);
        let job = if need_full {
            SvdJob::Full
        } else {
            SvdJob::Thin
        };

        let svd = Svd::new(unfolded.view(), job)?;
        let rk = select_mode_rank(svd.singular_values(), explicit_rk, mode_delta_sq);
        let u_trunc = Mat::try_from_view(svd.u().slice(0..rows, 0..rk)?)?;

        let mut next_shape = core.shape().to_vec();
        next_shape[mode] = rk;

        core = fold_scaled_vh(&svd, rk, mode, &next_shape)?;
        factors.push(u_trunc);
    }

    Ok(TuckerDecomp { core, factors })
}

fn fold_scaled_vh<T: KernelScalar>(
    svd: &Svd<T>,
    rk: usize,
    mode: usize,
    next_shape: &[usize],
) -> Result<Tensor<T>, SolveError> {
    let cols = svd.ncols();
    let sv = svd.singular_values();
    let vh = svd.vh();
    let eff = rk.min(sv.len());

    let mut scaled_vh = Mat::try_zeros(rk, cols)?;

    for row in 0..eff {
        let sigma = T::from_real(sv[row]);

        for col in 0..cols {
            scaled_vh[(row, col)] = sigma * vh[(row, col)];
        }
    }

    Tensor::fold(scaled_vh.view(), mode, next_shape)
}

fn refine_hooi<T: KernelScalar>(
    tensor: &Tensor<T>,
    initial: TuckerDecomp<T>,
    max_iters: usize,
    rtol: f64,
) -> Result<TuckerDecomp<T>, SolveError> {
    let d = tensor.order();

    if d <= 1 || max_iters == 0 || tensor.is_empty() {
        return Ok(initial);
    }

    let x_norm = tensor.frobenius_norm().to_f64();

    if x_norm == 0.0 {
        return Ok(initial);
    }

    let ranks: Vec<usize> = initial.ranks().to_vec();

    if ranks.contains(&0) {
        return Ok(initial);
    }

    let mut factors = initial.factors;
    let mut core = initial.core;
    let mut adjoints = Vec::with_capacity(d);

    for fac in &factors {
        adjoints.push(adjoint_mat(fac.view())?);
    }

    let mut prev_core_norm = core.frobenius_norm().to_f64();

    for _ in 0..max_iters {
        for mode in 0..d {
            let projected = project_except_mode(tensor, mode, &adjoints)?;
            let unfolded = projected.unfold(mode)?;
            let (rows, cols) = unfolded.shape();
            let rk = ranks[mode];
            let job = if rk > cols {
                SvdJob::Full
            } else {
                SvdJob::Thin
            };

            let svd = Svd::new(unfolded.view(), job)?;
            let u_new = Mat::try_from_view(svd.u().slice(0..rows, 0..rk)?)?;
            adjoints[mode] = adjoint_mat(u_new.view())?;
            factors[mode] = u_new;

            if mode + 1 == d {
                core = fold_scaled_vh(&svd, rk, mode, &ranks)?;
            }
        }

        let core_norm = core.frobenius_norm().to_f64();

        if (core_norm - prev_core_norm).abs() <= rtol * x_norm {
            break;
        }

        prev_core_norm = core_norm;
    }

    Ok(TuckerDecomp { core, factors })
}

fn project_except_mode<T: KernelScalar>(
    tensor: &Tensor<T>,
    skip_mode: usize,
    adjoints: &[Mat<T>],
) -> Result<Tensor<T>, SolveError> {
    let d = tensor.order();
    let mut modes: Vec<usize> = (0..d).filter(|&k| k != skip_mode).collect();

    modes.sort_by(|&a, &b| {
        let lhs = (adjoints[a].nrows() as u128) * (tensor.shape()[b].max(1) as u128);
        let rhs = (adjoints[b].nrows() as u128) * (tensor.shape()[a].max(1) as u128);

        lhs.cmp(&rhs).then_with(|| a.cmp(&b))
    });

    let mut current = tensor.mode_product(modes[0], adjoints[modes[0]].view())?;

    for &m in &modes[1..] {
        current = current.mode_product(m, adjoints[m].view())?;
    }

    Ok(current)
}

/// Compute a fast Randomized Sequentially Truncated HOSVD (`randomized_st_hosvd`) of `tensor`
/// over parallel [`Executor`].
///
/// Replaces the full per-mode SVD of [`st_hosvd`] with a randomized range finder (`Y = X_(k) Ω`,
/// optional subspace power iterations, thin QR `Q`, projected matrix `B = Q^H X_(k)`, and compact
/// LQ + small SVD), parallelized via `exec`.
///
/// # Errors
/// Returns [`SolveError`] if `options` are invalid, `tensor` has non-finite values, cancellation
/// occurs, or any GEMM/QR/LQ/SVD/allocation fails.
pub fn randomized_st_hosvd<T: KernelScalar>(
    tensor: &Tensor<T>,
    options: RandomizedTuckerOptions,
    exec: Executor<'_>,
) -> Result<TuckerDecomp<T>, SolveError> {
    exec.check_cancelled()?;
    options.validate(tensor.shape())?;
    check_slice_finite(tensor.as_slice())?;

    let d = tensor.order();

    if d == 0 {
        return Ok(TuckerDecomp {
            core: tensor.clone(),
            factors: Vec::new(),
        });
    }

    let x_norm = tensor.frobenius_norm().to_f64();
    let mode_delta_sq = options
        .tolerance
        .map(|tol| (tol * tol) * (x_norm * x_norm) / (d as f64));
    let adaptive_tol = options.tolerance.is_some() && options.ranks.is_none();

    let mut rng = SplitMix64::new(options.seed);
    let mut core = tensor.clone();
    let mut factors = Vec::with_capacity(d);

    for mode in 0..d {
        exec.check_cancelled()?;
        let unfolded = unfold_par(&core, mode, exec)?;
        let (rows, cols) = unfolded.shape();
        let explicit_rk = options.ranks.as_ref().map(|r| r[mode]);
        let max_possible = rows.min(cols);

        if rows == 0 || cols == 0 {
            let rk = explicit_rk.unwrap_or(0);
            let mut next_shape = core.shape().to_vec();
            next_shape[mode] = rk;
            core = Tensor::try_zeros(&next_shape)?;
            factors.push(Mat::try_zeros(rows, rk)?);
            continue;
        }

        // Choose sketch width `ell`, adapting if tolerance-driven mode saturates.
        let mut ell = match explicit_rk {
            Some(rk) => rk.saturating_add(options.oversampling).min(max_possible),
            None => {
                if adaptive_tol {
                    options
                        .initial_sketch_rank
                        .saturating_add(options.oversampling)
                        .min(max_possible)
                } else {
                    max_possible
                }
            }
        };

        let (u_trunc, next_unfolded, rk) = loop {
            exec.check_cancelled()?;

            // Fall back to direct thin SVD when the sketch would cover >= 3/4 of the matrix.
            if ell * 4 >= max_possible * 3 || explicit_rk.is_some_and(|rk| rk > cols) {
                let job = if explicit_rk.is_some_and(|rk| rk > cols) {
                    SvdJob::Full
                } else {
                    SvdJob::Thin
                };
                let svd = Svd::new(unfolded.view(), job)?;
                let rk = select_mode_rank(svd.singular_values(), explicit_rk, mode_delta_sq);
                let u_mat = Mat::try_from_view(svd.u().slice(0..rows, 0..rk)?)?;
                let eff = rk.min(svd.singular_values().len());
                let mut next_unf = Mat::try_zeros(rk, cols)?;

                for r in 0..eff {
                    let s = T::from_real(svd.singular_values()[r]);

                    for c in 0..cols {
                        next_unf[(r, c)] = s * svd.vh()[(r, c)];
                    }
                }

                break (u_mat, next_unf, rk);
            }

            // Randomized range finder: `Y = X_(mode) * Omega` (`rows × ell`).
            let inv_scale = T::Real::from_f64(1.0 / Elementary::sqrt(cols as f64));
            let mut omega = Mat::try_zeros(cols, ell)?;

            for col in 0..ell {
                for row in 0..cols {
                    omega[(row, col)] = rng.next_gaussian::<T>().scale(inv_scale);
                }
            }

            let mut y_mat = Mat::try_zeros(rows, ell)?;
            gemm_conj_into_exec(
                unfolded.view(),
                Conj::No,
                omega.view(),
                Conj::No,
                y_mat.view_mut(),
                Accum::Replace,
                T::ONE,
                exec,
            )?;

            let mut q = thin_qr_q_exec(y_mat.view(), exec)?;

            // Subspace power iterations with QR stabilization at every half-step.
            for _ in 0..options.power_iters {
                let q_cols = q.ncols();
                let mut z_mat = Mat::try_zeros(cols, q_cols)?;
                gemm_conj_into_exec(
                    unfolded.view().transpose(),
                    Conj::Yes,
                    q.view(),
                    Conj::No,
                    z_mat.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                )?;
                let q_z = thin_qr_q_exec(z_mat.view(), exec)?;

                let mut y_next = Mat::try_zeros(rows, q_z.ncols())?;
                gemm_conj_into_exec(
                    unfolded.view(),
                    Conj::No,
                    q_z.view(),
                    Conj::No,
                    y_next.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                )?;
                q = thin_qr_q_exec(y_next.view(), exec)?;
            }

            let q_dim = q.ncols();

            // Project `B = Q^H * X_(mode)` (`q_dim × cols`) via parallel BLAS-3 GEMM.
            let mut b_mat = Mat::try_zeros(q_dim, cols)?;
            gemm_conj_into_exec(
                q.view().transpose(),
                Conj::Yes,
                unfolded.view(),
                Conj::No,
                b_mat.view_mut(),
                Accum::Replace,
                T::ONE,
                exec,
            )?;

            // Extract exact singular values of `B` without squaring via thin LQ + tiny `q × q` SVD.
            let (u_b, sv_vec) = if cols > q_dim {
                let (l_mat, _q_row) = thin_lq_l_and_q(b_mat.view())?;
                let svd_l = Svd::new(l_mat.view(), SvdJob::Thin)?;
                let u_copy = Mat::try_from_view(svd_l.u())?;
                let sv_copy = svd_l.singular_values().to_vec();
                (u_copy, sv_copy)
            } else {
                let svd_b = Svd::new(b_mat.view(), SvdJob::Thin)?;
                let u_copy = Mat::try_from_view(svd_b.u())?;
                let sv_copy = svd_b.singular_values().to_vec();
                (u_copy, sv_copy)
            };

            // Compute exact uncaptured residual energy `||X_(mode)||_F^2 - ||B||_F^2` so the
            // adaptive tolerance check accounts for energy outside `span(Q)`!
            let b_sq: f64 = sv_vec
                .iter()
                .map(|s| {
                    let v = s.to_f64();
                    v * v
                })
                .sum();
            let core_norm = core.frobenius_norm().to_f64();
            let outside_sq = (core_norm * core_norm - b_sq).max(0.0);

            if adaptive_tol
                && let Some(delta_sq) = mode_delta_sq
                && (outside_sq > delta_sq * 0.5
                    || sv_vec
                        .last()
                        .is_some_and(|s| s.to_f64() * s.to_f64() > delta_sq * 0.25))
                && ell < max_possible
            {
                ell = (ell * 2).min(max_possible);
                continue;
            }

            let adj_delta_sq = mode_delta_sq.map(|dsq| (dsq - outside_sq).max(0.0));
            let rk = select_mode_rank(&sv_vec, explicit_rk, adj_delta_sq);

            if adaptive_tol && rk.saturating_add(1) >= ell && ell < max_possible {
                ell = (ell * 2).min(max_possible);
                continue;
            }

            let u_b_trunc = u_b.view().slice(0..q_dim, 0..rk)?;

            // Factor `U_mode = Q * U_b[:, 0..rk]` (`rows × rk`).
            let mut u_mode = Mat::try_zeros(rows, rk)?;
            gemm_conj_into_exec(
                q.view(),
                Conj::No,
                u_b_trunc,
                Conj::No,
                u_mode.view_mut(),
                Accum::Replace,
                T::ONE,
                exec,
            )?;

            // Projected core unfolding `next_unf = U_b[:, 0..rk]^H * B` (`rk × cols`).
            let mut next_unf = Mat::try_zeros(rk, cols)?;
            gemm_conj_into_exec(
                u_b_trunc.transpose(),
                Conj::Yes,
                b_mat.view(),
                Conj::No,
                next_unf.view_mut(),
                Accum::Replace,
                T::ONE,
                exec,
            )?;

            break (u_mode, next_unf, rk);
        };

        let mut next_shape = core.shape().to_vec();
        next_shape[mode] = rk;
        core = fold_par(next_unfolded.view(), mode, &next_shape, exec)?;
        factors.push(u_trunc);
    }

    Ok(TuckerDecomp { core, factors })
}
