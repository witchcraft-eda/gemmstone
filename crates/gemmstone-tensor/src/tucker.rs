//! Tucker decompositions: classic HOSVD, Sequentially Truncated HOSVD (ST-HOSVD),
//! and Higher-Order Orthogonal Iteration (HOOI).
#![forbid(unsafe_code)]

use crate::tensor::Tensor;
use crate::util::{adjoint_mat, check_slice_finite, truncated_rank_tail_sq, validate_tol};
use alloc::vec::Vec;
use gemmstone_core::{Float, KernelScalar, MatrixView, SolveError};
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
