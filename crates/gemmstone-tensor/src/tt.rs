//! Oseledets Tensor-Train (`TT`) decomposition (`TT-SVD`), contraction, inner product,
//! addition, and rounding (`TT-rounding`).
#![forbid(unsafe_code)]

use crate::tensor::Tensor;
use crate::util::{
    check_slice_finite, checked_product, gemm_conj_into, gemm_row_major_vec, thin_lq_l_and_q,
    thin_qr_r, truncated_rank_tail_sq, validate_tol, zeroed_vec,
};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Float, KernelScalar, MatrixView, SolveError, Zero,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_matrix::Mat;

/// Configuration options for [`tt_svd`] and [`TensorTrain::round`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TtOptions {
    /// Optional per-bond cap on internal TT ranks `[r_1, ..., r_{d-1}]` (length `d - 1`).
    pub max_ranks: Option<Vec<usize>>,
    /// Optional uniform cap applied to every internal TT rank `r_1, ..., r_{d-1}`.
    pub max_rank: Option<usize>,
    /// Optional relative Frobenius error target `eps`.
    ///
    /// Distributed as `delta = (eps / sqrt(d - 1)) * ‖X‖_F` across the `d - 1` sequential SVDs
    /// so `‖X - X_TT‖_F <= eps * ‖X‖_F` is mathematically guaranteed.
    pub tolerance: Option<f64>,
}

impl TtOptions {
    /// Set explicit per-bond internal TT rank caps `[r_1, ..., r_{d-1}]`.
    #[inline]
    pub fn with_max_ranks(mut self, max_ranks: Vec<usize>) -> Self {
        self.max_ranks = Some(max_ranks);
        self
    }

    /// Set a uniform upper bound on all internal TT ranks.
    #[inline]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    /// Set the relative Frobenius error tolerance `eps`.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = Some(tolerance);
        self
    }

    fn validate(&self, order: usize) -> Result<(), SolveError> {
        if let Some(tol) = self.tolerance {
            validate_tol("tolerance", tol)?;
        }

        if let Some(ref max_ranks) = self.max_ranks {
            let expected = order.saturating_sub(1);

            if max_ranks.len() != expected {
                return Err(SolveError::DimensionMismatch {
                    expected: (expected, 1),
                    actual: (max_ranks.len(), 1),
                });
            }
        }

        Ok(())
    }

    fn bond_cap(&self, bond: usize, available: usize) -> usize {
        let mut cap = available;

        if let Some(uniform) = self.max_rank {
            cap = cap.min(uniform);
        }

        if let Some(ref per_bond) = self.max_ranks {
            cap = cap.min(per_bond[bond]);
        }

        cap
    }
}

/// Tensor-Train (`TT`) representation storing `d` three-way cores `G_k` of shape
/// `[r_k, n_k, r_{k+1}]` with boundary ranks `r_0 = r_d = 1`.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorTrain<T: KernelScalar> {
    cores: Vec<Tensor<T>>,
}

impl<T: KernelScalar> TensorTrain<T> {
    /// Construct a [`TensorTrain`] from explicit 3-way cores `[G_0, ..., G_{d-1}]`, validating
    /// rank consistency (`r_0 = r_d = 1` and `G_k.shape()[2] == G_{k+1}.shape()[0]`).
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `cores` is empty or any core does not have order
    /// `3` or boundary ranks `r_0 = r_d = 1`, [`SolveError::DimensionMismatch`] if adjacent core
    /// bond dimensions disagree, or [`SolveError::NonFinite`] if any core contains non-finite
    /// entries.
    pub fn from_cores(cores: Vec<Tensor<T>>) -> Result<Self, SolveError> {
        if cores.is_empty() {
            return Err(SolveError::InvalidOption {
                name: "cores",
                requirement: "at least one TT core is required",
            });
        }

        for (k, core) in cores.iter().enumerate() {
            if core.order() != 3 {
                return Err(SolveError::InvalidOption {
                    name: "cores",
                    requirement: "every TT core must be a 3-way tensor [r_k, n_k, r_{k+1}]",
                });
            }

            check_slice_finite(core.as_slice())?;

            if k == 0 && core.shape()[0] != 1 {
                return Err(SolveError::InvalidOption {
                    name: "cores",
                    requirement: "first TT core must have left rank r_0 = 1",
                });
            }

            if k + 1 == cores.len() && core.shape()[2] != 1 {
                return Err(SolveError::InvalidOption {
                    name: "cores",
                    requirement: "last TT core must have right rank r_d = 1",
                });
            }

            if k > 0 && cores[k - 1].shape()[2] != core.shape()[0] {
                return Err(SolveError::DimensionMismatch {
                    expected: (cores[k - 1].shape()[2], 1),
                    actual: (core.shape()[0], 1),
                });
            }
        }

        Ok(Self { cores })
    }

    /// Compress a dense `d`-way tensor into Tensor-Train format via Oseledets Algorithm 1
    /// (`TT-SVD`).
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `tensor.order() == 0` or `options` is invalid,
    /// [`SolveError::DimensionMismatch`] if `options.max_ranks` has wrong length,
    /// [`SolveError::NonFinite`] if `tensor` contains non-finite values, or any SVD/allocation
    /// error.
    pub fn tt_svd(tensor: &Tensor<T>, options: TtOptions) -> Result<Self, SolveError> {
        tt_svd(tensor, options)
    }

    /// Borrow the slice of 3-way TT cores `[G_0, ..., G_{d-1}]`.
    #[inline]
    pub fn cores(&self) -> &[Tensor<T>] {
        &self.cores
    }

    /// Tensor order `d` (number of modes / cores).
    #[inline]
    pub fn order(&self) -> usize {
        self.cores.len()
    }

    /// Ambient tensor shape `[n_0, n_1, ..., n_{d-1}]`.
    pub fn shape(&self) -> Vec<usize> {
        self.cores.iter().map(|c| c.shape()[1]).collect()
    }

    /// Full TT rank vector `[r_0, r_1, ..., r_{d-1}, r_d]` (length `d + 1`, with `r_0 = r_d = 1`).
    pub fn ranks(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.cores.len() + 1);
        out.push(self.cores[0].shape()[0]);

        for core in &self.cores {
            out.push(core.shape()[2]);
        }

        out
    }

    /// Internal TT bond ranks `[r_1, ..., r_{d-1}]` (length `d - 1`).
    pub fn internal_ranks(&self) -> Vec<usize> {
        let d = self.cores.len();

        if d <= 1 {
            return Vec::new();
        }

        self.cores[..d - 1].iter().map(|c| c.shape()[2]).collect()
    }

    /// Total number of scalar entries stored across all TT cores.
    pub fn storage_entries(&self) -> usize {
        self.cores.iter().map(Tensor::len).sum()
    }

    /// Storage ratio `storage_entries() / dense_entries` (`0.0` for empty tensors).
    pub fn compression_ratio(&self) -> f64 {
        let dense_total = self
            .cores
            .iter()
            .fold(1usize, |acc, c| acc.saturating_mul(c.shape()[1]));

        if dense_total == 0 {
            return 0.0;
        }

        (self.storage_entries() as f64) / (dense_total as f64)
    }

    /// Evaluate a single tensor entry `X[index]` in `O(d r^2)` operations without materializing
    /// the dense tensor.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `index.len() != self.order()`, or
    /// [`SolveError::InvalidOption`] if any coordinate exceeds its mode dimension.
    pub fn eval(&self, index: &[usize]) -> Result<T, SolveError> {
        let d = self.order();

        if index.len() != d {
            return Err(SolveError::DimensionMismatch {
                expected: (d, 1),
                actual: (index.len(), 1),
            });
        }

        for (k, (&coord, core)) in index.iter().zip(&self.cores).enumerate() {
            if coord >= core.shape()[1] {
                let _ = k;

                return Err(SolveError::InvalidOption {
                    name: "index",
                    requirement: "each coordinate must satisfy index[k] < shape[k]",
                });
            }
        }

        let mut cur = vec![T::ONE];

        for (&coord, core) in index.iter().zip(&self.cores) {
            let r_left = core.shape()[0];
            let n_k = core.shape()[1];
            let r_right = core.shape()[2];
            let slice = core.as_slice();
            let mut next = vec![T::ZERO; r_right];

            for (a, &va) in cur.iter().enumerate().take(r_left) {
                let row_base = (a * n_k + coord) * r_right;

                for b in 0..r_right {
                    next[b] = Arithmetic::mul_add(va, slice[row_base + b], next[b]);
                }
            }

            cur = next;
        }

        Ok(cur[0])
    }

    /// Compute the exact Hermitian inner product `<self, other> = sum_i conj(self[i]) * other[i]`
    /// in `O(d n r^3)` operations without materializing either tensor.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `self.shape() != other.shape()`, or any
    /// allocation/GEMM error.
    pub fn dot(&self, other: &Self) -> Result<T, SolveError> {
        let d = self.order();

        if d != other.order() || self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: (d, self.storage_entries()),
                actual: (other.order(), other.storage_entries()),
            });
        }

        let mut env = Mat::try_ones(1, 1)?;

        for k in 0..d {
            let a_core = &self.cores[k];
            let b_core = &other.cores[k];

            let ra_l = a_core.shape()[0];
            let nk = a_core.shape()[1];
            let ra_r = a_core.shape()[2];

            let rb_l = b_core.shape()[0];
            let rb_r = b_core.shape()[2];

            if ra_l == 0 || rb_l == 0 || nk == 0 || ra_r == 0 || rb_r == 0 {
                env = Mat::try_zeros(ra_r, rb_r)?;
                continue;
            }

            // Step 1: contract `rb_l` between `env` (`ra_l × rb_l`) and `B_k` (`rb_l × (nk * rb_r)`),
            // storing `W` in contiguous row-major order `(ra_l * nk) × rb_r`.
            let b_mat = MatrixView::from_row_major(b_core.as_slice(), rb_l, nk * rb_r)?;
            let (w_data, _, _) =
                gemm_row_major_vec(env.view(), ConjTrans::NoTrans, b_mat, ConjTrans::NoTrans)?;

            // Step 2: contract `(ra_l * nk)` between `A_k^H` (`ra_r × (ra_l * nk)`) and `W`
            // (`(ra_l * nk) × rb_r`).
            let a_mat = MatrixView::from_row_major(a_core.as_slice(), ra_l * nk, ra_r)?;
            let w_mat = MatrixView::from_row_major(&w_data, ra_l * nk, rb_r)?;
            let mut next_env = Mat::try_zeros(ra_r, rb_r)?;

            gemm_conj_into(
                a_mat.transpose(),
                Conj::Yes,
                w_mat,
                Conj::No,
                next_env.view_mut(),
                Accum::Replace,
                T::ONE,
            )?;

            env = next_env;
        }

        Ok(env[(0, 0)])
    }

    /// Compute the exact Frobenius norm `‖self‖_F` in `O(d n r^3)` operations via left-to-right
    /// QR orthogonalization (avoiding inner-product squaring cancellation).
    ///
    /// # Errors
    /// Returns [`SolveError`] if any intermediate QR, GEMM, or allocation fails.
    pub fn frobenius_norm(&self) -> Result<T::Real, SolveError> {
        let d = self.order();

        if d == 1 {
            return Ok(self.cores[0].frobenius_norm());
        }

        let mut r_mat = Mat::try_ones(1, 1)?;

        for core in &self.cores[..(d - 1)] {
            let r_left = core.shape()[0];
            let nk = core.shape()[1];
            let r_right = core.shape()[2];
            let q_prev = r_mat.nrows();

            if q_prev == 0 || r_left == 0 || nk == 0 || r_right == 0 {
                return Ok(T::Real::ZERO);
            }

            let c_mat = MatrixView::from_row_major(core.as_slice(), r_left, nk * r_right)?;
            let (prod_data, _, _) =
                gemm_row_major_vec(r_mat.view(), ConjTrans::NoTrans, c_mat, ConjTrans::NoTrans)?;
            let prod_view = MatrixView::from_row_major(&prod_data, q_prev * nk, r_right)?;

            r_mat = thin_qr_r(prod_view)?;
        }

        let last = &self.cores[d - 1];
        let r_left = last.shape()[0];
        let n_last = last.shape()[1];
        let q_prev = r_mat.nrows();

        if q_prev == 0 || r_left == 0 || n_last == 0 {
            return Ok(T::Real::ZERO);
        }

        let last_mat = MatrixView::from_row_major(last.as_slice(), r_left, n_last)?;
        let (final_data, _, _) = gemm_row_major_vec(
            r_mat.view(),
            ConjTrans::NoTrans,
            last_mat,
            ConjTrans::NoTrans,
        )?;
        let final_tensor = Tensor::from_vec([q_prev, n_last], final_data)?;

        Ok(final_tensor.frobenius_norm())
    }

    /// Return a scaled copy `alpha * self` in `O(n_0 r_1)` operations.
    pub fn scale(&self, alpha: T) -> Self {
        let mut cores = self.cores.clone();

        if let Some(first) = cores.first_mut() {
            for val in first.as_mut_slice() {
                *val *= alpha;
            }
        }

        Self { cores }
    }

    /// Compute the exact Tensor-Train sum `self + other` via block-diagonal core concatenation.
    ///
    /// Internal ranks sum (`r_k(A + B) = r_k(A) + r_k(B)`); follow with [`Self::round`] to
    /// recompress back to minimal ranks.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `self.shape() != other.shape()`, or
    /// [`SolveError::Shape`] if allocating the concatenated cores fails.
    pub fn add(&self, other: &Self) -> Result<Self, SolveError> {
        let d = self.order();

        if d != other.order() || self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: (d, self.storage_entries()),
                actual: (other.order(), other.storage_entries()),
            });
        }

        if d == 1 {
            let n0 = self.cores[0].shape()[1];
            let a = self.cores[0].as_slice();
            let b = other.cores[0].as_slice();
            let mut data = zeroed_vec::<T>(n0)?;

            for i in 0..n0 {
                data[i] = a[i] + b[i];
            }

            return Ok(Self {
                cores: vec![Tensor::from_vec([1, n0, 1], data)?],
            });
        }

        let mut cores = Vec::with_capacity(d);

        for k in 0..d {
            let a = &self.cores[k];
            let b = &other.cores[k];

            let ra_l = a.shape()[0];
            let nk = a.shape()[1];
            let ra_r = a.shape()[2];

            let rb_l = b.shape()[0];
            let rb_r = b.shape()[2];

            let r_left = if k == 0 { 1 } else { ra_l + rb_l };
            let r_right = if k + 1 == d { 1 } else { ra_r + rb_r };

            let mut out = Tensor::try_zeros(&[r_left, nk, r_right])?;
            let a_slice = a.as_slice();
            let b_slice = b.as_slice();
            let out_slice = out.as_mut_slice();

            for i in 0..nk {
                // Copy block A into top-left `[0..ra_l, i, 0..ra_r]`.
                for al in 0..ra_l {
                    let src_base = (al * nk + i) * ra_r;
                    let dst_base = (al * nk + i) * r_right;

                    out_slice[dst_base..(dst_base + ra_r)]
                        .copy_from_slice(&a_slice[src_base..(src_base + ra_r)]);
                }

                // Copy block B into `[row_off..row_off+rb_l, i, col_off..col_off+rb_r]`.
                let row_off = if k == 0 { 0 } else { ra_l };
                let col_off = if k + 1 == d { 0 } else { ra_r };

                for bl in 0..rb_l {
                    let src_base = (bl * nk + i) * rb_r;
                    let dst_base = ((row_off + bl) * nk + i) * r_right + col_off;

                    out_slice[dst_base..(dst_base + rb_r)]
                        .copy_from_slice(&b_slice[src_base..(src_base + rb_r)]);
                }
            }

            cores.push(out);
        }

        Ok(Self { cores })
    }

    /// Recompress this Tensor-Train using Oseledets Algorithm 2 (`TT-rounding`): right-to-left
    /// LQ orthogonalization followed by left-to-right truncated SVD compression.
    ///
    /// Guarantees `‖self - rounded‖_F <= eps * ‖self‖_F` whenever `options.tolerance = Some(eps)`
    /// (and no tighter rank cap intervenes).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `options` is invalid, or any LQ, SVD, GEMM, or allocation fails.
    pub fn round(&self, options: TtOptions) -> Result<Self, SolveError> {
        let d = self.order();
        options.validate(d)?;

        if d <= 1 {
            return Ok(self.clone());
        }

        let mut cores = self.cores.clone();

        // Pass 1: Right-to-left LQ orthogonalization so cores `1..d` have orthonormal rows.
        for k in (1..d).rev() {
            let r_left = cores[k].shape()[0];
            let nk = cores[k].shape()[1];
            let r_right = cores[k].shape()[2];

            let cols = checked_product(&[nk, r_right])?;
            let mat = MatrixView::from_row_major(cores[k].as_slice(), r_left, cols)?;
            let (l, q) = thin_lq_l_and_q(mat)?;
            let q_dim = q.nrows();

            let q_data = mat_to_row_major_vec(q.view())?;
            cores[k] = Tensor::from_vec([q_dim, nk, r_right], q_data)?;

            let prev = &cores[k - 1];
            let prev_l = prev.shape()[0];
            let prev_n = prev.shape()[1];
            let prev_rows = checked_product(&[prev_l, prev_n])?;
            let prev_mat = MatrixView::from_row_major(prev.as_slice(), prev_rows, r_left)?;
            let (absorbed, _, _) =
                gemm_row_major_vec(prev_mat, ConjTrans::NoTrans, l.view(), ConjTrans::NoTrans)?;
            cores[k - 1] = Tensor::from_vec([prev_l, prev_n, q_dim], absorbed)?;
        }

        // Because cores `1..d` are right-orthogonal, `‖cores[0]‖_F == ‖self‖_F` exactly.
        let x_norm = cores[0].frobenius_norm().to_f64();
        let delta_sq = options
            .tolerance
            .map(|tol| (tol * tol) * (x_norm * x_norm) / ((d - 1) as f64));

        // Pass 2: Left-to-right truncated SVD compression.
        for k in 0..(d - 1) {
            let r_left = cores[k].shape()[0];
            let nk = cores[k].shape()[1];
            let r_right = cores[k].shape()[2];

            let rows = checked_product(&[r_left, nk])?;
            let mat = MatrixView::from_row_major(cores[k].as_slice(), rows, r_right)?;
            let svd = Svd::new(mat, SvdJob::Thin)?;
            let sv = svd.singular_values();
            let cap = options.bond_cap(k, sv.len());
            let r_new = select_tt_rank(sv, delta_sq, cap, x_norm);

            let u_trunc = svd.u().slice(0..rows, 0..r_new)?;
            let u_data = mat_to_row_major_vec(u_trunc)?;
            cores[k] = Tensor::from_vec([r_left, nk, r_new], u_data)?;

            let mut s_vh = Mat::try_zeros(r_new, r_right)?;

            for row in 0..r_new {
                let sigma = T::from_real(sv[row]);

                for col in 0..r_right {
                    s_vh[(row, col)] = sigma * svd.vh()[(row, col)];
                }
            }

            let next = &cores[k + 1];
            let next_n = next.shape()[1];
            let next_r = next.shape()[2];
            let next_cols = checked_product(&[next_n, next_r])?;
            let next_mat = MatrixView::from_row_major(next.as_slice(), r_right, next_cols)?;
            let (absorbed, _, _) = gemm_row_major_vec(
                s_vh.view(),
                ConjTrans::NoTrans,
                next_mat,
                ConjTrans::NoTrans,
            )?;
            cores[k + 1] = Tensor::from_vec([r_new, next_n, next_r], absorbed)?;
        }

        Ok(Self { cores })
    }

    /// Reconstruct the full dense `d`-way [`Tensor<T>`] by contracting all TT cores left-to-right.
    ///
    /// # Errors
    /// Returns [`SolveError`] if the reconstructed shape overflows `usize` or any GEMM/allocation
    /// fails.
    pub fn to_tensor(&self) -> Result<Tensor<T>, SolveError> {
        let shape = self.shape();
        let d = shape.len();

        if d == 1 {
            return Tensor::from_vec(shape, self.cores[0].as_slice().to_vec());
        }

        let mut prefix_rows = shape[0];
        let mut r_cur = self.cores[0].shape()[2];
        let mut acc = self.cores[0].as_slice().to_vec();

        for core in &self.cores[1..] {
            let nk = core.shape()[1];
            let r_next = core.shape()[2];
            let cols = checked_product(&[nk, r_next])?;

            let left_view = MatrixView::from_row_major(&acc, prefix_rows, r_cur)?;
            let right_view = MatrixView::from_row_major(core.as_slice(), r_cur, cols)?;
            let (next_data, _, _) = gemm_row_major_vec(
                left_view,
                ConjTrans::NoTrans,
                right_view,
                ConjTrans::NoTrans,
            )?;

            prefix_rows = checked_product(&[prefix_rows, nk])?;
            r_cur = r_next;
            acc = next_data;
        }

        Tensor::from_vec(shape, acc)
    }
}

/// Compress a dense `d`-way tensor into Tensor-Train format via Oseledets Algorithm 1 (`TT-SVD`).
///
/// # Errors
/// Returns [`SolveError::InvalidOption`] if `tensor.order() == 0` or `options` is invalid,
/// [`SolveError::DimensionMismatch`] if `options.max_ranks` has length `!= tensor.order() - 1`,
/// [`SolveError::NonFinite`] if `tensor` contains non-finite values, or any SVD/allocation error.
pub fn tt_svd<T: KernelScalar>(
    tensor: &Tensor<T>,
    options: TtOptions,
) -> Result<TensorTrain<T>, SolveError> {
    let d = tensor.order();

    if d == 0 {
        return Err(SolveError::InvalidOption {
            name: "tensor",
            requirement: "tensor order must be at least 1",
        });
    }

    options.validate(d)?;
    check_slice_finite(tensor.as_slice())?;

    let shape = tensor.shape();

    if d == 1 {
        let core = Tensor::from_vec([1, shape[0], 1], tensor.as_slice().to_vec())?;

        return Ok(TensorTrain { cores: vec![core] });
    }

    let x_norm = tensor.frobenius_norm().to_f64();
    let delta_sq = options
        .tolerance
        .map(|tol| (tol * tol) * (x_norm * x_norm) / ((d - 1) as f64));

    let mut cores = Vec::with_capacity(d);
    let mut cur_data = tensor.as_slice().to_vec();
    let mut r_prev = 1usize;

    for k in 0..(d - 1) {
        let nk = shape[k];
        let rows = checked_product(&[r_prev, nk])?;
        let cols = checked_product(&shape[(k + 1)..])?;

        let mat = MatrixView::from_row_major(&cur_data, rows, cols)?;
        let svd = Svd::new(mat, SvdJob::Thin)?;
        let sv = svd.singular_values();
        let cap = options.bond_cap(k, sv.len());
        let r_next = select_tt_rank(sv, delta_sq, cap, x_norm);

        let u_trunc = svd.u().slice(0..rows, 0..r_next)?;
        let u_data = mat_to_row_major_vec(u_trunc)?;
        cores.push(Tensor::from_vec([r_prev, nk, r_next], u_data)?);

        let next_len = checked_product(&[r_next, cols])?;
        let mut next_data = zeroed_vec::<T>(next_len)?;
        let vh = svd.vh();

        for row in 0..r_next {
            let sigma = T::from_real(sv[row]);
            let row_base = row * cols;

            for col in 0..cols {
                next_data[row_base + col] = sigma * vh[(row, col)];
            }
        }

        cur_data = next_data;
        r_prev = r_next;
    }

    cores.push(Tensor::from_vec([r_prev, shape[d - 1], 1], cur_data)?);

    Ok(TensorTrain { cores })
}

fn select_tt_rank<R: Float>(
    singular_values: &[R],
    delta_sq: Option<f64>,
    cap: usize,
    x_norm: f64,
) -> usize {
    if cap == 0 {
        return 0;
    }

    let kept = match delta_sq {
        Some(dsq) => truncated_rank_tail_sq(singular_values, dsq, cap),
        None => cap,
    };

    if kept == 0 && x_norm == 0.0 {
        return 1.min(cap);
    }

    kept
}

fn mat_to_row_major_vec<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Vec<T>, SolveError> {
    let (rows, cols) = mat.shape();
    let len = checked_product(&[rows, cols])?;
    let mut out = zeroed_vec::<T>(len)?;

    for row in 0..rows {
        let base = row * cols;

        for col in 0..cols {
            out[base + col] = mat[(row, col)];
        }
    }

    Ok(out)
}
