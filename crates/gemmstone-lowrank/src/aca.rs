//! Low-rank matrix blocks (`U Vᴴ`) and partially-pivoted Adaptive Cross Approximation (`ACA+`).
#![forbid(unsafe_code)]

use crate::util::{
    dot_hermitian, gemm_alloc, gemv_conj_notrans_add, norm2_sq_f64, thin_qr_q_and_r,
    truncated_rank_frobenius, validate_tol,
};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, ConjTrans, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, LinOp, MatrixView,
    MatrixViewMut, MemStack, Scratch, SolveError, StackReq, VectorView, VectorViewMut, Zero,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_kernels::gemv;
use gemmstone_matrix::Mat;

/// Configuration for [`aca_plus`] and [`aca_plus_matrix`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcaOptions {
    /// Target relative Frobenius approximation tolerance (default `1e-6`).
    pub tolerance: f64,
    /// Maximum rank permitted before terminating ACA+ (default `64`).
    pub max_rank: usize,
}

impl Default for AcaOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_rank: 64,
        }
    }
}

impl AcaOptions {
    /// Construct ACA+ options with explicit `tolerance` and `max_rank`.
    #[inline]
    pub const fn new(tolerance: f64, max_rank: usize) -> Self {
        Self {
            tolerance,
            max_rank,
        }
    }

    /// Return a copy with `tolerance` updated.
    #[inline]
    pub const fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Return a copy with `max_rank` updated.
    #[inline]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank;
        self
    }

    fn validate(self) -> Result<(), SolveError> {
        validate_tol("tolerance", self.tolerance)
    }
}

/// Low-rank matrix block representing `M = U * Vᴴ` where `U` is `m × r` and `V` is `n × r`.
///
/// Entry `(i, j)` equals `sum_{k=0..r} U[i, k] * conj(V[j, k])`.
#[derive(Clone, Debug)]
pub struct LowRankBlock<T: KernelScalar> {
    u: Mat<T>,
    v: Mat<T>,
}

impl<T: KernelScalar> LowRankBlock<T> {
    /// Construct a rank-0 zero block of shape `nrows × ncols`.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            u: Mat::zeros(nrows, 0),
            v: Mat::zeros(ncols, 0),
        }
    }

    /// Construct a low-rank block from explicit factor matrices `u` (`m × r`) and `v` (`n × r`).
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `u.ncols() != v.ncols()`.
    pub fn from_factors(u: Mat<T>, v: Mat<T>) -> Result<Self, SolveError> {
        if u.ncols() != v.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (v.nrows(), u.ncols()),
                actual: v.shape(),
            });
        }

        Ok(Self { u, v })
    }

    /// Number of rows `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.u.nrows()
    }

    /// Number of columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.v.nrows()
    }

    /// Dimensions `(nrows, ncols)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Stored factor rank `r`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.u.ncols()
    }

    /// Left factor `U` (`m × r`).
    #[inline]
    pub fn u(&self) -> MatrixView<'_, T> {
        self.u.view()
    }

    /// Right factor `V` (`n × r`), representing `M = U * Vᴴ`.
    #[inline]
    pub fn v(&self) -> MatrixView<'_, T> {
        self.v.view()
    }

    /// Total scalar entries stored in `U` and `V`: `(m + n) * r`.
    #[inline]
    pub fn storage_entries(&self) -> usize {
        self.nrows()
            .saturating_add(self.ncols())
            .saturating_mul(self.rank())
    }

    /// Scale this block by `alpha`, returning `(alpha * U) * Vᴴ`.
    pub fn scale(&self, alpha: T) -> Self {
        if alpha == T::ZERO || self.rank() == 0 {
            return Self::zeros(self.nrows(), self.ncols());
        }

        Self {
            u: self.u.scale(alpha),
            v: self.v.clone(),
        }
    }

    /// Materialize the dense `m × n` matrix `U * Vᴴ`.
    pub fn to_dense(&self) -> Mat<T> {
        let m = self.nrows();
        let n = self.ncols();
        let r = self.rank();

        if m == 0 || n == 0 || r == 0 {
            return Mat::zeros(m, n);
        }

        gemm_alloc(
            self.u.view(),
            ConjTrans::NoTrans,
            self.v.view(),
            ConjTrans::ConjTrans,
            T::ONE,
        )
        .expect("low-rank factor shapes match")
    }

    /// Exact Frobenius norm `||U Vᴴ||_F` computed in `O((m + n) r² + r³)` time via thin QR without
    /// forming the dense `m × n` matrix.
    pub fn frobenius_norm(&self) -> T::Real {
        let r = self.rank();

        if r == 0 || self.nrows() == 0 || self.ncols() == 0 {
            return T::Real::ZERO;
        }

        if r == 1 {
            let un = self.u.norm_frobenius();
            let vn = self.v.norm_frobenius();

            return un * vn;
        }

        let Ok((_, ru)) = thin_qr_q_and_r(self.u.view()) else {
            return self.to_dense().norm_frobenius();
        };
        let Ok((_, rv)) = thin_qr_q_and_r(self.v.view()) else {
            return self.to_dense().norm_frobenius();
        };
        let Ok(core) = gemm_alloc(
            ru.view(),
            ConjTrans::NoTrans,
            rv.view(),
            ConjTrans::ConjTrans,
            T::ONE,
        ) else {
            return self.to_dense().norm_frobenius();
        };

        core.norm_frobenius()
    }

    /// Recompress `U Vᴴ` via thin QR of `U` and `V` followed by a small SVD of `R_u R_vᴴ`
    /// truncated to relative Frobenius tolerance `tol` and maximum rank `max_rank`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `tol` is negative or non-finite, factors contain non-finite
    /// values, allocation fails, or QR/SVD fails.
    pub fn recompress(&self, tol: f64, max_rank: usize) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        let m = self.nrows();
        let n = self.ncols();
        let r = self.rank();

        if m == 0 || n == 0 || r == 0 || max_rank == 0 {
            return Ok(Self::zeros(m, n));
        }

        let (qu, ru) = thin_qr_q_and_r(self.u.view())?;
        let (qv, rv) = thin_qr_q_and_r(self.v.view())?;

        let core = gemm_alloc(
            ru.view(),
            ConjTrans::NoTrans,
            rv.view(),
            ConjTrans::ConjTrans,
            T::ONE,
        )?;
        let svd = Svd::new(core.view(), SvdJob::Thin)?;

        let k = truncated_rank_frobenius(svd.singular_values(), tol, max_rank);

        if k == 0 {
            return Ok(Self::zeros(m, n));
        }

        let uk_slice = svd.u().slice(0..qu.ncols(), 0..k)?;
        let vk_slice = svd.v().slice(0..qv.ncols(), 0..k)?;

        let mut u_new = gemm_alloc(
            qu.view(),
            ConjTrans::NoTrans,
            uk_slice,
            ConjTrans::NoTrans,
            T::ONE,
        )?;
        let mut v_new = gemm_alloc(
            qv.view(),
            ConjTrans::NoTrans,
            vk_slice,
            ConjTrans::NoTrans,
            T::ONE,
        )?;

        for col in 0..k {
            let sqrt_s = T::Real::from_f64(Elementary::sqrt(svd.singular_values()[col].to_f64()));

            for row in 0..m {
                u_new[(row, col)] = u_new[(row, col)].scale(sqrt_s);
            }

            for row in 0..n {
                v_new[(row, col)] = v_new[(row, col)].scale(sqrt_s);
            }
        }

        Ok(Self { u: u_new, v: v_new })
    }

    /// Formatted low-rank addition `self + other`, recompressed to relative tolerance `tol` and
    /// cap `max_rank`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if shapes mismatch, `tol` is invalid, allocation fails, or
    /// recompression fails.
    pub fn add_formatted(
        &self,
        other: &Self,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        if self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: self.shape(),
                actual: other.shape(),
            });
        }

        if self.rank() == 0 {
            return other.recompress(tol, max_rank);
        }

        if other.rank() == 0 {
            return self.recompress(tol, max_rank);
        }

        let u_cat = Mat::hstack(&[self.u.view(), other.u.view()])?;
        let v_cat = Mat::hstack(&[self.v.view(), other.v.view()])?;

        Self { u: u_cat, v: v_cat }.recompress(tol, max_rank)
    }

    /// Accumulate `y += alpha * op(U Vᴴ) * x` for `trans` in `{NoTrans, Trans, ConjTrans}`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `x` or `y` length is incompatible with
    /// `op(self)`.
    pub fn matvec_add(
        &self,
        alpha: T,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let (out_rows, in_cols) = self.shape_for(trans);

        if x.len() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != out_rows {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, 1),
                actual: (y.len(), 1),
            });
        }

        let r = self.rank();

        if out_rows == 0 || in_cols == 0 || r == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut tmp = vec![T::ZERO; r];

        self.matvec_add_with_buf(alpha, x, y, trans, &mut tmp)
    }

    pub(crate) fn matvec_add_with_buf(
        &self,
        alpha: T,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        trans: ConjTrans,
        tmp: &mut [T],
    ) -> Result<(), SolveError> {
        let r = self.rank();

        if r == 0 || alpha == T::ZERO || self.nrows() == 0 || self.ncols() == 0 {
            return Ok(());
        }

        let buf = &mut tmp[..r];

        match trans {
            ConjTrans::NoTrans => {
                gemv(
                    self.v.view(),
                    ConjTrans::ConjTrans,
                    x,
                    VectorViewMut::from_slice(buf),
                    Accum::Replace,
                    T::ONE,
                )?;
                gemv(
                    self.u.view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(buf),
                    y,
                    Accum::Add,
                    alpha,
                )?;
            }
            ConjTrans::ConjTrans => {
                gemv(
                    self.u.view(),
                    ConjTrans::ConjTrans,
                    x,
                    VectorViewMut::from_slice(buf),
                    Accum::Replace,
                    T::ONE,
                )?;
                gemv(
                    self.v.view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(buf),
                    y,
                    Accum::Add,
                    alpha,
                )?;
            }
            ConjTrans::Trans => {
                // (U Vᴴ)ᵀ x = conj(V) (Uᵀ x)
                gemv(
                    self.u.view(),
                    ConjTrans::Trans,
                    x,
                    VectorViewMut::from_slice(buf),
                    Accum::Replace,
                    T::ONE,
                )?;
                gemv_conj_notrans_add(self.v.view(), VectorView::from_slice(buf), y, alpha)?;
            }
        }

        Ok(())
    }

    /// Compress a dense matrix directly into a [`LowRankBlock`] via truncated thin SVD.
    pub(crate) fn from_dense_truncated(
        mat: MatrixView<'_, T>,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        let (m, n) = mat.shape();

        if m == 0 || n == 0 || max_rank == 0 {
            return Ok(Self::zeros(m, n));
        }

        let svd = Svd::new(mat, SvdJob::Thin)?;
        let k = truncated_rank_frobenius(svd.singular_values(), tol, max_rank);

        if k == 0 {
            return Ok(Self::zeros(m, n));
        }

        let u_view = svd.u();
        let v_view = svd.v();
        let mut u = Mat::try_zeros(m, k)?;
        let mut v = Mat::try_zeros(n, k)?;

        for col in 0..k {
            let sqrt_s = T::Real::from_f64(Elementary::sqrt(svd.singular_values()[col].to_f64()));

            for row in 0..m {
                u[(row, col)] = u_view[(row, col)].scale(sqrt_s);
            }

            for row in 0..n {
                v[(row, col)] = v_view[(row, col)].scale(sqrt_s);
            }
        }

        Ok(Self { u, v })
    }

    /// Split a low-rank block horizontally at `row_split` into top and bottom blocks.
    pub(crate) fn split_rows(&self, row_split: usize) -> Result<(Self, Self), SolveError> {
        let m = self.nrows();
        let r = self.rank();
        let u_top = Mat::try_from_view(self.u.slice(0..row_split, 0..r)?)?;
        let u_bot = Mat::try_from_view(self.u.slice(row_split..m, 0..r)?)?;

        Ok((
            Self {
                u: u_top,
                v: self.v.clone(),
            },
            Self {
                u: u_bot,
                v: self.v.clone(),
            },
        ))
    }

    /// Split a low-rank block vertically at `col_split` into left and right blocks.
    pub(crate) fn split_cols(&self, col_split: usize) -> Result<(Self, Self), SolveError> {
        let n = self.ncols();
        let r = self.rank();
        let v_left = Mat::try_from_view(self.v.slice(0..col_split, 0..r)?)?;
        let v_right = Mat::try_from_view(self.v.slice(col_split..n, 0..r)?)?;

        Ok((
            Self {
                u: self.u.clone(),
                v: v_left,
            },
            Self {
                u: self.u.clone(),
                v: v_right,
            },
        ))
    }
}

impl<T: KernelScalar> LinOp<T> for LowRankBlock<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.u.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.v.nrows()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        if self.rank() == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(self.rank(), LANE_ALIGN)
        }
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let (out_rows, in_cols) = self.shape_for(trans);

        if x.len() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != out_rows {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let r = self.rank();

        if out_rows == 0 || in_cols == 0 || r == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut tmp, _) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |_| T::ZERO);

        self.matvec_add_with_buf(alpha, x, y, trans, &mut tmp)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let (out_rows, in_cols) = self.shape_for(trans);
        let nrhs = x.ncols();

        if x.nrows() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, nrhs),
                actual: x.shape(),
            });
        }

        if y.shape() != (out_rows, nrhs) {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, nrhs),
                actual: y.shape(),
            });
        }

        for col in 0..nrhs {
            exec.check_cancelled()?;
            let x_col = x.column(col)?;
            let y_col = y.reborrow().into_column(col)?;
            self.apply_trans(trans, x_col, y_col, accum, alpha, exec, scratch)?;
        }

        Ok(())
    }
}

/// Evaluate row `row_idx` of the current ACA residual `A[row_idx, :] - sum_s u_s[row_idx] * v_sᴴ`.
fn eval_residual_row<T: KernelScalar, F: FnMut(usize, usize) -> T>(
    row_idx: usize,
    ncols: usize,
    eval: &mut F,
    u_cols: &[Vec<T>],
    v_cols: &[Vec<T>],
    out: &mut [T],
) -> Result<(), SolveError> {
    for (j, slot) in out.iter_mut().enumerate().take(ncols) {
        let val = eval(row_idx, j);

        if !val.is_finite() {
            return Err(SolveError::NonFinite);
        }

        *slot = val;
    }

    for (u_s, v_s) in u_cols.iter().zip(v_cols.iter()) {
        let u_ir = u_s[row_idx];

        if u_ir != T::ZERO {
            for j in 0..ncols {
                out[j] -= KernelScalar::mul_fast(u_ir, v_s[j].conj());
            }
        }
    }

    Ok(())
}

/// Evaluate column `col_idx` of the current ACA residual `A[:, col_idx] - sum_s u_s * conj(v_s[col_idx])`.
fn eval_residual_col<T: KernelScalar, F: FnMut(usize, usize) -> T>(
    col_idx: usize,
    nrows: usize,
    eval: &mut F,
    u_cols: &[Vec<T>],
    v_cols: &[Vec<T>],
    out: &mut [T],
) -> Result<(), SolveError> {
    for (i, slot) in out.iter_mut().enumerate().take(nrows) {
        let val = eval(i, col_idx);

        if !val.is_finite() {
            return Err(SolveError::NonFinite);
        }

        *slot = val;
    }

    for (u_s, v_s) in u_cols.iter().zip(v_cols.iter()) {
        let v_jc = v_s[col_idx].conj();

        if v_jc != T::ZERO {
            for i in 0..nrows {
                out[i] -= KernelScalar::mul_fast(u_s[i], v_jc);
            }
        }
    }

    Ok(())
}

fn argmax_unused<T: KernelScalar>(vec: &[T], used: &[bool]) -> Option<(usize, f64)> {
    let mut best_idx = None;
    let mut best_abs = -1.0_f64;

    for (idx, (&val, &is_used)) in vec.iter().zip(used.iter()).enumerate() {
        if !is_used {
            let a = val.abs().to_f64();

            if a > best_abs {
                best_abs = a;
                best_idx = Some(idx);
            }
        }
    }

    best_idx.map(|i| (i, best_abs))
}

fn pick_next_unused(used: &[bool], start_hint: usize) -> Option<usize> {
    let n = used.len();

    if n == 0 {
        return None;
    }

    let start = start_hint % n;

    for offset in 0..n {
        let idx = (start + offset) % n;

        if !used[idx] {
            return Some(idx);
        }
    }

    None
}

/// Partially-pivoted **ACA+** with reference-row/reference-column cross-check, incremental
/// Frobenius norm tracking, and post-compression to minimal rank.
///
/// The closure `eval(i, j)` is queried lazily only along pivot rows/columns and reference crosses,
/// never materializing the full `nrows × ncols` matrix.
///
/// # Errors
/// Returns [`SolveError`] if `opts.tolerance` is invalid, `eval` returns a non-finite entry,
/// allocation fails, or final recompression fails.
pub fn aca_plus<T: KernelScalar, F: FnMut(usize, usize) -> T>(
    nrows: usize,
    ncols: usize,
    mut eval: F,
    opts: AcaOptions,
) -> Result<LowRankBlock<T>, SolveError> {
    opts.validate()?;

    let k_max = opts.max_rank.min(nrows).min(ncols);

    if k_max == 0 {
        return Ok(LowRankBlock::zeros(nrows, ncols));
    }

    let mut used_rows = vec![false; nrows];
    let mut used_cols = vec![false; ncols];
    let mut u_cols: Vec<Vec<T>> = Vec::new();
    let mut v_cols: Vec<Vec<T>> = Vec::new();

    let mut ref_row: Option<usize> = None;
    let mut ref_col: Option<usize> = None;
    let mut ref_row_res = vec![T::ZERO; ncols];
    let mut ref_col_res = vec![T::ZERO; nrows];

    let mut row_work = vec![T::ZERO; ncols];
    let mut col_work = vec![T::ZERO; nrows];

    let mut norm_sq = 0.0_f64;
    let mut row_probe_cursor = 0usize;
    let mut col_probe_cursor = 0usize;
    let zero_floor = T::Real::MIN_POSITIVE.to_f64() * 64.0;

    while u_cols.len() < k_max {
        if ref_row.is_none()
            && let Some(idx) = pick_next_unused(&used_rows, row_probe_cursor)
        {
            row_probe_cursor = idx.wrapping_add(1);
            eval_residual_row(idx, ncols, &mut eval, &u_cols, &v_cols, &mut ref_row_res)?;
            ref_row = Some(idx);
        }

        if ref_col.is_none()
            && let Some(idx) = pick_next_unused(&used_cols, col_probe_cursor)
        {
            col_probe_cursor = idx.wrapping_add(1);
            eval_residual_col(idx, nrows, &mut eval, &u_cols, &v_cols, &mut ref_col_res)?;
            ref_col = Some(idx);
        }

        let mut best_from_row = ref_row.and_then(|_| argmax_unused(&ref_row_res, &used_cols));
        let mut best_from_col = ref_col.and_then(|_| argmax_unused(&ref_col_res, &used_rows));

        let ref_max = best_from_row
            .map_or(0.0, |(_, a)| a)
            .max(best_from_col.map_or(0.0, |(_, a)| a));
        let approx_norm = Elementary::sqrt(norm_sq.max(0.0));
        let tiny_pivot = zero_floor.max(1e-30 * approx_norm);

        // If the current reference cross is zero, probe a few spread-out unused rows/columns
        // to prevent false convergence on zero-bordered or block-structured kernels.
        if ref_max <= tiny_pivot {
            let max_probes = 16usize.min(nrows.max(ncols));
            let row_stride = (nrows / max_probes.max(1)).max(1);
            let col_stride = (ncols / max_probes.max(1)).max(1);
            let mut found_nonzero = false;

            for probe in 0..max_probes {
                if let Some(r_idx) = pick_next_unused(&used_rows, probe.saturating_mul(row_stride))
                {
                    eval_residual_row(r_idx, ncols, &mut eval, &u_cols, &v_cols, &mut ref_row_res)?;
                    ref_row = Some(r_idx);
                    best_from_row = argmax_unused(&ref_row_res, &used_cols);

                    if best_from_row.is_some_and(|(_, a)| a > tiny_pivot) {
                        found_nonzero = true;
                        break;
                    }
                }

                if let Some(c_idx) = pick_next_unused(&used_cols, probe.saturating_mul(col_stride))
                {
                    eval_residual_col(c_idx, nrows, &mut eval, &u_cols, &v_cols, &mut ref_col_res)?;
                    ref_col = Some(c_idx);
                    best_from_col = argmax_unused(&ref_col_res, &used_rows);

                    if best_from_col.is_some_and(|(_, a)| a > tiny_pivot) {
                        found_nonzero = true;
                        break;
                    }
                }
            }

            if !found_nonzero {
                break;
            }
        }

        let row_best_abs = best_from_row.map_or(-1.0, |(_, a)| a);
        let col_best_abs = best_from_col.map_or(-1.0, |(_, a)| a);

        let (i_pivot, j_pivot, u_k, v_k) = if col_best_abs >= row_best_abs {
            let Some((i_piv, _)) = best_from_col else {
                break;
            };

            if ref_row == Some(i_piv) {
                row_work.copy_from_slice(&ref_row_res);
            } else {
                eval_residual_row(i_piv, ncols, &mut eval, &u_cols, &v_cols, &mut row_work)?;
            }

            let Some((j_piv, piv_abs)) = argmax_unused(&row_work, &used_cols) else {
                used_rows[i_piv] = true;
                if ref_row == Some(i_piv) {
                    ref_row = None;
                }
                continue;
            };

            if piv_abs <= tiny_pivot {
                used_rows[i_piv] = true;
                if ref_row == Some(i_piv) {
                    ref_row = None;
                }
                continue;
            }

            let pivot = row_work[j_piv];
            let mut v_vec = vec![T::ZERO; ncols];

            for j in 0..ncols {
                v_vec[j] = KernelScalar::div_fast(row_work[j], pivot).conj();
            }

            if ref_col == Some(j_piv) {
                col_work.copy_from_slice(&ref_col_res);
            } else {
                eval_residual_col(j_piv, nrows, &mut eval, &u_cols, &v_cols, &mut col_work)?;
            }

            (i_piv, j_piv, col_work.clone(), v_vec)
        } else {
            let Some((j_piv, _)) = best_from_row else {
                break;
            };

            if ref_col == Some(j_piv) {
                col_work.copy_from_slice(&ref_col_res);
            } else {
                eval_residual_col(j_piv, nrows, &mut eval, &u_cols, &v_cols, &mut col_work)?;
            }

            let Some((i_piv, piv_abs)) = argmax_unused(&col_work, &used_rows) else {
                used_cols[j_piv] = true;
                if ref_col == Some(j_piv) {
                    ref_col = None;
                }
                continue;
            };

            if piv_abs <= tiny_pivot {
                used_cols[j_piv] = true;
                if ref_col == Some(j_piv) {
                    ref_col = None;
                }
                continue;
            }

            let pivot = col_work[i_piv];
            let mut u_vec = vec![T::ZERO; nrows];

            for i in 0..nrows {
                u_vec[i] = KernelScalar::div_fast(col_work[i], pivot);
            }

            if ref_row == Some(i_piv) {
                row_work.copy_from_slice(&ref_row_res);
            } else {
                eval_residual_row(i_piv, ncols, &mut eval, &u_cols, &v_cols, &mut row_work)?;
            }

            let mut v_vec = vec![T::ZERO; ncols];

            for j in 0..ncols {
                v_vec[j] = row_work[j].conj();
            }

            (i_piv, j_piv, u_vec, v_vec)
        };

        used_rows[i_pivot] = true;
        used_cols[j_pivot] = true;

        // Update reference row and reference column residuals in O(m + n).
        if let Some(rr) = ref_row {
            if rr == i_pivot {
                ref_row = None;
            } else {
                let u_rr = u_k[rr];

                for j in 0..ncols {
                    ref_row_res[j] -= KernelScalar::mul_fast(u_rr, v_k[j].conj());
                }
            }
        }

        if let Some(rc) = ref_col {
            if rc == j_pivot {
                ref_col = None;
            } else {
                let v_rc = v_k[rc].conj();

                for i in 0..nrows {
                    ref_col_res[i] -= KernelScalar::mul_fast(u_k[i], v_rc);
                }
            }
        }

        // Incremental Frobenius norm update: ||R_{k+1}||_F^2 = ||R_k||_F^2 + 2 Re <R_k, u_k v_k^H> + ||u_k||^2 ||v_k||^2.
        let u_norm_sq = norm2_sq_f64(&u_k);
        let v_norm_sq = norm2_sq_f64(&v_k);
        let step_norm_sq = u_norm_sq * v_norm_sq;
        let step_norm = Elementary::sqrt(step_norm_sq);

        let mut cross = 0.0_f64;

        for (u_s, v_s) in u_cols.iter().zip(v_cols.iter()) {
            let uu = dot_hermitian(u_s, &u_k);
            let vv = dot_hermitian(&v_k, v_s);
            let prod = KernelScalar::mul_fast(uu, vv);
            cross += prod.real().to_f64();
        }

        norm_sq = (norm_sq + 2.0 * cross + step_norm_sq).max(0.0);
        u_cols.push(u_k);
        v_cols.push(v_k);

        let cur_norm = Elementary::sqrt(norm_sq);

        if cur_norm > 0.0 && step_norm <= opts.tolerance * cur_norm {
            // Refresh whichever reference line was just consumed so we verify convergence
            // against live unused rows and columns.
            if ref_row.is_none()
                && let Some(idx) = pick_next_unused(&used_rows, row_probe_cursor)
            {
                row_probe_cursor = idx.wrapping_add(1);
                eval_residual_row(idx, ncols, &mut eval, &u_cols, &v_cols, &mut ref_row_res)?;
                ref_row = Some(idx);
            }

            if ref_col.is_none()
                && let Some(idx) = pick_next_unused(&used_cols, col_probe_cursor)
            {
                col_probe_cursor = idx.wrapping_add(1);
                eval_residual_col(idx, nrows, &mut eval, &u_cols, &v_cols, &mut ref_col_res)?;
                ref_col = Some(idx);
            }

            let ref_row_norm = if ref_row.is_some() {
                Elementary::sqrt(norm2_sq_f64(&ref_row_res))
            } else {
                0.0
            };
            let ref_col_norm = if ref_col.is_some() {
                Elementary::sqrt(norm2_sq_f64(&ref_col_res))
            } else {
                0.0
            };

            if ref_row_norm <= opts.tolerance * cur_norm
                && ref_col_norm <= opts.tolerance * cur_norm
            {
                break;
            }
        }
    }

    let r = u_cols.len();

    if r == 0 {
        return Ok(LowRankBlock::zeros(nrows, ncols));
    }

    let mut u = Mat::try_zeros(nrows, r)?;
    let mut v = Mat::try_zeros(ncols, r)?;

    for col in 0..r {
        for row in 0..nrows {
            u[(row, col)] = u_cols[col][row];
        }

        for row in 0..ncols {
            v[(row, col)] = v_cols[col][row];
        }
    }

    let block = LowRankBlock { u, v };

    if r > 1 {
        block.recompress(opts.tolerance * 0.5, opts.max_rank)
    } else {
        Ok(block)
    }
}

/// Convenience wrapper applying [`aca_plus`] to a dense [`MatrixView`].
///
/// # Errors
/// Returns [`SolveError`] under the same conditions as [`aca_plus`].
pub fn aca_plus_matrix<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    opts: AcaOptions,
) -> Result<LowRankBlock<T>, SolveError> {
    aca_plus(mat.nrows(), mat.ncols(), |i, j| mat[(i, j)], opts)
}
