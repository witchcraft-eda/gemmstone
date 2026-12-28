use gemmstone_core::{
    Accum, Conj, ConjTrans, Elementary, Executor, KernelScalar, LANE_ALIGN, LinOp, MatrixView,
    MatrixViewMut, MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_kernels::panel::{axpy_contiguous, gemv_row_streaming, hemv_lower_col_range};
use gemmstone_kernels::{axpy, gemm_conj, gemm_scratch_req, gemv};

/// Minimum multiply-add work before splitting dense GEMV across parallel executor lanes.
///
/// Kept large enough (~8 MB of `f64` matrix data) that small `O(n r)` preconditioner projections
/// stay single-threaded without thread-dispatch overhead, while large `O(n²)` kernel matvecs
/// saturate multi-core memory bandwidth.
const PARALLEL_GEMV_MIN_OPS: usize = 1_000_000;

#[inline]
pub(super) fn is_all_zero_vec<T: KernelScalar>(v: VectorView<'_, T>) -> bool {
    if let Some(slice) = v.as_slice() {
        slice.iter().all(|&x| x == T::ZERO)
    } else {
        v.iter().all(|&x| x == T::ZERO)
    }
}

/// Internal dense sketching operator using BLAS-3 `gemm_conj` with the caller's [`Executor`].
pub(super) struct DenseSketchOp<'a, T: KernelScalar> {
    pub(super) k: MatrixView<'a, T>,
}

impl<T: KernelScalar> LinOp<T> for DenseSketchOp<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.k.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.k.ncols()
    }

    fn apply_block_scratch_req(
        &self,
        trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let (m, k_dim) = self.shape_for(trans);

        gemm_scratch_req::<T>(m, k_dim, nrhs, exec)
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
        parallel_hermitian_dense_gemv(
            self.k,
            ConjTrans::NoTrans,
            x,
            y,
            accum,
            alpha,
            exec,
            scratch,
        )
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let (k_view, conj_k) = match trans {
            ConjTrans::NoTrans => (self.k, Conj::No),
            ConjTrans::Trans => (self.k.transpose(), Conj::No),
            ConjTrans::ConjTrans => (self.k.transpose(), Conj::Yes),
        };

        gemm_conj(k_view, conj_k, x, Conj::No, y, accum, alpha, exec, scratch)?;

        Ok(())
    }
}

/// Internal dense shifted operator `(K + μ I)` using SIMD streaming row-major GEMV + `exec.join`.
pub(super) struct ShiftedDenseOp<'a, T: KernelScalar> {
    pub(super) k: MatrixView<'a, T>,
    pub(super) mu: T::Real,
}

impl<T: KernelScalar> LinOp<T> for ShiftedDenseOp<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.k.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.k.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        hermitian_dense_gemv_scratch_req::<T>(self.k.nrows(), exec)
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

        let n = self.k.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if n == 0 || alpha == T::ZERO || is_all_zero_vec(x) {
            if accum == Accum::Replace {
                y.fill(T::ZERO);
            }

            return Ok(());
        }

        parallel_hermitian_dense_gemv(self.k, trans, x, y.reborrow(), accum, alpha, exec, scratch)?;

        let shift_coeff = alpha.scale(self.mu);

        if shift_coeff != T::ZERO {
            axpy(shift_coeff, x, y)?;
        }

        Ok(())
    }
}

/// Lightweight borrowed shifted operator `(op + μ I)` using SIMD `axpy` for the ridge term.
pub(super) struct ShiftedLinOpRef<'a, T: KernelScalar, O: LinOp<T> + ?Sized> {
    pub(super) op: &'a O,
    pub(super) mu: T::Real,
}

impl<T: KernelScalar, O: LinOp<T> + ?Sized> LinOp<T> for ShiftedLinOpRef<'_, T, O> {
    #[inline]
    fn nrows(&self) -> usize {
        self.op.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.op.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.op.apply_scratch_req(exec)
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

        self.op
            .apply_trans(trans, x, y.reborrow(), accum, alpha, exec, scratch)?;

        let shift_coeff = alpha.scale(self.mu);

        if shift_coeff != T::ZERO {
            axpy(shift_coeff, x, y)?;
        }

        Ok(())
    }
}

#[inline]
pub(super) fn hermitian_dense_gemv_scratch_req<T: KernelScalar>(
    n: usize,
    exec: Executor<'_>,
) -> StackReq {
    if T::IS_REAL && n >= 256 {
        StackReq::new_aligned::<T>(exec.lanes().max(1).saturating_mul(n), LANE_ALIGN)
    } else {
        StackReq::EMPTY
    }
}

/// Equal-area lower-triangle split index in `[j_start, j_end)` so `left_lanes` and `right_lanes`
/// read the same number of lower-triangle entries (`~0.5 * n^2 / lanes` per lane).
#[inline]
fn split_lower_tri_equal_area(
    n: usize,
    j_start: usize,
    j_end: usize,
    left_lanes: usize,
    total_lanes: usize,
) -> usize {
    let rem_s = (n - j_start) as f64;
    let rem_e = (n - j_end) as f64;
    let frac = (left_lanes as f64) / (total_lanes as f64);
    let rem_mid_sq = rem_s * rem_s - (rem_s * rem_s - rem_e * rem_e) * frac;
    let rem_mid = Elementary::sqrt(rem_mid_sq.max(0.0));
    let raw = n.saturating_sub(rem_mid as usize);
    let aligned = raw & !3;
    aligned.clamp(j_start + 1, j_end - 1)
}

#[allow(clippy::too_many_arguments)]
fn parallel_hemv_lower_rec<T: KernelScalar>(
    cols: &[T],
    n: usize,
    j_start: usize,
    j_end: usize,
    x: &[T],
    y_out: &mut [T],
    y_extra: &mut [T],
    lanes: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if lanes > 1 && j_end - j_start >= 8 && y_extra.len() >= n {
        let left_lanes = lanes / 2;
        let right_lanes = lanes - left_lanes;
        let j_mid = split_lower_tri_equal_area(n, j_start, j_end, left_lanes, lanes);
        let left_extra_len = (left_lanes - 1) * n;
        let (left_extra, rest) = y_extra.split_at_mut(left_extra_len);
        let (y_right, right_extra) = rest.split_at_mut(n);

        let mut empty = [];
        let (r1, r2) = exec.join(
            MemStack::new(&mut empty),
            |e1, _| {
                parallel_hemv_lower_rec(
                    cols, n, j_start, j_mid, x, y_out, left_extra, left_lanes, e1,
                )
            },
            |e2, _| {
                parallel_hemv_lower_rec(
                    cols,
                    n,
                    j_mid,
                    j_end,
                    x,
                    y_right,
                    right_extra,
                    right_lanes,
                    e2,
                )
            },
        );
        r1?;
        r2?;

        axpy_contiguous(T::ONE, &y_right[j_mid..n], &mut y_out[j_mid..n])?;
        return Ok(());
    }

    hemv_lower_col_range(cols, n, j_start, j_end, x, y_out)?;
    Ok(())
}

/// Fast Hermitian dense GEMV `y <- alpha * op(K) * x` exploiting `Kᴴ == K` so column-major `K`
/// reads only the lower triangle (`50%` DRAM traffic) on real symmetric systems with sufficient
/// scratch, or streams contiguous row-major SIMD GEMV otherwise.
#[allow(clippy::too_many_arguments)]
fn parallel_hermitian_dense_gemv<T: KernelScalar>(
    k: MatrixView<'_, T>,
    trans: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = k.nrows();
    if T::IS_REAL
        && n >= 256
        && n == k.ncols()
        && let (Some(col_slice), Some(xs), Some(ys)) =
            (k.as_col_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        let lanes = exec.lanes().max(1);
        let need_direct = accum == Accum::Replace && alpha == T::ONE;
        let scratch_vecs = if need_direct { lanes - 1 } else { lanes };
        let req = StackReq::new_aligned::<T>(scratch_vecs.saturating_mul(n), LANE_ALIGN);
        if stack.can_hold(req) {
            if need_direct {
                ys.fill(T::ZERO);
                let (mut y_extra, _) =
                    stack.make_aligned_with::<T>(scratch_vecs * n, LANE_ALIGN, |_| T::ZERO);
                parallel_hemv_lower_rec(col_slice, n, 0, n, xs, ys, &mut y_extra, lanes, exec)?;
            } else {
                let (mut scratch_buf, _) =
                    stack.make_aligned_with::<T>(scratch_vecs * n, LANE_ALIGN, |_| T::ZERO);
                let (y_acc, y_extra) = scratch_buf.split_at_mut(n);
                parallel_hemv_lower_rec(col_slice, n, 0, n, xs, y_acc, y_extra, lanes, exec)?;
                if accum == Accum::Replace {
                    for (dst, &src) in ys.iter_mut().zip(y_acc.iter()) {
                        *dst = KernelScalar::mul_fast(alpha, src);
                    }
                } else {
                    axpy_contiguous(alpha, y_acc, ys)?;
                }
            }
            return Ok(());
        }
    }

    // Column-major `K` (`K == Kᴴ`): `K * x == Kᴴ * x`, whose transpose is contiguous row-major.
    if k.as_col_major_slice().is_some() {
        let mode = match trans {
            ConjTrans::NoTrans | ConjTrans::ConjTrans => ConjTrans::ConjTrans,
            ConjTrans::Trans => ConjTrans::Trans,
        };

        return parallel_gemv_split_cols(k, mode, x, y, accum, alpha, exec, stack);
    }

    // Row-major `K` (`K == Kᴴ`): `NoTrans` / `ConjTrans` already streams contiguous rows.
    if k.as_row_major_slice().is_some() && !matches!(trans, ConjTrans::Trans) {
        return parallel_gemv_split_rows(k, ConjTrans::NoTrans, x, y, accum, alpha, exec, stack);
    }

    // General strided fallback.
    if matches!(trans, ConjTrans::NoTrans) {
        parallel_gemv_split_rows(k, ConjTrans::NoTrans, x, y, accum, alpha, exec, stack)
    } else {
        gemv(k, trans, x, y, accum, alpha)?;
        Ok(())
    }
}

/// Split a column-major matrix `a` (`k × m`) by columns so each sub-view remains contiguous
/// column-major and `gemv(sub, Trans/ConjTrans, ...)` runs contiguous row-major SIMD GEMV.
#[allow(clippy::too_many_arguments)]
fn parallel_gemv_split_cols<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let (k_dim, out_rows) = a.shape();

    if exec.lanes() > 1 && out_rows >= 32 && k_dim.saturating_mul(out_rows) >= PARALLEL_GEMV_MIN_OPS
    {
        let mid = ((out_rows / 2) / 16).max(1) * 16;
        let mid = mid.min(out_rows - 1);
        let (a_left, a_right) = a.split_at_columns(mid)?;
        let (y_top, y_bot) = y.split_at(mid)?;

        let (r1, r2) = exec.join(
            stack,
            |e1, s1| parallel_gemv_split_cols(a_left, mode, x, y_top, accum, alpha, e1, s1),
            |e2, s2| parallel_gemv_split_cols(a_right, mode, x, y_bot, accum, alpha, e2, s2),
        );

        r1?;
        r2?;

        return Ok(());
    }

    if let (Some(col_slice), Some(xs), Some(ys)) =
        (a.as_col_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        let conj = matches!(mode, ConjTrans::ConjTrans);
        gemv_row_streaming(col_slice, out_rows, k_dim, xs, ys, conj, accum, alpha)?;
    } else {
        gemv(a, mode, x, y, accum, alpha)?;
    }

    Ok(())
}

/// Split a row-major (or general) matrix `a` (`m × k`) by rows across parallel executor lanes.
#[allow(clippy::too_many_arguments)]
fn parallel_gemv_split_rows<T: KernelScalar>(
    a: MatrixView<'_, T>,
    mode: ConjTrans,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    accum: Accum,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let (out_rows, k_dim) = a.shape();

    if exec.lanes() > 1 && out_rows >= 32 && out_rows.saturating_mul(k_dim) >= PARALLEL_GEMV_MIN_OPS
    {
        let mid = ((out_rows / 2) / 16).max(1) * 16;
        let mid = mid.min(out_rows - 1);
        let (a_top, a_bot) = a.split_at_rows(mid)?;
        let (y_top, y_bot) = y.split_at(mid)?;

        let (r1, r2) = exec.join(
            stack,
            |e1, s1| parallel_gemv_split_rows(a_top, mode, x, y_top, accum, alpha, e1, s1),
            |e2, s2| parallel_gemv_split_rows(a_bot, mode, x, y_bot, accum, alpha, e2, s2),
        );

        r1?;
        r2?;

        return Ok(());
    }

    if matches!(mode, ConjTrans::NoTrans)
        && let (Some(row_slice), Some(xs), Some(ys)) =
            (a.as_row_major_slice(), x.as_slice(), y.as_mut_slice())
    {
        gemv_row_streaming(row_slice, out_rows, k_dim, xs, ys, false, accum, alpha)?;
    } else {
        gemv(a, mode, x, y, accum, alpha)?;
    }

    Ok(())
}

/// Compute `out = Uᴴ * r` (`rank` outputs) splitting columns of `U` (`n × rank`) across lanes.
pub(super) fn parallel_gemv_u_conj_trans<T: KernelScalar>(
    u: MatrixView<'_, T>,
    r: VectorView<'_, T>,
    out: VectorViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if u.as_col_major_slice().is_some() {
        return parallel_gemv_split_cols(
            u,
            ConjTrans::ConjTrans,
            r,
            out,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        );
    }

    gemv(u, ConjTrans::ConjTrans, r, out, Accum::Replace, T::ONE)?;

    Ok(())
}

/// Compute `z += alpha * U * tmp` (`n` outputs) using SIMD `gemv` on single-lane executors and
/// parallel row-strip contiguous `axpy` when `exec.lanes() > 1` on column-major `U`.
pub(super) fn parallel_gemv_u_notrans_update<T: KernelScalar>(
    u: MatrixView<'_, T>,
    tmp: VectorView<'_, T>,
    mut z: VectorViewMut<'_, T>,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (n, r) = u.shape();

    if exec.lanes() > 1
        && n >= 128
        && n.saturating_mul(r) >= PARALLEL_GEMV_MIN_OPS
        && let (Some(u_cols), Some(tmp_s), Some(z_s)) =
            (u.as_col_major_slice(), tmp.as_slice(), z.as_mut_slice())
    {
        return parallel_col_major_axpy_update(u_cols, n, tmp_s, z_s, 0, alpha, exec, stack);
    }

    gemv(u, ConjTrans::NoTrans, tmp, z, Accum::Add, alpha)?;

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn parallel_col_major_axpy_update<T: KernelScalar>(
    u_cols: &[T],
    n: usize,
    tmp: &[T],
    z_strip: &mut [T],
    row_start: usize,
    alpha: T,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    let len = z_strip.len();

    if exec.lanes() > 1 && len >= 128 && len.saturating_mul(tmp.len()) >= PARALLEL_GEMV_MIN_OPS {
        let mid = ((len / 2) / 32).max(1) * 32;
        let mid = mid.min(len - 1);
        let (z_top, z_bot) = z_strip.split_at_mut(mid);

        let (r1, r2) = exec.join(
            stack,
            |e1, s1| {
                parallel_col_major_axpy_update(u_cols, n, tmp, z_top, row_start, alpha, e1, s1)
            },
            |e2, s2| {
                parallel_col_major_axpy_update(
                    u_cols,
                    n,
                    tmp,
                    z_bot,
                    row_start + mid,
                    alpha,
                    e2,
                    s2,
                )
            },
        );

        r1?;
        r2?;

        return Ok(());
    }

    let row_end = row_start + len;

    for (j, &coeff) in tmp.iter().enumerate() {
        let scaled = KernelScalar::mul_fast(alpha, coeff);

        if scaled != T::ZERO {
            let col_slice = &u_cols[(j * n + row_start)..(j * n + row_end)];
            axpy_contiguous(scaled, col_slice, z_strip)?;
        }
    }

    Ok(())
}
