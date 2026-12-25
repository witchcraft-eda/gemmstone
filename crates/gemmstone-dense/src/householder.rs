//! Canonical overflow- and subnormal-safe Householder reflectors (`LAPACK dlarfg / zlarfg`),
//! rank-1 left/right reflector updates, and Compact-WY block transformations (`Q = I - Y T Y^H`).
//!
//! Shared across `Qr`, `ColPivQr`, `Svd` (bidiagonalization), `Schur` / `GeneralizedSchur`
//! (Hessenberg reduction), and `HermitianEigen` (unitary tridiagonalization).
use crate::error::SolveError;
#[cfg(test)]
use gemmstone_core::Magnitude;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, MatrixView,
    MatrixViewMut, MemStack, StackReq, VectorView, VectorViewMut, Zero, checked_count,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req, panel::axpy_contiguous};

/// Generate a Householder reflector `H = I − τ v vᴴ` in place on `x`.
/// Returns `(β, τ)` with real `β`, implicit `v[0] = 1` and `H x = β e₀`.
///
/// Overwrites `x[0]` with `T::from_real(beta)` and `x[1..]` with `v[1..]`.
/// Note that `Hᴴ = I − conj(τ) v vᴴ`.
///
/// # Errors
/// Returns [`SolveError::NonFinite`] if `x` contains a non-finite entry, or
/// [`SolveError::OutOfRange`] if computing the norm, `beta`, `tau`, or normalized reflector tail
/// overflows or underflows out of representable range.
pub fn householder_vector<T: KernelScalar>(
    mut x: VectorViewMut<'_, T>,
) -> Result<(T::Real, T), SolveError> {
    let m = x.len();
    if m == 0 {
        return Ok((T::Real::ZERO, T::ZERO));
    }
    let x0 = x[0];
    if !x0.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let mut tail_scale = T::Real::ZERO;
    for r in 1..m {
        let a = x[r].abs();
        if !a.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if a > tail_scale {
            tail_scale = a;
        }
    }

    if tail_scale == T::Real::ZERO && x0.imag() == T::Real::ZERO {
        return Ok((x0.real(), T::ZERO));
    }

    let full_scale = tail_scale.max(x0.abs());
    if full_scale == T::Real::ZERO {
        return Ok((T::Real::ZERO, T::ZERO));
    }

    let fs_t = T::from_real(full_scale);
    let mut sum_sq = T::Real::ZERO;
    for r in 0..m {
        let s = KernelScalar::div_fast(x[r], fs_t);
        sum_sq = gemmstone_core::Arithmetic::mul_add(s.real(), s.real(), sum_sq);
        sum_sq = gemmstone_core::Arithmetic::mul_add(s.imag(), s.imag(), sum_sq);
    }
    let norm_s = sum_sq.sqrt();
    let norm = full_scale * norm_s;
    if !norm.is_finite() || norm == T::Real::ZERO {
        return Err(SolveError::OutOfRange);
    }

    // Compute in scaled space so `x0 - beta` and `beta - conj(x0)` never overflow near `MAX`.
    let beta_s = if x0.real() >= T::Real::ZERO {
        -norm_s
    } else {
        norm_s
    };
    let beta = full_scale * beta_s;
    if !beta.is_finite() {
        return Err(SolveError::OutOfRange);
    }
    let x0_s = KernelScalar::div_fast(x0, fs_t);
    let beta_s_t = T::from_real(beta_s);
    let v0_s = x0_s - beta_s_t;
    let tau = KernelScalar::div_fast(beta_s_t - x0_s.conj(), beta_s_t);
    if !tau.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    x[0] = T::from_real(beta);
    for r in 1..m {
        let xr_s = KernelScalar::div_fast(x[r], fs_t);
        let scaled = KernelScalar::div_fast(xr_s, v0_s);
        if !scaled.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        x[r] = scaled;
    }

    Ok((beta, tau))
}

/// Generate a Householder reflector on `mat[row_start..m, col]` in place, writing real `beta`
/// to `mat[(row_start, col)]` and `v[1..]` to `mat[(row_start + 1)..m, col]`, returning `tau`.
///
/// # Errors
/// Returns [`SolveError`] if `col` or `row_start..m` is out of bounds or if [`householder_vector`]
/// fails.
#[inline]
pub fn householder_column<T: KernelScalar>(
    mat: MatrixViewMut<'_, T>,
    row_start: usize,
    col: usize,
) -> Result<T, SolveError> {
    let m = mat.nrows();
    let col_vec = mat.into_column(col)?.into_slice(row_start..m)?;
    let (_, tau) = householder_vector(col_vec)?;

    Ok(tau)
}

/// Generate a right Householder reflector on row `mat[row, col_start..n]` by conjugating entries
/// before and around [`householder_vector`], writing real `beta` into `mat[(row, col_start)]`
/// and `v[1..]` into `mat[row, (col_start + 1)..n]` (with implicit `v[0] = 1`) such that
/// `mat[row, col_start..n] (I − conj(τ) v vᴴ) = [β, 0, …, 0]`.
///
/// # Errors
/// Returns [`SolveError`] if `row` or `col_start..n` is out of bounds or if [`householder_vector`]
/// fails.
pub fn householder_row_conj<T: KernelScalar>(
    mat: MatrixViewMut<'_, T>,
    row: usize,
    col_start: usize,
) -> Result<T, SolveError> {
    let n = mat.ncols();
    let mut row_vec = mat.into_row(row)?.into_slice(col_start..n)?;

    for value in row_vec.iter_mut() {
        *value = value.conj();
    }

    let (_, tau) = householder_vector(row_vec)?;

    Ok(tau)
}

/// Compute a 2- or 3-element real Householder reflector `(v, tau, alpha)` with `tau = 2 / (v^T v)`
/// mapping `x[0..nr]` to `[alpha, 0, ...]` (`(I - tau * v * v^T) * x = alpha * e_0`).
#[inline]
pub fn householder_small_real<R: KernelReal>(x: &[R; 3], nr: usize) -> ([R; 3], R, R) {
    let mut scale = x[0].abs().max(x[1].abs());
    if nr == 3 {
        scale = scale.max(x[2].abs());
    }
    if scale == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, R::ZERO);
    }
    let x0 = KernelScalar::div_fast(x[0], scale);
    let x1 = KernelScalar::div_fast(x[1], scale);
    let x2 = if nr == 3 {
        KernelScalar::div_fast(x[2], scale)
    } else {
        R::ZERO
    };
    let tail_sq = x1 * x1 + x2 * x2;
    if tail_sq == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, x[0]);
    }
    let norm = (x0 * x0 + tail_sq).sqrt();
    let beta = if x0 >= R::ZERO { -norm } else { norm };
    let v0 = x0 - beta;
    let vtv = v0 * v0 + tail_sq;
    let tau = KernelScalar::div_fast(R::from_f64(2.0), vtv);
    ([v0, x1, x2], tau, scale * beta)
}

fn check_reflector_tail(dim: usize, len: usize) -> Result<(), SolveError> {
    let expected = dim.saturating_sub(1);

    if len != expected {
        return Err(SolveError::DimensionMismatch {
            expected: (expected, 1),
            actual: (len, 1),
        });
    }

    Ok(())
}

/// Apply left rank-1 reflector `dst <- (I - coeff * v * v^H) * dst` in place, where
/// `v = [1; v_tail]` (`dst.nrows() == 1 + v_tail.len()`).
///
/// When `work.len() >= dst.ncols()`, uses a row-streaming loop that vectorizes across contiguous
/// row-major slices; otherwise falls back seamlessly to a zero-scratch column-wise update.
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `v_tail.len() != dst.nrows().saturating_sub(1)`,
/// or [`SolveError::NonFinite`] if an intermediate product or updated entry is non-finite.
pub fn apply_householder_left<T: KernelScalar>(
    v_tail: VectorView<'_, T>,
    coeff: T,
    mut dst: MatrixViewMut<'_, T>,
    work: &mut [T],
) -> Result<(), SolveError> {
    let (m, nc) = dst.shape();
    check_reflector_tail(m, v_tail.len())?;

    if coeff == T::ZERO || m == 0 || nc == 0 {
        return Ok(());
    }

    // Column-major panel: compute the dot in its original order, then update
    // adjacent output rows together. The implicit leading one stays separate.
    if dst.layout().row_stride() == 1
        && let Some(v) = v_tail.as_slice()
    {
        for j in 0..nc {
            let mut column = dst.column_mut(j)?;
            let (top, tail) = column
                .as_mut_slice()
                .expect("unit row stride")
                .split_first_mut()
                .expect("nonempty panel");
            let mut dot = *top;
            for (&vr, &entry) in v.iter().zip(tail.iter()) {
                dot = gemmstone_core::Arithmetic::mul_add(vr.conj(), entry, dot);
            }
            let w = KernelScalar::mul_fast(coeff, dot);
            let updated = *top - w;
            if !w.is_finite() || !updated.is_finite() {
                return Err(SolveError::NonFinite);
            }
            *top = updated;
            axpy_contiguous(-w, v, tail)?;
            if tail.iter().any(|entry| !entry.is_finite()) {
                return Err(SolveError::NonFinite);
            }
        }
        return Ok(());
    }

    if work.len() >= nc {
        let dots = &mut work[..nc];
        {
            let row0 = dst.as_view().row(0)?;
            if let Some(s) = row0.as_slice() {
                dots.copy_from_slice(s);
            } else {
                for (j, slot) in dots.iter_mut().enumerate() {
                    *slot = dst[(0, j)];
                }
            }
        }
        for r in 1..m {
            let vr_conj = v_tail[r - 1].conj();
            if vr_conj == T::ZERO {
                continue;
            }
            let row_r = dst.as_view().row(r)?;
            if let Some(s) = row_r.as_slice() {
                axpy_contiguous(vr_conj, s, dots)?;
            } else {
                for (j, slot) in dots.iter_mut().enumerate() {
                    *slot = gemmstone_core::Arithmetic::mul_add(vr_conj, dst[(r, j)], *slot);
                }
            }
        }
        for (j, slot) in dots.iter_mut().enumerate() {
            let w = KernelScalar::mul_fast(coeff, *slot);
            if !w.is_finite() {
                return Err(SolveError::NonFinite);
            }
            *slot = w;
            let updated = dst[(0, j)] - w;
            if !updated.is_finite() {
                return Err(SolveError::NonFinite);
            }
            dst[(0, j)] = updated;
        }
        for r in 1..m {
            let vr = v_tail[r - 1];
            if vr == T::ZERO {
                continue;
            }
            let neg_vr = -vr;
            let mut row_r = dst.row_mut(r)?;
            if let Some(s) = row_r.as_mut_slice() {
                axpy_contiguous(neg_vr, dots, s)?;
                if s.iter().any(|v| !v.is_finite()) {
                    return Err(SolveError::NonFinite);
                }
            } else {
                for (j, &w) in dots.iter().enumerate() {
                    let updated = gemmstone_core::Arithmetic::mul_add(neg_vr, w, dst[(r, j)]);
                    if !updated.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    dst[(r, j)] = updated;
                }
            }
        }
        return Ok(());
    }

    for c in 0..nc {
        let mut dot = dst[(0, c)];
        for r in 1..m {
            dot = gemmstone_core::Arithmetic::mul_add(v_tail[r - 1].conj(), dst[(r, c)], dot);
        }
        let w = KernelScalar::mul_fast(coeff, dot);
        if !w.is_finite() {
            return Err(SolveError::NonFinite);
        }
        let top = dst[(0, c)] - w;
        if !top.is_finite() {
            return Err(SolveError::NonFinite);
        }
        dst[(0, c)] = top;
        let neg_w = -w;
        for r in 1..m {
            let updated = gemmstone_core::Arithmetic::mul_add(v_tail[r - 1], neg_w, dst[(r, c)]);
            if !updated.is_finite() {
                return Err(SolveError::NonFinite);
            }
            dst[(r, c)] = updated;
        }
    }
    Ok(())
}

/// Apply right rank-1 reflector `dst <- dst * (I - coeff * v * v^H)` in place, where
/// `v = [1; v_tail]` (`dst.ncols() == 1 + v_tail.len()`).
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `v_tail.len() != dst.ncols().saturating_sub(1)`,
/// or [`SolveError::NonFinite`] if an intermediate product or updated entry is non-finite.
pub fn apply_householder_right<T: KernelScalar>(
    v_tail: VectorView<'_, T>,
    coeff: T,
    mut dst: MatrixViewMut<'_, T>,
) -> Result<(), SolveError> {
    let (m, n) = dst.shape();
    check_reflector_tail(n, v_tail.len())?;

    if coeff == T::ZERO || m == 0 || n == 0 {
        return Ok(());
    }

    for r in 0..m {
        let mut dot = dst[(r, 0)];
        for c in 1..n {
            dot = gemmstone_core::Arithmetic::mul_add(dst[(r, c)], v_tail[c - 1], dot);
        }
        let w = KernelScalar::mul_fast(coeff, dot);
        if !w.is_finite() {
            return Err(SolveError::NonFinite);
        }
        let first = dst[(r, 0)] - w;
        if !first.is_finite() {
            return Err(SolveError::NonFinite);
        }
        dst[(r, 0)] = first;
        let neg_w = -w;
        for c in 1..n {
            let updated =
                gemmstone_core::Arithmetic::mul_add(neg_w, v_tail[c - 1].conj(), dst[(r, c)]);
            if !updated.is_finite() {
                return Err(SolveError::NonFinite);
            }
            dst[(r, c)] = updated;
        }
    }
    Ok(())
}

/// Scratch memory required for [`apply_wy_block_left`] on a `rem_m × kb` reflector panel
/// updating a `rem_m × nc` trailing matrix.
pub fn wy_scratch_req<T: KernelScalar>(
    rem_m: usize,
    kb: usize,
    nc: usize,
    exec: Executor<'_>,
) -> StackReq {
    let t_req = StackReq::new_aligned::<T>(kb.saturating_mul(kb), LANE_ALIGN);
    let y_req = StackReq::new_aligned::<T>(rem_m.saturating_mul(kb), LANE_ALIGN);
    let w_req = StackReq::new_aligned::<T>(kb.saturating_mul(nc), LANE_ALIGN);
    let w2_req = StackReq::new_aligned::<T>(kb.saturating_mul(nc), LANE_ALIGN);
    let g1 = gemm_scratch_req::<T>(kb, rem_m, nc, exec);
    let g2 = gemm_scratch_req::<T>(kb, kb, nc, exec);
    let g3 = gemm_scratch_req::<T>(rem_m, kb, nc, exec);
    t_req
        .and(y_req)
        .and(w_req)
        .and(w2_req)
        .and(g1.or(g2).or(g3))
}

/// Build the `kb × kb` upper-triangular Compact-WY factor `T` (row-major in `t_buf`)
/// such that `Q_b = H_0^H ... H_{kb-1}^H = I - Y * T * Y^H` and `Q_b^H = I - Y * T^H * Y^H`.
///
/// The panel needs at least `kb` rows and columns, `tau` needs `kb` coefficients
/// and `t_buf` needs `kb * kb` entries. Sizes are checked before writing.
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `panel`, `tau`, or `t_buf` is smaller than
/// required for `kb`, or [`SolveError::OutOfRange`] if `kb * kb` overflows `usize`.
pub fn build_wy_t<T: KernelScalar>(
    panel: MatrixView<'_, T>,
    tau: &[T],
    t_buf: &mut [T],
    kb: usize,
) -> Result<(), SolveError> {
    validate_wy_panel(panel, tau, kb)?;
    let elements = checked_count(kb, kb)?;
    if t_buf.len() < elements {
        return Err(SolveError::DimensionMismatch {
            expected: (elements, 1),
            actual: (t_buf.len(), 1),
        });
    }

    let rem_m = panel.nrows();
    t_buf[..elements].fill(T::ZERO);

    for j in 0..kb {
        let t_jj = tau[j].conj();
        if t_jj == T::ZERO {
            continue;
        }
        for i in 0..j {
            let mut dot = panel[(j, i)].conj();
            for r in (j + 1)..rem_m {
                dot = gemmstone_core::Arithmetic::mul_add(panel[(r, i)].conj(), panel[(r, j)], dot);
            }
            t_buf[i * kb + j] = dot;
        }
        let neg_tjj = -t_jj;
        for i in 0..j {
            let mut sum = T::ZERO;
            for l in i..j {
                sum =
                    gemmstone_core::Arithmetic::mul_add(t_buf[i * kb + l], t_buf[l * kb + j], sum);
            }
            t_buf[i * kb + j] = KernelScalar::mul_fast(neg_tjj, sum);
        }
        t_buf[j * kb + j] = t_jj;
    }

    Ok(())
}

fn validate_wy_panel<T>(panel: MatrixView<'_, T>, tau: &[T], kb: usize) -> Result<(), SolveError> {
    if panel.nrows() < kb || panel.ncols() < kb {
        return Err(SolveError::DimensionMismatch {
            expected: (kb, kb),
            actual: panel.shape(),
        });
    }

    if tau.len() < kb {
        return Err(SolveError::DimensionMismatch {
            expected: (kb, 1),
            actual: (tau.len(), 1),
        });
    }

    Ok(())
}

/// Apply Compact-WY block reflector `Q_b^H = I - Y * T^H * Y^H` (`conj_trans == true`) or
/// `Q_b = I - Y * T * Y^H` (`conj_trans == false`) from the left to `dst` (`rem_m × nc`),
/// dispatching all block products through [`gemmstone_kernels::gemm`] / [`gemmstone_kernels::gemm_conj`] with `exec`.
///
/// # Errors
/// Returns [`SolveError`] if `panel`, `tau`, or `dst` dimensions are incompatible, `stack` is
/// smaller than [`wy_scratch_req`], execution is cancelled, or an underlying GEMM kernel fails.
pub fn apply_wy_block_left<T: KernelScalar>(
    panel: MatrixView<'_, T>,
    tau: &[T],
    dst: MatrixViewMut<'_, T>,
    conj_trans: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let rem_m = panel.nrows();
    let kb = panel.ncols();
    let nc = dst.ncols();
    exec.check_cancelled()?;
    if dst.nrows() != rem_m {
        return Err(SolveError::DimensionMismatch {
            expected: (rem_m, nc),
            actual: dst.shape(),
        });
    }
    validate_wy_panel(panel, tau, kb)?;

    if rem_m == 0 || kb == 0 || nc == 0 {
        return Ok(());
    }

    let mut scratch = gemmstone_core::Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(wy_scratch_req::<T>(rem_m, kb, nc, exec))?;
    let (mut t_buf, stack) = stack.make_aligned_with::<T>(kb * kb, LANE_ALIGN, |_| T::ZERO);
    build_wy_t(panel, tau, &mut t_buf, kb)?;

    // Materialize unit-lower-triangular Y (`rem_m × kb`)
    let (y_buf, stack) = stack.make_aligned_with::<T>(rem_m * kb, LANE_ALIGN, |idx| {
        let r = idx / kb;
        let c = idx % kb;
        if r > c {
            panel[(r, c)]
        } else if r == c {
            T::ONE
        } else {
            T::ZERO
        }
    });
    let y_view = MatrixView::from_row_major(&y_buf, rem_m, kb)?;

    let (mut w_buf, stack) = stack.make_aligned_with::<T>(kb * nc, LANE_ALIGN, |_| T::ZERO);
    let (mut w2_buf, stack) = stack.make_aligned_with::<T>(kb * nc, LANE_ALIGN, |_| T::ZERO);

    // 1. W = Y^H * C (`kb × nc`)
    {
        let w_mut = MatrixViewMut::from_row_major(&mut w_buf, kb, nc)?;
        gemm_conj(
            y_view.transpose(),
            Conj::Yes,
            dst.as_view(),
            Conj::No,
            w_mut,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    // 2. W2 = (T^H if conj_trans else T) * W (`kb × nc`)
    {
        let t_view = MatrixView::from_row_major(&t_buf, kb, kb)?;
        let w_view = MatrixView::from_row_major(&w_buf, kb, nc)?;
        let w2_mut = MatrixViewMut::from_row_major(&mut w2_buf, kb, nc)?;
        let (t_op, conj_t) = if conj_trans {
            (t_view.transpose(), Conj::Yes)
        } else {
            (t_view, Conj::No)
        };
        gemm_conj(
            t_op,
            conj_t,
            w_view,
            Conj::No,
            w2_mut,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    // 3. C -= Y * W2 (`rem_m × nc`)
    let w2_view = MatrixView::from_row_major(&w2_buf, kb, nc)?;
    gemm(y_view, w2_view, dst, Accum::Add, -T::ONE, exec, stack)?;

    Ok(())
}

/// Apply a sequence of `factors.ncols()` Householder reflectors stored below the diagonal of
/// `factors` (`m × n_refl`) with scalars `tau[0..n_refl]` from the left to `dst` (`m × nc`),
/// using Compact-WY panels of width `nb` when `use_wy` is set and `stack` holds the workspace,
/// falling back seamlessly to unblocked rank-1 updates otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_wy_sequence_left<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut dst: MatrixViewMut<'_, T>,
    conj_trans: bool,
    nb: usize,
    use_wy: bool,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n_refl) = factors.shape();
    let nc = dst.ncols();
    if m == 0 || n_refl == 0 || nc == 0 {
        return Ok(());
    }
    let block = nb.max(1).min(n_refl);
    if use_wy && stack.can_hold(wy_scratch_req::<T>(m, block, nc, exec)) {
        if conj_trans {
            for k in (0..n_refl).step_by(block) {
                let kb = block.min(n_refl - k);
                let panel = factors.slice(k..m, k..(k + kb))?;
                let dst_sub = dst.slice_mut(k..m, 0..nc)?;
                apply_wy_block_left(panel, &tau[k..(k + kb)], dst_sub, true, exec, stack)?;
            }
        } else {
            let num_blocks = n_refl.div_ceil(block);
            for b in (0..num_blocks).rev() {
                let k = b * block;
                let kb = block.min(n_refl - k);
                let panel = factors.slice(k..m, k..(k + kb))?;
                let dst_sub = dst.slice_mut(k..m, 0..nc)?;
                apply_wy_block_left(panel, &tau[k..(k + kb)], dst_sub, false, exec, stack)?;
            }
        }
        return Ok(());
    }

    let work_req = StackReq::new_aligned::<T>(nc, LANE_ALIGN);
    if stack.can_hold(work_req) {
        let (mut work, _) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);
        apply_unblocked_sequence_left(factors, &tau[..n_refl], dst, conj_trans, &mut work)
    } else {
        apply_unblocked_sequence_left(factors, &tau[..n_refl], dst, conj_trans, &mut [])
    }
}

fn apply_unblocked_sequence_left<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    tau: &[T],
    mut dst: MatrixViewMut<'_, T>,
    conj_trans: bool,
    work: &mut [T],
) -> Result<(), SolveError> {
    let (m, n_refl) = factors.shape();
    let nc = dst.ncols();
    if conj_trans {
        for (k, &tk) in tau.iter().enumerate().take(n_refl) {
            if tk != T::ZERO {
                let v_tail = factors.slice((k + 1)..m, k..(k + 1))?.column(0)?;
                let dst_sub = dst.slice_mut(k..m, 0..nc)?;
                apply_householder_left(v_tail, tk, dst_sub, work)?;
            }
        }
    } else {
        for k in (0..n_refl).rev() {
            let tk_conj = tau[k].conj();
            if tk_conj != T::ZERO {
                let v_tail = factors.slice((k + 1)..m, k..(k + 1))?.column(0)?;
                let dst_sub = dst.slice_mut(k..m, 0..nc)?;
                apply_householder_left(v_tail, tk_conj, dst_sub, work)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mat::Mat;
    use gemmstone_core::{Complex, MemBuffer};

    #[test]
    fn householder_complex_left_right_and_compact_wy_match() {
        let m = 7;
        let kb = 3;
        let nc = 4;
        let mut panel = Mat::from_fn(m, kb, |r, c| {
            Complex::from_cartesian((r as f64) * 0.7 - (c as f64), (c as f64) * 0.5 + 0.3)
        });
        let mut tau = [Complex::ZERO; 3];
        let mut work = [Complex::ZERO; 7];
        for (k, coeff) in tau.iter_mut().enumerate() {
            *coeff = householder_column(panel.view_mut(), k, k).unwrap();
            if k + 1 < kb {
                let (left, right) = panel.view_mut().split_at_columns(k + 1).unwrap();
                let v_tail = left
                    .as_view()
                    .slice((k + 1)..m, k..(k + 1))
                    .unwrap()
                    .column(0)
                    .unwrap();
                let dst = right.into_slice(k..m, 0..(kb - k - 1)).unwrap();
                apply_householder_left(v_tail, *coeff, dst, &mut work).unwrap();
            }
        }

        let probe = Mat::from_fn(m, nc, |r, c| {
            Complex::from_cartesian(((r * 3 + c) as f64) * 0.25, -((r + c * 2) as f64) * 0.2)
        });
        let mut c_unblk = probe.clone();
        for (k, &coeff) in tau.iter().enumerate() {
            let v_tail = panel
                .view()
                .slice((k + 1)..m, k..(k + 1))
                .unwrap()
                .column(0)
                .unwrap();
            let dst = c_unblk.view_mut().into_slice(k..m, 0..nc).unwrap();
            apply_householder_left(v_tail, coeff, dst, &mut work).unwrap();
        }

        let mut c_wy = probe;
        let mut buf = MemBuffer::new(wy_scratch_req::<Complex<f64>>(m, kb, nc, Executor::Seq));
        apply_wy_block_left(
            panel.view(),
            &tau,
            c_wy.view_mut(),
            true,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        for r in 0..m {
            for c in 0..nc {
                assert!(
                    (c_unblk[(r, c)] - c_wy[(r, c)]).abs() < 1e-13,
                    "mismatch at ({r},{c}): {:?} vs {:?}",
                    c_unblk[(r, c)],
                    c_wy[(r, c)]
                );
            }
        }
    }
}
