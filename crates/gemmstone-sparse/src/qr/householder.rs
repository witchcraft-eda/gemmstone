//! Overflow-safe Householder reflector generation and Compact-WY Level-3 BLAS frontal updates.

use crate::SolveError;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm_conj, gemm_scratch_req, panel::axpy_contiguous};

use super::NONE;

/// Panel width for blocked Compact-WY Householder reflections inside a front.
pub(super) const QR_FRONT_BLOCK: usize = 32;

/// Minimum live reflectors in a panel to dispatch Compact-WY `gemm_conj`.
pub(super) const QR_WY_MIN_PANEL: usize = 4;

/// Minimum trailing columns (or RHS columns) to dispatch Compact-WY `gemm_conj`.
const QR_WY_MIN_TRAILING: usize = 8;

/// Minimum active rows in a front to dispatch Compact-WY `gemm_conj`.
pub(super) const QR_WY_MIN_ROWS: usize = 8;

/// Overflow- and underflow-safe Euclidean 2-norm of a contiguous slice `x`.
fn col_norm_scaled<T: KernelScalar>(x: &[T]) -> Result<T::Real, SolveError> {
    let mut scale = T::Real::ZERO;

    for &v in x {
        let a = v.abs();

        if !a.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if a > scale {
            scale = a;
        }
    }

    if scale == T::Real::ZERO {
        return Ok(T::Real::ZERO);
    }

    let scale_t = T::from_real(scale);
    let mut sum_sq = T::Real::ZERO;

    for &v in x {
        let s = KernelScalar::div_fast(v, scale_t);
        sum_sq = Arithmetic::mul_add(s.real(), s.real(), sum_sq);

        if !T::IS_REAL {
            sum_sq = Arithmetic::mul_add(s.imag(), s.imag(), sum_sq);
        }
    }

    let norm = scale * sum_sq.sqrt();

    if !norm.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(norm)
}

/// Generate a Householder reflector `H = I - tau * v * v^H` in place on `x` (`H x = beta * e_0`),
/// writing real `beta` into `x[0]` and normalized tail `v[1..]` into `x[1..]` (implicit `v[0] = 1`).
fn householder_vec_in_place<T: KernelScalar>(x: &mut [T]) -> Result<(T::Real, T), SolveError> {
    if x.is_empty() {
        return Ok((T::Real::ZERO, T::ZERO));
    }

    let x0 = x[0];

    if !x0.is_finite() {
        return Err(SolveError::NonFinite);
    }

    let mut tail_scale = T::Real::ZERO;

    for &xr in &x[1..] {
        let a = xr.abs();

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

    for &xr in x.iter() {
        let s = KernelScalar::div_fast(xr, fs_t);
        sum_sq = Arithmetic::mul_add(s.real(), s.real(), sum_sq);

        if !T::IS_REAL {
            sum_sq = Arithmetic::mul_add(s.imag(), s.imag(), sum_sq);
        }
    }

    let norm_s = sum_sq.sqrt();
    let norm = full_scale * norm_s;

    if !norm.is_finite() || norm == T::Real::ZERO {
        return Err(SolveError::OutOfRange);
    }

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

    for xr in &mut x[1..] {
        let xr_s = KernelScalar::div_fast(*xr, fs_t);
        let scaled = KernelScalar::div_fast(xr_s, v0_s);

        if !scaled.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        *xr = scaled;
    }

    Ok((beta, tau))
}

/// Apply a contiguous packed sequence of `taus.len()` Householder reflectors
/// `H_{k-1} ... H_0` (where reflector `p` acts on `col_slice[p..rem_m]`) to a single column.
pub(super) fn apply_packed_reflectors_to_col<T: KernelScalar>(
    packed_v: &[T],
    taus: &[T],
    rem_m: usize,
    col_slice: &mut [T],
) -> Result<(), SolveError> {
    let mut v_off = 0usize;

    for (p, &tp) in taus.iter().enumerate() {
        let tail_len = rem_m - 1 - p;
        let v_tail = &packed_v[v_off..v_off + tail_len];
        v_off += tail_len;

        if tp == T::ZERO {
            continue;
        }

        let (top, tail) = col_slice[p..rem_m]
            .split_first_mut()
            .expect("nonempty reflector subcolumn");
        let mut dot = *top;

        for (&vr, &entry) in v_tail.iter().zip(tail.iter()) {
            dot = Arithmetic::mul_add(vr.conj(), entry, dot);
        }

        let w = KernelScalar::mul_fast(tp, dot);
        let updated_top = *top - w;

        if !w.is_finite() || !updated_top.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        *top = updated_top;

        if !tail.is_empty() {
            axpy_contiguous(-w, v_tail, tail)?;

            if tail.iter().any(|entry| !entry.is_finite()) {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    Ok(())
}

/// Apply a packed panel of `taus.len()` Householder reflectors `Q_b^H = I - Y T^H Y^H` to the
/// column-major slice `mat[r0..r0 + rem_m, col_start..col_start + nc]` via Compact-WY `gemm_conj`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_packed_wy_left_col_major<T: KernelScalar>(
    packed_v: &[T],
    taus: &[T],
    rem_m: usize,
    mat_buf: &mut [T],
    mat_rows: usize,
    mat_cols: usize,
    r0: usize,
    col_start: usize,
    nc: usize,
    wy_t: &mut Vec<T>,
    wy_y: &mut Vec<T>,
    wy_w: &mut Vec<T>,
    wy_w2: &mut Vec<T>,
    gemm_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    let kb = taus.len();

    if kb == 0 || rem_m == 0 || nc == 0 {
        return Ok(());
    }

    // Materialize unit-lower-trapezoidal `Y` (`rem_m × kb`) in column-major layout.
    wy_y.clear();
    wy_y.resize(rem_m * kb, T::ZERO);
    let mut v_off = 0usize;

    for p in 0..kb {
        let tail_len = rem_m - 1 - p;
        let col_base = p * rem_m;
        wy_y[col_base + p] = T::ONE;

        if tail_len > 0 {
            wy_y[col_base + p + 1..col_base + rem_m]
                .copy_from_slice(&packed_v[v_off..v_off + tail_len]);
        }

        v_off += tail_len;
    }

    // Build upper-triangular Compact-WY factor `T` (`kb × kb`, row-major) such that
    // `Q_b = H_0^H ... H_{kb-1}^H = I - Y T Y^H` and `Q_b^H = I - Y T^H Y^H`.
    wy_t.clear();
    wy_t.resize(kb * kb, T::ZERO);

    for j in 0..kb {
        let t_jj = taus[j].conj();

        if t_jj == T::ZERO {
            continue;
        }

        let col_j = &wy_y[j * rem_m..(j + 1) * rem_m];

        for i in 0..j {
            let col_i = &wy_y[i * rem_m..(i + 1) * rem_m];
            let mut dot = col_i[j].conj();

            for r in (j + 1)..rem_m {
                dot = Arithmetic::mul_add(col_i[r].conj(), col_j[r], dot);
            }

            wy_t[i * kb + j] = dot;
        }

        let neg_tjj = -t_jj;

        for i in 0..j {
            let mut sum = T::ZERO;

            for l in i..j {
                sum = Arithmetic::mul_add(wy_t[i * kb + l], wy_t[l * kb + j], sum);
            }

            wy_t[i * kb + j] = KernelScalar::mul_fast(neg_tjj, sum);
        }

        wy_t[j * kb + j] = t_jj;
    }

    wy_w.clear();
    wy_w.resize(kb * nc, T::ZERO);
    wy_w2.clear();
    wy_w2.resize(kb * nc, T::ZERO);

    let g1 = gemm_scratch_req::<T>(kb, rem_m, nc, Executor::Seq);
    let g2 = gemm_scratch_req::<T>(kb, kb, nc, Executor::Seq);
    let g3 = gemm_scratch_req::<T>(rem_m, kb, nc, Executor::Seq);
    let need = g1.or(g2).or(g3);

    if !MemStack::new(gemm_scratch).can_hold(need) {
        *gemm_scratch = MemBuffer::new(need);
    }

    let stack = MemStack::new(gemm_scratch);
    let y_view = MatrixView::from_col_major(wy_y.as_slice(), rem_m, kb)?;
    let t_view = MatrixView::from_row_major(wy_t.as_slice(), kb, kb)?;

    let mat_view = MatrixViewMut::from_col_major(mat_buf, mat_rows, mat_cols)?;
    let c_mut = mat_view.into_slice(r0..(r0 + rem_m), col_start..(col_start + nc))?;

    // 1. W = Y^H * C (`kb × nc`)
    {
        let w_mut = MatrixViewMut::from_row_major(wy_w.as_mut_slice(), kb, nc)?;
        gemm_conj(
            y_view.transpose(),
            Conj::Yes,
            c_mut.as_view(),
            Conj::No,
            w_mut,
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    // 2. W2 = T^H * W (`kb × nc`)
    {
        let w_view = MatrixView::from_row_major(wy_w.as_slice(), kb, nc)?;
        let w2_mut = MatrixViewMut::from_row_major(wy_w2.as_mut_slice(), kb, nc)?;
        gemm_conj(
            t_view.transpose(),
            Conj::Yes,
            w_view,
            Conj::No,
            w2_mut,
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    // 3. C -= Y * W2 (`rem_m × nc`)
    {
        let w2_view = MatrixView::from_row_major(wy_w2.as_slice(), kb, nc)?;
        gemm_conj(
            y_view,
            Conj::No,
            w2_view,
            Conj::No,
            c_mut,
            Accum::Add,
            -T::ONE,
            Executor::Seq,
            stack,
        )?;
    }

    for c in col_start..(col_start + nc) {
        let col_slice = &mat_buf[c * mat_rows + r0..c * mat_rows + r0 + rem_m];

        if col_slice.iter().any(|v| !v.is_finite()) {
            return Err(SolveError::OutOfRange);
        }
    }

    Ok(())
}

/// Factor columns `col_begin..col_end` of a column-major dense front (`m_c × width_c`) using
/// blocked Compact-WY Householder reflections, updating trailing columns through `width_c`.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_front_columns<T: KernelScalar>(
    front_buf: &mut [T],
    m_c: usize,
    width_c: usize,
    col_begin: usize,
    col_end: usize,
    r_cur: &mut usize,
    col_tols: Option<&[T::Real]>,
    mut pivot_rows_out: Option<&mut [usize]>,
    v_data: &mut Vec<T>,
    tau: &mut Vec<T>,
    wy_t: &mut Vec<T>,
    wy_y: &mut Vec<T>,
    wy_w: &mut Vec<T>,
    wy_w2: &mut Vec<T>,
    gemm_scratch: &mut MemBuffer,
) -> Result<(), SolveError> {
    let mut col = col_begin;

    while col < col_end && *r_cur < m_c {
        let r0 = *r_cur;
        let rem_m = m_c - r0;
        let max_panel = QR_FRONT_BLOCK.min(col_end - col).min(rem_m);

        let panel_v_start = v_data.len();
        let panel_tau_start = tau.len();
        let mut panel_live = 0usize;
        let mut panel_end_col = col;

        for offset in 0..max_panel {
            let c = col + offset;
            panel_end_col = c + 1;

            if panel_live > 0 {
                let col_slice = &mut front_buf[c * m_c + r0..(c + 1) * m_c];
                apply_packed_reflectors_to_col(
                    &v_data[panel_v_start..],
                    &tau[panel_tau_start..panel_tau_start + panel_live],
                    rem_m,
                    col_slice,
                )?;
            }

            let row = r0 + panel_live;
            let subcol = &mut front_buf[c * m_c + row..(c + 1) * m_c];
            let norm = col_norm_scaled(subcol)?;

            let is_dead = match col_tols {
                Some(tols) => norm <= tols[c - col_begin],
                None => norm == T::Real::ZERO,
            };

            if is_dead {
                if let Some(ref mut pivs) = pivot_rows_out {
                    pivs[c - col_begin] = NONE;
                }

                break;
            }

            let (_, t_val) = householder_vec_in_place(subcol)?;
            tau.push(t_val);
            v_data.extend_from_slice(&subcol[1..]);
            // Clear the Householder reflector tail from `front_buf` (which stores the
            // reduced matrix `Q_f^H F`) so subsequent contribution-block extraction copies
            // exact zeros below the diagonal rather than reflector entries.
            subcol[1..].fill(T::ZERO);

            if let Some(ref mut pivs) = pivot_rows_out {
                pivs[c - col_begin] = row;
            }

            panel_live += 1;
        }

        if panel_live > 0 && panel_end_col < width_c {
            let trailing_cols = width_c - panel_end_col;

            if panel_live >= QR_WY_MIN_PANEL
                && trailing_cols >= QR_WY_MIN_TRAILING
                && rem_m >= QR_WY_MIN_ROWS
            {
                apply_packed_wy_left_col_major(
                    &v_data[panel_v_start..],
                    &tau[panel_tau_start..panel_tau_start + panel_live],
                    rem_m,
                    front_buf,
                    m_c,
                    width_c,
                    r0,
                    panel_end_col,
                    trailing_cols,
                    wy_t,
                    wy_y,
                    wy_w,
                    wy_w2,
                    gemm_scratch,
                )?;
            } else {
                for tc in panel_end_col..width_c {
                    let col_slice = &mut front_buf[tc * m_c + r0..(tc + 1) * m_c];
                    apply_packed_reflectors_to_col(
                        &v_data[panel_v_start..],
                        &tau[panel_tau_start..panel_tau_start + panel_live],
                        rem_m,
                        col_slice,
                    )?;
                }
            }
        }

        *r_cur += panel_live;
        col = panel_end_col;
    }

    if let Some(pivs) = pivot_rows_out {
        pivs[col - col_begin..col_end - col_begin].fill(NONE);
    }

    Ok(())
}
