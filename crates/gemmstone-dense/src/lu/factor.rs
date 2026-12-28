use super::{LU_BLOCK, Lu};
use crate::equilibrate::{RUIZ_MAX_SWEEPS, div_entry_field, div_entry_scale};
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::trsm::trsm;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, Magnitude, MatrixViewMut, MemStack, One,
    Zero,
};
use gemmstone_kernels::{Accum, gemm};

#[inline]
pub(super) fn safe_inv_diag_from<T: KernelScalar>(diag: T, inv_diag: T) -> T {
    if !inv_diag.is_finite() || inv_diag == T::ZERO {
        return T::ZERO;
    }

    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let diag_max = diag.real().abs().max(diag.imag().abs());
    let inv_max = inv_diag.real().abs().max(inv_diag.imag().abs());

    if diag_max >= min_norm && inv_max >= min_norm {
        inv_diag
    } else {
        T::ZERO
    }
}

pub(super) fn equilibrate_rect_nonzero_lines<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    row_scales: &mut [T::Real],
    col_scales: &mut [T::Real],
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();

    for i in 0..m {
        for j in 0..n {
            if !mat[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    row_scales.fill(T::Real::ONE);
    col_scales.fill(T::Real::ONE);

    if m == 0 || n == 0 {
        return Ok(());
    }

    for _ in 0..RUIZ_MAX_SWEEPS {
        let mut changed = false;

        for (i, r_scale) in row_scales.iter_mut().enumerate() {
            let mut rmax = T::Real::ZERO;

            for j in 0..n {
                let a = mat[(i, j)].abs();

                if a > rmax {
                    rmax = a;
                }
            }

            if rmax == T::Real::ZERO {
                continue;
            }

            let dr = rmax.sqrt();

            if dr != T::Real::ONE && dr.is_finite() && dr > T::Real::ZERO {
                changed = true;
                let next_rs = *r_scale * dr;

                if !next_rs.is_finite() || next_rs == T::Real::ZERO {
                    return Err(SolveError::OutOfRange);
                }

                *r_scale = next_rs;

                for j in 0..n {
                    mat[(i, j)] = div_entry_scale(mat[(i, j)], dr)?;
                }
            }
        }

        for (j, c_scale) in col_scales.iter_mut().enumerate() {
            let mut cmax = T::Real::ZERO;

            for i in 0..m {
                let a = mat[(i, j)].abs();

                if a > cmax {
                    cmax = a;
                }
            }

            if cmax == T::Real::ZERO {
                continue;
            }

            let dc = cmax.sqrt();

            if dc != T::Real::ONE && dc.is_finite() && dc > T::Real::ZERO {
                changed = true;
                let next_cs = *c_scale * dc;

                if !next_cs.is_finite() || next_cs == T::Real::ZERO {
                    return Err(SolveError::OutOfRange);
                }

                *c_scale = next_cs;

                for i in 0..m {
                    mat[(i, j)] = div_entry_scale(mat[(i, j)], dc)?;
                }
            }
        }

        if !changed {
            break;
        }
    }

    for (i, r_scale) in row_scales.iter_mut().enumerate() {
        let mut rmax = T::Real::ZERO;

        for j in 0..n {
            let a = mat[(i, j)].abs();

            if a > rmax {
                rmax = a;
            }
        }

        if rmax == T::Real::ZERO || rmax == T::Real::ONE {
            continue;
        }

        let next_rs = *r_scale * rmax;

        if !next_rs.is_finite() || next_rs == T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }

        *r_scale = next_rs;

        for j in 0..n {
            mat[(i, j)] = div_entry_scale(mat[(i, j)], rmax)?;
        }
    }

    for (j, c_scale) in col_scales.iter_mut().enumerate() {
        let mut cmax = T::Real::ZERO;

        for i in 0..m {
            let a = mat[(i, j)].abs();

            if a > cmax {
                cmax = a;
            }
        }

        if cmax == T::Real::ZERO || cmax == T::Real::ONE {
            continue;
        }

        let next_cs = *c_scale * cmax;

        if !next_cs.is_finite() || next_cs == T::Real::ZERO {
            return Err(SolveError::OutOfRange);
        }

        *c_scale = next_cs;

        for i in 0..m {
            mat[(i, j)] = div_entry_scale(mat[(i, j)], cmax)?;
        }
    }

    Ok(())
}

pub(super) fn factor_in_place_inner<T: KernelScalar>(
    mat: MatrixViewMut<'_, T>,
    row_perm: &mut [usize],
    u_inv_diag: Option<&mut [T]>,
    equilibrated: bool,
    pivot_tol: Option<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    for (i, slot) in row_perm.iter_mut().enumerate() {
        *slot = i;
    }

    if k == 0 {
        return Ok(());
    }

    // Validate finiteness and determine scale-appropriate singularity threshold
    // in the matrix's contiguous layout order (using `abs_sq` for complex to avoid `m*n` `hypot`s).
    let mut max_norm = T::Real::ZERO;

    if mat.layout().row_stride() == 1 {
        let view = mat.as_view();

        if T::IS_REAL {
            for j in 0..n {
                let col = view.column(j)?.as_slice().expect("unit row stride column");

                for &v in col {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    let a = v.real().abs();

                    if a > max_norm {
                        max_norm = a;
                    }
                }
            }
        } else {
            let mut max_sq = T::Real::ZERO;
            let mut any_nonzero = false;

            for j in 0..n {
                let col = view.column(j)?.as_slice().expect("unit row stride column");

                for &v in col {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    if v != T::ZERO {
                        any_nonzero = true;
                        let sq = v.abs_sq();

                        if sq > max_sq || !sq.is_finite() {
                            max_sq = sq;
                        }
                    }
                }
            }

            let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);

            if !any_nonzero {
                max_norm = T::Real::ZERO;
            } else if max_sq.is_finite() && max_sq >= min_sq {
                max_norm = max_sq.sqrt();
            } else {
                for j in 0..n {
                    let col = view.column(j)?.as_slice().expect("unit row stride column");

                    for &v in col {
                        let a = v.abs();

                        if a > max_norm {
                            max_norm = a;
                        }
                    }
                }
            }
        }
    } else {
        for i in 0..m {
            for j in 0..n {
                let v = mat[(i, j)];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let a = v.abs();

                if a > max_norm {
                    max_norm = a;
                }
            }
        }
    }

    if max_norm == T::Real::ZERO {
        return Err(SolveError::singular(0));
    }

    let tolerance = if let Some(tol) = pivot_tol {
        tol
    } else {
        let factor_scale =
            T::Real::from_usize(m.max(n).saturating_mul(8)).ok_or(SolveError::OutOfRange)?;

        if equilibrated {
            T::Real::EPSILON * factor_scale
        } else {
            T::Real::EPSILON * factor_scale * max_norm
        }
    };

    if n <= LU_BLOCK || !stack.can_hold(Lu::<T>::factor_rect_scratch_req(m, n, exec)) {
        return lu_unblocked_panel(mat, k, row_perm, None, u_inv_diag, tolerance);
    }

    lu_blocked(mat, row_perm, u_inv_diag, tolerance, exec, stack)
}

fn lu_blocked<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    row_perm: &mut [usize],
    mut u_inv_diag: Option<&mut [T]>,
    tolerance: T::Real,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);
    let nb = LU_BLOCK.min(k);
    let (mut panel_pivs, stack) = stack.make_with::<usize>(nb, |_| 0);

    for step in (0..k).step_by(LU_BLOCK) {
        exec.check_cancelled()?;
        let kb = LU_BLOCK.min(k - step);

        // 1. Factorize panel A[step..m, step..step+kb] with partial pivoting, recording local swaps.
        {
            let panel = mat.slice_mut(step..m, step..step + kb)?;
            let inv_slice = u_inv_diag
                .as_deref_mut()
                .map(|inv| &mut inv[step..step + kb]);
            lu_unblocked_panel(
                panel,
                kb,
                &mut row_perm[step..m],
                Some(&mut panel_pivs[..kb]),
                inv_slice,
                tolerance,
            )
            .map_err(|e| e.map_pivot(|j| step + j))?;
        }

        // 2. Apply panel row swaps to left columns 0..step and trailing columns step+kb..n
        //    column-by-column when column-major so each column stays cache-resident.
        if mat.layout().row_stride() == 1 {
            for c in (0..step).chain((step + kb)..n) {
                let mut col_view = mat.column_mut(c)?;
                let col_slice = col_view.as_mut_slice().expect("unit row stride column");

                for (j, &piv_rel) in panel_pivs[..kb].iter().enumerate() {
                    if piv_rel != j {
                        col_slice.swap(step + j, step + piv_rel);
                    }
                }
            }
        } else {
            for (j, &piv_rel) in panel_pivs[..kb].iter().enumerate() {
                if piv_rel != j {
                    let r1 = step + j;
                    let r2 = step + piv_rel;

                    for c in 0..step {
                        let tmp = mat[(r1, c)];
                        mat[(r1, c)] = mat[(r2, c)];
                        mat[(r2, c)] = tmp;
                    }

                    for c in (step + kb)..n {
                        let tmp = mat[(r1, c)];
                        mat[(r1, c)] = mat[(r2, c)];
                        mat[(r2, c)] = tmp;
                    }
                }
            }
        }

        // 3. Solve L11 * U12 = A12 and update Schur complement A22 -= L21 * U12.
        if step + kb < n {
            let (_, mut bottom_right) = mat.reborrow().split_at_rows(step)?;
            let (mut top_strip, mut bot_strip) = bottom_right.reborrow().split_at_rows(kb)?;

            // Top strip: [A10 | L11\U11 | A12]
            let (_, mut top_active) = top_strip.reborrow().split_at_columns(step)?;
            let (l11_mut, mut a12) = top_active.reborrow().split_at_columns(kb)?;
            let l11 = l11_mut.as_view();

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                l11,
                a12.reborrow(),
                exec,
                stack,
            )?;

            // Bottom strip: [A20 | L21 | A22] (present when rows remain below the panel).
            if step + kb < m {
                let (_, mut bot_active) = bot_strip.reborrow().split_at_columns(step)?;
                let (l21_mut, a22) = bot_active.reborrow().split_at_columns(kb)?;
                let l21 = l21_mut.as_view();

                gemm(l21, a12.as_view(), a22, Accum::Add, -T::ONE, exec, stack)?;
            }
        }
    }

    Ok(())
}

/// Unblocked partial-pivoting LU on an `m × cols` panel (`width <= m.min(cols)`).
fn lu_unblocked_panel<T: KernelScalar>(
    mut panel: MatrixViewMut<'_, T>,
    width: usize,
    row_perm: &mut [usize],
    mut local_swaps: Option<&mut [usize]>,
    mut u_inv_diag: Option<&mut [T]>,
    tolerance: T::Real,
) -> Result<(), SolveError> {
    let m = panel.nrows();
    let cols = panel.ncols();
    debug_assert!(width <= m && width <= cols);

    // Fast stride-1 column-major path: pivot search, multiplier scaling, and trailing rank-1
    // updates all stream contiguously down each column with zero inner-loop finiteness branches
    // so LLVM vectorizes the O(n³) rank-1 AXPY updates to NEON.
    if panel.layout().row_stride() == 1 {
        let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
        let tol_sq = tolerance * tolerance;
        let tol_sq_ok = tolerance == T::Real::ZERO || (tol_sq.is_finite() && tol_sq >= min_sq);

        for j in 0..width {
            let mut pivot_row = j;
            let mut pivot_abs = T::Real::ZERO;

            {
                let col_j = panel
                    .as_view()
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");

                if T::IS_REAL {
                    for (offset, &v) in col_j[j..m].iter().enumerate() {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let a = v.real().abs();

                        if a > pivot_abs {
                            pivot_abs = a;
                            pivot_row = j + offset;
                        }
                    }

                    if pivot_abs <= tolerance {
                        return Err(SolveError::singular(j));
                    }
                } else {
                    let mut pivot_sq = T::Real::ZERO;
                    let mut need_exact = !tol_sq_ok;

                    for (offset, &v) in col_j[j..m].iter().enumerate() {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        let sq = v.abs_sq();

                        if !sq.is_finite() {
                            need_exact = true;
                        } else if sq > pivot_sq {
                            pivot_sq = sq;
                            pivot_row = j + offset;
                        }
                    }

                    if !need_exact && pivot_sq >= min_sq {
                        if pivot_sq <= tol_sq {
                            return Err(SolveError::singular(j));
                        }
                    } else {
                        pivot_row = j;

                        for (offset, &v) in col_j[j..m].iter().enumerate() {
                            let a = v.abs();

                            if a > pivot_abs {
                                pivot_abs = a;
                                pivot_row = j + offset;
                            }
                        }

                        if pivot_abs <= tolerance {
                            return Err(SolveError::singular(j));
                        }
                    }
                }
            }

            if let Some(swaps) = local_swaps.as_deref_mut() {
                swaps[j] = pivot_row;
            }

            if pivot_row != j {
                row_perm.swap(j, pivot_row);

                for c in 0..cols {
                    let mut col_c = panel.column_mut(c)?;
                    col_c
                        .as_mut_slice()
                        .expect("unit row stride column")
                        .swap(j, pivot_row);
                }
            }

            {
                let mut col_j_view = panel.column_mut(j)?;
                let col_j = col_j_view.as_mut_slice().expect("unit row stride column");
                let pivot = col_j[j];
                let inv_piv = KernelScalar::div_fast(T::ONE, pivot);
                let safe_inv = safe_inv_diag_from(pivot, inv_piv);

                if let Some(inv_out) = u_inv_diag.as_deref_mut() {
                    inv_out[j] = safe_inv;
                }

                if safe_inv != T::ZERO {
                    for v in &mut col_j[j + 1..m] {
                        *v = KernelScalar::mul_fast(*v, safe_inv);
                    }
                } else {
                    for v in &mut col_j[j + 1..m] {
                        *v = div_entry_field(*v, pivot)?;
                    }
                }
            }

            if j + 1 < cols && j + 1 < m {
                let (left_part, mut right_part) = panel.reborrow().split_at_columns(j + 1)?;
                let l_col = &left_part
                    .as_view()
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column")[j + 1..m];

                for c_rel in 0..right_part.ncols() {
                    let mut col_c_view = right_part.column_mut(c_rel)?;
                    let col_c = col_c_view.as_mut_slice().expect("unit row stride column");
                    let u_jc = col_c[j];

                    if u_jc == T::ZERO {
                        continue;
                    }

                    let neg_u = -u_jc;

                    for (dst, &l_rj) in col_c[j + 1..m].iter_mut().zip(l_col.iter()) {
                        *dst = Arithmetic::mul_add(neg_u, l_rj, *dst);
                    }
                }
            }
        }

        return Ok(());
    }

    for j in 0..width {
        let mut pivot_row = j;
        let mut pivot_abs = T::Real::ZERO;

        for r in j..m {
            let v = panel[(r, j)];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let a = v.abs();

            if a > pivot_abs {
                pivot_abs = a;
                pivot_row = r;
            }
        }

        if pivot_abs <= tolerance {
            return Err(SolveError::singular(j));
        }

        if let Some(swaps) = local_swaps.as_deref_mut() {
            swaps[j] = pivot_row;
        }

        if pivot_row != j {
            row_perm.swap(j, pivot_row);

            for c in 0..cols {
                let tmp = panel[(j, c)];
                panel[(j, c)] = panel[(pivot_row, c)];
                panel[(pivot_row, c)] = tmp;
            }
        }

        let pivot = panel[(j, j)];

        if let Some(inv_out) = u_inv_diag.as_deref_mut() {
            inv_out[j] = safe_inv_diag_from(pivot, KernelScalar::div_fast(T::ONE, pivot));
        }

        for r in (j + 1)..m {
            let factor = div_entry_field(panel[(r, j)], pivot)?;
            panel[(r, j)] = factor;
            let neg_factor = -factor;

            for c in (j + 1)..cols {
                let pv = panel[(j, c)];
                let updated = Arithmetic::mul_add(neg_factor, pv, panel[(r, c)]);

                if !updated.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                panel[(r, c)] = updated;
            }
        }
    }

    Ok(())
}
