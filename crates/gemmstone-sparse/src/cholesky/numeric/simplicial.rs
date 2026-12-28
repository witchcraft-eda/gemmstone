//! Simplicial Cholesky (`L Lᴴ`) elimination-tree factorization kernels.

use super::gather_entry_value;
use crate::cholesky::symbolic::{EtreeTask, SymbolicCholesky, ereach_row_shifted};
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, Magnitude, MemStack, SolveError, Zero,
};

/// Factor a closed contiguous column range `[col_start..col_end)` of `SparseCholesky` inside
/// slices shifted by `base_col` (`base_col <= col_start`), preserving exact sequential reduction
/// order with zero heap allocations.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_chol_range<T: KernelScalar, I: SparseIndex>(
    col_start: usize,
    col_end: usize,
    base_col: usize,
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    l_diag: &mut [T::Real],
    l_values: &mut [T],
    y: &mut [T],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
    col_cursor: &mut [usize],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let val_base = symbolic.l_col_ptrs[base_col];
    let slice_len = flag.len();
    let l_rows = symbolic.l_row_indices();

    for k in col_start..col_end {
        if k.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
        let mut b_kk = T::ZERO;
        let mut saw_diag = false;

        for entry in b_slice {
            let row = entry.row.to_usize();
            let v = gather_entry_value(vals, entry);
            if row == k {
                b_kk = v;
                saw_diag = true;
            } else {
                y[row - base_col] = v;
            }
        }

        if !saw_diag {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
        let b_re = b_kk.real();
        if b_re <= T::Real::ZERO {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
        if b_kk.imag() != T::Real::ZERO {
            let local_scale = local_a_scale[k].max(b_re);
            let imag_tol = eps_imag_scale * local_scale;
            if b_kk.imag().abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }

        let top = ereach_row_shifted(
            k,
            base_col,
            b_slice,
            symbolic.etree_raw(),
            flag,
            reach_tmp,
            s_stack,
        );

        let mut d_k = b_re;
        for &j in &s_stack[top..slice_len] {
            let j_loc = j - base_col;
            let yj = y[j_loc];
            y[j_loc] = T::ZERO;

            let dj = l_diag[j_loc];
            let l_kj_conj = KernelScalar::div_fast(yj, T::from_real(dj));
            if !l_kj_conj.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let neg_lkj_conj = -l_kj_conj;
            let col_end_pos = col_cursor[j_loc];
            for pos in symbolic.l_col_ptrs[j]..col_end_pos {
                let i = l_rows[pos].to_usize();
                y[i - base_col] =
                    Arithmetic::mul_add(l_values[pos - val_base], neg_lkj_conj, y[i - base_col]);
            }

            let l_kj = l_kj_conj.conj();
            l_values[col_end_pos - val_base] = l_kj;
            col_cursor[j_loc] = col_end_pos + 1;

            d_k -= l_kj.abs_sq();
            if !d_k.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        if d_k <= T::Real::ZERO {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
        let l_kk = d_k.sqrt();
        if !l_kk.is_finite() || l_kk == T::Real::ZERO {
            return Err(SolveError::not_positive_definite(symbolic.perm()[k]));
        }
        l_diag[k - base_col] = l_kk;
    }

    Ok(())
}

/// Recursively execute an elimination-tree fork-join plan over disjoint slices of `l_diag`,
/// `l_values`, and scratch buffers using `Executor::join` under `#![forbid(unsafe_code)]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_chol_node<T: KernelScalar, I: SparseIndex>(
    node_idx: usize,
    base_col: usize,
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    l_diag: &mut [T::Real],
    l_values: &mut [T],
    y: &mut [T],
    flag: &mut [usize],
    reach_tmp: &mut [usize],
    s_stack: &mut [usize],
    col_cursor: &mut [usize],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    match symbolic.etree_plan().nodes[node_idx] {
        EtreeTask::Seq { start, end } => factor_chol_range(
            start,
            end,
            base_col,
            vals,
            symbolic,
            local_a_scale,
            eps_imag_scale,
            l_diag,
            l_values,
            y,
            flag,
            reach_tmp,
            s_stack,
            col_cursor,
            exec,
        ),
        EtreeTask::Fork {
            left,
            right,
            start,
            mid,
            sep,
            end,
        } => {
            if exec.lanes() <= 1 {
                return factor_chol_range(
                    start,
                    end,
                    base_col,
                    vals,
                    symbolic,
                    local_a_scale,
                    eps_imag_scale,
                    l_diag,
                    l_values,
                    y,
                    flag,
                    reach_tmp,
                    s_stack,
                    col_cursor,
                    exec,
                );
            }

            debug_assert_eq!(start, base_col);
            let left_len = mid - start;
            let right_len = sep - mid;
            let val_base = symbolic.l_col_ptrs[start];
            let l_val_mid = symbolic.l_col_ptrs[mid] - val_base;
            let l_val_sep = symbolic.l_col_ptrs[sep] - val_base;

            {
                let (l_diag_l, rem) = l_diag.split_at_mut(left_len);
                let (l_diag_r, _) = rem.split_at_mut(right_len);

                let (l_val_l, rem) = l_values.split_at_mut(l_val_mid);
                let (l_val_r, _) = rem.split_at_mut(l_val_sep - l_val_mid);

                let (y_l, rem) = y.split_at_mut(left_len);
                let (y_r, _) = rem.split_at_mut(right_len);

                let (flag_l, rem) = flag.split_at_mut(left_len);
                let (flag_r, _) = rem.split_at_mut(right_len);

                let (reach_l, rem) = reach_tmp.split_at_mut(left_len);
                let (reach_r, _) = rem.split_at_mut(right_len);

                let (s_stack_l, rem) = s_stack.split_at_mut(left_len);
                let (s_stack_r, _) = rem.split_at_mut(right_len);

                let (cur_l, rem) = col_cursor.split_at_mut(left_len);
                let (cur_r, _) = rem.split_at_mut(right_len);

                let (res_l, res_r) = exec.join(
                    MemStack::new(&mut []),
                    |el, _| {
                        factor_chol_node(
                            left,
                            start,
                            vals,
                            symbolic,
                            local_a_scale,
                            eps_imag_scale,
                            l_diag_l,
                            l_val_l,
                            y_l,
                            flag_l,
                            reach_l,
                            s_stack_l,
                            cur_l,
                            el,
                        )
                    },
                    |er, _| {
                        factor_chol_node(
                            right,
                            mid,
                            vals,
                            symbolic,
                            local_a_scale,
                            eps_imag_scale,
                            l_diag_r,
                            l_val_r,
                            y_r,
                            flag_r,
                            reach_r,
                            s_stack_r,
                            cur_r,
                            er,
                        )
                    },
                );
                res_l?;
                res_r?;
            }

            if sep < end {
                factor_chol_range(
                    sep,
                    end,
                    base_col,
                    vals,
                    symbolic,
                    local_a_scale,
                    eps_imag_scale,
                    l_diag,
                    l_values,
                    y,
                    flag,
                    reach_tmp,
                    s_stack,
                    col_cursor,
                    exec,
                )?;
            }

            Ok(())
        }
    }
}
