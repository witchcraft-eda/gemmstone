//! `SparseLdlt` numeric factorization, refactorization, inertia, and factor accessors.

use super::bk_factor::{factor_sparse_bunch_kaufman, factor_sparse_bunch_kaufman_into};
use super::bk_refactor::refactor_bk_fixed_pattern;
use super::supernodal::{
    SnodeFactorCtx, extract_csc_from_supernodes_raw, factor_snode_ldlt_node,
    factor_snode_ldlt_range,
};
use super::{
    FactorState, SparseLdlt, SupernodalCscLazy, compute_local_a_scale, gather_entry_value,
    validate_input,
};
use crate::cholesky::symbolic::{NONE, SymbolicCholesky, ereach_row};
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MemStack, One, SolveError,
    Zero,
};
use std::sync::{Arc, OnceLock};

impl<T: KernelScalar, I: SparseIndex> SparseLdlt<T, I> {
    /// Stage 2: Factorize `mat` into an owned [`SparseLdlt<T, I>`] (`P A Pᵀ = L D Lᴴ`),
    /// supporting both SPD/HPD and indefinite symmetric/Hermitian quasi-definite systems.
    pub fn factor(
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<Self, SolveError> {
        let snode_csc = symbolic.supernodal_arc().map(|sn| {
            Box::new(SupernodalCscLazy {
                l_col_ptrs: Arc::clone(&symbolic.l_col_ptrs),
                l_row_indices: symbolic.l_row_indices.clone(),
                sn: Arc::clone(sn),
                cache: OnceLock::new(),
            })
        });
        let is_supernodal = snode_csc.is_some();

        let mut ldlt = Self {
            state: FactorState {
                plan: Arc::clone(&symbolic.plan),
                valid: true,
            },
            n: symbolic.nrows(),
            l_nnz: symbolic.l_nnz(),
            d: vec![T::Real::ZERO; symbolic.nrows()],
            l_values: if is_supernodal {
                Vec::new()
            } else {
                vec![T::ZERO; symbolic.l_nnz()]
            },
            snode_vals: vec![T::ZERO; symbolic.supernode_panel_len()],
            snode_csc,
            bk: None,
            _marker: std::marker::PhantomData,
        };
        ldlt.refactor(mat, symbolic, exec, stack)?;
        Ok(ldlt)
    }

    /// Stage 3: Recompute numeric `L * D * L^H` factors in place for a matrix sharing
    /// `symbolic`'s sparsity pattern with **zero heap allocations**.
    pub fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        symbolic: &SymbolicCholesky<I>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.state.check_plan(symbolic)?;
        validate_input(mat, symbolic)?;
        let n = self.n;
        if n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        let mut max_diag_abs = T::Real::ZERO;
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let a = v.abs();
            if a > max_diag_abs {
                max_diag_abs = a;
            }
        }
        if max_diag_abs == T::Real::ZERO {
            return Err(SolveError::singular(symbolic.perm()[0]));
        }

        let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
        let eps_imag_scale = T::Real::EPSILON * imag_scale;
        let tiny_pivot_tol = T::Real::EPSILON * T::Real::from_f64(1e4);

        // When a previous factorization already established a Bunch–Kaufman pivot pattern,
        // attempt fast zero-allocation left-looking refactorization on that exact pattern first,
        // falling back to dynamic BK re-pivoting (reusing buffers) only if a pivot becomes unstable.
        if let Some(bk) = self.bk.as_mut() {
            self.state.valid = false;
            if refactor_bk_fixed_pattern(vals, bk, eps_imag_scale, exec)? {
                self.state.valid = true;
                return Ok(());
            }

            factor_sparse_bunch_kaufman_into(vals, symbolic, eps_imag_scale, exec, bk)?;
            self.state.valid = true;
            return Ok(());
        }

        // On first factorization (`self.bk` is `None`), scan permuted diagonals in O(n) with zero
        // heap allocations: if any column `k` of `P A Pᵀ` has a structurally absent or near-zero
        // diagonal (`|Re(b_kk)| <= tiny_pivot_tol * max_diag_abs`) while carrying off-diagonal
        // couplings (the exact signature of saddle-point KKT `[[H, Jᴴ], [J, 0]]` or zero-diagonal
        // indefinite systems), bypass the static supernodal/simplicial pass and route directly to
        // sparse Bunch–Kaufman (which also validates diagonal Hermiticity and exact singularity).
        let zero_diag_tol = tiny_pivot_tol * max_diag_abs;
        let mut has_zero_diag_kkt = false;

        for k in 0..n {
            if k.is_multiple_of(256) {
                exec.check_cancelled()?;
            }

            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let (diag_val, upper_offdiag_count) = match b_slice.last() {
                Some(entry) if entry.row.to_usize() == k => {
                    (gather_entry_value(vals, entry), b_slice.len() - 1)
                }
                _ => (T::ZERO, b_slice.len()),
            };

            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let has_offdiag_coupling = upper_offdiag_count > 0 || has_lower_coupling;

            if has_offdiag_coupling && diag_val.real().abs() <= zero_diag_tol {
                has_zero_diag_kkt = true;
                break;
            }
        }

        if has_zero_diag_kkt {
            self.state.valid = false;
            self.bk = None;

            let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
            self.bk = Some(bk);
            self.state.valid = true;

            return Ok(());
        }

        if let Some(sn) = symbolic.supernodal_data() {
            let scale_len = if T::IS_REAL { 0 } else { n };
            let (mut local_a_scale, stack) =
                stack.make_aligned_with::<T::Real>(scale_len, LANE_ALIGN, |_| T::Real::ZERO);
            compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

            self.state.valid = false;
            if let Some(lazy) = self.snode_csc.as_mut() {
                lazy.cache.take();
            }
            self.bk = None;
            debug_assert_eq!(self.snode_vals.len(), sn.total_panel_len());

            let ctx = SnodeFactorCtx {
                vals,
                symbolic,
                sn,
                local_a_scale: &local_a_scale,
                eps_imag_scale,
                max_diag_abs,
                tiny_pivot_tol,
            };

            let static_ok = if exec.lanes() > 1 && sn.snode_plan.has_parallelism() {
                factor_snode_ldlt_node(
                    0,
                    0,
                    0,
                    &ctx,
                    &mut self.d,
                    &mut self.snode_vals,
                    exec,
                    stack,
                )?
            } else {
                factor_snode_ldlt_range(
                    0,
                    sn.num_supernodes(),
                    0,
                    &ctx,
                    &mut self.d,
                    &mut self.snode_vals,
                    exec,
                    true,
                    stack,
                )?
            };

            if !static_ok {
                let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
                self.bk = Some(bk);
                self.state.valid = true;
                return Ok(());
            }

            self.state.valid = true;
            return Ok(());
        }

        let (mut y, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut local_a_scale, stack) =
            stack.make_aligned_with::<T::Real>(n, LANE_ALIGN, |_| T::Real::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

        self.state.valid = false;
        self.bk = None;
        let mut needs_bk = false;

        'static_path: for k in 0..n {
            if k % 128 == 0 {
                exec.check_cancelled()?;
            }
            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut b_kk = T::ZERO;
            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_entry_value(vals, entry);
                if row == k {
                    b_kk = v;
                } else {
                    y[row] = v;
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                symbolic.etree_raw(),
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            let l_rows = symbolic.l_row_indices();
            let mut d_k = b_kk.real();
            let mut schur_scale = T::Real::ZERO;
            for &j in &s_stack[top..n] {
                // Solve unit-lower L[0..k, 0..k] * w = B[0..k, k] where w_j = D_j * conj(L_{k, j}).
                let wj = y[j];
                y[j] = T::ZERO;

                let neg_wj = -wj;
                let col_end = col_cursor[j];
                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = l_rows[pos].to_usize();
                    y[i] = gemmstone_core::Arithmetic::mul_add(self.l_values[pos], neg_wj, y[i]);
                }

                let dj = self.d[j];
                let l_kj = KernelScalar::div_fast(wj.conj(), T::from_real(dj));
                if !l_kj.is_finite() {
                    needs_bk = true;
                    break 'static_path;
                }
                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                // D_k -= L_{k, j} * D_j * conj(L_{k, j}) = Re(L_{k, j} * w_j).
                let upd_re = KernelScalar::mul_fast(l_kj, wj).real();
                let upd_abs = upd_re.abs();
                if upd_abs > schur_scale {
                    schur_scale = upd_abs;
                }
                d_k -= upd_re;
                if !d_k.is_finite() {
                    needs_bk = true;
                    break 'static_path;
                }
            }

            if b_kk.imag() != T::Real::ZERO {
                let local_scale = local_a_scale[k]
                    .max(schur_scale)
                    .max(d_k.abs())
                    .max(b_kk.real().abs());
                let imag_tol = eps_imag_scale * local_scale;
                if b_kk.imag().abs() > imag_tol {
                    return Err(SolveError::NotHermitian);
                }
            }

            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let unstable_1x1 = d_k == T::Real::ZERO
                || (has_lower_coupling
                    && d_k.abs() <= tiny_pivot_tol * schur_scale.max(max_diag_abs));
            if unstable_1x1 {
                needs_bk = true;
                break 'static_path;
            }
            self.d[k] = d_k;
        }

        if needs_bk {
            let bk = factor_sparse_bunch_kaufman(vals, symbolic, eps_imag_scale, exec)?;
            self.bk = Some(bk);
            self.state.valid = true;
            return Ok(());
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.state.valid = true;
        Ok(())
    }

    /// False after a failed destructive update until a successful refactor.
    /// While invalid, factor slices are empty and solves return InvalidFactorization.
    pub fn is_valid(&self) -> bool {
        self.state.valid
    }

    /// Number of strict lower-triangular nonzeros stored in `L` (`0` when invalid).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        if !self.is_valid() {
            return 0;
        }
        match &self.bk {
            Some(bk) => bk.l_values.len(),
            None => self.l_nnz,
        }
    }

    /// Whether the active factorization used the static supernodal path without dynamic BK fallback.
    #[inline]
    pub fn uses_supernodal(&self, symbolic: &SymbolicCholesky<I>) -> bool {
        self.is_valid() && self.bk.is_none() && symbolic.uses_supernodal()
    }

    /// Returns `true` if the current factorization used `2 × 2` Bunch–Kaufman pivots.
    #[inline]
    pub fn has_2x2_pivots(&self) -> bool {
        self.is_valid() && self.bk.as_ref().is_some_and(|bk| bk.num_2x2 > 0)
    }

    /// Number of `2 × 2` Hermitian diagonal pivot blocks in the current factorization.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        if !self.is_valid() {
            return 0;
        }
        self.bk.as_ref().map_or(0, |bk| bk.num_2x2)
    }

    /// Real diagonal pivots `D` of `P A Pᵀ = L D Lᴴ`.
    #[inline]
    pub fn d(&self) -> &[T::Real] {
        if !self.is_valid() {
            return &[];
        }
        match &self.bk {
            Some(bk) => &bk.d,
            None => &self.d,
        }
    }

    /// Strict lower-triangular CSC nonzero values of unit-diagonal `L`.
    #[inline]
    pub fn l_values(&self) -> &[T] {
        if !self.is_valid() {
            return &[];
        }
        if let Some(bk) = &self.bk {
            return &bk.l_values;
        }
        if let Some(lazy) = self.snode_csc.as_deref() {
            lazy.cache.get_or_init(|| {
                let mut l_values = vec![T::ZERO; self.l_nnz];
                extract_csc_from_supernodes_raw(
                    &lazy.l_col_ptrs,
                    lazy.l_row_indices.get(),
                    &lazy.sn,
                    &self.snode_vals,
                    None,
                    &mut l_values,
                );
                l_values
            })
        } else {
            &self.l_values
        }
    }

    /// Matrix inertia `(num_positive, num_negative, num_zero)` from Sylvester's law of inertia,
    /// accounting for both `1 × 1` and `2 × 2` Hermitian diagonal blocks.
    /// Counts are all zero when no valid pivots are available.
    pub fn inertia(&self) -> (usize, usize, usize) {
        if !self.is_valid() {
            return (0, 0, 0);
        }

        let mut pos = 0usize;
        let mut neg = 0usize;
        let mut zero = 0usize;

        if let Some(bk) = &self.bk {
            let mut k = 0usize;
            while k < self.n {
                if bk.pivot_size[k] == 2 {
                    let d0 = bk.d[k];
                    let d1 = bk.d[k + 1];
                    let e = bk.d_off[k];
                    let scale = d0.abs().max(d1.abs()).max(e.abs());
                    if scale == T::Real::ZERO {
                        zero += 2;
                    } else {
                        let inv = KernelScalar::div_fast(T::Real::ONE, scale);
                        let a = d0 * inv;
                        let b = d1 * inv;
                        let es = e.scale(inv);
                        let det = a * b - es.abs_sq();
                        let tr = a + b;
                        if det < T::Real::ZERO {
                            pos += 1;
                            neg += 1;
                        } else if det > T::Real::ZERO {
                            if tr > T::Real::ZERO {
                                pos += 2;
                            } else {
                                neg += 2;
                            }
                        } else {
                            zero += 1;
                            if tr > T::Real::ZERO {
                                pos += 1;
                            } else if tr < T::Real::ZERO {
                                neg += 1;
                            } else {
                                zero += 1;
                            }
                        }
                    }
                    k += 2;
                } else {
                    let di = bk.d[k];
                    if di > T::Real::ZERO {
                        pos += 1;
                    } else if di < T::Real::ZERO {
                        neg += 1;
                    } else {
                        zero += 1;
                    }
                    k += 1;
                }
            }
            return (pos, neg, zero);
        }

        for &di in &self.d {
            if di > T::Real::ZERO {
                pos += 1;
            } else if di < T::Real::ZERO {
                neg += 1;
            } else {
                zero += 1;
            }
        }
        (pos, neg, zero)
    }

    /// Return `true` if all eigenvalues of `D` are strictly positive.
    #[inline]
    pub fn is_positive_definite(&self) -> bool {
        self.is_valid() && self.inertia() == (self.n, 0, 0)
    }
}
