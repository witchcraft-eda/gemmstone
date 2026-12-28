//! Direct sparse complex-symmetric `LDLᵀ` factor, workspace, and trait implementations.

use std::sync::Arc;

use crate::compressed::{CompressedPattern, CompressedView};
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Complex, ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization,
    KernelReal, KernelScalar, LANE_ALIGN, Magnitude, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
    checked_div_field,
};
use gemmstone_matrix::{Col, Mat};

use super::bk::{DynamicBkComplexSymFactor, factor_sparse_complex_symmetric_bk, solve_bk_in_place};
use super::etree::ereach_row;
use super::supernodal::{
    SnodeFactorCtx, factor_snode_csym_node, factor_snode_csym_range, solve_supernodal_in_place,
};
use super::{ComplexSymmetricOptions, NONE, SymbolicComplexSymmetric, gather_sym_value};

/// Direct sparse complex-symmetric (`A = Aᵀ`, non-Hermitian) `P A Pᵀ = L D Lᵀ` factorization.
///
/// Stores only the lower-triangular factor `L` and complex diagonal/block-diagonal `D` (`1 × 1`
/// and `2 × 2` complex-symmetric blocks), automatically choosing between the BLAS-3 supernodal
/// fast path, the simplicial fast path, and the dynamic sparse Bunch–Kaufman complex-symmetric
/// pivot engine.
#[derive(Clone, Debug)]
pub struct SparseComplexSymmetricLdlt<R: KernelReal, I: SparseIndex = usize> {
    symbolic: SymbolicComplexSymmetric<I>,
    valid: bool,
    active_supernodal: bool,
    d: Vec<Complex<R>>,
    l_values: Vec<Complex<R>>,
    snode_vals: Vec<Complex<R>>,
    bk: Option<DynamicBkComplexSymFactor<R>>,
}

impl<R: KernelReal, I: SparseIndex> SparseComplexSymmetricLdlt<R, I> {
    /// Analyze and factor a square complex-symmetric matrix with default options.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::new`] and [`Self::factor`].
    pub fn new(mat: CompressedView<'_, Complex<R>, I>) -> Result<Self, SolveError> {
        let options = ComplexSymmetricOptions::default();
        let symbolic = SymbolicComplexSymmetric::analyze(
            &mat.to_pattern(),
            options,
            Executor::Seq,
            MemStack::new(&mut []),
        )?;
        let mut scratch = MemBuffer::new(symbolic.factor_scratch_req::<R>(Executor::Seq));

        Self::factor(mat, &symbolic, options, Executor::Seq, &mut scratch)
    }

    /// Factor a complex-symmetric matrix (`A = Aᵀ`) against an existing [`SymbolicComplexSymmetric`]
    /// plan.
    ///
    /// Accepts either a full symmetric CSC/CSR matrix (verifying `A[i, j] == A[j, i]` without
    /// conjugation) or a lower-triangle-only / upper-triangle-only compressed matrix matching
    /// `symbolic`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` fails validation, [`SolveError::NonSquare`], [`SolveError::DimensionMismatch`],
    /// or [`SolveError::SymbolicMismatch`] if `mat` does not match `symbolic`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::NotHermitian`] if symmetric mirror
    /// entries disagree (`A[i, j] != A[j, i]`), [`SolveError::Numeric`] wrapping
    /// [`gemmstone_core::NumericError::Singular`] if the matrix is singular, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn factor<'s>(
        mat: CompressedView<'_, Complex<R>, I>,
        symbolic: &SymbolicComplexSymmetric<I>,
        options: ComplexSymmetricOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        validate_input(mat, symbolic)?;

        let want_supernodal = options.use_supernodal && symbolic.uses_supernodal();

        let mut factor = Self {
            symbolic: symbolic.clone(),
            valid: false,
            active_supernodal: false,
            d: vec![Complex::<R>::ZERO; symbolic.dim()],
            l_values: if want_supernodal {
                Vec::new()
            } else {
                vec![Complex::<R>::ZERO; symbolic.nnz_l()]
            },
            snode_vals: if want_supernodal {
                vec![Complex::<R>::ZERO; symbolic.supernode_panel_len()]
            } else {
                Vec::new()
            },
            bk: None,
        };

        factor.refactor(mat, symbolic, options, exec, scratch)?;

        Ok(factor)
    }

    /// Recompute numeric complex-symmetric `L D Lᵀ` factors in place for an updated matrix sharing
    /// `symbolic`'s sparsity pattern (e.g., across AC frequency sweeps `ω₁, ω₂, …`), reusing
    /// factor buffers without rebuilding symbolic analysis.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` fails validation, [`SolveError::SymbolicMismatch`] if `symbolic` differs from
    /// the plan used to construct this factor or `mat` does not match `symbolic`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small, [`SolveError::NonFinite`]
    /// if `mat` contains a non-finite entry, [`SolveError::NotHermitian`] if symmetric mirror
    /// entries disagree (`A[i, j] != A[j, i]`), [`SolveError::Numeric`] wrapping
    /// [`gemmstone_core::NumericError::Singular`] if the matrix is singular, or
    /// [`SolveError::OutOfRange`] on numeric overflow.
    pub fn refactor<'s>(
        &mut self,
        mat: CompressedView<'_, Complex<R>, I>,
        symbolic: &SymbolicComplexSymmetric<I>,
        options: ComplexSymmetricOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if !Arc::ptr_eq(&self.symbolic.plan, &symbolic.plan) {
            return Err(SolveError::SymbolicMismatch);
        }

        validate_input(mat, symbolic)?;

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(symbolic.factor_scratch_req::<R>(exec))?;
        let n = symbolic.dim();

        if n == 0 {
            self.valid = true;
            self.active_supernodal = false;
            self.bk = None;
            return Ok(());
        }

        let vals = mat.values();
        let mut max_entry_abs = R::ZERO;

        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let a = v.abs();

            if a > max_entry_abs {
                max_entry_abs = a;
            }
        }

        let min_piv = R::from_f64(options.min_pivot_abs);

        if max_entry_abs == R::ZERO || max_entry_abs <= min_piv {
            self.valid = false;
            return Err(SolveError::singular(symbolic.perm()[0]));
        }

        let pivot_threshold = R::from_f64(options.pivot_threshold);
        let tiny_pivot_tol = R::EPSILON * R::from_f64(1e4);
        let sing_mult = if R::IS_F32 {
            R::from_f64(16.0)
        } else {
            R::from_f64(64.0)
        };
        let sing_eps = R::EPSILON * sing_mult;

        self.valid = false;
        self.active_supernodal = false;
        self.bk = None;

        if options.use_supernodal
            && let Some(sn) = symbolic.supernodal_data()
        {
            let needed = sn.total_panel_len();

            if self.snode_vals.len() != needed {
                self.snode_vals.resize(needed, Complex::<R>::ZERO);
            }

            let (mut local_a_scale, stack) =
                stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
            compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

            let ctx = SnodeFactorCtx {
                vals,
                symbolic,
                sn,
                local_a_scale: &local_a_scale,
                max_entry_abs,
                pivot_threshold,
                min_piv,
                tiny_pivot_tol,
                sing_eps,
            };

            let static_ok = if exec.lanes() > 1 && sn.snode_plan.has_parallelism() {
                factor_snode_csym_node(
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
                factor_snode_csym_range(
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
                let bk = factor_sparse_complex_symmetric_bk(vals, symbolic, options, exec)?;
                self.bk = Some(bk);
                self.valid = true;
                return Ok(());
            }

            self.active_supernodal = true;
            self.valid = true;
            return Ok(());
        }

        // Static simplicial complex-symmetric LDL^T fast path with automatic BK fallback.
        if self.l_values.len() != symbolic.nnz_l() {
            self.l_values.resize(symbolic.nnz_l(), Complex::<R>::ZERO);
        }

        let (mut y, stack) =
            stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);
        let (mut local_a_scale, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
        let (mut flag, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut reach_tmp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut s_stack, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut col_cursor, _) = stack.make_with::<usize>(n, |j| symbolic.l_col_ptrs[j]);

        compute_local_a_scale(vals, symbolic, &mut local_a_scale, exec)?;

        let inv_sqrt_eps = KernelScalar::div_fast(R::ONE, R::EPSILON.sqrt());
        let growth_cap = inv_sqrt_eps;
        let mut needs_bk = false;

        'static_path: for k in 0..n {
            if k.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];
            let mut b_kk = Complex::<R>::ZERO;

            for entry in b_slice {
                let row = entry.row.to_usize();
                let v = gather_sym_value(vals, entry);

                if row == k {
                    b_kk = v;
                } else {
                    y[row] = v;
                }
            }

            let top = ereach_row(
                k,
                b_slice,
                &symbolic.etree,
                &mut flag,
                &mut reach_tmp,
                &mut s_stack,
            );

            let mut d_k = b_kk;
            let mut schur_scale = local_a_scale[k];

            for &j in &s_stack[top..n] {
                let wj = y[j];
                y[j] = Complex::<R>::ZERO;

                let neg_wj = -wj;
                let col_end = col_cursor[j];

                for pos in symbolic.l_col_ptrs[j]..col_end {
                    let i = symbolic.l_row_indices[pos].to_usize();
                    y[i] = Arithmetic::mul_add(self.l_values[pos], neg_wj, y[i]);
                }

                let dj = self.d[j];
                let dj_abs = dj.abs();
                let wj_abs = wj.abs();

                if pivot_threshold > R::ZERO && dj_abs <= pivot_threshold * wj_abs {
                    needs_bk = true;
                    break 'static_path;
                }

                // Unconjugated quotient: L_{k, j} = w_j / d_j.
                let l_kj = KernelScalar::div_fast(wj, dj);

                if !l_kj.is_finite() || l_kj.abs() > growth_cap {
                    needs_bk = true;
                    break 'static_path;
                }

                self.l_values[col_end] = l_kj;
                col_cursor[j] = col_end + 1;

                // Unconjugated complex-symmetric Schur update: d_k -= L_{k, j} * d_j * L_{k, j}.
                let upd = KernelScalar::mul_fast(l_kj, wj);
                let upd_abs = upd.abs();

                if upd_abs > schur_scale {
                    schur_scale = upd_abs;
                }

                d_k -= upd;

                if !d_k.is_finite() {
                    needs_bk = true;
                    break 'static_path;
                }
            }

            let d_abs = d_k.abs();
            let has_lower_coupling = symbolic.l_col_ptrs[k + 1] > symbolic.l_col_ptrs[k];
            let unstable_1x1 = !d_abs.is_finite()
                || d_abs == R::ZERO
                || d_abs <= min_piv
                || d_abs <= sing_eps * schur_scale
                || (has_lower_coupling && d_abs <= tiny_pivot_tol * schur_scale.max(max_entry_abs));

            if unstable_1x1 {
                needs_bk = true;
                break 'static_path;
            }

            self.d[k] = d_k;
        }

        if needs_bk {
            let bk = factor_sparse_complex_symmetric_bk(vals, symbolic, options, exec)?;
            self.bk = Some(bk);
            self.valid = true;
            return Ok(());
        }

        debug_assert_eq!(&*col_cursor, &symbolic.l_col_ptrs[1..]);
        self.valid = true;

        Ok(())
    }

    /// Transfer these factor buffers into a reusable [`SparseComplexSymmetricLdltWorkspace`]
    /// without copying them.
    pub fn into_workspace(
        self,
        options: ComplexSymmetricOptions,
    ) -> SparseComplexSymmetricLdltWorkspace<R, I> {
        SparseComplexSymmetricLdltWorkspace {
            symbolic: self.symbolic.clone(),
            options,
            storage: Some(self),
        }
    }

    /// Borrow the underlying symbolic plan.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicComplexSymmetric<I> {
        &self.symbolic
    }

    /// Whether this factorization is currently valid (false after a failed refactor until a
    /// subsequent successful refactor).
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Order `n` of the factored system.
    #[inline]
    pub fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    /// Number of strict lower-triangular nonzeros stored in `L` (`0` when invalid).
    #[inline]
    pub fn nnz_l(&self) -> usize {
        if !self.valid {
            return 0;
        }

        match &self.bk {
            Some(bk) => bk.l_values.len(),
            None => self.symbolic.nnz_l(),
        }
    }

    /// Total number of scalar entries allocated in the active lower factor storage
    /// (`snode_vals.len()` when supernodal, `l_values.len()` when simplicial or Bunch–Kaufman).
    #[inline]
    pub fn stored_l_len(&self) -> usize {
        if !self.valid {
            return 0;
        }

        if let Some(bk) = &self.bk {
            bk.l_values.len()
        } else if self.active_supernodal {
            self.snode_vals.len()
        } else {
            self.l_values.len()
        }
    }

    /// Whether the active factorization used the BLAS-3 supernodal fast path without dynamic
    /// Bunch–Kaufman fallback.
    #[inline]
    pub fn uses_supernodal(&self) -> bool {
        self.valid && self.bk.is_none() && self.active_supernodal
    }

    /// Whether the active factorization used any `2 × 2` complex-symmetric Bunch–Kaufman pivots.
    #[inline]
    pub fn has_2x2_pivots(&self) -> bool {
        self.valid && self.bk.as_ref().is_some_and(|bk| bk.num_2x2 > 0)
    }

    /// Number of `2 × 2` complex-symmetric diagonal pivot blocks in the active factorization.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        if !self.valid {
            return 0;
        }

        self.bk.as_ref().map_or(0, |bk| bk.num_2x2)
    }

    /// Complex diagonal entries of `D` in pivot order (`&[]` when invalid).
    ///
    /// When [`Self::num_2x2_pivots`] is nonzero, entries `d()[k]` and `d()[k + 1]` correspond to
    /// the diagonal entries of the `2 × 2` complex-symmetric pivot block at `(k, k + 1)`.
    #[inline]
    pub fn d(&self) -> &[Complex<R>] {
        if !self.valid {
            return &[];
        }

        match &self.bk {
            Some(bk) => &bk.d,
            None => &self.d,
        }
    }

    /// Solve `A * X = rhs`, allocating the output matrix and temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output matrix fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve(&self, rhs: MatrixView<'_, Complex<R>>) -> Result<Mat<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve(self, rhs)
    }

    /// Solve `op(A) * X = rhs`, allocating the output matrix and temporary scratch.
    ///
    /// Because `A = Aᵀ`:
    /// - `ConjTrans::NoTrans` and `ConjTrans::Trans` solve `A X = rhs` directly via
    ///   `Pᵀ L⁻ᵀ D⁻¹ L⁻¹ P rhs` (unconjugated).
    /// - `ConjTrans::ConjTrans` solves `Aᴴ X = conj(A) X = rhs` via zero-allocation in-place
    ///   conjugation `X = conj(A⁻¹ conj(rhs))`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output matrix fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_trans(
        &self,
        rhs: MatrixView<'_, Complex<R>>,
        mode: ConjTrans,
    ) -> Result<Mat<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_trans(self, mode, rhs)
    }

    /// Solve `Aᴴ * X = rhs`, allocating the output matrix and temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns the same error variants as [`Self::solve_trans`].
    pub fn solve_conj_trans(
        &self,
        rhs: MatrixView<'_, Complex<R>>,
    ) -> Result<Mat<Complex<R>>, SolveError> {
        self.solve_trans(rhs, ConjTrans::ConjTrans)
    }

    /// Solve `A * x = rhs` for a single vector, allocating the output vector and temporary scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output vector fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Col<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_vec(self, rhs)
    }

    /// Solve `op(A) * x = rhs` for a single vector, allocating the output vector and temporary
    /// scratch.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InvalidFactorization`] if factors are invalid, [`SolveError::Shape`] if
    /// allocating the output vector fails, [`SolveError::NonFinite`] if `rhs` contains NaN or
    /// infinity, or [`SolveError::OutOfRange`] on numeric overflow.
    pub fn solve_vec_trans(
        &self,
        rhs: VectorView<'_, Complex<R>>,
        mode: ConjTrans,
    ) -> Result<Col<Complex<R>>, SolveError> {
        gemmstone_matrix::solve::solve_vec_trans(self, mode, rhs)
    }

    /// Solve `Aᴴ * x = rhs` for a single vector, allocating the output vector and temporary
    /// scratch.
    ///
    /// # Errors
    ///
    /// Returns the same error variants as [`Self::solve_vec_trans`].
    pub fn solve_vec_conj_trans(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Col<Complex<R>>, SolveError> {
        self.solve_vec_trans(rhs, ConjTrans::ConjTrans)
    }

    /// Solve `op(A) * X = rhs` in place with checked scratch and zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`]
    /// on numeric overflow.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Solve `op(A) * x = rhs` in place for a single vector with checked scratch and zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::InvalidFactorization`] if factors are invalid,
    /// [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()`,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonFinite`] if `rhs` contains NaN or infinity, or [`SolveError::OutOfRange`]
    /// on numeric overflow.
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_vec_with_scratch(rhs, mode, exec, scratch.into())
    }

    fn solve_direct_in_place(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        let nrhs = rhs.ncols();

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        if let Some(bk) = &self.bk {
            return solve_bk_in_place(bk, n, rhs, exec, stack);
        }

        if self.active_supernodal
            && let Some(sn) = self.symbolic.supernodal_data()
        {
            return solve_supernodal_in_place(
                &self.symbolic,
                sn,
                &self.snode_vals,
                &self.d,
                rhs,
                exec,
                stack,
            );
        }

        // Parallelize multi-RHS column batches across lanes when scratch permits.
        if nrhs >= 2
            && exec.lanes() > 1
            && stack.can_hold(StackReq::new_aligned::<Complex<R>>(
                n.saturating_mul(2),
                LANE_ALIGN,
            ))
        {
            let mid = nrhs / 2;

            if let Ok((left_rhs, right_rhs)) = rhs.reborrow().split_at_columns(mid) {
                let (res_l, res_r) = exec.join(
                    stack,
                    |el, sl| self.solve_direct_in_place(left_rhs, el, sl),
                    |er, sr| self.solve_direct_in_place(right_rhs, er, sr),
                );
                res_l?;
                res_r?;
                return Ok(());
            }
        }

        let perm = self.symbolic.perm();
        let l_ptrs = self.symbolic.l_col_ptrs();
        let l_rows = self.symbolic.l_row_indices();

        let blk = nrhs.min(16);

        if blk > 1 && stack.can_hold(StackReq::new_aligned::<Complex<R>>(n * blk, LANE_ALIGN)) {
            let (mut work, _) =
                stack.make_aligned_with::<Complex<R>>(n * blk, LANE_ALIGN, |_| Complex::<R>::ZERO);

            for col0 in (0..nrhs).step_by(blk) {
                exec.check_cancelled()?;
                let bcols = blk.min(nrhs - col0);

                for (k, &orig) in perm.iter().enumerate() {
                    let dst = &mut work[k * bcols..(k + 1) * bcols];

                    for c in 0..bcols {
                        dst[c] = rhs[(orig, col0 + c)];
                    }
                }

                // 1. Forward solve: L * Z = P * B.
                for j in 0..n {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &head[j * bcols..(j + 1) * bcols];

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &mut tail[off..off + bcols];

                        for (dst, &zj) in row_i.iter_mut().zip(row_j.iter()) {
                            *dst = Arithmetic::mul_add(neg_lij, zj, *dst);
                        }
                    }
                }

                // 2. Complex diagonal solve: D * Y = Z.
                for j in 0..n {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let dj = self.d[j];

                    for v in &mut work[j * bcols..(j + 1) * bcols] {
                        *v = checked_div_field(*v, dj)?;
                    }
                }

                // 3. Unconjugated backward solve: Lᵀ * U = Y.
                for j in (0..n).rev() {
                    if j.is_multiple_of(128) {
                        exec.check_cancelled()?;
                    }

                    let (head, tail) = work.split_at_mut((j + 1) * bcols);
                    let row_j = &mut head[j * bcols..(j + 1) * bcols];

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        let neg_lij = -self.l_values[pos];
                        let off = (i - (j + 1)) * bcols;
                        let row_i = &tail[off..off + bcols];

                        for (dst, &ui) in row_j.iter_mut().zip(row_i.iter()) {
                            *dst = Arithmetic::mul_add(neg_lij, ui, *dst);

                            if !dst.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }
                        }
                    }
                }

                for (k, &orig) in perm.iter().enumerate() {
                    let src = &work[k * bcols..(k + 1) * bcols];

                    for c in 0..bcols {
                        rhs[(orig, col0 + c)] = src[c];
                    }
                }
            }

            return Ok(());
        }

        let (mut work, _) =
            stack.make_aligned_with::<Complex<R>>(n, LANE_ALIGN, |_| Complex::<R>::ZERO);

        for col in 0..nrhs {
            exec.check_cancelled()?;

            for (k, &orig) in perm.iter().enumerate() {
                work[k] = rhs[(orig, col)];
            }

            // 1. Forward solve: L * z = P * b.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let zj = work[j];

                if zj != Complex::<R>::ZERO {
                    let neg_zj = -zj;

                    for pos in l_ptrs[j]..l_ptrs[j + 1] {
                        let i = l_rows[pos].to_usize();
                        work[i] = Arithmetic::mul_add(self.l_values[pos], neg_zj, work[i]);
                    }
                }
            }

            // 2. Complex diagonal solve: D * y = z.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                work[j] = checked_div_field(work[j], self.d[j])?;
            }

            // 3. Unconjugated backward solve: Lᵀ * u = y.
            for j in (0..n).rev() {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }

                let mut sum = work[j];

                for pos in l_ptrs[j]..l_ptrs[j + 1] {
                    let i = l_rows[pos].to_usize();
                    sum = Arithmetic::mul_add(-self.l_values[pos], work[i], sum);
                }

                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                work[j] = sum;
            }

            for (k, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[k];
            }
        }

        Ok(())
    }
}

impl<R: KernelReal, I: SparseIndex> Factorization<Complex<R>> for SparseComplexSymmetricLdlt<R, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.symbolic.solve_scratch_req::<R>(nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        mut scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if !self.valid {
            return Err(SolveError::InvalidFactorization);
        }

        let n = self.dim();
        let (m, nrhs) = rhs.shape();

        if m != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: (m, nrhs),
            });
        }

        let stack = scratch.try_as_stack(self.solve_scratch_req(nrhs, exec))?;

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        match mode {
            ConjTrans::NoTrans | ConjTrans::Trans => self.solve_direct_in_place(rhs, exec, stack),
            ConjTrans::ConjTrans => {
                // A = Aᵀ => Aᴴ = conj(A) => Aᴴ X = B <=> A conj(X) = conj(B).
                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }

                let res = self.solve_direct_in_place(rhs.reborrow(), exec, stack);

                for j in 0..nrhs {
                    for i in 0..n {
                        rhs[(i, j)] = rhs[(i, j)].conj();
                    }
                }

                res
            }
        }
    }
}

impl<R: KernelReal, I: SparseIndex> Preconditioner<Complex<R>>
    for SparseComplexSymmetricLdlt<R, I>
{
    #[inline]
    fn dim(&self) -> usize {
        self.symbolic.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.solve_scratch_req(1, exec)
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.solve_scratch_req(nrhs, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, Complex<R>>,
        mut z: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let expected = (self.dim(), r.ncols());

        for actual in [r.shape(), z.shape()] {
            if actual != expected {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }

        z.copy_from(r)?;
        self.solve_with_scratch(z, trans, exec, Scratch::Fixed(stack))
    }
}

/// Reusable workspace tying one immutable [`SymbolicComplexSymmetric`] ordering to persistent
/// numeric factor storage for repeated AC frequency-sweep updates.
#[derive(Clone, Debug)]
pub struct SparseComplexSymmetricLdltWorkspace<R: KernelReal, I: SparseIndex = usize> {
    symbolic: SymbolicComplexSymmetric<I>,
    options: ComplexSymmetricOptions,
    storage: Option<SparseComplexSymmetricLdlt<R, I>>,
}

impl<R: KernelReal, I: SparseIndex> SparseComplexSymmetricLdltWorkspace<R, I> {
    /// Analyze a square symmetric CSC or CSR pattern using [`ComplexSymmetricOptions::default()`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::analyze`].
    pub fn analyze(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        Self::analyze_with_options(pattern, ComplexSymmetricOptions::default())
    }

    /// Analyze a square symmetric CSC or CSR pattern using custom [`ComplexSymmetricOptions`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SymbolicComplexSymmetric::analyze`].
    pub fn analyze_with_options(
        pattern: &CompressedPattern<I>,
        options: ComplexSymmetricOptions,
    ) -> Result<Self, SolveError> {
        let symbolic = SymbolicComplexSymmetric::analyze(
            pattern,
            options,
            Executor::Seq,
            MemStack::new(&mut []),
        )?;

        Ok(Self::from_symbolic(symbolic, options))
    }

    /// Construct a workspace from an owned immutable symbolic plan and options.
    pub fn from_symbolic(
        symbolic: SymbolicComplexSymmetric<I>,
        options: ComplexSymmetricOptions,
    ) -> Self {
        Self {
            symbolic,
            options,
            storage: None,
        }
    }

    /// Share an existing symbolic plan across numeric updates.
    pub fn new(symbolic: &SymbolicComplexSymmetric<I>, options: ComplexSymmetricOptions) -> Self {
        Self::from_symbolic(symbolic.clone(), options)
    }

    /// Create an independent numeric workspace in precision `U` sharing the same symbolic plan.
    pub fn fork<U: KernelReal>(&self) -> SparseComplexSymmetricLdltWorkspace<U, I> {
        SparseComplexSymmetricLdltWorkspace {
            symbolic: self.symbolic.clone(),
            options: self.options,
            storage: None,
        }
    }

    /// Borrow the immutable symbolic analysis.
    #[inline]
    pub fn symbolic(&self) -> &SymbolicComplexSymmetric<I> {
        &self.symbolic
    }

    /// Active numeric options used during [`Self::factor`].
    #[inline]
    pub fn options(&self) -> ComplexSymmetricOptions {
        self.options
    }

    /// Update numeric pivot and supernodal dispatch options for subsequent factorizations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation.
    pub fn set_options(&mut self, options: ComplexSymmetricOptions) -> Result<(), SolveError> {
        options.validate()?;
        self.options = options;
        Ok(())
    }

    /// Scratch required for [`Self::factor`] followed by sequential vector solves.
    pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.symbolic
            .factor_scratch_req::<R>(exec)
            .or(self.symbolic.solve_scratch_req::<R>(1, Executor::Seq))
    }

    /// Borrow the last valid completed factorization, if any.
    #[inline]
    pub fn current(&self) -> Option<&SparseComplexSymmetricLdlt<R, I>> {
        self.storage.as_ref().filter(|f| f.is_valid())
    }

    /// Factor or refactor `mat` in place using `ctx` (`&mut SolveWorkspace`, `&mut MemBuffer`,
    /// `&mut MemStack`, or `(Executor, scratch)`), reusing factor buffers across updates.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`SparseComplexSymmetricLdlt::factor`] or
    /// [`SparseComplexSymmetricLdlt::refactor`].
    pub fn factor<'a, 'c>(
        &'a mut self,
        mat: CompressedView<'_, Complex<R>, I>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<&'a SparseComplexSymmetricLdlt<R, I>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;
        let stack = scratch.try_as_stack(self.symbolic.factor_scratch_req::<R>(exec))?;

        match &mut self.storage {
            Some(f) => {
                f.refactor(mat, &self.symbolic, self.options, exec, stack)?;
                Ok(f)
            }
            slot @ None => Ok(slot.insert(SparseComplexSymmetricLdlt::factor(
                mat,
                &self.symbolic,
                self.options,
                exec,
                stack,
            )?)),
        }
    }
}

impl<R: KernelReal, I: SparseIndex> DirectWorkspace for SparseComplexSymmetricLdltWorkspace<R, I> {
    type Scalar = Complex<R>;
    type Input<'a> = CompressedView<'a, Complex<R>, I>;
    type Factor = SparseComplexSymmetricLdlt<R, I>;

    fn factor_with_context(
        &mut self,
        input: CompressedView<'_, Complex<R>, I>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(input, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

fn validate_input<R: KernelReal, I: SparseIndex>(
    mat: CompressedView<'_, Complex<R>, I>,
    symbolic: &SymbolicComplexSymmetric<I>,
) -> Result<(), SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    if mat.nrows() != symbolic.dim() {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.dim(), symbolic.dim()),
            actual: mat.shape(),
        });
    }

    if mat.major() != symbolic.major
        || mat.nnz() != symbolic.nnz
        || mat.pattern_hash() != symbolic.pattern.pattern_hash()
    {
        return Err(SolveError::SymbolicMismatch);
    }

    // Single-triangle inputs have no mirrors. When both triangles are stored, verify exact
    // complex-symmetric agreement `A[i, j] == A[j, i]` (NO conjugation!) within stamping roundoff.
    let values = mat.values();
    let tol_scale = R::EPSILON * R::from_f64(64.0);
    let quarter = R::from_f64(0.25);
    let overflow_guard = R::MAX * quarter;

    for &(off_a, off_b) in symbolic.mirrors.iter() {
        let a = values[off_a];
        let b = values[off_b];

        if !a.is_finite() || !b.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if a != b {
            let a_abs = a.abs();
            let b_abs = b.abs();
            let exceeds = if a_abs > overflow_guard || b_abs > overflow_guard {
                let diff_q = (a.scale(quarter) - b.scale(quarter)).abs();
                let mag_q = a_abs * quarter + b_abs * quarter;
                !diff_q.is_finite() || diff_q > tol_scale * mag_q
            } else {
                let diff = (a - b).abs();
                let mag = a_abs + b_abs;
                !diff.is_finite() || diff > tol_scale * mag
            };

            if exceeds {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    Ok(())
}

fn compute_local_a_scale<R: KernelReal, I: SparseIndex>(
    vals: &[Complex<R>],
    symbolic: &SymbolicComplexSymmetric<I>,
    local_a_scale: &mut [R],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = symbolic.dim();

    for k in 0..n {
        if k.is_multiple_of(128) {
            exec.check_cancelled()?;
        }

        let b_slice = &symbolic.b_entries[symbolic.b_col_ptrs[k]..symbolic.b_col_ptrs[k + 1]];

        for entry in b_slice {
            let row = entry.row.to_usize();
            let mag = gather_sym_value(vals, entry).abs();

            if mag > local_a_scale[k] {
                local_a_scale[k] = mag;
            }

            if mag > local_a_scale[row] {
                local_a_scale[row] = mag;
            }
        }
    }

    Ok(())
}
