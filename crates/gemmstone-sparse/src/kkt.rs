//! Sparse saddle-point KKT direct solver and block/constraint preconditioners.
//!
//! Models structured Hermitian (or real symmetric) saddle-point KKT systems:
//!
//! ```text
//! [ H    Jᴴ ] [ x ]   [ f ]
//! [ J   -C  ] [ λ ] = [ g ]
//! ```
//!
//! where `H ∈ F^{n×n}` is Hermitian, `J ∈ F^{m×n}` is the constraint Jacobian, and optional
//! `C ∈ F^{m×m}` is Hermitian positive semi-definite compliance/regularization (defaulting to
//! `C = 0` for exact equality constraints).
//!
//! ## Provided Components
//! - [`SparseSaddleSystem`]: validated block container implementing matrix-free [`LinOp<T>`]
//!   across `NoTrans`, `Trans`, and `ConjTrans` (parallelized across primal/dual blocks via
//!   [`Executor`]) and exact O(`n + m + nnz`) CSC assembly with optional primal/dual
//!   regularization.
//! - [`SparseKktSolver`]: direct sparse KKT solver backed by [`SparseLdlt`] with joint
//!   fill-reducing ordering, `1 × 1` / `2 × 2` Hermitian Bunch–Kaufman pivoting, zero-allocation
//!   pattern-reusing [`SparseKktSolver::refactor`], exact inertia reporting, and ergonomic
//!   [`SparseKktSolver::solve_split`].
//! - [`KktBlockDiagPreconditioner`]: Murphy–Golub–Wathen Hermitian positive-definite
//!   block-diagonal preconditioner `blkdiag(Ĥ, Ŝ)` compatible with `Minres`.
//! - [`KktBlockTriangularPreconditioner`]: Elman–Silvester–Wathen lower block-triangular
//!   preconditioner `[[Ĥ, 0], [J, -Ŝ]]⁻¹` with exact `NoTrans`, `Trans`, and `ConjTrans`
//!   application for `Gmres` / `Fgmres`.
//! - [`KktConstraintPreconditioner`]: Keller–Gould–Wathen indefinite constraint preconditioner
//!   `[[diag(H), Jᴴ], [J, -C]]⁻¹` factored via [`SparseLdlt`], enforcing exact linearized
//!   constraints at every Krylov step.
#![forbid(unsafe_code)]

use crate::cholesky::{CholeskyOptions, SparseCholesky, SparseLdlt, SymbolicCholesky};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::Ordering;
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, Factorization, Float, KernelScalar, LinOp, Magnitude,
    MatrixView, MatrixViewMut, MemBuffer, MemStack, NumericError, One, Preconditioner, Scratch,
    SolveError, StackReq, StructureError, VectorView, VectorViewMut, Zero,
};

/// Normalize a square sparse matrix to full Hermitian CSC storage and verify finiteness and
/// Hermiticity (`A = Aᴴ`).
///
/// Accepts full Hermitian matrices (verifying mirror agreement up to floating-point rounding) as
/// well as single-triangle (lower-only or upper-only) inputs, mirroring a single triangle with
/// conjugation so matrix-free `SpMV` is always exact.
fn normalize_hermitian_csc<T: KernelScalar, I: SparseIndex>(
    mat: CompressedMat<T, I>,
) -> Result<CompressedMat<T, I>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    for &v in mat.values() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let csc = if mat.major() == Major::Col {
        mat
    } else {
        mat.to_csc()?
    };

    let n = csc.nrows();
    if n == 0 {
        return Ok(csc);
    }

    let mut strict_upper = 0usize;
    let mut strict_lower = 0usize;
    let mut row_scale = vec![T::Real::ZERO; n];

    for col in 0..n {
        let (rows, vals) = csc.as_view().lane(col);
        for (&row_i, &v) in rows.iter().zip(vals) {
            let row = row_i.to_usize();
            let mag = v.abs();
            if mag > row_scale[row] {
                row_scale[row] = mag;
            }
            if mag > row_scale[col] {
                row_scale[col] = mag;
            }

            if row < col {
                strict_upper += 1;
            } else if row > col {
                strict_lower += 1;
            }
        }
    }

    let imag_scale = T::Real::from_usize(n.max(1).saturating_mul(16)).unwrap_or(T::Real::ONE);
    let eps_imag_scale = T::Real::EPSILON * imag_scale;
    let mirror_tol = T::Real::EPSILON * T::Real::from_f64(64.0);
    let quarter = T::Real::from_f64(0.25);
    let overflow_guard = T::Real::MAX * quarter;

    // Validate real diagonal entries.
    for (col, &rscale) in row_scale.iter().enumerate() {
        if let Some(&v) = csc.get(col, col)
            && v.imag() != T::Real::ZERO
        {
            let scale = rscale.max(v.real().abs());
            if v.imag().abs() > eps_imag_scale * scale {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    // Both triangles present: verify structural and numerical Hermitian symmetry.
    if strict_upper > 0 && strict_lower > 0 {
        if strict_upper != strict_lower {
            return Err(SolveError::NotHermitian);
        }

        for col in 0..n {
            let (rows, vals) = csc.as_view().lane(col);
            for (&row_i, &a) in rows.iter().zip(vals) {
                let row = row_i.to_usize();
                if row >= col {
                    continue;
                }

                let Some(&mirror_raw) = csc.get(col, row) else {
                    return Err(SolveError::NotHermitian);
                };
                let b = mirror_raw.conj();
                if a != b {
                    let a_abs = a.abs();
                    let b_abs = b.abs();
                    let exceeds = if a_abs > overflow_guard || b_abs > overflow_guard {
                        let diff_q = (a.scale(quarter) - b.scale(quarter)).abs();
                        let mag_q = a_abs * quarter + b_abs * quarter;
                        !diff_q.is_finite() || diff_q > mirror_tol * mag_q
                    } else {
                        let diff = (a - b).abs();
                        let mag = a_abs + b_abs;
                        !diff.is_finite() || diff > mirror_tol * mag
                    };
                    if exceeds {
                        return Err(SolveError::NotHermitian);
                    }
                }
            }
        }

        return Ok(csc);
    }

    // Purely diagonal matrix: already full Hermitian CSC.
    if strict_upper == 0 && strict_lower == 0 {
        return Ok(csc);
    }

    // Single-triangle input: expand to full Hermitian CSC by inserting conjugated mirrors.
    let mut col_counts = vec![0usize; n];
    for col in 0..n {
        let (rows, _) = csc.as_view().lane(col);
        for &row_i in rows {
            let row = row_i.to_usize();
            col_counts[col] += 1;
            if row != col {
                col_counts[row] += 1;
            }
        }
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    ptrs.push(I::zero());
    let mut total = 0usize;
    for &cnt in &col_counts {
        total = total
            .checked_add(cnt)
            .ok_or(StructureError::IndexOverflow)?;
        ptrs.push(I::try_from_usize(total).ok_or(StructureError::IndexOverflow)?);
    }

    let mut buckets: Vec<Vec<(I, T)>> = col_counts.into_iter().map(Vec::with_capacity).collect();
    for col in 0..n {
        let col_i = I::try_from_usize(col).ok_or(StructureError::IndexOverflow)?;
        let (rows, vals) = csc.as_view().lane(col);
        for (&row_i, &v) in rows.iter().zip(vals) {
            let row = row_i.to_usize();
            buckets[col].push((row_i, v));
            if row != col {
                buckets[row].push((col_i, v.conj()));
            }
        }
    }

    let mut indices = Vec::with_capacity(total);
    let mut values = Vec::with_capacity(total);
    for col_entries in &mut buckets {
        col_entries.sort_unstable_by_key(|&(r, _)| r);
        for &(r, v) in col_entries.iter() {
            indices.push(r);
            values.push(v);
        }
    }

    let full = CompressedMat::new(Major::Col, n, n, ptrs, indices, values)?;
    Ok(full)
}

/// Apply `y += alpha * conj(A) * x` for a CSC matrix `A` without allocating `conj(A)`.
fn spmv_conj_csc_add<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    x: VectorView<'_, T>,
    mut y: VectorViewMut<'_, T>,
    alpha: T,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if T::IS_REAL {
        return spmv_with_executor(a, ConjTrans::NoTrans, x, y, Accum::Add, alpha, exec);
    }

    exec.check_cancelled()?;
    debug_assert_eq!(a.major(), Major::Col);

    let (rows, cols) = a.shape();
    if x.len() != cols {
        return Err(SolveError::DimensionMismatch {
            expected: (cols, 1),
            actual: (x.len(), 1),
        });
    }
    if y.len() != rows {
        return Err(SolveError::DimensionMismatch {
            expected: (rows, 1),
            actual: (y.len(), 1),
        });
    }
    if rows == 0 || alpha == T::ZERO {
        return Ok(());
    }
    if !alpha.is_finite() || a.nnz() == 0 {
        if !alpha.is_finite() {
            let nan_term = alpha * T::ZERO;
            for r in 0..rows {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                y[r] += nan_term;
            }
        }
        return Ok(());
    }

    let unit_alpha = alpha == T::ONE;
    if let (Some(xs), Some(ys)) = (x.as_slice(), y.as_mut_slice()) {
        for (c, &xc) in xs.iter().enumerate() {
            if c.is_multiple_of(128) {
                exec.check_cancelled()?;
            }
            let scaled_x = if unit_alpha {
                xc
            } else {
                KernelScalar::mul_fast(alpha, xc)
            };
            let (r_idx, vals) = a.lane(c);
            for (&r, &v) in r_idx.iter().zip(vals) {
                let row = r.to_usize();
                ys[row] = Arithmetic::mul_add(v.conj(), scaled_x, ys[row]);
            }
        }
    } else {
        for c in 0..cols {
            if c.is_multiple_of(128) {
                exec.check_cancelled()?;
            }
            let xc = x[c];
            let scaled_x = if unit_alpha {
                xc
            } else {
                KernelScalar::mul_fast(alpha, xc)
            };
            let (r_idx, vals) = a.lane(c);
            for (&r, &v) in r_idx.iter().zip(vals) {
                let row = r.to_usize();
                y[row] = Arithmetic::mul_add(v.conj(), scaled_x, y[row]);
            }
        }
    }

    Ok(())
}

/// Structured sparse saddle-point KKT system
/// `K = [[H, Jᴴ], [J, -C]]` with Hermitian `H` (`n × n`), constraint Jacobian `J` (`m × n`),
/// and optional Hermitian positive semi-definite compliance `C` (`m × m`, defaulting to `0`).
///
/// Implements [`LinOp<T>`] directly matrix-free across `NoTrans`, `Trans`, and `ConjTrans`
/// (with parallel primal/dual block execution under multi-lane [`Executor`]s) and provides
/// O(`n + m + nnz`) CSC assembly via [`Self::assemble_csc`] and
/// [`Self::assemble_regularized_csc`].
#[derive(Clone, Debug)]
pub struct SparseSaddleSystem<T: KernelScalar, I: SparseIndex = usize> {
    h: CompressedMat<T, I>,
    j: CompressedMat<T, I>,
    c: Option<CompressedMat<T, I>>,
}

impl<T: KernelScalar, I: SparseIndex> SparseSaddleSystem<T, I> {
    /// Validate block shapes, finiteness, and Hermiticity, normalizing all blocks to CSC storage.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `h` or `c` is not square,
    /// [`SolveError::DimensionMismatch`] if `j.ncols() != h.nrows()` or `c.shape() != (m, m)`,
    /// [`SolveError::NonFinite`] if any stored entry is `NaN` or infinite,
    /// [`SolveError::NotHermitian`] if `h` or `c` violates Hermitian symmetry, or
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if `n + m` or
    /// converted CSC offsets overflow `I`.
    pub fn new(
        h: CompressedMat<T, I>,
        j: CompressedMat<T, I>,
        c: Option<CompressedMat<T, I>>,
    ) -> Result<Self, SolveError> {
        let h_csc = normalize_hermitian_csc(h)?;
        let n = h_csc.nrows();

        if j.ncols() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (j.nrows(), n),
                actual: j.shape(),
            });
        }
        for &v in j.values() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let j_csc = if j.major() == Major::Col {
            j
        } else {
            j.to_csc()?
        };
        let m = j_csc.nrows();

        let total = n.checked_add(m).ok_or(StructureError::IndexOverflow)?;
        if total > I::MAX_USIZE || total.checked_add(1).is_none() {
            return Err(StructureError::IndexOverflow.into());
        }

        let c_csc = match c {
            Some(c_mat) => {
                if c_mat.nrows() != c_mat.ncols() {
                    return Err(SolveError::NonSquare);
                }
                if c_mat.nrows() != m {
                    return Err(SolveError::DimensionMismatch {
                        expected: (m, m),
                        actual: c_mat.shape(),
                    });
                }
                Some(normalize_hermitian_csc(c_mat)?)
            }
            None => None,
        };

        Ok(Self {
            h: h_csc,
            j: j_csc,
            c: c_csc,
        })
    }

    /// Number of primal unknowns `n`.
    #[inline]
    pub fn primal_dim(&self) -> usize {
        self.h.nrows()
    }

    /// Number of dual constraints / Lagrange multipliers `m`.
    #[inline]
    pub fn dual_dim(&self) -> usize {
        self.j.nrows()
    }

    /// Total KKT system dimension `n + m`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.primal_dim() + self.dual_dim()
    }

    /// Primal Hermitian block `H` (`n × n`, CSC).
    #[inline]
    pub fn h(&self) -> &CompressedMat<T, I> {
        &self.h
    }

    /// Constraint Jacobian block `J` (`m × n`, CSC).
    #[inline]
    pub fn j(&self) -> &CompressedMat<T, I> {
        &self.j
    }

    /// Optional dual compliance/regularization block `C` (`m × m`, CSC).
    #[inline]
    pub fn c(&self) -> Option<&CompressedMat<T, I>> {
        self.c.as_ref()
    }

    /// Assemble the full unregularized KKT matrix `K = [[H, Jᴴ], [J, -C]]` in CSC storage.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if combined
    /// matrix dimensions or nonzero counts overflow `I`.
    pub fn assemble_csc(&self) -> Result<CompressedMat<T, I>, SolveError> {
        self.assemble_regularized_csc(T::Real::ZERO, T::Real::ZERO)
    }

    /// Assemble the regularized KKT matrix
    /// `K_reg = [[H + primal_reg * I_n, Jᴴ], [J, -(C + dual_reg * I_m)]]` in CSC storage.
    ///
    /// When `primal_reg == 0` (respectively `dual_reg == 0`), no extra diagonal entries are
    /// inserted into the primal (respectively dual) block.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `primal_reg` or `dual_reg` is negative or
    /// non-finite, or [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if
    /// combined dimensions or nonzero counts overflow `I`.
    pub fn assemble_regularized_csc(
        &self,
        primal_reg: T::Real,
        dual_reg: T::Real,
    ) -> Result<CompressedMat<T, I>, SolveError> {
        let (mat, _) = self.assemble_regularized_with_plan(primal_reg, dual_reg)?;
        Ok(mat)
    }

    fn assemble_regularized_with_plan(
        &self,
        primal_reg: T::Real,
        dual_reg: T::Real,
    ) -> Result<(CompressedMat<T, I>, KktScatterPlan), SolveError> {
        if !primal_reg.is_finite() || primal_reg < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "primal_reg",
                requirement: "finite and nonnegative",
            });
        }
        if !dual_reg.is_finite() || dual_reg < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "dual_reg",
                requirement: "finite and nonnegative",
            });
        }

        let n = self.primal_dim();
        let m = self.dual_dim();
        let total = n.checked_add(m).ok_or(StructureError::IndexOverflow)?;

        if total > I::MAX_USIZE || total.checked_add(1).is_none() {
            return Err(StructureError::IndexOverflow.into());
        }

        let add_p_reg = primal_reg > T::Real::ZERO;
        let add_d_reg = dual_reg > T::Real::ZERO;
        let p_reg_t = T::from_real(primal_reg);
        let neg_d_reg_t = -T::from_real(dual_reg);

        // Build `(j_csr_pattern, j_src_remap)` so columns `n..n+m` of `K` read `Jᴴ` in strictly
        // ascending row order while preserving exact source offsets into `self.j.values()`.
        let (j_csr_pat, j_csr_src) = self.j.pattern().to_major_with_perm(Major::Row)?;
        let h_vals = self.h.values();
        let j_vals = self.j.values();
        let c_vals = self.c.as_ref().map(CompressedMat::values);

        let est_nnz = self
            .h
            .nnz()
            .saturating_add(self.j.nnz().saturating_mul(2))
            .saturating_add(self.c.as_ref().map_or(0, CompressedMat::nnz))
            .saturating_add(if add_p_reg { n } else { 0 })
            .saturating_add(if add_d_reg { m } else { 0 });

        let mut ptrs = Vec::with_capacity(total + 1);
        let mut indices = Vec::with_capacity(est_nnz);
        let mut values = Vec::with_capacity(est_nnz);
        ptrs.push(I::zero());

        let mut h_map = Vec::with_capacity(self.h.nnz());
        let mut j_map = Vec::with_capacity(self.j.nnz());
        let mut jh_map = Vec::with_capacity(self.j.nnz());
        let mut c_map = Vec::with_capacity(self.c.as_ref().map_or(0, CompressedMat::nnz));
        let mut primal_diag_dst = Vec::with_capacity(if add_p_reg { n } else { 0 });
        let mut dual_diag_dst = Vec::with_capacity(if add_d_reg { m } else { 0 });

        // Columns 0..n: [H + primal_reg * I; J].
        for col in 0..n {
            let h_range = self.h.pattern().lane_range(col);
            let h_rows = &self.h.pattern().indices()[h_range.clone()];
            let mut diag_emitted = false;

            for (offset, &row_i) in h_rows.iter().enumerate() {
                let row = row_i.to_usize();
                let src = h_range.start + offset;

                if add_p_reg && !diag_emitted && row > col {
                    let dst = values.len();
                    indices.push(I::try_from_usize(col).ok_or(StructureError::IndexOverflow)?);
                    values.push(p_reg_t);
                    primal_diag_dst.push(dst);
                    diag_emitted = true;
                }

                let dst = values.len();
                indices.push(row_i);
                let mut val = h_vals[src];
                h_map.push((dst, src));

                if row == col {
                    diag_emitted = true;
                    if add_p_reg {
                        val += p_reg_t;
                        primal_diag_dst.push(dst);
                    }
                }
                values.push(val);
            }

            if add_p_reg && !diag_emitted {
                let dst = values.len();
                indices.push(I::try_from_usize(col).ok_or(StructureError::IndexOverflow)?);
                values.push(p_reg_t);
                primal_diag_dst.push(dst);
            }

            let j_range = self.j.pattern().lane_range(col);
            let j_rows = &self.j.pattern().indices()[j_range.clone()];
            for (offset, &row_i) in j_rows.iter().enumerate() {
                let shifted = row_i
                    .to_usize()
                    .checked_add(n)
                    .ok_or(StructureError::IndexOverflow)?;
                let dst = values.len();
                let src = j_range.start + offset;
                indices.push(I::try_from_usize(shifted).ok_or(StructureError::IndexOverflow)?);
                values.push(j_vals[src]);
                j_map.push((dst, src));
            }

            ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
        }

        // Columns n..n+m: [Jᴴ; -(C + dual_reg * I)].
        let j_csr_src = j_csr_src.as_deref();
        for d_col in 0..m {
            let jh_range = j_csr_pat.lane_range(d_col);
            let jh_rows = &j_csr_pat.indices()[jh_range.clone()];
            for (offset, &row_i) in jh_rows.iter().enumerate() {
                let dst = values.len();
                let pos = jh_range.start + offset;
                let src = j_csr_src.map_or(pos, |map| map[pos]);
                indices.push(row_i);
                values.push(j_vals[src].conj());
                jh_map.push((dst, src));
            }

            let mut diag_emitted = false;
            if let (Some(c_mat), Some(cv)) = (&self.c, c_vals) {
                let c_range = c_mat.pattern().lane_range(d_col);
                let c_rows = &c_mat.pattern().indices()[c_range.clone()];

                for (offset, &row_i) in c_rows.iter().enumerate() {
                    let row = row_i.to_usize();
                    let src = c_range.start + offset;

                    if add_d_reg && !diag_emitted && row > d_col {
                        let shifted = d_col.checked_add(n).ok_or(StructureError::IndexOverflow)?;
                        let dst = values.len();
                        indices
                            .push(I::try_from_usize(shifted).ok_or(StructureError::IndexOverflow)?);
                        values.push(neg_d_reg_t);
                        dual_diag_dst.push(dst);
                        diag_emitted = true;
                    }

                    let shifted = row.checked_add(n).ok_or(StructureError::IndexOverflow)?;
                    let dst = values.len();
                    indices.push(I::try_from_usize(shifted).ok_or(StructureError::IndexOverflow)?);
                    let mut val = -cv[src];
                    c_map.push((dst, src));

                    if row == d_col {
                        diag_emitted = true;
                        if add_d_reg {
                            val += neg_d_reg_t;
                            dual_diag_dst.push(dst);
                        }
                    }
                    values.push(val);
                }
            }

            if add_d_reg && !diag_emitted {
                let shifted = d_col.checked_add(n).ok_or(StructureError::IndexOverflow)?;
                let dst = values.len();
                indices.push(I::try_from_usize(shifted).ok_or(StructureError::IndexOverflow)?);
                values.push(neg_d_reg_t);
                dual_diag_dst.push(dst);
            }

            ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
        }

        let assembled = CompressedMat::new(Major::Col, total, total, ptrs, indices, values)?;
        let plan = KktScatterPlan {
            h_map,
            j_map,
            jh_map,
            c_map,
            primal_diag_dst,
            dual_diag_dst,
        };

        Ok((assembled, plan))
    }
}

impl<T: KernelScalar, I: SparseIndex> LinOp<T> for SparseSaddleSystem<T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.dim()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.dim()
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.primal_dim();
        let m = self.dual_dim();
        let total = n + m;

        if x.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (x.len(), 1),
            });
        }
        if y.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }
        if total == 0 || alpha == T::ZERO {
            return Ok(());
        }

        if !alpha.is_finite() {
            let nan_term = alpha * T::ZERO;
            for i in 0..total {
                if i.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                y[i] += nan_term;
            }
            return Ok(());
        }

        let (x_p, x_d) = x.split_at(n)?;
        let (y_p, y_d) = y.split_at(n)?;

        let h_view = self.h.as_view();
        let j_view = self.j.as_view();
        let c_view = self.c.as_ref().map(CompressedMat::as_view);

        let apply_primal =
            |mut yp: VectorViewMut<'_, T>, ep: Executor<'_>| -> Result<(), SolveError> {
                if n == 0 {
                    return Ok(());
                }

                spmv_with_executor(h_view, trans, x_p, yp.reborrow(), Accum::Add, alpha, ep)?;

                if m > 0 {
                    let j_upper_mode = match trans {
                        ConjTrans::NoTrans | ConjTrans::ConjTrans => ConjTrans::ConjTrans,
                        ConjTrans::Trans => ConjTrans::Trans,
                    };
                    spmv_with_executor(j_view, j_upper_mode, x_d, yp, Accum::Add, alpha, ep)?;
                }

                Ok(())
            };

        let apply_dual =
            |mut yd: VectorViewMut<'_, T>, ed: Executor<'_>| -> Result<(), SolveError> {
                if m == 0 {
                    return Ok(());
                }

                if n > 0 {
                    match trans {
                        ConjTrans::NoTrans | ConjTrans::ConjTrans => {
                            spmv_with_executor(
                                j_view,
                                ConjTrans::NoTrans,
                                x_p,
                                yd.reborrow(),
                                Accum::Add,
                                alpha,
                                ed,
                            )?;
                        }
                        ConjTrans::Trans => {
                            spmv_conj_csc_add(j_view, x_p, yd.reborrow(), alpha, ed)?;
                        }
                    }
                }

                if let Some(cv) = c_view {
                    spmv_with_executor(cv, trans, x_d, yd, Accum::Add, -alpha, ed)?;
                }

                Ok(())
            };

        if exec.lanes() > 1 && n > 0 && m > 0 {
            let (res_p, res_d) = exec.join(
                stack,
                |ep, _| apply_primal(y_p, ep),
                |ed, _| apply_dual(y_d, ed),
            );
            res_p?;
            res_d
        } else {
            apply_primal(y_p, exec)?;
            apply_dual(y_d, exec)
        }
    }
}

/// Configuration options for [`SparseKktSolver`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseKktOptions {
    /// Fill-reducing symmetric ordering over the full KKT graph (default [`Ordering::Amd`]).
    pub ordering: Ordering,
    /// Optional nonnegative diagonal shift added to `H` (`H + primal_regularization * I_n`,
    /// default `0.0`).
    pub primal_regularization: f64,
    /// Optional nonnegative diagonal shift added to `C` (`-(C + dual_regularization * I_m)`,
    /// default `0.0`).
    pub dual_regularization: f64,
}

impl Default for SparseKktOptions {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            primal_regularization: 0.0,
            dual_regularization: 0.0,
        }
    }
}

impl SparseKktOptions {
    /// Return a copy with `ordering` updated.
    #[inline]
    pub fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Return a copy with `primal_regularization` updated.
    #[inline]
    pub fn with_primal_regularization(mut self, primal_regularization: f64) -> Self {
        self.primal_regularization = primal_regularization;
        self
    }

    /// Return a copy with `dual_regularization` updated.
    #[inline]
    pub fn with_dual_regularization(mut self, dual_regularization: f64) -> Self {
        self.dual_regularization = dual_regularization;
        self
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `primal_regularization` or `dual_regularization`
    /// is negative or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.primal_regularization.is_finite() || self.primal_regularization < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "primal_regularization",
                requirement: "finite and nonnegative",
            });
        }
        if !self.dual_regularization.is_finite() || self.dual_regularization < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "dual_regularization",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

/// Zero-allocation value-scatter plan from `(H, J, C)` into the assembled CSC KKT matrix.
#[derive(Clone, Debug)]
struct KktScatterPlan {
    h_map: Vec<(usize, usize)>,
    j_map: Vec<(usize, usize)>,
    jh_map: Vec<(usize, usize)>,
    c_map: Vec<(usize, usize)>,
    primal_diag_dst: Vec<usize>,
    dual_diag_dst: Vec<usize>,
}

/// Direct sparse saddle-point KKT solver backed by [`SparseLdlt`] with joint fill-reducing
/// ordering and sparse `1 × 1` / `2 × 2` Hermitian Bunch–Kaufman pivoting.
///
/// Supports fast [`Self::refactor`] reusing symbolic analysis, assembled KKT value storage, and
/// [`SparseLdlt`]'s cached Bunch–Kaufman pivot pattern and buffers, plus ergonomic primal/dual
/// [`Self::solve_split`] and [`Factorization<T>`] / [`Preconditioner<T>`] traits.
pub struct SparseKktSolver<T: KernelScalar, I: SparseIndex = usize> {
    primal_dim: usize,
    dual_dim: usize,
    options: SparseKktOptions,
    h_pattern: CompressedPattern<I>,
    j_pattern: CompressedPattern<I>,
    c_pattern: Option<CompressedPattern<I>>,
    assembled: CompressedMat<T, I>,
    scatter: KktScatterPlan,
    ldlt: SparseLdlt<T, I>,
    factor_buf: MemBuffer,
}

impl<T: KernelScalar, I: SparseIndex> std::fmt::Debug for SparseKktSolver<T, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseKktSolver")
            .field("primal_dim", &self.primal_dim)
            .field("dual_dim", &self.dual_dim)
            .field("options", &self.options)
            .field("inertia", &self.ldlt.inertia())
            .field("num_2x2_pivots", &self.ldlt.num_2x2_pivots())
            .field("factor_buf_bytes", &self.factor_buf.len())
            .finish()
    }
}

impl<T: KernelScalar, I: SparseIndex> SparseKktSolver<T, I> {
    /// Assemble and factor a sparse saddle-point KKT system via [`SparseLdlt`] with joint
    /// fill-reducing ordering and `1 × 1` / `2 × 2` Bunch–Kaufman pivoting.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::Cancelled`]
    /// if cancelled, [`SolveError::Structure`] on index overflow, or [`SolveError::Numeric`] if
    /// the KKT matrix is singular, non-finite, or numerically out of range.
    pub fn factor(
        system: &SparseSaddleSystem<T, I>,
        options: SparseKktOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let primal_reg = T::Real::from_f64(options.primal_regularization);
        let dual_reg = T::Real::from_f64(options.dual_regularization);
        let (assembled, scatter) = system.assemble_regularized_with_plan(primal_reg, dual_reg)?;

        let symbolic = SymbolicCholesky::analyze_indefinite(
            assembled.pattern(),
            CholeskyOptions {
                ordering: options.ordering,
            },
            exec,
            MemStack::new(&mut []),
        )?;

        let mut factor_buf = MemBuffer::new(symbolic.factor_scratch_req::<T>(exec));
        let ldlt = SparseLdlt::factor(assembled.as_view(), &symbolic, exec, &mut factor_buf)?;

        Ok(Self {
            primal_dim: system.primal_dim(),
            dual_dim: system.dual_dim(),
            options,
            h_pattern: system.h().pattern().clone(),
            j_pattern: system.j().pattern().clone(),
            c_pattern: system.c().map(|c| c.pattern().clone()),
            assembled,
            scatter,
            ldlt,
            factor_buf,
        })
    }

    /// Re-assemble numeric entries and refactorize `system` in place, reusing symbolic analysis,
    /// assembled CSC storage, and [`SparseLdlt`]'s Bunch–Kaufman pattern and buffers.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `system`'s primal or dual dimension differs from the factored system,
    /// [`SolveError::SymbolicMismatch`] if the sparsity pattern changed incompatibly, or
    /// [`SolveError::Numeric`] if refactorization fails (e.g. singular or non-finite values).
    pub fn refactor(
        &mut self,
        system: &SparseSaddleSystem<T, I>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if system.primal_dim() != self.primal_dim || system.dual_dim() != self.dual_dim {
            return Err(SolveError::DimensionMismatch {
                expected: (
                    self.primal_dim + self.dual_dim,
                    self.primal_dim + self.dual_dim,
                ),
                actual: (system.dim(), system.dim()),
            });
        }

        let same_patterns = system.h().pattern() == &self.h_pattern
            && system.j().pattern() == &self.j_pattern
            && system.c().map(CompressedMat::pattern) == self.c_pattern.as_ref();

        if same_patterns {
            let h_vals = system.h().values();
            let j_vals = system.j().values();
            let c_vals = system.c().map(CompressedMat::values);
            let dst = self.assembled.values_mut();

            dst.fill(T::ZERO);

            for &(d_pos, s_pos) in &self.scatter.h_map {
                dst[d_pos] = h_vals[s_pos];
            }
            for &(d_pos, s_pos) in &self.scatter.j_map {
                dst[d_pos] = j_vals[s_pos];
            }
            for &(d_pos, s_pos) in &self.scatter.jh_map {
                dst[d_pos] = j_vals[s_pos].conj();
            }
            if let Some(cv) = c_vals {
                for &(d_pos, s_pos) in &self.scatter.c_map {
                    dst[d_pos] = -cv[s_pos];
                }
            }

            if self.options.primal_regularization > 0.0 {
                let reg = T::from_real(T::Real::from_f64(self.options.primal_regularization));
                for &d_pos in &self.scatter.primal_diag_dst {
                    dst[d_pos] += reg;
                }
            }
            if self.options.dual_regularization > 0.0 {
                let neg_reg = -T::from_real(T::Real::from_f64(self.options.dual_regularization));
                for &d_pos in &self.scatter.dual_diag_dst {
                    dst[d_pos] += neg_reg;
                }
            }

            return self.ldlt.refactor_in_place(
                self.assembled.as_view(),
                exec,
                &mut self.factor_buf,
            );
        }

        let primal_reg = T::Real::from_f64(self.options.primal_regularization);
        let dual_reg = T::Real::from_f64(self.options.dual_regularization);
        let assembled = system.assemble_regularized_csc(primal_reg, dual_reg)?;

        self.ldlt
            .refactor_in_place(assembled.as_view(), exec, &mut self.factor_buf)
    }

    /// Solve the split KKT system `[[H, Jᴴ], [J, -C]] [x; λ] = [f; g]`, returning `(x, λ)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `f.len() != self.primal_dim()` or
    /// `g.len() != self.dual_dim()`, or propagates [`SolveError`] from the triangular solve.
    pub fn solve_split(&self, f: &[T], g: &[T]) -> Result<(Vec<T>, Vec<T>), SolveError> {
        if f.len() != self.primal_dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.primal_dim, 1),
                actual: (f.len(), 1),
            });
        }
        if g.len() != self.dual_dim {
            return Err(SolveError::DimensionMismatch {
                expected: (self.dual_dim, 1),
                actual: (g.len(), 1),
            });
        }

        let mut rhs = Vec::with_capacity(self.dim());
        rhs.extend_from_slice(f);
        rhs.extend_from_slice(g);

        let mut buf = MemBuffer::new(self.solve_scratch_req(1, Executor::Seq));
        self.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            ConjTrans::NoTrans,
            Executor::Seq,
            &mut buf,
        )?;

        let lambda = rhs.split_off(self.primal_dim);
        Ok((rhs, lambda))
    }

    /// Solve `K * z = rhs` for a combined `[f; g]` right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()` or propagates
    /// numerical solve errors.
    pub fn solve(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_slice_mode(ConjTrans::NoTrans, rhs)
    }

    /// Solve `Kᵀ * z = rhs` for a combined `[f; g]` right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()` or propagates
    /// numerical solve errors.
    pub fn solve_trans(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_slice_mode(ConjTrans::Trans, rhs)
    }

    /// Solve `Kᴴ * z = rhs` for a combined `[f; g]` right-hand-side vector.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.dim()` or propagates
    /// numerical solve errors.
    pub fn solve_conj_trans(&self, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        self.solve_slice_mode(ConjTrans::ConjTrans, rhs)
    }

    fn solve_slice_mode(&self, mode: ConjTrans, rhs: &[T]) -> Result<Vec<T>, SolveError> {
        let total = self.dim();
        if rhs.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (rhs.len(), 1),
            });
        }

        let mut out = rhs.to_vec();
        let mut buf = MemBuffer::new(self.solve_scratch_req(1, Executor::Seq));
        self.solve_vec_in_place(
            VectorViewMut::from_slice(&mut out),
            mode,
            Executor::Seq,
            &mut buf,
        )?;

        Ok(out)
    }

    /// Transient scratch required by [`Self::solve_in_place`] for `nrhs` right-hand sides.
    #[inline]
    pub fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        self.ldlt.solve_scratch_req(nrhs, exec)
    }

    /// Solve `op(K) * X = rhs` in place across one or more right-hand sides with zero heap
    /// allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::DimensionMismatch`] if
    /// `rhs.nrows() != self.dim()`, [`SolveError::InsufficientScratch`] if fixed scratch is too
    /// small, or [`SolveError::Numeric`] if `rhs` or triangular substitution fails numerically.
    pub fn solve_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.ldlt
            .solve_with_scratch(rhs, mode, exec, scratch.into())
    }

    /// Solve `op(K) * x = rhs` in place for a single vector with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs.into_matrix(), mode, exec, scratch)
    }

    /// Exact matrix inertia `(num_positive, num_negative, num_zero)` from Sylvester's law of
    /// inertia, accounting for both `1 × 1` and `2 × 2` Hermitian Bunch–Kaufman pivot blocks.
    #[inline]
    pub fn inertia(&self) -> (usize, usize, usize) {
        self.ldlt.inertia()
    }

    /// Number of `2 × 2` Hermitian diagonal pivot blocks used in the active factorization.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        self.ldlt.num_2x2_pivots()
    }

    /// Number of primal unknowns `n`.
    #[inline]
    pub fn primal_dim(&self) -> usize {
        self.primal_dim
    }

    /// Number of dual constraints `m`.
    #[inline]
    pub fn dual_dim(&self) -> usize {
        self.dual_dim
    }

    /// Total KKT system dimension `n + m`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.primal_dim + self.dual_dim
    }

    /// Options used to configure this solver.
    #[inline]
    pub fn options(&self) -> SparseKktOptions {
        self.options
    }

    /// Borrow the underlying [`SparseLdlt`] factorization.
    #[inline]
    pub fn ldlt(&self) -> &SparseLdlt<T, I> {
        &self.ldlt
    }
}

impl<T: KernelScalar, I: SparseIndex> Factorization<T> for SparseKktSolver<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        SparseKktSolver::dim(self)
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        SparseKktSolver::solve_scratch_req(self, nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, T>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        self.ldlt.solve_with_scratch(rhs, mode, exec, scratch)
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for SparseKktSolver<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        SparseKktSolver::dim(self)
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
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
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

/// Configuration options shared by the iterative KKT preconditioners
/// ([`KktBlockDiagPreconditioner`], [`KktBlockTriangularPreconditioner`], and
/// [`KktConstraintPreconditioner`]).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KktPreconditionerOptions {
    /// Fill-reducing ordering for internal sparse Cholesky / `LDLᴴ` factors (default
    /// [`Ordering::Amd`]).
    pub ordering: Ordering,
    /// Optional explicit nonnegative diagonal shift added to `H` before factoring `Ĥ`
    /// (default `0.0`). Block preconditioners automatically add a minimal adaptive positive
    /// shift if `H + h_diag_shift * I` is still not positive definite.
    pub h_diag_shift: f64,
    /// Optional explicit nonnegative diagonal shift added to the approximate Schur complement
    /// `Ŝ = C + J diag(|Re(H_ii)|)⁻¹ Jᴴ` (or to `C` in [`KktConstraintPreconditioner`],
    /// default `0.0`).
    pub schur_diag_shift: f64,
    /// Relative floor for `|Re(H_ii)|` when forming the inverse-diagonal weight in
    /// `J diag(|Re(H_ii)|)⁻¹ Jᴴ` (default `1e-12`).
    pub min_h_diag: f64,
}

impl Default for KktPreconditionerOptions {
    fn default() -> Self {
        Self {
            ordering: Ordering::Amd,
            h_diag_shift: 0.0,
            schur_diag_shift: 0.0,
            min_h_diag: 1e-12,
        }
    }
}

impl KktPreconditionerOptions {
    /// Return a copy with `ordering` updated.
    #[inline]
    pub fn with_ordering(mut self, ordering: Ordering) -> Self {
        self.ordering = ordering;
        self
    }

    /// Return a copy with `h_diag_shift` updated.
    #[inline]
    pub fn with_h_diag_shift(mut self, h_diag_shift: f64) -> Self {
        self.h_diag_shift = h_diag_shift;
        self
    }

    /// Return a copy with `schur_diag_shift` updated.
    #[inline]
    pub fn with_schur_diag_shift(mut self, schur_diag_shift: f64) -> Self {
        self.schur_diag_shift = schur_diag_shift;
        self
    }

    /// Return a copy with `min_h_diag` updated.
    #[inline]
    pub fn with_min_h_diag(mut self, min_h_diag: f64) -> Self {
        self.min_h_diag = min_h_diag;
        self
    }

    /// Validate all configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any shift is negative or non-finite, or if
    /// `min_h_diag` is not strictly positive and finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.h_diag_shift.is_finite() || self.h_diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "h_diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        if !self.schur_diag_shift.is_finite() || self.schur_diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "schur_diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        if !self.min_h_diag.is_finite() || self.min_h_diag <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "min_h_diag",
                requirement: "finite and strictly positive",
            });
        }

        Ok(())
    }
}

/// Factor a Hermitian CSC matrix `mat` via [`SparseCholesky`], automatically applying a minimal
/// positive diagonal shift if `mat + explicit_shift * I` is semi-definite or indefinite.
fn factor_hpd_with_shift<T: KernelScalar, I: SparseIndex>(
    mat: &CompressedMat<T, I>,
    explicit_shift: T::Real,
    ordering: Ordering,
    exec: Executor<'_>,
) -> Result<(SparseCholesky<T, I>, T::Real), SolveError> {
    let n = mat.nrows();
    let opts = CholeskyOptions { ordering };

    if n == 0 {
        let sym = SymbolicCholesky::analyze(mat.pattern(), opts, exec, MemStack::new(&mut []))?;
        let mut buf = MemBuffer::new(StackReq::EMPTY);
        let chol = SparseCholesky::factor(mat.as_view(), &sym, exec, &mut buf)?;
        return Ok((chol, explicit_shift));
    }

    // Attempt with only the caller-requested shift first (no pattern copy when shift == 0).
    let initial_res = if explicit_shift == T::Real::ZERO {
        let sym = SymbolicCholesky::analyze(mat.pattern(), opts, exec, MemStack::new(&mut []))?;
        let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(exec));
        SparseCholesky::factor(mat.as_view(), &sym, exec, &mut buf)
    } else {
        let shifted = mat.add_diag(T::from_real(explicit_shift))?;
        let sym = SymbolicCholesky::analyze(shifted.pattern(), opts, exec, MemStack::new(&mut []))?;
        let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(exec));
        SparseCholesky::factor(shifted.as_view(), &sym, exec, &mut buf)
    };

    match initial_res {
        Ok(chol) => return Ok((chol, explicit_shift)),
        Err(SolveError::Numeric(NumericError::NotPositiveDefinite { .. })) => {}
        Err(other) => return Err(other),
    }

    // Compute scale and Gershgorin lower bound (supporting both full and lower-only CSC input).
    let mut scale = T::Real::ZERO;
    let mut diag_re = vec![T::Real::ZERO; n];
    let mut off_sum = vec![T::Real::ZERO; n];
    let mut has_upper = false;
    let mut has_lower = false;

    for (col, diag_slot) in diag_re.iter_mut().enumerate() {
        let (rows, vals) = mat.as_view().lane(col);
        for (&row_i, &v) in rows.iter().zip(vals) {
            let row = row_i.to_usize();
            let a = v.abs();
            if a > scale {
                scale = a;
            }
            if row == col {
                *diag_slot = v.real();
            } else if row < col {
                has_upper = true;
            } else {
                has_lower = true;
            }
        }
    }

    let single_triangle = has_upper ^ has_lower;
    for col in 0..n {
        let (rows, vals) = mat.as_view().lane(col);
        for (&row_i, &v) in rows.iter().zip(vals) {
            let row = row_i.to_usize();
            if row != col {
                let a = v.abs();
                off_sum[col] += a;
                if single_triangle {
                    off_sum[row] += a;
                }
            }
        }
    }

    if scale == T::Real::ZERO {
        scale = T::Real::ONE;
    }

    let mut min_gersh = T::Real::MAX;
    for i in 0..n {
        let lb = diag_re[i] + explicit_shift - off_sum[i];
        if lb < min_gersh {
            min_gersh = lb;
        }
    }

    // Build a base matrix guaranteed to contain every diagonal slot, then reuse one symbolic
    // analysis across progressive shift attempts.
    let base = mat.add_diag(T::from_real(explicit_shift))?;
    let diag_slots: Vec<usize> = (0..n)
        .map(|i| {
            base.pattern()
                .find_offset(i, i)
                .expect("add_diag guarantees every diagonal slot exists")
        })
        .collect();
    let base_diag_vals: Vec<T> = diag_slots.iter().map(|&p| base.values()[p]).collect();

    let sym = SymbolicCholesky::analyze(base.pattern(), opts, exec, MemStack::new(&mut []))?;
    let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(exec));
    let mut candidate = base;

    let gersh_shift = if min_gersh <= T::Real::ZERO {
        -min_gersh + scale * T::Real::from_f64(1e-2)
    } else {
        scale * T::Real::from_f64(1e-2)
    };

    let rel_steps = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0];
    let mut shifts: Vec<T::Real> = rel_steps
        .iter()
        .map(|&s| scale * T::Real::from_f64(s))
        .collect();
    shifts.push(gersh_shift);
    shifts.push(gersh_shift * T::Real::from_f64(2.0) + scale);

    for extra in shifts {
        if extra <= T::Real::ZERO || !extra.is_finite() {
            continue;
        }
        let extra_t = T::from_real(extra);
        let vals_mut = candidate.values_mut();
        for (&slot, &orig_d) in diag_slots.iter().zip(&base_diag_vals) {
            vals_mut[slot] = orig_d + extra_t;
        }

        match SparseCholesky::factor(candidate.as_view(), &sym, exec, &mut buf) {
            Ok(chol) => return Ok((chol, explicit_shift + extra)),
            Err(SolveError::Numeric(NumericError::NotPositiveDefinite { .. })) => continue,
            Err(other) => return Err(other),
        }
    }

    Err(SolveError::not_positive_definite(0))
}

/// Form the lower-triangular Hermitian CSC sparse approximate Schur complement
/// `Ŝ = C + J diag(|Re(H_ii)|)⁻¹ Jᴴ` (`m × m`).
///
/// Computing only the lower triangle (`row >= col`) halves SpGEMM work and guarantees exact
/// structural and numerical Hermiticity with real diagonals for [`SparseCholesky`].
fn form_approx_schur_lower_csc<T: KernelScalar, I: SparseIndex>(
    system: &SparseSaddleSystem<T, I>,
    min_h_diag: f64,
    exec: Executor<'_>,
) -> Result<CompressedMat<T, I>, SolveError> {
    let n = system.primal_dim();
    let m = system.dual_dim();

    if m == 0 {
        let ptrs = vec![I::zero()];
        return Ok(CompressedMat::new(
            Major::Col,
            0,
            0,
            ptrs,
            Vec::new(),
            Vec::new(),
        )?);
    }

    let mut diag_abs = vec![T::Real::ZERO; n];
    let mut max_diag = T::Real::ZERO;

    for (i, slot) in diag_abs.iter_mut().enumerate() {
        if let Some(&v) = system.h().get(i, i) {
            let a = v.real().abs();
            *slot = a;
            if a > max_diag {
                max_diag = a;
            }
        }
    }

    let eps_floor = T::Real::EPSILON * T::Real::from_f64(64.0);
    let rel_floor = T::Real::from_f64(min_h_diag).max(eps_floor);
    let abs_floor = rel_floor * max_diag.max(T::Real::ONE);

    let inv_diag: Vec<T::Real> = diag_abs
        .into_iter()
        .map(|d| KernelScalar::div_fast(T::Real::ONE, d.max(abs_floor)))
        .collect();

    let j_csc = system.j().as_view();
    let j_csr = system.j().to_csr()?;
    let j_csr_view = j_csr.as_view();
    let c_view = system.c().map(CompressedMat::as_view);

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(m.saturating_mul(4));
    let mut values = Vec::with_capacity(m.saturating_mul(4));
    ptrs.push(I::zero());

    let mut marker = vec![usize::MAX; m];
    let mut acc = vec![T::ZERO; m];
    let mut active: Vec<usize> = Vec::new();

    for col in 0..m {
        if col.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        active.clear();

        // Accumulate lower-triangle entries of `C[:, col]`.
        if let Some(cv) = c_view {
            let (c_rows, c_vals) = cv.lane(col);
            let start = c_rows.partition_point(|r| r.to_usize() < col);
            for (&row_i, &v) in c_rows[start..].iter().zip(&c_vals[start..]) {
                let row = row_i.to_usize();
                marker[row] = col;
                active.push(row);
                acc[row] = v;
            }
        }

        // Accumulate lower-triangle entries of `(J * diag(inv_diag) * Jᴴ)[:, col]`.
        let (j_cols, j_row_vals) = j_csr_view.lane(col);
        for (&k_i, &j_col_k) in j_cols.iter().zip(j_row_vals) {
            let k = k_i.to_usize();
            let weight = j_col_k.conj().scale(inv_diag[k]);
            if weight == T::ZERO {
                continue;
            }

            let (j_rows, j_col_vals) = j_csc.lane(k);
            let start = j_rows.partition_point(|r| r.to_usize() < col);
            for (&row_i, &j_row_k) in j_rows[start..].iter().zip(&j_col_vals[start..]) {
                let row = row_i.to_usize();
                if marker[row] != col {
                    marker[row] = col;
                    active.push(row);
                    acc[row] = KernelScalar::mul_fast(j_row_k, weight);
                } else {
                    acc[row] = Arithmetic::mul_add(j_row_k, weight, acc[row]);
                }
            }
        }

        active.sort_unstable();
        for &row in &active {
            let mut val = acc[row];
            acc[row] = T::ZERO;

            if row == col {
                val = T::from_real(val.real());
            }

            if val != T::ZERO || row == col {
                indices.push(I::try_from_usize(row).ok_or(StructureError::IndexOverflow)?);
                values.push(val);
            }
        }

        ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
    }

    let mat = CompressedMat::new(Major::Col, m, m, ptrs, indices, values)?;
    Ok(mat)
}

/// Murphy–Golub–Wathen (2000) Hermitian positive-definite block-diagonal KKT preconditioner
/// `P_diag = blkdiag(Ĥ, Ŝ)`.
///
/// Approximates `H` via [`SparseCholesky`] (with optional or automatic positive diagonal shift
/// when `H` is semi-definite/indefinite) and factors the sparse approximate Schur complement
/// `Ŝ = C + J diag(|Re(H_ii)|)⁻¹ Jᴴ` via [`SparseCholesky`]. Because `P_diag` is strictly
/// Hermitian positive definite, it plugs directly into `gemmstone_krylov::Minres`.
#[derive(Clone, Debug)]
pub struct KktBlockDiagPreconditioner<T: KernelScalar, I: SparseIndex = usize> {
    primal_dim: usize,
    dual_dim: usize,
    h_chol: SparseCholesky<T, I>,
    s_chol: SparseCholesky<T, I>,
    h_shift_applied: T::Real,
    schur_shift_applied: T::Real,
}

impl<T: KernelScalar, I: SparseIndex> KktBlockDiagPreconditioner<T, I> {
    /// Build a block-diagonal HPD preconditioner using default [`KktPreconditionerOptions`] and
    /// [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::build`].
    pub fn new(system: &SparseSaddleSystem<T, I>) -> Result<Self, SolveError> {
        Self::build(system, KktPreconditionerOptions::default(), Executor::Seq)
    }

    /// Build a block-diagonal HPD preconditioner `blkdiag(Ĥ, Ŝ)` for `system`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::Cancelled`]
    /// if cancelled, or propagates sparse Cholesky / structure errors if building `Ĥ` or `Ŝ`
    /// fails.
    pub fn build(
        system: &SparseSaddleSystem<T, I>,
        options: KktPreconditionerOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let h_shift = T::Real::from_f64(options.h_diag_shift);
        let (h_chol, h_shift_applied) =
            factor_hpd_with_shift(system.h(), h_shift, options.ordering, exec)?;

        let s_approx = form_approx_schur_lower_csc(system, options.min_h_diag, exec)?;
        let s_shift = T::Real::from_f64(options.schur_diag_shift);
        let (s_chol, schur_shift_applied) =
            factor_hpd_with_shift(&s_approx, s_shift, options.ordering, exec)?;

        Ok(Self {
            primal_dim: system.primal_dim(),
            dual_dim: system.dual_dim(),
            h_chol,
            s_chol,
            h_shift_applied,
            schur_shift_applied,
        })
    }

    /// Number of primal unknowns `n`.
    #[inline]
    pub fn primal_dim(&self) -> usize {
        self.primal_dim
    }

    /// Number of dual constraints `m`.
    #[inline]
    pub fn dual_dim(&self) -> usize {
        self.dual_dim
    }

    /// Total diagonal shift applied to `H` when factoring `Ĥ`.
    #[inline]
    pub fn h_shift_applied(&self) -> T::Real {
        self.h_shift_applied
    }

    /// Total diagonal shift applied to `Ŝ` when factoring the approximate Schur complement.
    #[inline]
    pub fn schur_shift_applied(&self) -> T::Real {
        self.schur_shift_applied
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for KktBlockDiagPreconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.primal_dim + self.dual_dim
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let per_lane = self
            .h_chol
            .solve_scratch_req(1, Executor::Seq)
            .or(self.s_chol.solve_scratch_req(1, Executor::Seq));

        if exec.lanes() > 1 && self.primal_dim > 0 && self.dual_dim > 0 {
            exec.fission_scratch_req(per_lane)
        } else {
            per_lane
        }
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let total = self.dim();

        if r.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (z.len(), 1),
            });
        }
        if total == 0 {
            return Ok(());
        }

        let n = self.primal_dim;
        let m = self.dual_dim;

        for i in 0..total {
            z[i] = r[i];
        }

        let (z_p, z_d) = z.split_at(n)?;

        if exec.lanes() > 1 && n > 0 && m > 0 {
            let (res_p, res_d) = exec.join(
                stack,
                |_, sl| {
                    self.h_chol
                        .solve_vec_trans_in_place(z_p, trans, Executor::Seq, sl)
                },
                |_, sr| {
                    self.s_chol
                        .solve_vec_trans_in_place(z_d, trans, Executor::Seq, sr)
                },
            );
            res_p?;
            res_d
        } else {
            if n > 0 {
                self.h_chol
                    .solve_vec_trans_in_place(z_p, trans, Executor::Seq, &mut *stack)?;
            }
            if m > 0 {
                self.s_chol
                    .solve_vec_trans_in_place(z_d, trans, Executor::Seq, stack)?;
            }
            Ok(())
        }
    }
}

/// Elman–Silvester–Wathen lower block-triangular KKT preconditioner
/// `P_tri = [[Ĥ, 0], [J, -Ŝ]]`.
///
/// Pairs with `Gmres` / `Fgmres` for rapid convergence and supports exact `NoTrans`, `Trans`,
/// and `ConjTrans` application:
/// - `NoTrans`: `x = Ĥ⁻¹ f`, `λ = Ŝ⁻¹ (J x - g)`
/// - `Trans`: `λ = -Ŝ⁻ᵀ g`, `x = Ĥ⁻ᵀ (f - Jᵀ λ)`
/// - `ConjTrans`: `λ = -Ŝ⁻ᴴ g`, `x = Ĥ⁻ᴴ (f - Jᴴ λ)`
#[derive(Clone, Debug)]
pub struct KktBlockTriangularPreconditioner<T: KernelScalar, I: SparseIndex = usize> {
    primal_dim: usize,
    dual_dim: usize,
    h_chol: SparseCholesky<T, I>,
    s_chol: SparseCholesky<T, I>,
    j: CompressedMat<T, I>,
    h_shift_applied: T::Real,
    schur_shift_applied: T::Real,
}

impl<T: KernelScalar, I: SparseIndex> KktBlockTriangularPreconditioner<T, I> {
    /// Build a lower block-triangular preconditioner using default [`KktPreconditionerOptions`]
    /// and [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::build`].
    pub fn new(system: &SparseSaddleSystem<T, I>) -> Result<Self, SolveError> {
        Self::build(system, KktPreconditionerOptions::default(), Executor::Seq)
    }

    /// Build a lower block-triangular preconditioner `[[Ĥ, 0], [J, -Ŝ]]⁻¹` for `system`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::Cancelled`]
    /// if cancelled, or propagates sparse Cholesky / structure errors if building `Ĥ` or `Ŝ`
    /// fails.
    pub fn build(
        system: &SparseSaddleSystem<T, I>,
        options: KktPreconditionerOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let h_shift = T::Real::from_f64(options.h_diag_shift);
        let (h_chol, h_shift_applied) =
            factor_hpd_with_shift(system.h(), h_shift, options.ordering, exec)?;

        let s_approx = form_approx_schur_lower_csc(system, options.min_h_diag, exec)?;
        let s_shift = T::Real::from_f64(options.schur_diag_shift);
        let (s_chol, schur_shift_applied) =
            factor_hpd_with_shift(&s_approx, s_shift, options.ordering, exec)?;

        Ok(Self {
            primal_dim: system.primal_dim(),
            dual_dim: system.dual_dim(),
            h_chol,
            s_chol,
            j: system.j().clone(),
            h_shift_applied,
            schur_shift_applied,
        })
    }

    /// Number of primal unknowns `n`.
    #[inline]
    pub fn primal_dim(&self) -> usize {
        self.primal_dim
    }

    /// Number of dual constraints `m`.
    #[inline]
    pub fn dual_dim(&self) -> usize {
        self.dual_dim
    }

    /// Total diagonal shift applied to `H` when factoring `Ĥ`.
    #[inline]
    pub fn h_shift_applied(&self) -> T::Real {
        self.h_shift_applied
    }

    /// Total diagonal shift applied to `Ŝ` when factoring the approximate Schur complement.
    #[inline]
    pub fn schur_shift_applied(&self) -> T::Real {
        self.schur_shift_applied
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for KktBlockTriangularPreconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.primal_dim + self.dual_dim
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.h_chol
            .solve_scratch_req(1, exec)
            .or(self.s_chol.solve_scratch_req(1, exec))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let total = self.dim();

        if r.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != total {
            return Err(SolveError::DimensionMismatch {
                expected: (total, 1),
                actual: (z.len(), 1),
            });
        }
        if total == 0 {
            return Ok(());
        }

        let n = self.primal_dim;
        let m = self.dual_dim;
        let (r_p, r_d) = r.split_at(n)?;
        let (mut z_p, mut z_d) = z.split_at(n)?;

        match trans {
            ConjTrans::NoTrans => {
                // 1. x = Ĥ⁻¹ f
                for i in 0..n {
                    z_p[i] = r_p[i];
                }
                if n > 0 {
                    self.h_chol.solve_vec_trans_in_place(
                        z_p.reborrow(),
                        ConjTrans::NoTrans,
                        exec,
                        &mut *stack,
                    )?;
                }

                // 2. λ = Ŝ⁻¹ (J x - g)
                for i in 0..m {
                    z_d[i] = -r_d[i];
                }
                if n > 0 && m > 0 {
                    spmv_with_executor(
                        self.j.as_view(),
                        ConjTrans::NoTrans,
                        z_p.as_view(),
                        z_d.reborrow(),
                        Accum::Add,
                        T::ONE,
                        exec,
                    )?;
                }
                if m > 0 {
                    self.s_chol
                        .solve_vec_trans_in_place(z_d, ConjTrans::NoTrans, exec, stack)?;
                }
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                // Upper block-triangular adjoint/transpose solve:
                // 1. λ = -op(Ŝ)⁻¹ g
                for i in 0..m {
                    z_d[i] = -r_d[i];
                }
                if m > 0 {
                    self.s_chol.solve_vec_trans_in_place(
                        z_d.reborrow(),
                        trans,
                        exec,
                        &mut *stack,
                    )?;
                }

                // 2. x = op(Ĥ)⁻¹ (f - op(J) λ)
                for i in 0..n {
                    z_p[i] = r_p[i];
                }
                if n > 0 && m > 0 {
                    spmv_with_executor(
                        self.j.as_view(),
                        trans,
                        z_d.as_view(),
                        z_p.reborrow(),
                        Accum::Add,
                        -T::ONE,
                        exec,
                    )?;
                }
                if n > 0 {
                    self.h_chol
                        .solve_vec_trans_in_place(z_p, trans, exec, stack)?;
                }
            }
        }

        Ok(())
    }
}

/// Keller–Gould–Wathen (2000) indefinite constraint preconditioner
/// `P_C = [[G, Jᴴ], [J, -C]]` where `G = diag(H)`, factored once via [`SparseLdlt`].
///
/// Enforces exact linearized constraints `J x - C λ = g` at every Krylov application, pairs with
/// `Gmres` / `Fgmres`, solves diagonal-`H` KKT systems in a single iteration, and supports
/// `NoTrans`, `Trans`, and `ConjTrans`.
#[derive(Clone, Debug)]
pub struct KktConstraintPreconditioner<T: KernelScalar, I: SparseIndex = usize> {
    primal_dim: usize,
    dual_dim: usize,
    ldlt: SparseLdlt<T, I>,
}

impl<T: KernelScalar, I: SparseIndex> KktConstraintPreconditioner<T, I> {
    /// Build a constraint preconditioner using default [`KktPreconditionerOptions`] and
    /// [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::build`].
    pub fn new(system: &SparseSaddleSystem<T, I>) -> Result<Self, SolveError> {
        Self::build(system, KktPreconditionerOptions::default(), Executor::Seq)
    }

    /// Build a constraint preconditioner `P_C = [[diag(H), Jᴴ], [J, -C]]` factored via
    /// [`SparseLdlt`] with joint fill-reducing ordering and `1 × 1` / `2 × 2` Bunch–Kaufman
    /// pivoting.
    ///
    /// If `diag(H)` contains zero entries that render `P_C` singular on unconstrained primal
    /// degrees of freedom, zero diagonals of `G` are automatically replaced by a small positive
    /// floor scaled by `options.min_h_diag`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::Cancelled`]
    /// if cancelled, or propagates [`SolveError`] if factoring `P_C` fails.
    pub fn build(
        system: &SparseSaddleSystem<T, I>,
        options: KktPreconditionerOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let n = system.primal_dim();
        let m = system.dual_dim();
        let h_shift = T::Real::from_f64(options.h_diag_shift);
        let c_shift = T::Real::from_f64(options.schur_diag_shift);

        let mut g_diag = vec![T::Real::ZERO; n];
        let mut max_diag = T::Real::ZERO;

        for (i, slot) in g_diag.iter_mut().enumerate() {
            if let Some(&v) = system.h().get(i, i) {
                let re = v.real();
                *slot = re;
                if re.abs() > max_diag {
                    max_diag = re.abs();
                }
            }
        }

        let build_diag_mat = |diag: &[T::Real]| -> Result<CompressedMat<T, I>, SolveError> {
            let mut ptrs = Vec::with_capacity(n + 1);
            let mut indices = Vec::with_capacity(n);
            let mut values = Vec::with_capacity(n);
            ptrs.push(I::zero());

            for (i, &d) in diag.iter().enumerate() {
                if d != T::Real::ZERO {
                    indices.push(I::try_from_usize(i).ok_or(StructureError::IndexOverflow)?);
                    values.push(T::from_real(d));
                }
                ptrs.push(I::try_from_usize(values.len()).ok_or(StructureError::IndexOverflow)?);
            }

            Ok(CompressedMat::new(Major::Col, n, n, ptrs, indices, values)?)
        };

        let factor_for_diag = |diag: &[T::Real]| -> Result<SparseLdlt<T, I>, SolveError> {
            let g_mat = build_diag_mat(diag)?;
            let precond_sys = SparseSaddleSystem {
                h: g_mat,
                j: system.j().clone(),
                c: system.c().cloned(),
            };
            let p_csc = precond_sys.assemble_regularized_csc(h_shift, c_shift)?;
            let sym = SymbolicCholesky::analyze_indefinite(
                p_csc.pattern(),
                CholeskyOptions {
                    ordering: options.ordering,
                },
                exec,
                MemStack::new(&mut []),
            )?;
            let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(exec));
            SparseLdlt::factor(p_csc.as_view(), &sym, exec, &mut buf)
        };

        let ldlt = match factor_for_diag(&g_diag) {
            Ok(f) => f,
            Err(SolveError::Numeric(NumericError::Singular { .. })) => {
                // Only perturb zero/tiny diagonal entries of G if exact diag(H) is singular.
                let floor = T::Real::from_f64(options.min_h_diag).max(T::Real::from_f64(1e-6))
                    * max_diag.max(T::Real::ONE);
                for d in &mut g_diag {
                    if d.abs() < floor {
                        *d = floor;
                    }
                }
                factor_for_diag(&g_diag)?
            }
            Err(other) => return Err(other),
        };

        Ok(Self {
            primal_dim: n,
            dual_dim: m,
            ldlt,
        })
    }

    /// Number of primal unknowns `n`.
    #[inline]
    pub fn primal_dim(&self) -> usize {
        self.primal_dim
    }

    /// Number of dual constraints `m`.
    #[inline]
    pub fn dual_dim(&self) -> usize {
        self.dual_dim
    }

    /// Inertia `(num_positive, num_negative, num_zero)` of the factored constraint preconditioner.
    #[inline]
    pub fn inertia(&self) -> (usize, usize, usize) {
        self.ldlt.inertia()
    }

    /// Number of `2 × 2` Hermitian Bunch–Kaufman pivots used inside `P_C`.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        self.ldlt.num_2x2_pivots()
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for KktConstraintPreconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.primal_dim + self.dual_dim
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.ldlt.solve_scratch_req(1, exec)
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.ldlt.solve_scratch_req(nrhs, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_block(trans, r.as_matrix(), z.into_matrix(), exec, stack)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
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
        self.ldlt
            .solve_with_scratch(z, trans, exec, Scratch::Fixed(stack))
    }
}
