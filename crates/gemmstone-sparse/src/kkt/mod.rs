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

mod preconditioners;

pub use preconditioners::{
    KktBlockDiagPreconditioner, KktBlockTriangularPreconditioner, KktConstraintPreconditioner,
    KktPreconditionerOptions,
};
