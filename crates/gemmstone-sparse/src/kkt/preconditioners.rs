//! Block-diagonal, block-triangular, and constraint preconditioners for sparse saddle-point systems.

use super::*;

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
