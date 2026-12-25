//! Unsymmetric incomplete LU preconditioners for real and complex Krylov solvers
//! (`Gmres`, `Fgmres`, `BiCgStab`):
//! - [`Ilu0Preconditioner`]: zero-fill `ILU(0)` with pattern-locked zero-allocation
//!   [`Ilu0Workspace::factor`] for Newton-Krylov and frequency-sweep inner loops.
//! - [`IlutPreconditioner`]: Saad's dual-threshold `ILUT(p, tau)` ([`IlutOptions`]) with
//!   row-norm drop tolerance, per-row fill cap, and phase-preserving diagonal shift.
use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use crate::op::Preconditioner;
use gemmstone_core::Arithmetic;
use gemmstone_core::{
    Elementary, Executor, Float, KernelScalar, LANE_ALIGN, Magnitude, MemStack, One, StackReq,
    VectorView, VectorViewMut, Zero,
};
use gemmstone_core::{NumericError, SolveError};

const NONE: usize = usize::MAX;
const MISSING_SRC: u32 = u32::MAX;

/// Configuration parameters for zero-fill [`Ilu0Preconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ilu0Options {
    /// Relative diagonal perturbation `α ≥ 0` shifting near-zero or missing pivots away from zero
    /// along their complex phase by `α ‖A[i, :]‖₂`.
    pub diag_shift: f64,
    /// When `true`, compute a maximum-product bipartite matching (`MC64`) row permutation `P * A`
    /// before building the `ILU(0)` pattern so zero-diagonal saddle-point or constraint rows
    /// receive strong diagonal pivots.
    #[cfg_attr(feature = "serde", serde(default))]
    pub diagonal_matching: bool,
}

impl Default for Ilu0Options {
    fn default() -> Self {
        Self {
            diag_shift: 0.0,
            diagonal_matching: false,
        }
    }
}

impl Ilu0Options {
    /// Set the relative diagonal shift (`>= 0`).
    #[inline]
    pub const fn with_diag_shift(mut self, diag_shift: f64) -> Self {
        self.diag_shift = diag_shift;
        self
    }

    /// Enable or disable MC64 maximum-product diagonal matching before factorization.
    #[inline]
    pub const fn with_diagonal_matching(mut self, enabled: bool) -> Self {
        self.diagonal_matching = enabled;
        self
    }
}

/// Configuration parameters for Saad's dual-threshold [`IlutPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IlutOptions {
    /// Relative drop threshold `τ ≥ 0`: off-diagonal multipliers/entries with
    /// `|v| ≤ τ ‖A[i, :]‖₂` are discarded.
    pub drop_tol: f64,
    /// Maximum number of off-diagonal entries retained in each row of strict lower `L`
    /// and strict upper `U` (`p`).
    pub max_fill_per_row: usize,
    /// Relative diagonal perturbation `α ≥ 0` shifting near-zero or missing pivots
    /// away from zero along their complex phase by `α max(‖A[i, :]‖₂, 1)`.
    pub diag_shift: f64,
    /// When `true`, compute a maximum-product bipartite matching (`MC64`) row permutation `P * A`
    /// before `ILUT` so zero-diagonal rows receive strong diagonal pivots.
    #[cfg_attr(feature = "serde", serde(default))]
    pub diagonal_matching: bool,
}

impl Default for IlutOptions {
    fn default() -> Self {
        Self {
            drop_tol: 1e-4,
            max_fill_per_row: 20,
            diag_shift: 0.0,
            diagonal_matching: false,
        }
    }
}

impl IlutOptions {
    /// Set the relative drop threshold (`>= 0`).
    #[inline]
    pub const fn with_drop_tol(mut self, drop_tol: f64) -> Self {
        self.drop_tol = drop_tol;
        self
    }

    /// Set the maximum retained off-diagonal fill entries per row in each of `L` and `U`.
    #[inline]
    pub const fn with_max_fill_per_row(mut self, max_fill_per_row: usize) -> Self {
        self.max_fill_per_row = max_fill_per_row;
        self
    }

    /// Set the relative diagonal shift (`>= 0`).
    #[inline]
    pub const fn with_diag_shift(mut self, diag_shift: f64) -> Self {
        self.diag_shift = diag_shift;
        self
    }

    /// Enable or disable MC64 maximum-product diagonal matching before factorization.
    #[inline]
    pub const fn with_diagonal_matching(mut self, enabled: bool) -> Self {
        self.diagonal_matching = enabled;
        self
    }
}

#[inline]
fn is_shift_retryable(err: &SolveError) -> bool {
    matches!(
        err,
        SolveError::Numeric(
            NumericError::Singular { .. } | NumericError::OutOfRange | NumericError::NonFinite
        )
    )
}

fn validate_shift_schedule(shifts: &[f64]) -> Result<(), SolveError> {
    if shifts.is_empty() {
        return Err(SolveError::InvalidOption {
            name: "diag_shift_schedule",
            requirement: "nonempty slice of finite nonnegative shifts",
        });
    }
    for &s in shifts {
        if !s.is_finite() || s < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "diag_shift_schedule",
                requirement: "all shifts finite and nonnegative",
            });
        }
    }
    Ok(())
}

type RowPermPair = (Vec<usize>, Vec<usize>);

/// Compute a bijective row permutation `row_perm` (`(P * A)[i, j] = A[row_perm[i], j]`) and its
/// inverse `inv_row_perm` (`inv_row_perm[orig_r] = i`) placing MC64 maximum-product matched
/// entries onto the diagonal. Returns `None` when the identity permutation is already matched.
fn compute_diagonal_row_perm<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
) -> Result<Option<RowPermPair>, SolveError> {
    let n = mat.nrows();
    if n <= 1 {
        return Ok(None);
    }
    let wt = crate::lu::max_product_transversal(mat)?;
    let mut row_perm = wt.col_match;
    if wt.structural_rank < n {
        let mut free_rows = Vec::with_capacity(n - wt.structural_rank);
        for (r, &m) in wt.row_match.iter().enumerate() {
            if m == usize::MAX {
                free_rows.push(r);
            }
        }
        let mut next_free = 0usize;
        for slot in &mut row_perm {
            if *slot == usize::MAX {
                *slot = free_rows[next_free];
                next_free += 1;
            }
        }
    }
    if row_perm.iter().enumerate().all(|(i, &r)| i == r) {
        return Ok(None);
    }
    let mut inv_row_perm = vec![0usize; n];
    for (i, &orig_r) in row_perm.iter().enumerate() {
        inv_row_perm[orig_r] = i;
    }
    Ok(Some((row_perm, inv_row_perm)))
}

/// Zero-fill incomplete LU (`ILU(0)`) preconditioner with pattern-locked zero-allocation
/// [`Ilu0Workspace::factor`] and allocation-free [`Preconditioner::apply`].
#[derive(Clone, Debug)]
pub struct Ilu0Preconditioner<T: KernelScalar, I: SparseIndex = usize> {
    n: usize,
    input_major: Major,
    input_nnz: usize,
    pattern_hash: u128,
    diag_shift: T::Real,
    row_perm: Option<Vec<usize>>,
    row_ptrs: Vec<usize>,
    diag_ptrs: Vec<usize>,
    col_indices: Vec<I>,
    /// Pre-resolved index into `mat.values()` for every internal CSR slot (`u32::MAX` if synthetic diagonal).
    src_offsets: Vec<u32>,
    lu_values: Vec<T>,
    inv_diag: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> Ilu0Preconditioner<T, I> {
    /// Scratch memory required for [`Ilu0Workspace::factor`].
    pub fn refactor_scratch_req(n: usize) -> StackReq {
        if n == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new::<usize>(n)
        }
    }

    /// Build an `ILU(0)` preconditioner from a square `CSC` or `CSR` sparse matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` or elimination produces a non-finite entry, [`SolveError::OutOfRange`] if `mat.nnz()`
    /// exceeds `u32::MAX - 1`, an index overflows `I`, or a multiplier/inverse pivot overflows, or
    /// [`SolveError::singular`] if a zero diagonal pivot is encountered.
    pub fn factor(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::factor_with_diag_shift(mat, T::Real::ZERO)
    }

    /// Build an `ILU(0)` preconditioner with an optional non-negative diagonal shift
    /// `diag_shift` stabilizing zero-diagonal saddle-point or branch-constraint rows.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `diag_shift` is negative or non-finite,
    /// [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if `mat` or
    /// elimination produces a non-finite entry, [`SolveError::OutOfRange`] if `mat.nnz()` exceeds
    /// `u32::MAX - 1`, an index overflows `I`, or scaling/inversion overflows, or
    /// [`SolveError::singular`] if a zero pivot is encountered.
    pub fn factor_with_diag_shift(
        mat: CompressedView<'_, T, I>,
        diag_shift: T::Real,
    ) -> Result<Self, SolveError> {
        if !diag_shift.is_finite() || diag_shift < T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        let mut pre = Self::build_structure(mat, diag_shift, false)?;
        let mut buf = gemmstone_core::MemBuffer::new(Self::refactor_scratch_req(pre.n));
        pre.refactor(mat, MemStack::new(&mut buf))?;
        Ok(pre)
    }

    /// Build an `ILU(0)` preconditioner with full [`Ilu0Options`] (including optional MC64
    /// maximum-product diagonal matching).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options.diag_shift` is negative or non-finite,
    /// [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if `mat` or
    /// elimination produces a non-finite entry, [`SolveError::OutOfRange`] if `mat.nnz()` exceeds
    /// `u32::MAX - 1`, an index overflows `I`, or scaling/inversion overflows,
    /// [`SolveError::singular`] if a zero pivot is encountered, or propagates any [`SolveError`]
    /// from MC64 diagonal matching when enabled.
    pub fn factor_with_options(
        mat: CompressedView<'_, T, I>,
        options: Ilu0Options,
    ) -> Result<Self, SolveError> {
        if !options.diag_shift.is_finite() || options.diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        let shift = T::Real::from_f64(options.diag_shift);
        let mut pre = Self::build_structure(mat, shift, options.diagonal_matching)?;
        let mut buf = gemmstone_core::MemBuffer::new(Self::refactor_scratch_req(pre.n));
        pre.refactor(mat, MemStack::new(&mut buf))?;
        Ok(pre)
    }

    /// Build an `ILU(0)` preconditioner trying each relative diagonal shift in `shifts` in order
    /// (e.g. `&[0.0, 1e-9, 1e-4]`) whenever numeric factorization encounters a zero or overflowing
    /// pivot. Builds the internal CSR structure and optional diagonal matching only once.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `shifts` is empty or contains a negative or
    /// non-finite entry, [`SolveError::NonSquare`] if `mat` is not square,
    /// [`SolveError::OutOfRange`] if `mat.nnz()` exceeds `u32::MAX - 1` or index conversion
    /// overflows `I`, or the final [`SolveError::Numeric`] failure (`Singular`, `OutOfRange`, or
    /// `NonFinite`) if every shift fails (or any [`SolveError`] from MC64 matching when enabled).
    pub fn factor_with_shift_schedule(
        mat: CompressedView<'_, T, I>,
        options: Ilu0Options,
        shifts: &[f64],
    ) -> Result<Self, SolveError> {
        validate_shift_schedule(shifts)?;
        let mut pre =
            Self::build_structure(mat, T::Real::from_f64(shifts[0]), options.diagonal_matching)?;
        let mut buf = gemmstone_core::MemBuffer::new(Self::refactor_scratch_req(pre.n));
        let mut last_err = None;
        for &shift in shifts {
            pre.diag_shift = T::Real::from_f64(shift);
            match pre.refactor(mat, MemStack::new(&mut buf)) {
                Ok(()) => return Ok(pre),
                Err(err) if is_shift_retryable(&err) => last_err = Some(err),
                Err(err) => return Err(err),
            }
        }
        Err(last_err.expect("nonempty shift schedule"))
    }

    /// Optional MC64 row permutation `row_perm` (`(P * A)[i, j] = A[row_perm[i], j]`) applied
    /// when `diagonal_matching` produced a non-identity matching.
    #[inline]
    pub fn row_perm(&self) -> Option<&[usize]> {
        self.row_perm.as_deref()
    }

    /// Active relative diagonal shift used in the most recent factorization.
    #[inline]
    pub fn diag_shift(&self) -> T::Real {
        self.diag_shift
    }

    fn build_structure(
        mat: CompressedView<'_, T, I>,
        diag_shift: T::Real,
        diagonal_matching: bool,
    ) -> Result<Self, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = mat.nrows();
        let input_major = mat.major();
        let input_nnz = mat.nnz();
        let pattern_hash = mat.pattern_hash();

        if input_nnz >= MISSING_SRC as usize {
            return Err(SolveError::OutOfRange);
        }

        if n == 0 {
            return Ok(Self {
                n: 0,
                input_major,
                input_nnz,
                pattern_hash,
                diag_shift,
                row_perm: None,
                row_ptrs: vec![0],
                diag_ptrs: Vec::new(),
                col_indices: Vec::new(),
                src_offsets: Vec::new(),
                lu_values: Vec::new(),
                inv_diag: Vec::new(),
            });
        }

        let perm_pair = if diagonal_matching {
            compute_diagonal_row_perm(mat)?
        } else {
            None
        };
        let (row_perm, inv_row_perm) = match perm_pair {
            Some((p, inv)) => (Some(p), Some(inv)),
            None => (None, None),
        };

        // Assemble internal CSR pattern (always including a `(i, i)` diagonal slot per row)
        // along with a direct `src_offsets` gather map from `mat.values()`.
        let mut rows: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n];
        match input_major {
            Major::Row => {
                let ptrs = mat.ptrs();
                let idxs = mat.indices();
                for orig_r in 0..n {
                    let r = inv_row_perm.as_ref().map_or(orig_r, |inv| inv[orig_r]);
                    let row_vec = &mut rows[r];
                    let s = ptrs[orig_r].to_usize();
                    let e = ptrs[orig_r + 1].to_usize();
                    row_vec.reserve((e - s) + 1);
                    let mut saw_diag = false;
                    for (offset, &idx) in idxs[s..e].iter().enumerate() {
                        let pos = s + offset;
                        let c = idx.to_usize();
                        if !saw_diag && c > r {
                            row_vec.push((r, MISSING_SRC));
                            saw_diag = true;
                        }
                        if c == r {
                            saw_diag = true;
                        }
                        row_vec.push((c, pos as u32));
                    }
                    if !saw_diag {
                        row_vec.push((r, MISSING_SRC));
                    }
                }
            }
            Major::Col => {
                let ptrs = mat.ptrs();
                let idxs = mat.indices();
                for c in 0..n {
                    let s = ptrs[c].to_usize();
                    let e = ptrs[c + 1].to_usize();
                    for (offset, &idx) in idxs[s..e].iter().enumerate() {
                        let pos = s + offset;
                        let orig_r = idx.to_usize();
                        let r = inv_row_perm.as_ref().map_or(orig_r, |inv| inv[orig_r]);
                        rows[r].push((c, pos as u32));
                    }
                }
                for (r, row_vec) in rows.iter_mut().enumerate() {
                    row_vec.sort_unstable_by_key(|&(c, _)| c);
                    if row_vec.binary_search_by_key(&r, |&(c, _)| c).is_err() {
                        row_vec.push((r, MISSING_SRC));
                        row_vec.sort_unstable_by_key(|&(c, _)| c);
                    }
                }
            }
        }

        let total_slots: usize = rows.iter().map(Vec::len).sum();
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut diag_ptrs = Vec::with_capacity(n);
        let mut col_indices = Vec::with_capacity(total_slots);
        let mut src_offsets = Vec::with_capacity(total_slots);
        row_ptrs.push(0);

        for (r, row_vec) in rows.into_iter().enumerate() {
            let mut diag_pos = NONE;
            for (c, src) in row_vec {
                if c == r {
                    diag_pos = col_indices.len();
                }
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                col_indices.push(ci);
                src_offsets.push(src);
            }
            debug_assert_ne!(diag_pos, NONE);
            diag_ptrs.push(diag_pos);
            row_ptrs.push(col_indices.len());
        }

        Ok(Self {
            n,
            input_major,
            input_nnz,
            pattern_hash,
            diag_shift,
            row_perm,
            row_ptrs,
            diag_ptrs,
            col_indices,
            src_offsets,
            lu_values: vec![T::ZERO; total_slots],
            inv_diag: vec![T::ZERO; n],
        })
    }

    /// Recompute numeric `ILU(0)` factors in place for a matrix with the exact same sparsity
    /// pattern, performing **zero heap allocations**.
    fn refactor(
        &mut self,
        mat: CompressedView<'_, T, I>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        if mat.nrows() != self.n {
            return Err(SolveError::DimensionMismatch {
                expected: (self.n, self.n),
                actual: mat.shape(),
            });
        }
        if mat.major() != self.input_major
            || mat.nnz() != self.input_nnz
            || mat.pattern_hash() != self.pattern_hash
        {
            return Err(SolveError::SymbolicMismatch);
        }
        if self.n == 0 {
            return Ok(());
        }

        let vals = mat.values();
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        // Gather input values into pattern-locked CSR slots.
        for (dst, &src) in self.lu_values.iter_mut().zip(&self.src_offsets) {
            *dst = if src == MISSING_SRC {
                T::ZERO
            } else {
                vals[src as usize]
            };
        }

        let n = self.n;
        let (mut iw, _) = stack.make_with::<usize>(n, |_| NONE);
        let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
        let max_sq = T::Real::MAX / T::Real::from_f64(1e8);
        let has_shift = self.diag_shift > T::Real::ZERO;

        for i in 0..n {
            let r_start = self.row_ptrs[i];
            let r_diag = self.diag_ptrs[i];
            let r_end = self.row_ptrs[i + 1];

            let mut row_norm = T::Real::ZERO;

            if has_shift {
                let mut sum_sq = T::Real::ZERO;
                let mut any_nonzero = false;

                for (pos, (&col_idx, &val)) in (r_start..r_end).zip(
                    self.col_indices[r_start..r_end]
                        .iter()
                        .zip(&self.lu_values[r_start..r_end]),
                ) {
                    iw[col_idx.to_usize()] = pos;

                    if val != T::ZERO {
                        any_nonzero = true;
                        sum_sq += val.abs_sq();
                    }
                }

                if any_nonzero {
                    if sum_sq.is_finite() && sum_sq >= min_sq && sum_sq <= max_sq {
                        row_norm = sum_sq.sqrt();
                    } else {
                        let mut r_scale = T::Real::ZERO;

                        for &val in &self.lu_values[r_start..r_end] {
                            let a = val.abs();

                            if a > r_scale {
                                r_scale = a;
                            }
                        }

                        if r_scale > T::Real::ZERO {
                            let st = T::from_real(r_scale);
                            let mut sq = T::Real::ZERO;

                            for &val in &self.lu_values[r_start..r_end] {
                                let s = KernelScalar::div_fast(val, st);
                                sq += s.abs_sq();
                            }

                            row_norm = r_scale * sq.sqrt();
                        }
                    }
                }
            } else {
                for (pos, &col_idx) in (r_start..r_end).zip(&self.col_indices[r_start..r_end]) {
                    iw[col_idx.to_usize()] = pos;
                }
            }

            // IKJ elimination across strict lower columns `k < i` in row `i`.
            for p in r_start..r_diag {
                let k = self.col_indices[p].to_usize();
                let l_ik = KernelScalar::mul_fast(self.lu_values[p], self.inv_diag[k]);

                if !l_ik.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                self.lu_values[p] = l_ik;

                if l_ik != T::ZERO {
                    let neg_lik = -l_ik;
                    let u_start = self.diag_ptrs[k] + 1;
                    let u_end = self.row_ptrs[k + 1];

                    for q in u_start..u_end {
                        let j = self.col_indices[q].to_usize();
                        let dst = iw[j];

                        if dst != NONE {
                            let u_kj = self.lu_values[q];
                            self.lu_values[dst] =
                                Arithmetic::mul_add(neg_lik, u_kj, self.lu_values[dst]);
                        }
                    }
                }
            }

            // Clear row markers and check finiteness of all updated entries in row `i` in one pass.
            let mut row_nonfinite = false;

            for (&col_idx, &val) in self.col_indices[r_start..r_end]
                .iter()
                .zip(&self.lu_values[r_start..r_end])
            {
                iw[col_idx.to_usize()] = NONE;

                if !val.is_finite() {
                    row_nonfinite = true;
                }
            }

            if row_nonfinite {
                return Err(SolveError::NonFinite);
            }

            let mut u_ii = self.lu_values[r_diag];

            if has_shift {
                let shift = if row_norm == T::Real::ZERO {
                    self.diag_shift
                } else {
                    self.diag_shift * row_norm
                };

                if !shift.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                u_ii = shift_pivot_away_from_zero(u_ii, shift);
                self.lu_values[r_diag] = u_ii;
            }

            if !u_ii.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if u_ii == T::ZERO {
                return Err(SolveError::singular(i));
            }

            let inv = KernelScalar::div_fast(T::ONE, u_ii);

            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            self.inv_diag[i] = inv;
        }

        Ok(())
    }

    /// Number of stored nonzeros across `L` and `U` (including the `n` diagonal pivots).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.lu_values.len()
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for Ilu0Preconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let n = self.n;
        if r.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let row_ptrs = &self.row_ptrs;
        let diag_ptrs = &self.diag_ptrs;
        let col_indices = &self.col_indices;
        let lu_values = &self.lu_values;
        let inv_diag = &self.inv_diag;

        if let (Some(rs), Some(zs)) = (r.as_slice(), z.as_mut_slice()) {
            // 1. Forward solve: L * y = P * r (contiguous slice fast path).
            if let Some(perm) = &self.row_perm {
                for i in 0..n {
                    if i % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = rs[perm[i]];
                    let ls = row_ptrs[i];
                    let le = diag_ptrs[i];

                    for (&c_idx, &lv) in col_indices[ls..le].iter().zip(&lu_values[ls..le]) {
                        sum = Arithmetic::mul_add(-lv, zs[c_idx.to_usize()], sum);
                    }

                    zs[i] = sum;
                }
            } else {
                for i in 0..n {
                    if i % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = rs[i];
                    let ls = row_ptrs[i];
                    let le = diag_ptrs[i];

                    for (&c_idx, &lv) in col_indices[ls..le].iter().zip(&lu_values[ls..le]) {
                        sum = Arithmetic::mul_add(-lv, zs[c_idx.to_usize()], sum);
                    }

                    zs[i] = sum;
                }
            }

            // 2. Backward solve: U * z = y (contiguous slice fast path).
            for i in (0..n).rev() {
                if i % 128 == 0 {
                    exec.check_cancelled()?;
                }

                let mut sum = zs[i];
                let us = diag_ptrs[i] + 1;
                let ue = row_ptrs[i + 1];

                for (&c_idx, &uv) in col_indices[us..ue].iter().zip(&lu_values[us..ue]) {
                    sum = Arithmetic::mul_add(-uv, zs[c_idx.to_usize()], sum);
                }

                zs[i] = KernelScalar::mul_fast(sum, inv_diag[i]);
            }

            return Ok(());
        }

        // 1. Forward solve: L * y = P * r (general strided fallback).
        for i in 0..n {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }

            let mut sum = match &self.row_perm {
                Some(perm) => r[perm[i]],
                None => r[i],
            };
            let ls = row_ptrs[i];
            let le = diag_ptrs[i];

            for (&c_idx, &lv) in col_indices[ls..le].iter().zip(&lu_values[ls..le]) {
                sum = Arithmetic::mul_add(-lv, z[c_idx.to_usize()], sum);
            }

            z[i] = sum;
        }

        // 2. Backward solve: U * z = y (general strided fallback).
        for i in (0..n).rev() {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }

            let mut sum = z[i];
            let us = diag_ptrs[i] + 1;
            let ue = row_ptrs[i + 1];

            for (&c_idx, &uv) in col_indices[us..ue].iter().zip(&lu_values[us..ue]) {
                sum = Arithmetic::mul_add(-uv, z[c_idx.to_usize()], sum);
            }

            z[i] = KernelScalar::mul_fast(sum, inv_diag[i]);
        }

        Ok(())
    }
}

/// Saad's dual-threshold incomplete LU (`ILUT(p, tau)`) preconditioner for unsymmetric
/// real and complex sparse systems, supporting zero-allocation warm [`IlutWorkspace::factor`]
/// updates and allocation-free [`Preconditioner::apply`].
#[derive(Clone, Debug)]
pub struct IlutPreconditioner<T: KernelScalar, I: SparseIndex = usize> {
    n: usize,
    row_perm: Option<Vec<usize>>,
    l_row_ptrs: Vec<usize>,
    l_col_indices: Vec<I>,
    l_values: Vec<T>,
    u_row_ptrs: Vec<usize>,
    u_col_indices: Vec<I>,
    u_values: Vec<T>,
    inv_diag: Vec<T>,
    csc_ptrs: Vec<usize>,
    csc_cols: Vec<I>,
    csc_vals: Vec<T>,
}

impl<T: KernelScalar, I: SparseIndex> IlutPreconditioner<T, I> {
    /// Construct an empty `IlutPreconditioner` container ready for [`IlutWorkspace::factor`].
    fn empty() -> Self {
        Self {
            n: 0,
            row_perm: None,
            l_row_ptrs: Vec::new(),
            l_col_indices: Vec::new(),
            l_values: Vec::new(),
            u_row_ptrs: Vec::new(),
            u_col_indices: Vec::new(),
            u_values: Vec::new(),
            inv_diag: Vec::new(),
            csc_ptrs: Vec::new(),
            csc_cols: Vec::new(),
            csc_vals: Vec::new(),
        }
    }

    /// Optional MC64 row permutation `row_perm` (`(P * A)[i, j] = A[row_perm[i], j]`) applied
    /// when `options.diagonal_matching` produced a non-identity matching.
    #[inline]
    pub fn row_perm(&self) -> Option<&[usize]> {
        self.row_perm.as_deref()
    }

    /// Transient `MemStack` scratch required by [`IlutWorkspace::factor`] for an
    /// `n × n` matrix.
    pub fn factor_scratch_req(n: usize) -> StackReq {
        if n == 0 {
            StackReq::EMPTY
        } else {
            StackReq::new_aligned::<T>(n, LANE_ALIGN)
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<usize>(n))
                .and(StackReq::new::<(usize, T)>(n))
        }
    }

    /// Factorize a square `CSC` or `CSR` sparse matrix using Saad's dual-threshold `ILUT(p, tau)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::InvalidOption`] if
    /// `options.drop_tol` or `options.diag_shift` is negative or non-finite,
    /// [`SolveError::NonFinite`] if `mat` or elimination produces a non-finite entry,
    /// [`SolveError::OutOfRange`] if index conversion or multiplier/pivot inversion overflows,
    /// [`SolveError::singular`] if a zero pivot is encountered, or propagates any [`SolveError`]
    /// from MC64 matching when enabled.
    pub fn factor(mat: CompressedView<'_, T, I>, options: IlutOptions) -> Result<Self, SolveError> {
        let mut pre = Self::empty();
        let mut buf = gemmstone_core::MemBuffer::new(StackReq::EMPTY);
        pre.factor_into(mat, options, (&mut buf).into())?;
        Ok(pre)
    }

    /// Factorize a square `CSC` or `CSR` matrix trying each relative diagonal shift in `shifts`
    /// in order (e.g. `&[0.0, 1e-9, 1e-4]`) whenever numeric factorization hits a zero or
    /// overflowing pivot.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `shifts` is empty, contains a negative or
    /// non-finite entry, or `options.drop_tol` is invalid; [`SolveError::NonSquare`] if `mat` is
    /// not square; or the final [`SolveError::Numeric`] failure (`Singular`, `OutOfRange`, or
    /// `NonFinite`) if every shift fails.
    pub fn factor_with_shift_schedule(
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        shifts: &[f64],
    ) -> Result<Self, SolveError> {
        validate_shift_schedule(shifts)?;
        let mut pre = Self::empty();
        let mut buf = gemmstone_core::MemBuffer::new(StackReq::EMPTY);
        pre.factor_with_shift_schedule_into(mat, options, shifts, (&mut buf).into())?;
        Ok(pre)
    }

    fn factor_with_shift_schedule_into(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        shifts: &[f64],
        mut scratch: gemmstone_core::Scratch<'_>,
    ) -> Result<(), SolveError> {
        validate_shift_schedule(shifts)?;
        let mut last_err = None;
        for &shift in shifts {
            let attempt_opts = options.with_diag_shift(shift);
            match self.factor_into(mat, attempt_opts, scratch.reborrow()) {
                Ok(()) => return Ok(()),
                Err(err) if is_shift_retryable(&err) => last_err = Some(err),
                Err(err) => return Err(err),
            }
        }
        Err(last_err.expect("nonempty shift schedule"))
    }

    /// Factorize `mat` into `self`, reusing `self`'s internal `L`/`U` buffer capacities and
    /// drawing all temporary row accumulators, heaps, and candidate slices from `scratch` so
    /// warm Newton iterations perform **zero heap allocations** once `L`/`U` capacities settle.
    fn factor_into(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        mut scratch: gemmstone_core::Scratch<'_>,
    ) -> Result<(), SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        if !options.drop_tol.is_finite() || options.drop_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "drop_tol",
                requirement: "finite and nonnegative",
            });
        }
        if !options.diag_shift.is_finite() || options.diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        let n = mat.nrows();
        if n == 0 {
            self.n = 0;
            self.row_perm = None;
            self.l_row_ptrs.clear();
            self.l_row_ptrs.push(0);
            self.l_col_indices.clear();
            self.l_values.clear();
            self.u_row_ptrs.clear();
            self.u_row_ptrs.push(0);
            self.u_col_indices.clear();
            self.u_values.clear();
            self.inv_diag.clear();
            return Ok(());
        }

        let vals = mat.values();
        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let (row_perm, inv_row_perm) = if options.diagonal_matching {
            match compute_diagonal_row_perm(mat)? {
                Some((p, inv)) => (Some(p), Some(inv)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        self.row_perm = row_perm;

        let stack = scratch.try_as_stack(Self::factor_scratch_req(n))?;

        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w_marker, stack) = stack.make_with::<usize>(n, |_| NONE);
        let (mut counts_or_cur, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut lower_heap, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut upper_cols, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut cand, _) = stack.make_with::<(usize, T)>(n, |_| (0, T::ZERO));

        let use_internal_csr = mat.major() == Major::Col || inv_row_perm.is_some();
        if mat.major() == Major::Col {
            counts_or_cur.fill(0);
            for c in 0..n {
                let (rows, _) = mat.lane(c);
                for &r in rows {
                    let ru = inv_row_perm
                        .as_ref()
                        .map_or(r.to_usize(), |inv| inv[r.to_usize()]);
                    counts_or_cur[ru] += 1;
                }
            }
            self.csc_ptrs.resize(n + 1, 0);
            self.csc_ptrs[0] = 0;
            for r in 0..n {
                self.csc_ptrs[r + 1] = self.csc_ptrs[r] + counts_or_cur[r];
            }
            let nnz = self.csc_ptrs[n];
            self.csc_cols.resize(nnz, I::zero());
            self.csc_vals.resize(nnz, T::ZERO);
            counts_or_cur.copy_from_slice(&self.csc_ptrs[..n]);
            for c in 0..n {
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                let (rows, cvals) = mat.lane(c);
                for (&r, &v) in rows.iter().zip(cvals) {
                    let ru = inv_row_perm
                        .as_ref()
                        .map_or(r.to_usize(), |inv| inv[r.to_usize()]);
                    let dst = counts_or_cur[ru];
                    self.csc_cols[dst] = ci;
                    self.csc_vals[dst] = v;
                    counts_or_cur[ru] = dst + 1;
                }
            }
        } else if let Some(perm) = &self.row_perm {
            self.csc_ptrs.resize(n + 1, 0);
            self.csc_ptrs[0] = 0;
            for (i, &orig_r) in perm.iter().enumerate() {
                let (cols, _) = mat.lane(orig_r);
                self.csc_ptrs[i + 1] = self.csc_ptrs[i] + cols.len();
            }
            let nnz = self.csc_ptrs[n];
            self.csc_cols.resize(nnz, I::zero());
            self.csc_vals.resize(nnz, T::ZERO);
            for (i, &orig_r) in perm.iter().enumerate() {
                let (cols, rvals) = mat.lane(orig_r);
                let s = self.csc_ptrs[i];
                let e = self.csc_ptrs[i + 1];
                self.csc_cols[s..e].copy_from_slice(cols);
                self.csc_vals[s..e].copy_from_slice(rvals);
            }
        }

        let drop_tol = T::Real::from_f64(options.drop_tol);
        let diag_shift = T::Real::from_f64(options.diag_shift);
        let p_cap = options.max_fill_per_row;
        let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
        let max_sq = T::Real::MAX * T::Real::from_f64(1e-8);

        self.l_row_ptrs.clear();
        if self.l_row_ptrs.capacity() < n + 1 {
            self.l_row_ptrs.reserve(n + 1 - self.l_row_ptrs.len());
        }
        self.l_row_ptrs.push(0);
        self.l_col_indices.clear();
        self.l_values.clear();

        self.u_row_ptrs.clear();
        if self.u_row_ptrs.capacity() < n + 1 {
            self.u_row_ptrs.reserve(n + 1 - self.u_row_ptrs.len());
        }
        self.u_row_ptrs.push(0);
        self.u_col_indices.clear();
        self.u_values.clear();

        self.inv_diag.resize(n, T::ZERO);

        for i in 0..n {
            let mut heap_len = 0usize;
            let mut upper_len = 0usize;
            let mut l_cand_len = 0usize;
            let mut w_diag = T::ZERO;

            let (r_cols, r_vals): (&[I], &[T]) = if !use_internal_csr {
                mat.lane(i)
            } else {
                let s = self.csc_ptrs[i];
                let e = self.csc_ptrs[i + 1];
                (&self.csc_cols[s..e], &self.csc_vals[s..e])
            };

            let mut sum_sq = T::Real::ZERO;
            let mut any_nonzero = false;

            for &v in r_vals {
                if v != T::ZERO {
                    any_nonzero = true;
                    sum_sq += v.abs_sq();
                }
            }

            let (row_norm, tau_i) = if !any_nonzero {
                (T::Real::ZERO, T::Real::ZERO)
            } else if sum_sq.is_finite() && sum_sq >= min_sq && sum_sq <= max_sq {
                let rn = sum_sq.sqrt();
                let t = if drop_tol == T::Real::ZERO {
                    T::Real::ZERO
                } else {
                    let prod = drop_tol * rn;

                    if prod.is_finite() {
                        prod
                    } else {
                        T::Real::INFINITY
                    }
                };
                (rn, t)
            } else {
                let mut r_scale = T::Real::ZERO;

                for &v in r_vals {
                    let a = v.abs();

                    if a > r_scale {
                        r_scale = a;
                    }
                }

                if r_scale == T::Real::ZERO {
                    (T::Real::ZERO, T::Real::ZERO)
                } else {
                    let st = T::from_real(r_scale);
                    let mut sq = T::Real::ZERO;

                    for &v in r_vals {
                        let s = KernelScalar::div_fast(v, st);
                        sq += s.abs_sq();
                    }

                    let root = sq.sqrt();
                    let rn = r_scale * root;
                    let t = if drop_tol == T::Real::ZERO {
                        T::Real::ZERO
                    } else if rn.is_finite() {
                        let prod = drop_tol * rn;

                        if prod.is_finite() {
                            prod
                        } else {
                            T::Real::INFINITY
                        }
                    } else {
                        let prod = (drop_tol * r_scale) * root;

                        if prod.is_finite() {
                            prod
                        } else {
                            T::Real::INFINITY
                        }
                    };
                    (rn, t)
                }
            };

            let tau_sq = tau_i * tau_i;
            let tau_sq_ok = tau_i == T::Real::ZERO || (tau_sq.is_finite() && tau_sq >= min_sq);

            for (&c_i, &v) in r_cols.iter().zip(r_vals) {
                if v == T::ZERO {
                    continue;
                }
                let c = c_i.to_usize();
                if c < i {
                    w[c] = v;
                    w_marker[c] = i;
                    min_heap_push(&mut lower_heap, &mut heap_len, c);
                } else if c == i {
                    w_diag = v;
                } else {
                    w[c] = v;
                    w_marker[c] = i;
                    upper_cols[upper_len] = c;
                    upper_len += 1;
                }
            }

            let clear_row_workspace = |w: &mut [T],
                                       w_marker: &mut [usize],
                                       lower_heap: &[usize],
                                       heap_len: usize,
                                       upper_cols: &[usize],
                                       upper_len: usize| {
                for &c in &lower_heap[..heap_len] {
                    w[c] = T::ZERO;
                    w_marker[c] = NONE;
                }
                for &c in &upper_cols[..upper_len] {
                    w[c] = T::ZERO;
                    w_marker[c] = NONE;
                }
            };

            while let Some(k) = min_heap_pop(&mut lower_heap, &mut heap_len) {
                let wk = w[k];
                w[k] = T::ZERO;
                w_marker[k] = NONE;

                if !wk.is_finite() {
                    clear_row_workspace(
                        &mut w,
                        &mut w_marker,
                        &lower_heap,
                        heap_len,
                        &upper_cols,
                        upper_len,
                    );
                    return Err(SolveError::NonFinite);
                }

                if wk == T::ZERO {
                    continue;
                }

                let mult = KernelScalar::mul_fast(wk, self.inv_diag[k]);

                if !mult.is_finite() {
                    clear_row_workspace(
                        &mut w,
                        &mut w_marker,
                        &lower_heap,
                        heap_len,
                        &upper_cols,
                        upper_len,
                    );
                    return Err(SolveError::OutOfRange);
                }

                if !exceeds_drop_tol(mult, tau_i, tau_sq, tau_sq_ok, min_sq) {
                    continue;
                }

                if p_cap > 0 {
                    cand[l_cand_len] = (k, mult);
                    l_cand_len += 1;
                }

                let neg_mult = -mult;
                let us = self.u_row_ptrs[k];
                let ue = self.u_row_ptrs[k + 1];

                for (&j_idx, &u_kj) in self.u_col_indices[us..ue]
                    .iter()
                    .zip(&self.u_values[us..ue])
                {
                    let j = j_idx.to_usize();

                    if j == i {
                        w_diag = Arithmetic::mul_add(neg_mult, u_kj, w_diag);
                    } else if j < i {
                        if w_marker[j] != i {
                            w[j] = KernelScalar::mul_fast(neg_mult, u_kj);
                            w_marker[j] = i;
                            min_heap_push(&mut lower_heap, &mut heap_len, j);
                        } else {
                            w[j] = Arithmetic::mul_add(neg_mult, u_kj, w[j]);
                        }
                    } else if w_marker[j] != i {
                        w[j] = KernelScalar::mul_fast(neg_mult, u_kj);
                        w_marker[j] = i;
                        upper_cols[upper_len] = j;
                        upper_len += 1;
                    } else {
                        w[j] = Arithmetic::mul_add(neg_mult, u_kj, w[j]);
                    }
                }
            }

            let l_kept = truncate_and_sort_slice(&mut cand[..l_cand_len], p_cap, min_sq);

            for &(c, val) in l_kept {
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                self.l_col_indices.push(ci);
                self.l_values.push(val);
            }

            self.l_row_ptrs.push(self.l_col_indices.len());

            let mut u_cand_len = 0usize;
            let mut row_nonfinite = !w_diag.is_finite();

            for &j in &upper_cols[..upper_len] {
                let wj = w[j];
                w[j] = T::ZERO;
                w_marker[j] = NONE;

                if !wj.is_finite() {
                    row_nonfinite = true;
                } else if p_cap > 0 && exceeds_drop_tol(wj, tau_i, tau_sq, tau_sq_ok, min_sq) {
                    cand[u_cand_len] = (j, wj);
                    u_cand_len += 1;
                }
            }

            if row_nonfinite {
                return Err(SolveError::NonFinite);
            }

            let u_kept = truncate_and_sort_slice(&mut cand[..u_cand_len], p_cap, min_sq);

            for &(c, val) in u_kept {
                let ci = I::try_from_usize(c).ok_or(SolveError::OutOfRange)?;
                self.u_col_indices.push(ci);
                self.u_values.push(val);
            }

            self.u_row_ptrs.push(self.u_col_indices.len());

            if diag_shift > T::Real::ZERO {
                let scale = if row_norm > T::Real::ZERO && row_norm.is_finite() {
                    row_norm
                } else {
                    T::Real::ONE
                };
                w_diag = shift_pivot_away_from_zero(w_diag, diag_shift * scale);
            }
            if !w_diag.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if w_diag == T::ZERO {
                return Err(SolveError::singular(i));
            }
            let inv = KernelScalar::div_fast(T::ONE, w_diag);
            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            self.inv_diag[i] = inv;
        }

        self.n = n;
        Ok(())
    }

    /// Release excess capacity across `L`/`U` factor buffers and temporary CSC transpose scratch.
    pub fn shrink_to_fit(&mut self) {
        self.l_row_ptrs.shrink_to_fit();
        self.l_col_indices.shrink_to_fit();
        self.l_values.shrink_to_fit();
        self.u_row_ptrs.shrink_to_fit();
        self.u_col_indices.shrink_to_fit();
        self.u_values.shrink_to_fit();
        self.inv_diag.shrink_to_fit();
        self.csc_ptrs = Vec::new();
        self.csc_cols = Vec::new();
        self.csc_vals = Vec::new();
    }

    /// Number of strict lower-triangular nonzeros retained in `L`.
    #[inline]
    pub fn l_nnz(&self) -> usize {
        self.l_values.len()
    }

    /// Number of strict upper-triangular nonzeros retained in `U`.
    #[inline]
    pub fn u_nnz(&self) -> usize {
        self.u_values.len()
    }

    /// Total nonzeros stored across `L`, `U`, and the `n` diagonal pivots.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.l_values.len() + self.u_values.len() + self.n
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for IlutPreconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    #[inline]
    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let n = self.n;
        if r.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        if n == 0 {
            return Ok(());
        }

        let l_ptrs = &self.l_row_ptrs;
        let l_cols = &self.l_col_indices;
        let l_vals = &self.l_values;
        let u_ptrs = &self.u_row_ptrs;
        let u_cols = &self.u_col_indices;
        let u_vals = &self.u_values;
        let inv_diag = &self.inv_diag;

        if let (Some(rs), Some(zs)) = (r.as_slice(), z.as_mut_slice()) {
            // 1. Unit-lower forward solve `L * y = P * r` (contiguous slice fast path).
            if let Some(perm) = &self.row_perm {
                for i in 0..n {
                    if i % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = rs[perm[i]];
                    let ls = l_ptrs[i];
                    let le = l_ptrs[i + 1];

                    for (&c_idx, &lv) in l_cols[ls..le].iter().zip(&l_vals[ls..le]) {
                        sum = Arithmetic::mul_add(-lv, zs[c_idx.to_usize()], sum);
                    }

                    zs[i] = sum;
                }
            } else {
                for i in 0..n {
                    if i % 128 == 0 {
                        exec.check_cancelled()?;
                    }

                    let mut sum = rs[i];
                    let ls = l_ptrs[i];
                    let le = l_ptrs[i + 1];

                    for (&c_idx, &lv) in l_cols[ls..le].iter().zip(&l_vals[ls..le]) {
                        sum = Arithmetic::mul_add(-lv, zs[c_idx.to_usize()], sum);
                    }

                    zs[i] = sum;
                }
            }

            // 2. Upper backward solve `U * z = y` (contiguous slice fast path).
            for i in (0..n).rev() {
                if i % 128 == 0 {
                    exec.check_cancelled()?;
                }

                let mut sum = zs[i];
                let us = u_ptrs[i];
                let ue = u_ptrs[i + 1];

                for (&c_idx, &uv) in u_cols[us..ue].iter().zip(&u_vals[us..ue]) {
                    sum = Arithmetic::mul_add(-uv, zs[c_idx.to_usize()], sum);
                }

                zs[i] = KernelScalar::mul_fast(sum, inv_diag[i]);
            }

            return Ok(());
        }

        // 1. Unit-lower forward solve `L * y = P * r` (general strided fallback).
        for i in 0..n {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }

            let mut sum = match &self.row_perm {
                Some(perm) => r[perm[i]],
                None => r[i],
            };
            let ls = l_ptrs[i];
            let le = l_ptrs[i + 1];

            for (&c_idx, &lv) in l_cols[ls..le].iter().zip(&l_vals[ls..le]) {
                sum = Arithmetic::mul_add(-lv, z[c_idx.to_usize()], sum);
            }

            z[i] = sum;
        }

        // 2. Upper backward solve `U * z = y` (general strided fallback).
        for i in (0..n).rev() {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }

            let mut sum = z[i];
            let us = u_ptrs[i];
            let ue = u_ptrs[i + 1];

            for (&c_idx, &uv) in u_cols[us..ue].iter().zip(&u_vals[us..ue]) {
                sum = Arithmetic::mul_add(-uv, z[c_idx.to_usize()], sum);
            }

            z[i] = KernelScalar::mul_fast(sum, inv_diag[i]);
        }

        Ok(())
    }
}

#[inline]
fn shift_pivot_away_from_zero<T: KernelScalar>(piv: T, shift: T::Real) -> T {
    if shift <= T::Real::ZERO {
        return piv;
    }
    let a = piv.abs();
    if a == T::Real::ZERO {
        return T::from_real(shift);
    }
    if piv.imag() == T::Real::ZERO {
        if piv.real() >= T::Real::ZERO {
            piv + T::from_real(shift)
        } else {
            piv - T::from_real(shift)
        }
    } else {
        let phase = KernelScalar::div_fast(piv, T::from_real(a));
        if phase.is_finite() {
            piv + phase.scale(shift)
        } else {
            piv + T::from_real(shift)
        }
    }
}

#[inline]
fn min_heap_push(heap: &mut [usize], len: &mut usize, val: usize) {
    let mut idx = *len;
    heap[idx] = val;
    *len = idx + 1;
    while idx > 0 {
        let parent = (idx - 1) / 2;
        if heap[idx] < heap[parent] {
            heap.swap(idx, parent);
            idx = parent;
        } else {
            break;
        }
    }
}

#[inline]
fn min_heap_pop(heap: &mut [usize], len: &mut usize) -> Option<usize> {
    if *len == 0 {
        return None;
    }
    let min_val = heap[0];
    *len -= 1;
    if *len > 0 {
        heap[0] = heap[*len];
        let n = *len;
        let mut idx = 0;
        loop {
            let left = 2 * idx + 1;
            if left >= n {
                break;
            }
            let right = left + 1;
            let smallest = if right < n && heap[right] < heap[left] {
                right
            } else {
                left
            };
            if heap[smallest] < heap[idx] {
                heap.swap(idx, smallest);
                idx = smallest;
            } else {
                break;
            }
        }
    }
    Some(min_val)
}

#[inline(always)]
fn exceeds_drop_tol<T: KernelScalar>(
    v: T,
    tau_i: T::Real,
    tau_sq: T::Real,
    tau_sq_ok: bool,
    min_sq: T::Real,
) -> bool {
    if tau_i == T::Real::ZERO {
        return v != T::ZERO;
    }

    if T::IS_REAL {
        return v.real().abs() > tau_i;
    }

    if tau_sq_ok {
        let sq = v.abs_sq();

        if sq.is_finite() && (sq >= min_sq || sq == T::Real::ZERO) {
            return sq > tau_sq;
        }
    }

    v.abs() > tau_i
}

#[inline]
fn truncate_and_sort_slice<T: KernelScalar>(
    cand: &mut [(usize, T)],
    max_keep: usize,
    min_sq: T::Real,
) -> &[(usize, T)] {
    if max_keep == 0 || cand.is_empty() {
        return &[];
    }

    let keep = cand.len().min(max_keep);

    if cand.len() > keep {
        if T::IS_REAL {
            cand.select_nth_unstable_by(keep - 1, |a, b| {
                b.1.real()
                    .abs()
                    .partial_cmp(&a.1.real().abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        } else {
            let all_sq_safe = cand.iter().all(|&(_, v)| {
                let sq = v.abs_sq();
                sq.is_finite() && (sq >= min_sq || sq == T::Real::ZERO)
            });

            if all_sq_safe {
                cand.select_nth_unstable_by(keep - 1, |a, b| {
                    b.1.abs_sq()
                        .partial_cmp(&a.1.abs_sq())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            } else {
                cand.select_nth_unstable_by(keep - 1, |a, b| {
                    b.1.abs()
                        .partial_cmp(&a.1.abs())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }
    }

    let kept = &mut cand[..keep];
    kept.sort_unstable_by_key(|&(col, _)| col);
    kept
}

/// Pattern-locked ILU(0) buffers. Updates borrow the completed preconditioner.
pub struct Ilu0Workspace<T: KernelScalar, I: SparseIndex = usize>(Ilu0Preconditioner<T, I>);

impl<T: KernelScalar, I: SparseIndex> Ilu0Preconditioner<T, I> {
    /// Transfer the buffers and diagonal shift into reusable storage.
    pub fn into_workspace(self) -> Ilu0Workspace<T, I> {
        Ilu0Workspace(self)
    }
}

impl<T: KernelScalar, I: SparseIndex> Ilu0Workspace<T, I> {
    /// Update the values without changing the pattern.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::DimensionMismatch`] or
    /// [`SolveError::SymbolicMismatch`] if `mat` does not match the locked pattern,
    /// [`SolveError::NonFinite`] if `mat` or elimination produces a non-finite entry,
    /// [`SolveError::OutOfRange`] if a multiplier, shift, or inverse pivot overflows, or
    /// [`SolveError::singular`] if a zero pivot is encountered.
    pub fn factor<'s>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<&Ilu0Preconditioner<T, I>, SolveError> {
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Ilu0Preconditioner::<T, I>::refactor_scratch_req(self.0.n))?;
        self.0.refactor(mat, stack)?;
        Ok(&self.0)
    }

    /// Update the values trying each relative diagonal shift in `shifts` in order without
    /// changing the pattern or reallocating on the heap.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `shifts` is empty or contains a negative or
    /// non-finite entry, [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonSquare`] / [`SolveError::DimensionMismatch`] /
    /// [`SolveError::SymbolicMismatch`] if `mat` does not match the locked pattern, or the final
    /// [`SolveError::Numeric`] failure (`Singular`, `OutOfRange`, or `NonFinite`) if every shift
    /// fails.
    pub fn factor_with_shift_schedule<'s>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        shifts: &[f64],
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<&Ilu0Preconditioner<T, I>, SolveError> {
        validate_shift_schedule(shifts)?;
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Ilu0Preconditioner::<T, I>::refactor_scratch_req(self.0.n))?;
        let mut last_err = None;
        for &shift in shifts {
            self.0.diag_shift = T::Real::from_f64(shift);
            match self.0.refactor(mat, stack) {
                Ok(()) => return Ok(&self.0),
                Err(err) if is_shift_retryable(&err) => last_err = Some(err),
                Err(err) => return Err(err),
            }
        }
        Err(last_err.expect("nonempty shift schedule"))
    }
}

/// Reusable ILUT storage. Capacity grows as required by the retained fill.
pub struct IlutWorkspace<T: KernelScalar, I: SparseIndex = usize>(IlutPreconditioner<T, I>);
impl<T: KernelScalar, I: SparseIndex> Default for IlutWorkspace<T, I> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T: KernelScalar, I: SparseIndex> IlutWorkspace<T, I> {
    /// Construct without allocating.
    pub fn new() -> Self {
        Self(IlutPreconditioner::empty())
    }
    /// Compute the incomplete factors, borrowing the result on success.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::InvalidOption`] if
    /// `options.drop_tol` or `options.diag_shift` is negative or non-finite,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is too small,
    /// [`SolveError::NonFinite`] if `mat` or elimination produces a non-finite entry,
    /// [`SolveError::OutOfRange`] if index conversion or multiplier/pivot inversion overflows, or
    /// [`SolveError::singular`] if a zero pivot is encountered.
    pub fn factor<'s>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<&IlutPreconditioner<T, I>, SolveError> {
        self.0.factor_into(mat, options, scratch.into())?;
        Ok(&self.0)
    }

    /// Compute the incomplete factors trying each relative diagonal shift in `shifts` in order
    /// while reusing internal buffer capacities.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `shifts` is empty, contains a negative or
    /// non-finite entry, or `options.drop_tol` is invalid; [`SolveError::NonSquare`] if `mat` is
    /// not square; [`SolveError::InsufficientScratch`] if fixed scratch is too small; or the final
    /// [`SolveError::Numeric`] failure (`Singular`, `OutOfRange`, or `NonFinite`) if every shift
    /// fails.
    pub fn factor_with_shift_schedule<'s>(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: IlutOptions,
        shifts: &[f64],
        scratch: impl Into<gemmstone_core::Scratch<'s>>,
    ) -> Result<&IlutPreconditioner<T, I>, SolveError> {
        self.0
            .factor_with_shift_schedule_into(mat, options, shifts, scratch.into())?;
        Ok(&self.0)
    }

    /// Release excess capacity.
    pub fn shrink_to_fit(&mut self) {
        self.0.shrink_to_fit()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Coo;
    use gemmstone_core::{MemBuffer, Preconditioner};

    #[test]
    fn ilut_zero_drop_tol_retains_u_off_diagonals_when_row_norm_overflows() {
        // Row 0 has two entries of `0.8 * f64::MAX`, so its L2 norm overflows to +inf.
        // With `drop_tol == 0.0`, `0.0 * inf = NaN` previously dropped the U off-diagonal.
        let s = 0.8 * f64::MAX;
        let mut coo = Coo::<f64>::new(2, 2);
        coo.push(0, 0, s);
        coo.push(0, 1, s);
        coo.push(1, 1, 2.0);
        let mat = coo.compile_csr().unwrap().0;

        let opts = IlutOptions {
            drop_tol: 0.0,
            max_fill_per_row: 4,
            diag_shift: 0.0,
            diagonal_matching: false,
        };
        let ilut = IlutPreconditioner::factor(mat.as_view(), opts).unwrap();
        assert_eq!(
            ilut.u_values.len(),
            1,
            "U off-diagonal must be retained when drop_tol == 0.0 despite infinite row norm"
        );

        // Verify applying M^{-1} to [s, 2.0] solves [[s, s], [0, 2]] x = [s, 2] -> x = [0, 1].
        let rhs = [s, 2.0];
        let mut out = [0.0; 2];
        let mut buf = MemBuffer::new(ilut.apply_scratch_req(Executor::Seq));
        ilut.apply(
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut out),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out[0].abs() < 1e-12 && (out[1] - 1.0).abs() < 1e-12,
            "got {out:?}"
        );
    }
}
