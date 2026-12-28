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

mod ilut;

use ilut::shift_pivot_away_from_zero;
pub use ilut::{IlutPreconditioner, IlutWorkspace};
