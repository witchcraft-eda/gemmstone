//! Generic zero-fill Incomplete Cholesky (`IC(0)`) preconditioner (`A ≈ L Lᴴ`) for real SPD
//! and complex HPD sparse matrices (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, Magnitude, MemStack, One,
    Preconditioner, SolveError, StructureError, VectorView, VectorViewMut, Zero,
};
use std::ops::{Index, IndexMut};

/// Configuration for [`Ic0Preconditioner`] and [`Ic0Workspace`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ic0Options {
    /// Initial non-negative diagonal shift added before incomplete Cholesky factorization
    /// (default `0.0`).
    pub diag_shift: f64,
    /// Number of geometric diagonal-shift retries when a non-positive pivot is encountered
    /// (default `6`). Set to `0` to fail immediately with
    /// [`gemmstone_core::NumericError::NotPositiveDefinite`].
    pub max_shift_attempts: usize,
    /// When `true` (default), fall back to a safe diagonal preconditioner if all shift retries
    /// fail; when `false`, return [`gemmstone_core::NumericError::NotPositiveDefinite`].
    pub fallback_to_diagonal: bool,
}

impl Default for Ic0Options {
    fn default() -> Self {
        Self {
            diag_shift: 0.0,
            max_shift_attempts: 6,
            fallback_to_diagonal: true,
        }
    }
}

impl Ic0Options {
    /// Return a copy with `diag_shift` updated.
    #[inline]
    pub fn with_diag_shift(mut self, diag_shift: f64) -> Self {
        self.diag_shift = diag_shift;
        self
    }

    /// Return a copy with `max_shift_attempts` updated.
    #[inline]
    pub fn with_max_shift_attempts(mut self, max_shift_attempts: usize) -> Self {
        self.max_shift_attempts = max_shift_attempts;
        self
    }

    /// Return a copy with `fallback_to_diagonal` updated.
    #[inline]
    pub fn with_fallback_to_diagonal(mut self, fallback_to_diagonal: bool) -> Self {
        self.fallback_to_diagonal = fallback_to_diagonal;
        self
    }

    /// Validate option ranges.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `diag_shift` is negative or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.diag_shift.is_finite() || self.diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite and nonnegative",
            });
        }
        Ok(())
    }
}

/// Zero-fill Incomplete Cholesky `IC(0)` preconditioner (`A ≈ L Lᴴ`) generic over scalar type `T`
/// (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`) and sparse index type `I`.
///
/// Accepts full symmetric/Hermitian, lower-triangular, or upper-triangular matrices in either
/// `CSR` or `CSC` storage. Applying the preconditioner via [`Preconditioner::apply`] or
/// [`Self::try_apply`] uses zero transient scratch and zero heap allocations.
#[derive(Clone, Debug)]
pub struct Ic0Preconditioner<T: KernelScalar, I: SparseIndex = usize> {
    n: usize,
    /// Lower-triangular CSR (`col <= row`, sorted ascending per row, last entry is diagonal `L_rr`).
    l_row_ptr: Vec<usize>,
    l_col_idx: Vec<I>,
    l_vals: Vec<T>,
    inv_diag: Vec<T::Real>,
    shift_used: T::Real,
}

/// Reusable workspace for pattern-locked zero-allocation `IC(0)` refactorization.
#[derive(Clone, Debug)]
pub struct Ic0Workspace<T: KernelScalar, I: SparseIndex = usize> {
    factor: Option<Ic0Preconditioner<T, I>>,
    l_orig: Vec<T>,
    orig_diag: Vec<T::Real>,
    counts: Vec<usize>,
    cursor: Vec<usize>,
    cached_shape: (usize, usize),
    cached_major: Major,
    cached_hash: u128,
}

impl<T: KernelScalar, I: SparseIndex> Default for Ic0Workspace<T, I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar, I: SparseIndex> Ic0Workspace<T, I> {
    /// Construct an empty `IC(0)` workspace without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            factor: None,
            l_orig: Vec::new(),
            orig_diag: Vec::new(),
            counts: Vec::new(),
            cursor: Vec::new(),
            cached_shape: (0, 0),
            cached_major: Major::Row,
            cached_hash: 0,
        }
    }

    /// Borrow the most recent successfully factored [`Ic0Preconditioner`], if valid.
    #[inline]
    pub fn current(&self) -> Option<&Ic0Preconditioner<T, I>> {
        self.factor.as_ref()
    }

    /// Consume the workspace and return its last factored [`Ic0Preconditioner`], if any.
    #[inline]
    pub fn into_preconditioner(self) -> Option<Ic0Preconditioner<T, I>> {
        self.factor
    }

    /// Factor `mat` with [`Ic0Options::default()`], reusing internal buffers when the matrix
    /// pattern is unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains a non-finite entry, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if diagonal index conversion overflows `I`.
    pub fn factor(
        &mut self,
        mat: CompressedView<'_, T, I>,
    ) -> Result<&Ic0Preconditioner<T, I>, SolveError> {
        self.factor_with_options(mat, Ic0Options::default())
    }

    /// Factor `mat` with explicit [`Ic0Options`], reusing internal buffers across repeated calls.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`] if
    /// `mat` is not square, [`SolveError::NonFinite`] if `mat` contains a non-finite entry,
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if index conversion
    /// overflows `I`, or [`SolveError::not_positive_definite`] if a non-positive pivot persists
    /// after exhausting `max_shift_attempts` with `fallback_to_diagonal == false`.
    pub fn factor_with_options(
        &mut self,
        mat: CompressedView<'_, T, I>,
        options: Ic0Options,
    ) -> Result<&Ic0Preconditioner<T, I>, SolveError> {
        options.validate()?;
        let n = mat.nrows();
        if mat.ncols() != n {
            return Err(SolveError::NonSquare);
        }
        for &v in mat.values() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let mut prev = self.factor.take().unwrap_or_else(|| Ic0Preconditioner {
            n: 0,
            l_row_ptr: Vec::new(),
            l_col_idx: Vec::new(),
            l_vals: Vec::new(),
            inv_diag: Vec::new(),
            shift_used: T::Real::ZERO,
        });

        let pattern_unchanged = prev.n == n
            && self.cached_shape == mat.shape()
            && self.cached_major == mat.major()
            && self.cached_hash == mat.pattern_hash()
            && prev.l_row_ptr.len() == n + 1;

        if !pattern_unchanged {
            extract_lower_triangle(
                mat,
                &mut prev.l_row_ptr,
                &mut prev.l_col_idx,
                &mut self.l_orig,
                &mut self.counts,
                &mut self.cursor,
            )?;
            prev.n = n;
            self.cached_shape = mat.shape();
            self.cached_major = mat.major();
            self.cached_hash = mat.pattern_hash();
        } else {
            refresh_lower_values(
                mat,
                &prev.l_row_ptr,
                &prev.l_col_idx,
                &mut self.l_orig,
                &mut self.cursor,
            );
        }

        prev.l_vals.resize(self.l_orig.len(), T::ZERO);
        prev.inv_diag.resize(n, T::Real::ONE);
        self.orig_diag.resize(n, T::Real::ZERO);

        let shift_used = factor_ic0_core(
            n,
            &prev.l_row_ptr,
            &prev.l_col_idx,
            &self.l_orig,
            &mut self.orig_diag,
            &mut prev.l_vals,
            &mut prev.inv_diag,
            options,
        )?;
        prev.shift_used = shift_used;

        Ok(self.factor.insert(prev))
    }
}

impl<T: KernelScalar, I: SparseIndex> Ic0Preconditioner<T, I> {
    /// Factor a square symmetric/Hermitian matrix (`CSR` or `CSC`, full or single-triangle)
    /// using [`Ic0Options::default()`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains a non-finite entry, or [`SolveError::Structure`] wrapping
    /// [`StructureError::IndexOverflow`] if index conversion overflows `I`.
    pub fn factor(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::factor_with_options(mat, Ic0Options::default())
    }

    /// Factor a square symmetric/Hermitian matrix (`CSR` or `CSC`, full or single-triangle)
    /// using explicit [`Ic0Options`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`] if
    /// `mat` is not square, [`SolveError::NonFinite`] if `mat` contains a non-finite entry,
    /// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if index conversion
    /// overflows `I`, or [`SolveError::not_positive_definite`] if a non-positive pivot persists
    /// after exhausting `max_shift_attempts` with `fallback_to_diagonal == false`.
    pub fn factor_with_options(
        mat: CompressedView<'_, T, I>,
        options: Ic0Options,
    ) -> Result<Self, SolveError> {
        let mut ws = Ic0Workspace::new();
        ws.factor_with_options(mat, options)?;
        Ok(ws
            .into_preconditioner()
            .expect("factor_with_options populated preconditioner"))
    }

    /// Preconditioner dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Number of stored nonzeros in the lower-triangular factor `L` (including diagonals).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.l_vals.len()
    }

    /// Effective diagonal shift applied during factorization (`0` if unshifted).
    #[inline]
    pub fn shift_used(&self) -> T::Real {
        self.shift_used
    }

    /// Apply `(L Lᴴ)^{-1} r` into `z` with dimension validation and zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `r.len()` or `z.len()` does not match
    /// [`Self::dim`].
    pub fn try_apply(&self, r: &[T], z: &mut [T]) -> Result<(), SolveError> {
        check_vectors(self.n, r.len(), z.len())?;
        self.solve_into(r, z, Executor::Seq)
    }

    pub(crate) fn solve_into(
        &self,
        r: &(impl Index<usize, Output = T> + ?Sized),
        z: &mut (impl IndexMut<usize, Output = T> + ?Sized),
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        // Forward solve L * y = r
        for i in 0..self.n {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let rs = self.l_row_ptr[i];
            let diag_pos = self.l_row_ptr[i + 1] - 1;
            let mut sum = r[i];
            for pos in rs..diag_pos {
                sum =
                    Arithmetic::mul_add(-self.l_vals[pos], z[self.l_col_idx[pos].to_usize()], sum);
            }
            z[i] = sum.scale(self.inv_diag[i]);
        }

        // Backward solve L^H * z = y
        for i in (0..self.n).rev() {
            let zi = z[i].scale(self.inv_diag[i]);
            z[i] = zi;
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            let rs = self.l_row_ptr[i];
            let diag_pos = self.l_row_ptr[i + 1] - 1;
            for pos in rs..diag_pos {
                let c = self.l_col_idx[pos].to_usize();
                let l_conj = self.l_vals[pos].conj();
                z[c] = Arithmetic::mul_add(-l_conj, zi, z[c]);
            }
        }
        Ok(())
    }

    /// Apply `(L Lᴴ)^{-1} r` into `z`.
    ///
    /// # Panics
    /// Panics if `r.len() != self.dim()` or `z.len() != self.dim()`.
    pub fn apply_slice(&self, r: &[T], z: &mut [T]) {
        self.try_apply(r, z)
            .expect("Ic0Preconditioner::apply_slice slice length must match preconditioner dim");
    }
}

impl<T: KernelScalar, I: SparseIndex> Preconditioner<T> for Ic0Preconditioner<T, I> {
    #[inline]
    fn dim(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        check_vectors(self.n, r.len(), z.len())?;
        self.solve_into(&r, &mut z, exec)
    }
}

#[inline]
fn check_vectors(n: usize, input: usize, output: usize) -> Result<(), SolveError> {
    for len in [input, output] {
        if len != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (len, 1),
            });
        }
    }
    Ok(())
}

/// Detect whether `mat` stores only the strict upper triangle (no strict lower entries).
fn is_upper_only<T, I: SparseIndex>(mat: CompressedView<'_, T, I>) -> bool {
    let n = mat.nrows();
    let mut has_lower = false;
    let mut has_upper = false;
    match mat.major() {
        Major::Row => {
            for r in 0..n {
                let (cols, _) = mat.lane(r);
                for &c_i in cols {
                    let c = c_i.to_usize();
                    if c < r {
                        has_lower = true;
                        break;
                    } else if c > r {
                        has_upper = true;
                    }
                }
                if has_lower {
                    break;
                }
            }
        }
        Major::Col => {
            for c in 0..n {
                let (rows, _) = mat.lane(c);
                for &r_i in rows {
                    let r = r_i.to_usize();
                    if r > c {
                        has_lower = true;
                        break;
                    } else if r < c {
                        has_upper = true;
                    }
                }
                if has_lower {
                    break;
                }
            }
        }
    }
    !has_lower && has_upper
}

/// Extract lower-triangular CSR (`col <= row`, sorted ascending, with an explicit diagonal at
/// `l_row_ptr[r + 1] - 1` even when absent from `mat`). If `mat` is upper-triangular-only,
/// reflects `(r, c, v)` to `(c, r, conj(v))`.
fn extract_lower_triangle<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    l_row_ptr: &mut Vec<usize>,
    l_col_idx: &mut Vec<I>,
    l_orig: &mut Vec<T>,
    counts: &mut Vec<usize>,
    cursor: &mut Vec<usize>,
) -> Result<(), SolveError> {
    let n = mat.nrows();
    let upper_only = is_upper_only(mat);

    l_row_ptr.clear();
    l_col_idx.clear();
    l_orig.clear();

    // Direct row-major extraction when `mat` is CSR and not upper-only (most common path).
    if mat.major() == Major::Row && !upper_only {
        l_row_ptr.reserve(n + 1);
        l_row_ptr.push(0);
        for r in 0..n {
            let (cols, vals) = mat.lane(r);
            let mut has_diag = false;
            for (&c_i, &v) in cols.iter().zip(vals) {
                let c = c_i.to_usize();
                if c > r {
                    break;
                }
                l_col_idx.push(c_i);
                l_orig.push(v);
                has_diag = c == r;
            }
            if !has_diag {
                l_col_idx.push(I::try_from_usize(r).ok_or(StructureError::IndexOverflow)?);
                l_orig.push(T::ZERO);
            }
            l_row_ptr.push(l_col_idx.len());
        }
        return Ok(());
    }

    // General scatter into lower-triangular CSR (handles CSC full/lower, CSC upper-only, CSR upper-only).
    // Note iterating the source lane in ascending order `0..n` inserts strictly sorted column
    // indices into every lower-triangular row automatically!
    counts.clear();
    counts.resize(n, 0);
    let mut has_diag = vec![false; n];

    match (mat.major(), upper_only) {
        (Major::Col, false) => {
            for c in 0..n {
                let (rows, _) = mat.lane(c);
                for &r_i in rows {
                    let r = r_i.to_usize();
                    if r >= c {
                        counts[r] += 1;
                        if r == c {
                            has_diag[r] = true;
                        }
                    }
                }
            }
        }
        (Major::Col, true) => {
            // Upper-only CSC: column `c` holds rows `r <= c`; reflecting gives row `c` with cols `r <= c`.
            l_row_ptr.reserve(n + 1);
            l_row_ptr.push(0);
            for r in 0..n {
                let (rows, vals) = mat.lane(r);
                let mut found_diag = false;
                for (&c_i, &v) in rows.iter().zip(vals) {
                    let c = c_i.to_usize();
                    if c > r {
                        break;
                    }
                    l_col_idx.push(c_i);
                    l_orig.push(if c < r { v.conj() } else { v });
                    found_diag = c == r;
                }
                if !found_diag {
                    l_col_idx.push(I::try_from_usize(r).ok_or(StructureError::IndexOverflow)?);
                    l_orig.push(T::ZERO);
                }
                l_row_ptr.push(l_col_idx.len());
            }
            return Ok(());
        }
        (Major::Row, true) => {
            // Upper-only CSR: row `r` holds cols `c >= r`; reflecting gives row `c` with col `r <= c`.
            for r in 0..n {
                let (cols, _) = mat.lane(r);
                for &c_i in cols {
                    let c = c_i.to_usize();
                    if c >= r {
                        counts[c] += 1;
                        if c == r {
                            has_diag[c] = true;
                        }
                    }
                }
            }
        }
        (Major::Row, false) => unreachable!(),
    }

    l_row_ptr.reserve(n + 1);
    l_row_ptr.push(0);
    let mut total = 0usize;
    for r in 0..n {
        let len = counts[r] + usize::from(!has_diag[r]);
        total += len;
        l_row_ptr.push(total);
    }
    l_col_idx.resize(total, I::zero());
    l_orig.resize(total, T::ZERO);
    cursor.clear();
    cursor.extend_from_slice(&l_row_ptr[..n]);

    match (mat.major(), upper_only) {
        (Major::Col, false) => {
            for c in 0..n {
                let c_i = I::try_from_usize(c).ok_or(StructureError::IndexOverflow)?;
                let (rows, vals) = mat.lane(c);
                for (&r_i, &v) in rows.iter().zip(vals) {
                    let r = r_i.to_usize();
                    if r >= c {
                        let pos = cursor[r];
                        l_col_idx[pos] = c_i;
                        l_orig[pos] = v;
                        cursor[r] = pos + 1;
                    }
                }
            }
        }
        (Major::Row, true) => {
            for r in 0..n {
                let r_i = I::try_from_usize(r).ok_or(StructureError::IndexOverflow)?;
                let (cols, vals) = mat.lane(r);
                for (&c_i, &v) in cols.iter().zip(vals) {
                    let c = c_i.to_usize();
                    if c >= r {
                        let pos = cursor[c];
                        l_col_idx[pos] = r_i;
                        l_orig[pos] = if r < c { v.conj() } else { v };
                        cursor[c] = pos + 1;
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    for r in 0..n {
        if !has_diag[r] {
            let pos = cursor[r];
            l_col_idx[pos] = I::try_from_usize(r).ok_or(StructureError::IndexOverflow)?;
            l_orig[pos] = T::ZERO;
        }
    }
    Ok(())
}

/// Zero-allocation value refresh for an unchanged sparsity pattern in [`Ic0Workspace`].
fn refresh_lower_values<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    l_row_ptr: &[usize],
    l_col_idx: &[I],
    l_orig: &mut [T],
    cursor: &mut Vec<usize>,
) {
    let n = mat.nrows();
    let upper_only = is_upper_only(mat);
    l_orig.fill(T::ZERO);

    match (mat.major(), upper_only) {
        (Major::Row, false) => {
            for r in 0..n {
                let end = l_row_ptr[r + 1];
                let (cols, vals) = mat.lane(r);
                for (pos, (&c_i, &v)) in (l_row_ptr[r]..).zip(cols.iter().zip(vals)) {
                    if c_i.to_usize() > r {
                        break;
                    }
                    debug_assert!(pos < end && l_col_idx[pos] == c_i);
                    l_orig[pos] = v;
                }
            }
        }
        (Major::Col, true) => {
            for r in 0..n {
                let end = l_row_ptr[r + 1];
                let (rows, vals) = mat.lane(r);
                for (pos, (&c_i, &v)) in (l_row_ptr[r]..).zip(rows.iter().zip(vals)) {
                    let c = c_i.to_usize();
                    if c > r {
                        break;
                    }
                    debug_assert!(pos < end && l_col_idx[pos] == c_i);
                    l_orig[pos] = if c < r { v.conj() } else { v };
                }
            }
        }
        (Major::Col, false) => {
            cursor.clear();
            cursor.extend_from_slice(&l_row_ptr[..n]);
            for c in 0..n {
                let (rows, vals) = mat.lane(c);
                for (&r_i, &v) in rows.iter().zip(vals) {
                    let r = r_i.to_usize();
                    if r >= c {
                        let pos = cursor[r];
                        l_orig[pos] = v;
                        cursor[r] = pos + 1;
                    }
                }
            }
        }
        (Major::Row, true) => {
            cursor.clear();
            cursor.extend_from_slice(&l_row_ptr[..n]);
            for r in 0..n {
                let (cols, vals) = mat.lane(r);
                for (&c_i, &v) in cols.iter().zip(vals) {
                    let c = c_i.to_usize();
                    if c >= r {
                        let pos = cursor[c];
                        l_orig[pos] = if r < c { v.conj() } else { v };
                        cursor[c] = pos + 1;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_ic0_core<T: KernelScalar, I: SparseIndex>(
    n: usize,
    l_row_ptr: &[usize],
    l_col_idx: &[I],
    l_orig: &[T],
    orig_diag: &mut [T::Real],
    l_vals: &mut [T],
    inv_diag: &mut [T::Real],
    options: Ic0Options,
) -> Result<T::Real, SolveError> {
    if n == 0 {
        return Ok(T::Real::ZERO);
    }
    let mut max_diag = T::Real::ZERO;
    for r in 0..n {
        let diag_pos = l_row_ptr[r + 1] - 1;
        let d = l_orig[diag_pos].real();
        orig_diag[r] = d;
        let abs_d = d.abs();
        if abs_d > max_diag {
            max_diag = abs_d;
        }
    }
    let shift_scale = if max_diag > T::Real::ZERO {
        max_diag
    } else {
        T::Real::ONE
    };
    let rel_floor = T::Real::from_f64(1e-6);

    let mut shift = T::Real::from_f64(options.diag_shift);
    let total_attempts = options.max_shift_attempts.saturating_add(1);
    let mut failed_pivot = 0usize;

    for attempt in 0..total_attempts {
        l_vals.copy_from_slice(l_orig);
        if shift > T::Real::ZERO {
            let shift_t = T::from_real(shift);
            for r in 0..n {
                let diag_pos = l_row_ptr[r + 1] - 1;
                l_vals[diag_pos] += shift_t;
            }
        }
        let mut ok = true;
        for r in 0..n {
            let rs = l_row_ptr[r];
            let re = l_row_ptr[r + 1];
            let diag_pos = re - 1;
            for pos in rs..diag_pos {
                let c = l_col_idx[pos].to_usize();
                let cs = l_row_ptr[c];
                let ce = l_row_ptr[c + 1] - 1;
                let mut sum = l_vals[pos];
                let mut pr = rs;
                let mut pc = cs;
                while pr < pos && pc < ce {
                    let kr = l_col_idx[pr];
                    let kc = l_col_idx[pc];
                    match kr.cmp(&kc) {
                        std::cmp::Ordering::Equal => {
                            sum = Arithmetic::mul_add(-l_vals[pr], l_vals[pc].conj(), sum);
                            pr += 1;
                            pc += 1;
                        }
                        std::cmp::Ordering::Less => pr += 1,
                        std::cmp::Ordering::Greater => pc += 1,
                    }
                }
                l_vals[pos] = sum.scale(inv_diag[c]);
            }

            let mut diag_v = l_vals[diag_pos].real();
            for &value in &l_vals[rs..diag_pos] {
                let vr = value.real();
                let vi = value.imag();
                diag_v = Arithmetic::mul_add(-vr, vr, diag_v);
                if !T::IS_REAL {
                    diag_v = Arithmetic::mul_add(-vi, vi, diag_v);
                }
            }

            let ref_d = (orig_diag[r] + shift).max(T::Real::ZERO);
            let min_piv = if ref_d > T::Real::ZERO {
                (ref_d * rel_floor).max(T::Real::MIN_POSITIVE)
            } else {
                T::Real::MIN_POSITIVE
            };
            if !diag_v.is_finite() || diag_v <= min_piv {
                ok = false;
                failed_pivot = r;
                break;
            }
            let root = diag_v.sqrt();
            let inv = KernelScalar::div_fast(T::Real::ONE, root);
            if !root.is_finite() || !inv.is_finite() {
                ok = false;
                failed_pivot = r;
                break;
            }
            l_vals[diag_pos] = T::from_real(root);
            inv_diag[r] = inv;
        }

        if ok {
            return Ok(shift);
        }

        if attempt + 1 < total_attempts {
            shift = if shift == T::Real::ZERO {
                shift_scale * T::Real::from_f64(0.02)
            } else {
                shift * T::Real::from_f64(4.0)
            };
        }
    }

    if !options.fallback_to_diagonal {
        return Err(SolveError::not_positive_definite(failed_pivot));
    }

    // Safe diagonal fallback so preconditioner construction remains robust for non-M-matrices.
    l_vals.fill(T::ZERO);
    for r in 0..n {
        let diag_pos = l_row_ptr[r + 1] - 1;
        let d = orig_diag[r];
        let root = if d > T::Real::ZERO && d.is_finite() {
            d.sqrt()
        } else {
            T::Real::ONE
        };
        let inv = KernelScalar::div_fast(T::Real::ONE, root);
        let (final_root, final_inv) = if inv.is_finite() && inv > T::Real::ZERO {
            (root, inv)
        } else {
            (T::Real::ONE, T::Real::ONE)
        };
        l_vals[diag_pos] = T::from_real(final_root);
        inv_diag[r] = final_inv;
    }
    Ok(shift)
}
