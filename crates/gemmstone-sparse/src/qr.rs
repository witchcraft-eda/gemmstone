//! Generic sparse least squares by COLAMD-ordered flat CSR Givens QR over real and complex
//! scalars (`f32`, `f64`, `Complex32`, `Complex64`), with reusable [`SymbolicSparseQr`]
//! analysis and [`SparseQrWorkspace`] numerical refactorization.

use crate::lu::ordering::colamd_order_raw;
use crate::{CompressedPattern, CompressedView, Major, SolveError, SparseIndex};
use gemmstone_core::{Arithmetic, Float, KernelScalar, NumericError, One, Zero, givens::Givens};

/// Reusable symbolic analysis for [`SparseQr<T>`], caching the COLAMD column permutation,
/// active-row compaction, George–Heath row insertion order, and source value gather offsets.
#[derive(Debug, Clone)]
pub struct SymbolicSparseQr {
    rows: usize,
    cols: usize,
    major: Major,
    nnz: usize,
    pattern_hash: u128,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    unperm_swaps: Vec<(usize, usize)>,
    /// Original row indices of active rows in George–Heath insertion order.
    row_order: Vec<usize>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    sorted_active_rows: Vec<usize>,
    /// Row boundaries (`len == row_order.len() + 1`) into `in_cols` and `in_src_offsets`.
    in_ptrs: Vec<usize>,
    /// Ordered COLAMD column indices for each entry in insertion-ordered rows.
    in_cols: Vec<usize>,
    /// Direct offset into `CompressedView::values()` for each entry in insertion-ordered rows.
    in_src_offsets: Vec<usize>,
}

/// Decompose the unpermutation `out[orig] = y[inv_col_perm[orig]]` into `< n` in-place swaps.
fn build_unperm_swaps(inv_col_perm: &[usize]) -> Vec<(usize, usize)> {
    let n = inv_col_perm.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut pos: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::new();
    for (i, &want) in inv_col_perm.iter().enumerate() {
        let j = pos[want];
        if i != j {
            swaps.push((i, j));
            let cur_i = cur[i];
            cur.swap(i, j);
            pos[want] = i;
            pos[cur_i] = j;
        }
    }
    swaps
}

impl SymbolicSparseQr {
    /// Analyze a tall (`nrows >= ncols`) CSR or CSC sparsity pattern, computing the COLAMD
    /// column permutation and George–Heath row insertion order once for reuse across repeated
    /// numeric factorizations.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `pattern.nrows() < pattern.ncols()`.
    pub fn analyze<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Self, SolveError> {
        let (m, n) = (pattern.nrows(), pattern.ncols());
        if m < n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (m, n),
            });
        }

        let major = pattern.major();
        let nnz = pattern.nnz();
        let pattern_hash = pattern.pattern_hash();

        if n == 0 {
            return Ok(Self {
                rows: m,
                cols: 0,
                major,
                nnz,
                pattern_hash,
                col_perm: Vec::new(),
                unperm_swaps: Vec::new(),
                row_order: Vec::new(),
                sorted_active_rows: Vec::new(),
                in_ptrs: vec![0],
                in_cols: Vec::new(),
                in_src_offsets: Vec::new(),
            });
        }

        // Collect structural coordinates with their source offset in `O(nnz + n)` memory
        // (never allocating `O(m)` buffers so sparse matrices with huge empty row spaces stay lean).
        let mut entries: Vec<(usize, usize, usize)> = Vec::with_capacity(nnz);
        let ptrs = pattern.ptrs();
        let indices = pattern.indices();
        for lane in 0..pattern.major_dim() {
            let start = ptrs[lane].to_usize();
            let end = ptrs[lane + 1].to_usize();
            for (local, &minor) in indices[start..end].iter().enumerate() {
                let offset = start + local;
                let (i, j) = match major {
                    Major::Row => (lane, minor.to_usize()),
                    Major::Col => (minor.to_usize(), lane),
                };
                entries.push((i, j, offset));
            }
        }

        let mut sorted_active_rows: Vec<usize> = entries.iter().map(|&(i, _, _)| i).collect();
        sorted_active_rows.sort_unstable();
        sorted_active_rows.dedup();
        let active_rows = sorted_active_rows.len();

        let col_perm = if n > 2 && active_rows > 0 {
            let mut col_counts = vec![0usize; n];
            for &(_, j, _) in &entries {
                col_counts[j] += 1;
            }
            let mut csc_ptrs = Vec::with_capacity(n + 1);
            csc_ptrs.push(0usize);
            for &cnt in &col_counts {
                csc_ptrs.push(csc_ptrs.last().unwrap() + cnt);
            }
            let mut cursor = csc_ptrs[..n].to_vec();
            let mut csc_rows = vec![0usize; entries.len()];
            for &(orig_r, orig_c, _) in &entries {
                let compact_r = sorted_active_rows
                    .binary_search(&orig_r)
                    .expect("active row recorded");
                let pos = cursor[orig_c];
                csc_rows[pos] = compact_r;
                cursor[orig_c] = pos + 1;
            }
            colamd_order_raw(active_rows, n, &csc_ptrs, &csc_rows)
        } else {
            (0..n).collect()
        };

        let mut inv_col_perm = vec![0usize; n];
        for (ord_c, &orig_c) in col_perm.iter().enumerate() {
            inv_col_perm[orig_c] = ord_c;
        }
        let unperm_swaps = build_unperm_swaps(&inv_col_perm);

        // Build per-compact-row entry lists in COLAMD column coordinates.
        let mut row_counts = vec![0usize; active_rows];
        let mut compact_entries: Vec<(usize, usize, usize)> = Vec::with_capacity(entries.len());
        for &(orig_r, orig_c, src_off) in &entries {
            let cr = sorted_active_rows
                .binary_search(&orig_r)
                .expect("active row recorded");
            row_counts[cr] += 1;
            compact_entries.push((cr, inv_col_perm[orig_c], src_off));
        }

        let mut raw_ptrs = Vec::with_capacity(active_rows + 1);
        raw_ptrs.push(0usize);
        for &cnt in &row_counts {
            raw_ptrs.push(raw_ptrs.last().unwrap() + cnt);
        }
        let mut row_cursor = raw_ptrs[..active_rows].to_vec();
        let mut raw_entries = vec![(0usize, 0usize); compact_entries.len()];
        for (cr, ord_c, src_off) in compact_entries {
            let pos = row_cursor[cr];
            raw_entries[pos] = (ord_c, src_off);
            row_cursor[cr] = pos + 1;
        }
        for cr in 0..active_rows {
            raw_entries[raw_ptrs[cr]..raw_ptrs[cr + 1]].sort_unstable_by_key(|&(c, _)| c);
        }

        // Order active rows by leading COLAMD column (George–Heath row ordering).
        let mut compact_order: Vec<usize> = (0..active_rows).collect();
        compact_order.sort_unstable_by_key(|&cr| {
            let first_col = raw_entries[raw_ptrs[cr]].0;
            (first_col, sorted_active_rows[cr])
        });

        let mut row_order = Vec::with_capacity(active_rows);
        let mut in_ptrs = Vec::with_capacity(active_rows + 1);
        let mut in_cols = Vec::with_capacity(entries.len());
        let mut in_src_offsets = Vec::with_capacity(entries.len());
        in_ptrs.push(0usize);

        for cr in compact_order {
            row_order.push(sorted_active_rows[cr]);
            for &(ord_c, src_off) in &raw_entries[raw_ptrs[cr]..raw_ptrs[cr + 1]] {
                in_cols.push(ord_c);
                in_src_offsets.push(src_off);
            }
            in_ptrs.push(in_cols.len());
        }

        Ok(Self {
            rows: m,
            cols: n,
            major,
            nnz,
            pattern_hash,
            col_perm,
            unperm_swaps,
            row_order,
            sorted_active_rows,
            in_ptrs,
            in_cols,
            in_src_offsets,
        })
    }

    /// Convenience wrapper analyzing the structural pattern of `mat`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `mat.nrows() < mat.ncols()`.
    pub fn from_matrix<T: KernelScalar, I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        Self::analyze(&mat.to_pattern())
    }

    /// Number of rows `m` of the analyzed matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns `n` of the analyzed matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// COLAMD column permutation (`col_perm[k]` is the original column at ordered index `k`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Structural fingerprint of the analyzed sparsity pattern.
    #[inline]
    pub fn pattern_hash(&self) -> u128 {
        self.pattern_hash
    }
}

/// COLAMD-ordered sparse QR of a tall, full-column-rank real or complex matrix (`T: KernelScalar`).
///
/// The factor stores the upper-triangular `R` factor in flat CSR arrays (`r_ptrs`, `r_cols`,
/// `r_vals`) and a flat sequence of unitary Givens plane rotations, without forming normal
/// equations or dense `m × n` copies. Columns are permuted via COLAMD and rows are inserted in
/// George–Heath leading-column order to minimize fill-in; [`Self::solve_into`] runs with zero
/// heap allocations.
#[derive(Debug, Clone)]
pub struct SparseQr<T: KernelScalar = f64> {
    rows: usize,
    cols: usize,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    unperm_swaps: Vec<(usize, usize)>,
    /// Flat CSR row pointers for upper-triangular `R` (`len == cols + 1`).
    r_ptrs: Vec<usize>,
    /// Flat CSR column indices for `R` (`r_cols[r_ptrs[i]] == i` is the diagonal).
    r_cols: Vec<usize>,
    /// Flat CSR numerical values for `R`.
    r_vals: Vec<T>,
    /// Original row indices of active rows in Givens insertion order.
    row_order: Vec<usize>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    sorted_active_rows: Vec<usize>,
    /// Boundaries into `rotations` for each entry of `row_order` (`len == row_order.len() + 1`).
    rot_ptrs: Vec<usize>,
    /// Plane rotations `(ordered_col_j, givens)` applied during row insertion.
    rotations: Vec<(usize, Givens<T>)>,
}

/// Reusable numeric factorization workspace for [`SparseQr<T>`] avoiding repeated COLAMD
/// analysis and scratch reallocations across updates sharing the same sparsity pattern.
#[derive(Debug, Clone)]
pub struct SparseQrWorkspace<T: KernelScalar = f64> {
    factor: SparseQr<T>,
    valid: bool,
    upper: Vec<Vec<(usize, T)>>,
    cur_row: Vec<(usize, T)>,
    next_row: Vec<(usize, T)>,
    next_r: Vec<(usize, T)>,
    scale: Vec<T::Real>,
}

impl<T: KernelScalar> Default for SparseQrWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SparseQrWorkspace<T> {
    /// Create an empty reusable workspace without allocating.
    pub fn new() -> Self {
        Self {
            factor: SparseQr::empty(),
            valid: false,
            upper: Vec::new(),
            cur_row: Vec::new(),
            next_row: Vec::new(),
            next_r: Vec::new(),
            scale: Vec::new(),
        }
    }

    /// Borrow the most recent valid [`SparseQr<T>`] factor, if any.
    #[inline]
    pub fn current(&self) -> Option<&SparseQr<T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `a` against a precomputed [`SymbolicSparseQr`], reusing internal scratch buffers.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a`'s shape differs from `symbolic`,
    /// [`SolveError::SymbolicMismatch`] if `a`'s orientation, nonzero count, or pattern hash
    /// differs from `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Givens rotation overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_symbolic<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<&SparseQr<T>, SolveError> {
        self.valid = false;
        factor_qr_into(
            a,
            symbolic,
            &mut self.factor,
            &mut self.upper,
            &mut self.cur_row,
            &mut self.next_row,
            &mut self.next_r,
            &mut self.scale,
        )?;
        self.valid = true;
        Ok(&self.factor)
    }

    /// Analyze and factor `a` into this workspace in one call.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`] if
    /// a Givens rotation overflows, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
    ) -> Result<&SparseQr<T>, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        self.factor_with_symbolic(a, &sym)
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_qr_into<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    symbolic: &SymbolicSparseQr,
    out: &mut SparseQr<T>,
    upper: &mut Vec<Vec<(usize, T)>>,
    cur_row: &mut Vec<(usize, T)>,
    next_row: &mut Vec<(usize, T)>,
    next_r: &mut Vec<(usize, T)>,
    scale: &mut Vec<T::Real>,
) -> Result<(), SolveError> {
    let (m, n) = (a.nrows(), a.ncols());
    if m != symbolic.rows || n != symbolic.cols {
        return Err(SolveError::DimensionMismatch {
            expected: (symbolic.rows, symbolic.cols),
            actual: (m, n),
        });
    }
    if a.major() != symbolic.major
        || a.nnz() != symbolic.nnz
        || a.pattern_hash() != symbolic.pattern_hash
    {
        return Err(SolveError::SymbolicMismatch);
    }

    let vals = a.values();
    for &v in vals {
        if !v.is_finite() {
            return Err(NumericError::NonFinite.into());
        }
    }

    out.rows = m;
    out.cols = n;
    out.col_perm.clear();
    out.col_perm.extend_from_slice(&symbolic.col_perm);
    out.unperm_swaps.clear();
    out.unperm_swaps.extend_from_slice(&symbolic.unperm_swaps);
    out.row_order.clear();
    out.row_order.extend_from_slice(&symbolic.row_order);
    out.sorted_active_rows.clear();
    out.sorted_active_rows
        .extend_from_slice(&symbolic.sorted_active_rows);
    out.r_ptrs.clear();
    out.r_cols.clear();
    out.r_vals.clear();
    out.rot_ptrs.clear();
    out.rotations.clear();

    if n == 0 {
        out.r_ptrs.push(0);
        out.rot_ptrs.push(0);
        return Ok(());
    }

    let active_rows = symbolic.row_order.len();
    if active_rows == 0 {
        return Err(SolveError::rank_deficient(0, n));
    }

    scale.clear();
    scale.resize(n, T::Real::ZERO);
    upper.resize_with(n, Vec::new);
    for r_row in upper.iter_mut().take(n) {
        r_row.clear();
    }

    out.rot_ptrs.reserve(active_rows + 1);
    out.rot_ptrs.push(0usize);

    let mut nonzero_rows = 0usize;
    for t in 0..active_rows {
        let start = symbolic.in_ptrs[t];
        let end = symbolic.in_ptrs[t + 1];

        cur_row.clear();
        for p in start..end {
            let v = vals[symbolic.in_src_offsets[p]];
            if v != T::ZERO {
                let ord_c = symbolic.in_cols[p];
                cur_row.push((ord_c, v));
                let mag = v.abs();
                if mag > scale[ord_c] {
                    scale[ord_c] = mag;
                }
            }
        }

        if !cur_row.is_empty() {
            nonzero_rows += 1;
        }

        let mut cur_head = 0usize;
        while cur_head < cur_row.len() {
            let (j, v) = cur_row[cur_head];
            let w_tail = &cur_row[cur_head + 1..];
            let r_row = &mut upper[j];

            let (diag, r_tail) = match r_row.first() {
                Some(&(c0, d)) if c0 == j => (d, &r_row[1..]),
                _ => (T::ZERO, &r_row[..]),
            };

            let (rotation, d) = Givens::lartg(diag, v);
            if !d.is_finite() {
                return Err(NumericError::OutOfRange.into());
            }
            out.rotations.push((j, rotation));

            next_r.clear();
            next_row.clear();
            if d != T::ZERO {
                next_r.push((j, d));
            }

            let (mut pr, mut pw) = (0usize, 0usize);
            while pr < r_tail.len() && pw < w_tail.len() {
                let (kr, xr) = r_tail[pr];
                let (kw, xw) = w_tail[pw];
                let (col, u, w) = match kr.cmp(&kw) {
                    std::cmp::Ordering::Less => {
                        pr += 1;
                        let (u, w) = rotation.apply_2(xr, T::ZERO);
                        (kr, u, w)
                    }
                    std::cmp::Ordering::Greater => {
                        pw += 1;
                        let (u, w) = rotation.apply_2(T::ZERO, xw);
                        (kw, u, w)
                    }
                    std::cmp::Ordering::Equal => {
                        pr += 1;
                        pw += 1;
                        let (u, w) = rotation.apply_2(xr, xw);
                        (kr, u, w)
                    }
                };
                if !u.is_finite() || !w.is_finite() {
                    return Err(NumericError::OutOfRange.into());
                }
                if u != T::ZERO {
                    next_r.push((col, u));
                }
                if w != T::ZERO {
                    next_row.push((col, w));
                }
            }

            while pr < r_tail.len() {
                let (kr, xr) = r_tail[pr];
                pr += 1;
                let (u, w) = rotation.apply_2(xr, T::ZERO);
                if !u.is_finite() || !w.is_finite() {
                    return Err(NumericError::OutOfRange.into());
                }
                if u != T::ZERO {
                    next_r.push((kr, u));
                }
                if w != T::ZERO {
                    next_row.push((kr, w));
                }
            }

            while pw < w_tail.len() {
                let (kw, xw) = w_tail[pw];
                pw += 1;
                let (u, w) = rotation.apply_2(T::ZERO, xw);
                if !u.is_finite() || !w.is_finite() {
                    return Err(NumericError::OutOfRange.into());
                }
                if u != T::ZERO {
                    next_r.push((kw, u));
                }
                if w != T::ZERO {
                    next_row.push((kw, w));
                }
            }

            std::mem::swap(r_row, next_r);
            std::mem::swap(cur_row, next_row);
            cur_head = 0;
        }

        out.rot_ptrs.push(out.rotations.len());
    }

    // Check numerical full column rank using permuted column norms.
    let mut rank = 0usize;
    let mut total_r_nnz = 0usize;
    let row_scale = T::Real::from_usize(nonzero_rows.max(1)).unwrap_or(T::Real::ONE);
    for (k, row_r) in upper.iter().enumerate().take(n) {
        total_r_nnz += row_r.len();
        let diag = match row_r.first() {
            Some(&(c0, d)) if c0 == k => d,
            _ => T::ZERO,
        };
        if diag.abs() > T::Real::EPSILON * row_scale * scale[k] {
            rank += 1;
        }
    }
    if rank < n {
        return Err(SolveError::rank_deficient(rank, n));
    }

    // Flatten `upper` into contiguous CSR arrays (`r_ptrs`, `r_cols`, `r_vals`).
    out.r_ptrs.reserve(n + 1);
    out.r_cols.reserve(total_r_nnz);
    out.r_vals.reserve(total_r_nnz);
    out.r_ptrs.push(0usize);
    for row_r in upper.iter().take(n) {
        for &(col, val) in row_r {
            out.r_cols.push(col);
            out.r_vals.push(val);
        }
        out.r_ptrs.push(out.r_vals.len());
    }

    Ok(())
}

impl<T: KernelScalar> SparseQr<T> {
    fn empty() -> Self {
        Self {
            rows: 0,
            cols: 0,
            col_perm: Vec::new(),
            unperm_swaps: Vec::new(),
            r_ptrs: vec![0],
            r_cols: Vec::new(),
            r_vals: Vec::new(),
            row_order: Vec::new(),
            sorted_active_rows: Vec::new(),
            rot_ptrs: vec![0],
            rotations: Vec::new(),
        }
    }

    /// Factor a real or complex CSR or CSC matrix.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `a.nrows() < a.ncols()`,
    /// [`SolveError::NonFinite`] if `a` contains a non-finite entry, [`SolveError::OutOfRange`] if
    /// a Givens rotation overflows, or [`SolveError::Numeric`] wrapping
    /// [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn new<I: SparseIndex>(a: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        let sym = SymbolicSparseQr::from_matrix(a)?;
        Self::factor_with_symbolic(a, &sym)
    }

    /// Factor `a` using a precomputed [`SymbolicSparseQr`] analysis (skipping COLAMD and row
    /// sorting).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does
    /// not match `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Givens rotation overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn factor_with_symbolic<I: SparseIndex>(
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<Self, SolveError> {
        let mut qr = Self::empty();
        qr.refactor(a, symbolic)?;
        Ok(qr)
    }

    /// Recompute numeric `Q` rotations and flat CSR `R` in place for a matrix matching `symbolic`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] or [`SolveError::SymbolicMismatch`] if `a` does
    /// not match `symbolic`, [`SolveError::NonFinite`] if `a` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if a Givens rotation overflows, or [`SolveError::Numeric`]
    /// wrapping [`NumericError::RankDeficient`] if `a` lacks full column rank.
    pub fn refactor<I: SparseIndex>(
        &mut self,
        a: CompressedView<'_, T, I>,
        symbolic: &SymbolicSparseQr,
    ) -> Result<(), SolveError> {
        let mut upper = Vec::new();
        let mut cur_row = Vec::new();
        let mut next_row = Vec::new();
        let mut next_r = Vec::new();
        let mut scale = Vec::new();

        factor_qr_into(
            a,
            symbolic,
            self,
            &mut upper,
            &mut cur_row,
            &mut next_row,
            &mut next_r,
            &mut scale,
        )
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Number of stored nonzeros in the flat CSR upper-triangular factor `R`.
    #[inline]
    pub fn r_nnz(&self) -> usize {
        self.r_vals.len()
    }

    /// Number of stored Givens plane rotations.
    #[inline]
    pub fn num_rotations(&self) -> usize {
        self.rotations.len()
    }

    /// COLAMD column permutation (`col_perm[k]` is the original column at ordered index `k`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Solve `min_x ||A x - rhs||_2` into caller storage with **zero heap allocations**,
    /// returning the optimal residual 2-norm `||A x - rhs||_2`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len() != self.nrows()` or
    /// `x.len() != self.ncols()`, [`SolveError::NonFinite`] if `rhs` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if back-substitution or residual norm computation overflows or
    /// underflows out of representable range, or [`SolveError::singular`] if a zero diagonal entry
    /// is encountered in `R`.
    pub fn solve_into(&self, rhs: &[T], x: &mut [T]) -> Result<T::Real, SolveError> {
        if rhs.len() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, 1),
                actual: (rhs.len(), 1),
            });
        }
        if x.len() != self.cols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.cols, 1),
                actual: (x.len(), 1),
            });
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        x.fill(T::ZERO);
        let mut norm = T::Real::ZERO;

        // 1. Apply stored unitary Givens rotations to every active row in insertion order.
        for (t, &orig_row) in self.row_order.iter().enumerate() {
            let mut residual = rhs[orig_row];
            for &(j, g) in &self.rotations[self.rot_ptrs[t]..self.rot_ptrs[t + 1]] {
                (x[j], residual) = g.apply_2(x[j], residual);
            }
            norm = norm.hypot(residual.abs());
        }

        // 2. Include untouched (empty-in-A) rows in the residual Euclidean norm.
        let mut active_pos = 0usize;
        let num_active = self.sorted_active_rows.len();
        for (i, &value) in rhs.iter().enumerate() {
            if active_pos < num_active && self.sorted_active_rows[active_pos] == i {
                active_pos += 1;
                continue;
            }
            norm = norm.hypot(value.abs());
        }

        // 3. Back-substitute flat CSR `R * y = c_1` in place in `x`.
        for i in (0..self.cols).rev() {
            let start = self.r_ptrs[i];
            let end = self.r_ptrs[i + 1];
            let diag = self.r_vals[start];
            let mut v = x[i];
            for p in (start + 1)..end {
                v = Arithmetic::mul_add(-self.r_vals[p], x[self.r_cols[p]], v);
            }
            x[i] = gemmstone_core::checked_div_field(v, diag)?;
        }

        // 4. Unpermute `x` from COLAMD order back into original column order in place.
        for &(a, b) in &self.unperm_swaps {
            x.swap(a, b);
        }

        if !norm.is_finite() {
            return Err(NumericError::OutOfRange.into());
        }
        Ok(norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_rows_do_not_require_storage_or_change_rank() {
        let pattern = crate::CompressedPattern::new(
            Major::Col,
            isize::MAX as usize,
            1,
            vec![0usize, 1],
            vec![0],
        )
        .unwrap();
        let a = pattern.filled(1.0);
        SparseQr::new(a.as_view()).unwrap();
    }

    #[test]
    fn invalid_rhs_preserves_output() {
        let pattern =
            crate::CompressedPattern::new(Major::Col, 3, 1, vec![0usize, 1], vec![1]).unwrap();
        let a = pattern.filled(2.0);
        let qr = SparseQr::new(a.as_view()).unwrap();
        let mut x = [42.0];
        assert!(matches!(
            qr.solve_into(&[1., 4., f64::NAN], &mut x),
            Err(SolveError::NonFinite)
        ));
        assert_eq!(x, [42.0]);

        assert_eq!(qr.solve_into(&[3., 4., 4.], &mut x).unwrap(), 5.);
        assert_eq!(x, [2.]);
    }

    #[test]
    fn inconsistent_constraints_and_repeated_rhs() {
        let mut c = crate::Coo::<f64>::new(3, 2);
        for (i, j) in [(0, 0), (1, 1), (2, 0), (2, 1)] {
            c.push(i, j, 1.0);
        }
        let matrix = c.compile_csc().unwrap().0;
        let f = SparseQr::new(matrix.as_view()).unwrap();
        let mut x = [0.0; 2];
        let residual = f.solve_into(&[1.0, 2.0, 6.0], &mut x).unwrap();
        assert!((residual - 3.0_f64.sqrt()).abs() < 1e-14);
        assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        assert!(f.solve_into(&[2.0, 3.0, 5.0], &mut x).unwrap() < 1e-14);
        assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        let mut c = crate::Coo::<f64>::new(2, 2);
        for i in 0..2 {
            for j in 0..2 {
                c.push(i, j, 1.0);
            }
        }
        assert!(matches!(
            SparseQr::new(c.compile_csc().unwrap().0.as_view()),
            Err(SolveError::Numeric(NumericError::RankDeficient {
                rank: 1,
                expected: 2
            }))
        ));
    }

    #[test]
    fn sparse_qr_rejects_silent_solution_underflow_with_out_of_range() {
        let mut c = crate::Coo::<f64>::new(2, 2);
        c.push(0, 0, 1e200);
        c.push(1, 1, 1.0);
        let matrix = c.compile_csc().unwrap().0;
        let qr = SparseQr::new(matrix.as_view()).unwrap();
        let mut x = [0.0_f64; 2];
        assert_eq!(
            qr.solve_into(&[1e-200, 1.0], &mut x),
            Err(SolveError::OutOfRange)
        );
    }

    #[test]
    fn colamd_sparse_qr_solves_overdetermined_arrowhead_mesh_accurately() {
        let n = 40usize;
        let m = 2 * n;
        let mut coo = crate::Coo::<f64, u32>::new(m, n);
        for i in 0..n {
            coo.push(i, i, 3.0 + (i % 5) as f64);
            if i > 0 {
                coo.push(i, 0, 0.5);
                coo.push(n + i, i, 1.0);
                coo.push(n + i, i - 1, -0.25);
            } else {
                coo.push(n, 0, 2.0);
            }
        }
        let (mat, _) = coo.compile_csr().unwrap();
        let qr = SparseQr::new(mat.as_view()).unwrap();
        assert_eq!(qr.nrows(), m);
        assert_eq!(qr.ncols(), n);
        assert!(
            qr.r_nnz() < 200,
            "expected COLAMD to prevent dense arrowhead fill, got r_nnz={}",
            qr.r_nnz()
        );

        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let mut b = vec![0.0_f64; m];
        crate::spmv(
            mat.as_view(),
            gemmstone_core::ConjTrans::NoTrans,
            gemmstone_core::VectorView::from_slice(&x_true),
            gemmstone_core::VectorViewMut::from_slice(&mut b),
            gemmstone_core::Accum::Replace,
            1.0,
        )
        .unwrap();

        let mut x = vec![0.0_f64; n];
        let res = qr.solve_into(&b, &mut x).unwrap();
        assert!(res < 1e-12, "exact RHS residual={res:e}");
        for i in 0..n {
            assert!((x[i] - x_true[i]).abs() < 1e-12, "i={i}");
        }
    }
}
