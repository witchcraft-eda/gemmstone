//! Symmetric storage classification, diagonal equilibration, and symmetric SpMV operator
//! shared by [`crate::AmgPreconditioner`], [`crate::Ic0Preconditioner`], and [`crate::MixedPcg`].
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, ConjTrans, Executor, LinOp, MemStack, SolveError, StructureError, VectorView,
    VectorViewMut,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpdStorageMode {
    Full,
    SingleTriangle,
}

/// Detect whether `mat` uses full symmetric storage or single-triangle (lower-only / upper-only)
/// storage, validating finiteness and structural + numerical symmetry (`<= 64 * EPSILON`) while
/// reusing `cursor` capacity to avoid heap allocations on repeated solves.
pub(super) fn classify_spd_storage<I: SparseIndex>(
    mat: CompressedView<'_, f64, I>,
    cursor: &mut Vec<usize>,
) -> Result<SpdStorageMode, SolveError> {
    let n = mat.nrows();
    if mat.ncols() != n {
        return Err(SolveError::NonSquare);
    }
    if n == 0 {
        return Ok(SpdStorageMode::Full);
    }

    let mut strict_lower = 0usize;
    let mut strict_upper = 0usize;
    match mat.major() {
        Major::Row => {
            for r in 0..n {
                let (cols, vals) = mat.lane(r);
                for (&c_i, &v) in cols.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let c = c_i.to_usize();
                    if r > c {
                        strict_lower += 1;
                    } else if r < c {
                        strict_upper += 1;
                    }
                }
            }
        }
        Major::Col => {
            for c in 0..n {
                let (rows, vals) = mat.lane(c);
                for (&r_i, &v) in rows.iter().zip(vals) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let r = r_i.to_usize();
                    if r > c {
                        strict_lower += 1;
                    } else if r < c {
                        strict_upper += 1;
                    }
                }
            }
        }
    }

    if strict_lower == 0 && strict_upper == 0 {
        return Ok(SpdStorageMode::Full);
    }
    if (strict_upper == 0 && strict_lower > 0) || (strict_lower == 0 && strict_upper > 0) {
        return Ok(SpdStorageMode::SingleTriangle);
    }
    if strict_lower != strict_upper {
        return Err(SolveError::NotHermitian);
    }

    // Both triangles contain off-diagonal entries: verify exact structural mirror symmetry
    // and numerical symmetry `|a_ij - a_ji| <= 64 * EPSILON * (|a_ij| + |a_ji|)` in O(n + nnz).
    let ptrs = mat.ptrs();
    let indices = mat.indices();
    let values = mat.values();
    cursor.clear();
    cursor.extend((0..n).map(|v| ptrs[v].to_usize()));
    let tol_scale = 64.0 * f64::EPSILON;
    let overflow_guard = f64::MAX * 0.25;
    for u in 0..n {
        let s = ptrs[u].to_usize();
        let e = ptrs[u + 1].to_usize();
        for pos in s..e {
            let v = indices[pos].to_usize();
            let a = values[pos];
            let p = cursor[v];
            if p >= ptrs[v + 1].to_usize() || indices[p].to_usize() != u {
                return Err(SolveError::NotHermitian);
            }
            let b = values[p];
            if a != b {
                let aa = a.abs();
                let ba = b.abs();
                let bad = if aa > overflow_guard || ba > overflow_guard {
                    let dq = (0.25 * a - 0.25 * b).abs();
                    let mq = 0.25 * aa + 0.25 * ba;
                    !dq.is_finite() || dq > tol_scale * mq
                } else {
                    let d = (a - b).abs();
                    let m = aa + ba;
                    !d.is_finite() || d > tol_scale * m
                };
                if bad {
                    return Err(SolveError::NotHermitian);
                }
            }
            cursor[v] = p + 1;
        }
    }
    Ok(SpdStorageMode::Full)
}

pub(super) fn diagonal_scaling_and_mode<I: SparseIndex>(
    mat: CompressedView<'_, f64, I>,
) -> Result<(Vec<f64>, SpdStorageMode), SolveError> {
    let n = mat.nrows();
    if mat.ncols() != n {
        return Err(SolveError::NonSquare);
    }
    if n > u32::MAX as usize || mat.nnz() > u32::MAX as usize {
        return Err(SolveError::OutOfRange);
    }
    let mut sym_cursor = Vec::new();
    let storage_mode = classify_spd_storage(mat, &mut sym_cursor)?;

    let mut diag = vec![0.0_f64; n];
    let mut off_diag_nnz = 0usize;
    for (lane, entry) in diag.iter_mut().enumerate() {
        let (idxs, vals) = mat.lane(lane);
        for (&idx, &v) in idxs.iter().zip(vals.iter()) {
            if idx.to_usize() == lane {
                *entry += v;
            } else {
                off_diag_nnz += 1;
            }
        }
    }
    if storage_mode == SpdStorageMode::SingleTriangle {
        let expanded_nnz = mat
            .nnz()
            .checked_add(off_diag_nnz)
            .ok_or(SolveError::OutOfRange)?;
        if expanded_nnz > u32::MAX as usize {
            return Err(SolveError::OutOfRange);
        }
    }
    for (i, entry) in diag.iter_mut().enumerate() {
        if !entry.is_finite() || *entry <= 0.0 {
            return Err(SolveError::not_positive_definite(i));
        }
        *entry = 1.0 / entry.sqrt();
    }
    Ok((diag, storage_mode))
}

/// Build a symmetrically equilibrated full-storage `FP32` CSR matrix `Â = D^{-1/2} A D^{-1/2}`
/// from an `FP64` symmetric positive-definite matrix (`CSR` or `CSC`, full symmetric or
/// single-triangle storage), returning `(csr_f32, inv_sqrt_diag)`.
///
/// The resulting `CompressedMat<f32, u32>` can be passed directly to [`crate::AmgPreconditioner::build`],
/// [`crate::Ic0Preconditioner::factor`], or `gemmstone_metal::MetalAmgPreconditioner::build`.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::OutOfRange`] or
/// [`SolveError::Structure`] wrapping [`StructureError::IndexOverflow`] if dimensions or expanded
/// nonzeros exceed `u32::MAX`, [`SolveError::NonFinite`] if `mat` or a scaled `f32` entry is
/// non-finite, [`SolveError::NotHermitian`] if full storage is structurally or numerically
/// asymmetric, or [`SolveError::not_positive_definite`] if any diagonal entry is missing,
/// non-positive, or non-finite.
pub fn equilibrate_spd_fp32<I: SparseIndex>(
    mat: CompressedView<'_, f64, I>,
) -> Result<(CompressedMat<f32, u32>, Vec<f64>), SolveError> {
    let (inv_sqrt, mode) = diagonal_scaling_and_mode(mat)?;
    let csr = equilibrate_spd_fp32_with_scaling(mat, &inv_sqrt, mode)?;
    Ok((csr, inv_sqrt))
}

pub(super) fn equilibrate_spd_fp32_with_scaling<I: SparseIndex>(
    mat: CompressedView<'_, f64, I>,
    inv_sqrt: &[f64],
    storage_mode: SpdStorageMode,
) -> Result<CompressedMat<f32, u32>, SolveError> {
    let n = mat.nrows();
    if n > u32::MAX as usize {
        return Err(StructureError::IndexOverflow.into());
    }

    let mut row_ptr = vec![0u32; n + 1];
    let mut col_idx: Vec<u32>;
    let mut values: Vec<f32>;

    match storage_mode {
        SpdStorageMode::Full => {
            col_idx = Vec::with_capacity(mat.nnz());
            values = Vec::with_capacity(mat.nnz());
            match mat.major() {
                Major::Row => {
                    for r in 0..n {
                        let dr = inv_sqrt[r];
                        let (cols, vals) = mat.lane(r);
                        for (&c_i, &v) in cols.iter().zip(vals) {
                            let c = c_i.to_usize();
                            let scaled = (v * dr * inv_sqrt[c]) as f32;
                            if !scaled.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            col_idx.push(c as u32);
                            values.push(scaled);
                        }
                        row_ptr[r + 1] = u32::try_from(col_idx.len())
                            .map_err(|_| StructureError::IndexOverflow)?;
                    }
                }
                Major::Col => {
                    let mut counts = vec![0usize; n];
                    for c in 0..n {
                        let (rows, _) = mat.lane(c);
                        for &r_i in rows {
                            counts[r_i.to_usize()] += 1;
                        }
                    }
                    let mut acc = 0usize;
                    for r in 0..n {
                        acc += counts[r];
                        row_ptr[r + 1] =
                            u32::try_from(acc).map_err(|_| StructureError::IndexOverflow)?;
                    }
                    let nnz = acc;
                    col_idx.resize(nnz, 0);
                    values.resize(nnz, 0.0);
                    let mut cursor: Vec<usize> = row_ptr[..n].iter().map(|&p| p as usize).collect();
                    for c in 0..n {
                        let dc = inv_sqrt[c];
                        let (rows, vals) = mat.lane(c);
                        for (&r_i, &v) in rows.iter().zip(vals) {
                            let r = r_i.to_usize();
                            let scaled = (v * inv_sqrt[r] * dc) as f32;
                            if !scaled.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            let pos = cursor[r];
                            cursor[r] = pos + 1;
                            col_idx[pos] = c as u32;
                            values[pos] = scaled;
                        }
                    }
                }
            }
        }
        SpdStorageMode::SingleTriangle => {
            let mut counts = vec![0usize; n];
            match mat.major() {
                Major::Row => {
                    for r in 0..n {
                        let (cols, _) = mat.lane(r);
                        for &c_i in cols {
                            let c = c_i.to_usize();
                            counts[r] += 1;
                            if c != r {
                                counts[c] += 1;
                            }
                        }
                    }
                }
                Major::Col => {
                    for c in 0..n {
                        let (rows, _) = mat.lane(c);
                        for &r_i in rows {
                            let r = r_i.to_usize();
                            counts[r] += 1;
                            if r != c {
                                counts[c] += 1;
                            }
                        }
                    }
                }
            }
            let mut acc = 0usize;
            for r in 0..n {
                acc += counts[r];
                row_ptr[r + 1] = u32::try_from(acc).map_err(|_| StructureError::IndexOverflow)?;
            }
            let full_nnz = acc;
            col_idx = vec![0u32; full_nnz];
            values = vec![0.0_f32; full_nnz];
            let mut cursor: Vec<usize> = row_ptr[..n].iter().map(|&p| p as usize).collect();

            match mat.major() {
                Major::Row => {
                    for r in 0..n {
                        let dr = inv_sqrt[r];
                        let (cols, vals) = mat.lane(r);
                        for (&c_i, &v) in cols.iter().zip(vals) {
                            let c = c_i.to_usize();
                            let scaled = (v * dr * inv_sqrt[c]) as f32;
                            if !scaled.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            let pr = cursor[r];
                            cursor[r] = pr + 1;
                            col_idx[pr] = c as u32;
                            values[pr] = scaled;
                            if c != r {
                                let pc = cursor[c];
                                cursor[c] = pc + 1;
                                col_idx[pc] = r as u32;
                                values[pc] = scaled;
                            }
                        }
                    }
                }
                Major::Col => {
                    for c in 0..n {
                        let dc = inv_sqrt[c];
                        let (rows, vals) = mat.lane(c);
                        for (&r_i, &v) in rows.iter().zip(vals) {
                            let r = r_i.to_usize();
                            let scaled = (v * inv_sqrt[r] * dc) as f32;
                            if !scaled.is_finite() {
                                return Err(SolveError::NonFinite);
                            }
                            let pr = cursor[r];
                            cursor[r] = pr + 1;
                            col_idx[pr] = c as u32;
                            values[pr] = scaled;
                            if r != c {
                                let pc = cursor[c];
                                cursor[c] = pc + 1;
                                col_idx[pc] = r as u32;
                                values[pc] = scaled;
                            }
                        }
                    }
                }
            }
            for r in 0..n {
                let s = row_ptr[r] as usize;
                let e = row_ptr[r + 1] as usize;
                if !col_idx[s..e].is_sorted() {
                    sort_u32_f32_row(&mut col_idx[s..e], &mut values[s..e]);
                }
            }
        }
    }

    let pattern = CompressedPattern::new(Major::Row, n, n, row_ptr, col_idx)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

#[inline]
fn sort_u32_f32_row(cols: &mut [u32], vals: &mut [f32]) {
    let len = cols.len();
    for i in 1..len {
        let kc = cols[i];
        let kv = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > kc {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = kc;
        vals[j] = kv;
    }
}

/// Borrowed symmetric sparse operator implementing [`LinOp<f64>`] for both full-storage and
/// single-triangle (`Lower` / `Upper`) SPD matrices.
#[derive(Clone, Copy, Debug)]
pub(super) struct SymmetricSpdOp<'a, I: SparseIndex> {
    pub(super) mat: CompressedView<'a, f64, I>,
    pub(super) mode: SpdStorageMode,
}

impl<I: SparseIndex> LinOp<f64> for SymmetricSpdOp<'_, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.mat.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.mat.ncols()
    }

    fn apply(
        &self,
        x: VectorView<'_, f64>,
        mut y: VectorViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if self.mode == SpdStorageMode::Full {
            return spmv_with_executor(self.mat, ConjTrans::NoTrans, x, y, accum, alpha, exec);
        }
        exec.check_cancelled()?;
        let n = self.mat.nrows();
        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }
        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }
        if accum == Accum::Replace {
            y.fill(0.0);
        }
        if n == 0 || alpha == 0.0 {
            return Ok(());
        }
        if !alpha.is_finite() {
            let nan_term = alpha * 0.0;
            for r in 0..n {
                y[r] += nan_term;
            }
            return Ok(());
        }

        match self.mat.major() {
            Major::Row => {
                for r in 0..n {
                    if r % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let xr = alpha * x[r];
                    let (cols, vals) = self.mat.lane(r);
                    let mut row_acc = 0.0_f64;
                    for (&c_i, &v) in cols.iter().zip(vals) {
                        let c = c_i.to_usize();
                        row_acc = v.mul_add(x[c], row_acc);
                        if c != r {
                            y[c] = v.mul_add(xr, y[c]);
                        }
                    }
                    y[r] = alpha.mul_add(row_acc, y[r]);
                }
            }
            Major::Col => {
                for c in 0..n {
                    if c % 128 == 0 {
                        exec.check_cancelled()?;
                    }
                    let xc = alpha * x[c];
                    let (rows, vals) = self.mat.lane(c);
                    let mut col_acc = 0.0_f64;
                    for (&r_i, &v) in rows.iter().zip(vals) {
                        let r = r_i.to_usize();
                        y[r] = v.mul_add(xc, y[r]);
                        if r != c {
                            col_acc = v.mul_add(x[r], col_acc);
                        }
                    }
                    y[c] = alpha.mul_add(col_acc, y[c]);
                }
            }
        }
        Ok(())
    }
}
