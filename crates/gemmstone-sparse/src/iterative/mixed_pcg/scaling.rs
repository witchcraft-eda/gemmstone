//! Validate symmetric storage and derive the diagonal scaling once per matrix.
use crate::{CompressedView, Major, SparseIndex};
use gemmstone_core::SolveError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpdStorageMode {
    Full,
    SingleTriangle,
}

/// Detect whether `mat` uses full symmetric storage or single-triangle (lower-only / upper-only)
/// storage, validating finiteness and structural + numerical symmetry (`<= 64 * EPSILON`) while
/// reusing `cursor` capacity to avoid heap allocations on repeated solves.
pub(super) fn classify_storage<I: SparseIndex>(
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
    let storage_mode = classify_storage(mat, &mut sym_cursor)?;

    // Extract diagonal in FP64 (and verify expanded single-triangle nnz fits in u32).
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
