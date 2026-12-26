//! Shared SoA slab gather/scatter, complex pivot arithmetic, validation, and
//! permutation helpers for [`BatchRefactorTape`](super::BatchRefactorTape).

use gemmstone_core::{Executor, MemStack, SolveError, StructureError};

use super::SOA_SLAB_WIDTH;

#[inline]
pub(super) fn gather_soa_to_slab(
    src: &[f64],
    slab: &mut [f64],
    num_rows: usize,
    stride: usize,
    base: usize,
    active: usize,
) {
    if active == SOA_SLAB_WIDTH {
        for r in 0..num_rows {
            let s_off = r * stride + base;
            let d_off = r * SOA_SLAB_WIDTH;
            slab[d_off..d_off + SOA_SLAB_WIDTH]
                .copy_from_slice(&src[s_off..s_off + SOA_SLAB_WIDTH]);
        }
    } else {
        for r in 0..num_rows {
            let s_off = r * stride + base;
            let d_off = r * SOA_SLAB_WIDTH;
            slab[d_off..d_off + active].copy_from_slice(&src[s_off..s_off + active]);
            slab[d_off + active..d_off + SOA_SLAB_WIDTH].fill(0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn par_scatter_slabs_to_soa(
    slabs: &[f64],
    dst_rows: &mut [f64],
    total_rows: usize,
    row_start: usize,
    row_count: usize,
    batch_size: usize,
    stride: usize,
    num_slabs: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
) {
    if exec.lanes() <= 1 || row_count <= 32 {
        let slab_elems = total_rows * SOA_SLAB_WIDTH;

        for local_r in 0..row_count {
            let r = row_start + local_r;
            let dst_row = &mut dst_rows[local_r * stride..(local_r + 1) * stride];

            for s in 0..num_slabs {
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let src_off = s * slab_elems + r * SOA_SLAB_WIDTH;
                dst_row[base..base + active].copy_from_slice(&slabs[src_off..src_off + active]);
            }
        }

        return;
    }

    let mid = row_count / 2;
    let (lo, hi) = dst_rows.split_at_mut(mid * stride);
    exec.join(
        stack,
        |le, ls| {
            par_scatter_slabs_to_soa(
                slabs, lo, total_rows, row_start, mid, batch_size, stride, num_slabs, le, ls,
            );
        },
        |re, rs| {
            par_scatter_slabs_to_soa(
                slabs,
                hi,
                total_rows,
                row_start + mid,
                row_count - mid,
                batch_size,
                stride,
                num_slabs,
                re,
                rs,
            );
        },
    );
}

#[inline]
pub(super) fn complex_pivot_inv(pr: f64, pi: f64, min_pivot: f64) -> Option<(f64, f64)> {
    if !pr.is_finite() || !pi.is_finite() {
        return None;
    }

    let denom = pr * pr + pi * pi;
    let min_sq = min_pivot * min_pivot;

    if denom.is_finite()
        && denom >= 1e-290
        && (min_pivot == 0.0 || (min_sq.is_finite() && min_sq >= 1e-290))
    {
        if denom < min_sq {
            return None;
        }

        let inv_d = 1.0 / denom;
        let ir = pr * inv_d;
        let ii = -pi * inv_d;

        if ir.is_finite() && ii.is_finite() {
            return Some((ir, ii));
        }
    }

    let mag = pr.hypot(pi);

    if !mag.is_finite() || mag == 0.0 || mag < min_pivot {
        return None;
    }

    let (ir, ii) = if pr.abs() >= pi.abs() {
        let r = pi / pr;
        let d = pr + pi * r;
        (1.0 / d, -r / d)
    } else {
        let r = pr / pi;
        let d = pi + pr * r;
        (r / d, -1.0 / d)
    };

    if ir.is_finite() && ii.is_finite() {
        Some((ir, ii))
    } else {
        None
    }
}

#[inline]
pub(super) fn complex_div_checked(
    sr: f64,
    si: f64,
    dr: f64,
    di: f64,
    min_pivot: f64,
) -> Option<(f64, f64)> {
    if !sr.is_finite() || !si.is_finite() {
        return None;
    }

    if let Some((ir, ii)) = complex_pivot_inv(dr, di, min_pivot) {
        let xr = sr * ir - si * ii;
        let xi = sr * ii + si * ir;

        if xr.is_finite()
            && xi.is_finite()
            && ((xr != 0.0 || xi != 0.0) || (sr == 0.0 && si == 0.0))
        {
            return Some((xr, xi));
        }
    }

    let mag = dr.hypot(di);

    if !mag.is_finite() || mag == 0.0 || mag < min_pivot {
        return None;
    }

    let (xr, xi) = if dr.abs() >= di.abs() {
        let r = di / dr;
        let d = dr + di * r;
        ((sr + si * r) / d, (si - sr * r) / d)
    } else {
        let r = dr / di;
        let d = di + dr * r;
        ((sr * r + si) / d, (si * r - sr) / d)
    };

    if xr.is_finite() && xi.is_finite() {
        Some((xr, xi))
    } else {
        None
    }
}

#[inline]
pub(super) fn pivot_ok(piv: f64, min_pivot: f64) -> bool {
    piv.is_finite() && piv != 0.0 && piv.abs() >= min_pivot
}

#[inline]
pub(super) fn validate_min_pivot(min_pivot: f64) -> Result<(), SolveError> {
    if !min_pivot.is_finite() || min_pivot < 0.0 {
        return Err(SolveError::InvalidOption {
            name: "min_pivot",
            requirement: "finite and nonnegative",
        });
    }

    Ok(())
}

pub(super) fn validate_slots_soa(
    num_slots: usize,
    batch_size: usize,
    stride: usize,
    slots_len: usize,
    ok_len: usize,
) -> Result<(), SolveError> {
    if stride < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (stride, 1),
        });
    }

    if ok_len < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (ok_len, 1),
        });
    }

    let need = num_slots
        .checked_mul(stride)
        .ok_or(SolveError::OutOfRange)?;

    if slots_len < need {
        return Err(SolveError::DimensionMismatch {
            expected: (need, 1),
            actual: (slots_len, 1),
        });
    }

    Ok(())
}

pub(super) fn validate_single_vec_soa(
    n: usize,
    batch_size: usize,
    stride: usize,
    vec_len: usize,
) -> Result<(), SolveError> {
    if stride < batch_size {
        return Err(SolveError::DimensionMismatch {
            expected: (batch_size, 1),
            actual: (stride, 1),
        });
    }

    let need = n.checked_mul(stride).ok_or(SolveError::OutOfRange)?;

    if vec_len < need {
        return Err(SolveError::DimensionMismatch {
            expected: (need, 1),
            actual: (vec_len, 1),
        });
    }

    Ok(())
}

pub(super) fn validate_vec_soa(
    n: usize,
    batch_size: usize,
    stride: usize,
    src_len: usize,
    dst_len: usize,
) -> Result<(), SolveError> {
    validate_single_vec_soa(n, batch_size, stride, src_len)?;
    validate_single_vec_soa(n, batch_size, stride, dst_len)
}

pub(super) fn to_u32_perm(perm: &[usize]) -> Result<Vec<u32>, SolveError> {
    perm.iter()
        .map(|&v| u32::try_from(v).map_err(|_| StructureError::IndexOverflow.into()))
        .collect()
}

pub(super) fn invert_perm(perm: &[u32]) -> Result<Vec<u32>, SolveError> {
    let n = perm.len();
    let mut inv = vec![u32::MAX; n];

    for (k, &orig) in perm.iter().enumerate() {
        let ou = orig as usize;

        if ou >= n || inv[ou] != u32::MAX {
            return Err(SolveError::InvalidFactorization);
        }

        inv[ou] = k as u32;
    }

    Ok(inv)
}
