//! Zero-allocation sparse triangular solve (`sptrsv`) directly on CSR and CSC
//! [`CompressedView<'_, T, I>`] matrices across all combinations of [`Side`], [`Diag`], and
//! [`ConjTrans`].

use crate::compressed::{CompressedView, Major};
use crate::index::SparseIndex;
use gemmstone_core::{
    Arithmetic, ConjTrans, Diag, Executor, KernelScalar, Side, SolveError, VectorViewMut,
    checked_div_field,
};

#[inline(always)]
fn apply_conj<T: KernelScalar>(x: T, conj: bool) -> T {
    if conj { x.conj() } else { x }
}

/// Solve the sparse triangular system `op(A) x = b` in place (`rhs` is overwritten with `x`)
/// directly on a square CSR or CSC [`CompressedView<'_, T, I>`] with **zero heap allocations**.
///
/// Only the triangle selected by `side` (`Side::Lower` or `Side::Upper`) of `A` is read; entries
/// in the opposite triangle are ignored. Under [`ConjTrans::Trans`] or [`ConjTrans::ConjTrans`],
/// the triangular solve transposes `A` without copying or allocating.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
/// `rhs.len() != a.nrows()`, [`SolveError::NonFinite`] if `rhs` or any read matrix entry is
/// non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero,
/// or [`SolveError::OutOfRange`] if triangular substitution overflows or underflows out of
/// representable range.
pub fn sptrsv<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    rhs: VectorViewMut<'_, T>,
) -> Result<(), SolveError> {
    sptrsv_with_executor(a, side, diag, trans, rhs, Executor::Seq)
}

/// Solve `op(A) x = b` in place with cooperative cancellation checks via `exec` and **zero heap
/// allocations**. See [`sptrsv`] for full semantics.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
/// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
/// `rhs.len() != a.nrows()`, [`SolveError::NonFinite`] if `rhs` or any read matrix entry is
/// non-finite, [`SolveError::singular`] if a [`Diag::NonUnit`] diagonal entry is missing or zero,
/// or [`SolveError::OutOfRange`] if triangular substitution overflows or underflows out of
/// representable range.
pub fn sptrsv_with_executor<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
    side: Side,
    diag: Diag,
    trans: ConjTrans,
    mut rhs: VectorViewMut<'_, T>,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();
    if rhs.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs.len(), 1),
        });
    }
    if n == 0 {
        return Ok(());
    }

    for v in rhs.as_view().iter() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let conj = matches!(trans, ConjTrans::ConjTrans);
    let eff_a = match trans {
        ConjTrans::NoTrans => a,
        ConjTrans::Trans | ConjTrans::ConjTrans => a.transpose(),
    };
    let eff_side = match (side, trans) {
        (Side::Lower, ConjTrans::NoTrans)
        | (Side::Upper, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Lower,
        (Side::Upper, ConjTrans::NoTrans)
        | (Side::Lower, ConjTrans::Trans | ConjTrans::ConjTrans) => Side::Upper,
    };

    match (eff_a.major(), eff_side) {
        (Major::Row, Side::Lower) => {
            // Forward row-oriented solve: row r uses c < r and optional diagonal c == r.
            for r in 0..n {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = eff_a.lane(r);
                let mut sum = rhs[r];
                let mut diag_val: Option<T> = None;

                for (&c_idx, &v_raw) in cols.iter().zip(vals) {
                    let c = c_idx.to_usize();
                    if c > r {
                        break;
                    }
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let v = apply_conj(v_raw, conj);
                    if c < r {
                        sum = Arithmetic::mul_add(-v, rhs[c], sum);
                    } else {
                        diag_val = Some(v);
                    }
                }

                rhs[r] = match diag {
                    Diag::Unit => {
                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        sum
                    }
                    Diag::NonUnit => {
                        let d = diag_val.ok_or_else(|| SolveError::singular(r))?;
                        if d == T::ZERO {
                            return Err(SolveError::singular(r));
                        }
                        checked_div_field(sum, d)?
                    }
                };
            }
        }
        (Major::Row, Side::Upper) => {
            // Backward row-oriented solve: row r uses c > r and optional diagonal c == r.
            for r in (0..n).rev() {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (cols, vals) = eff_a.lane(r);
                let mut sum = rhs[r];
                let mut diag_val: Option<T> = None;

                let start = cols.partition_point(|c| c.to_usize() < r);
                for (&c_idx, &v_raw) in cols[start..].iter().zip(&vals[start..]) {
                    let c = c_idx.to_usize();
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let v = apply_conj(v_raw, conj);
                    if c == r {
                        diag_val = Some(v);
                    } else {
                        sum = Arithmetic::mul_add(-v, rhs[c], sum);
                    }
                }

                rhs[r] = match diag {
                    Diag::Unit => {
                        if !sum.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        sum
                    }
                    Diag::NonUnit => {
                        let d = diag_val.ok_or_else(|| SolveError::singular(r))?;
                        if d == T::ZERO {
                            return Err(SolveError::singular(r));
                        }
                        checked_div_field(sum, d)?
                    }
                };
            }
        }
        (Major::Col, Side::Lower) => {
            // Forward column-oriented solve: column j divides rhs[j] then scatters into i > j.
            for j in 0..n {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (rows, vals) = eff_a.lane(j);
                let start = rows.partition_point(|r| r.to_usize() < j);

                let (xj, tail_start) = match diag {
                    Diag::Unit => {
                        let xj = rhs[j];
                        if !xj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        let ts = if start < rows.len() && rows[start].to_usize() == j {
                            start + 1
                        } else {
                            start
                        };
                        (xj, ts)
                    }
                    Diag::NonUnit => {
                        if start >= rows.len() || rows[start].to_usize() != j {
                            return Err(SolveError::singular(j));
                        }
                        let d_raw = vals[start];
                        if !d_raw.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        let d = apply_conj(d_raw, conj);
                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }
                        let xj = checked_div_field(rhs[j], d)?;
                        rhs[j] = xj;
                        (xj, start + 1)
                    }
                };

                let neg_xj = -xj;
                for (&i_idx, &v_raw) in rows[tail_start..].iter().zip(&vals[tail_start..]) {
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let i = i_idx.to_usize();
                    let v = apply_conj(v_raw, conj);
                    rhs[i] = Arithmetic::mul_add(v, neg_xj, rhs[i]);
                }
            }
        }
        (Major::Col, Side::Upper) => {
            // Backward column-oriented solve: column j divides rhs[j] then scatters into i < j.
            for j in (0..n).rev() {
                if j.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                let (rows, vals) = eff_a.lane(j);
                let diag_pos = rows.partition_point(|r| r.to_usize() < j);

                let xj = match diag {
                    Diag::Unit => {
                        let xj = rhs[j];
                        if !xj.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        xj
                    }
                    Diag::NonUnit => {
                        if diag_pos >= rows.len() || rows[diag_pos].to_usize() != j {
                            return Err(SolveError::singular(j));
                        }
                        let d_raw = vals[diag_pos];
                        if !d_raw.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        let d = apply_conj(d_raw, conj);
                        if d == T::ZERO {
                            return Err(SolveError::singular(j));
                        }
                        let xj = checked_div_field(rhs[j], d)?;
                        rhs[j] = xj;
                        xj
                    }
                };

                let neg_xj = -xj;
                for (&i_idx, &v_raw) in rows[..diag_pos].iter().zip(&vals[..diag_pos]) {
                    if !v_raw.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    let i = i_idx.to_usize();
                    let v = apply_conj(v_raw, conj);
                    rhs[i] = Arithmetic::mul_add(v, neg_xj, rhs[i]);
                }
            }
        }
    }

    Ok(())
}
