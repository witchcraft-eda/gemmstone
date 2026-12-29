use super::{LU_BLOCK, Lu};
use crate::equilibrate::{Equilibration, checked_div_scale, rescale_field};
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::trsm::trsm;
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    One, StackReq, Zero,
};

#[derive(Clone, Copy)]
pub(super) struct LuFactors<'a, T: KernelScalar> {
    pub(super) factors: MatrixView<'a, T>,
    pub(super) row_perm: &'a [usize],
    pub(super) equilibration: Option<&'a Equilibration<T::Real>>,
    pub(super) u_inv_diag: Option<&'a [T]>,
}

#[derive(Clone, Copy)]
struct RhsColumn<'a, T: KernelScalar> {
    orig: &'a [T],
    nrhs: usize,
    col: usize,
}

#[derive(Clone, Copy)]
struct SolveExec<'a> {
    trans: ConjTrans,
    exec: Executor<'a>,
}

#[cold]
#[inline(never)]
fn checked_div_cold<T: KernelScalar>(v: T, diag: T) -> Result<T, SolveError> {
    gemmstone_core::equilibrate::checked_div_field(v, diag)
}

#[inline(always)]
fn div_diag_cached<T: KernelScalar>(v: T, diag: T, inv_diag: T) -> Result<T, SolveError> {
    if inv_diag != T::ZERO {
        let m = KernelScalar::mul_fast(v, inv_diag);

        if m.is_finite() && (m != T::ZERO || v == T::ZERO) {
            return Ok(m);
        }
    }

    checked_div_cold(v, diag)
}

/// Solve `op(A) * X = B` from caller-owned factors. The row permutation must be
/// a bijection of `0..n` and both scale vectors must contain n positive finite entries.
/// Uses the same workspace as [`Lu::solve_scratch_req_for`].
///
/// # Errors
/// Returns [`SolveError`] if `factors` is non-square, `row_perm`, `equilibration`, or `rhs`
/// dimensions are mismatched, `row_perm` or `equilibration` is invalid, `stack` is insufficient,
/// execution is cancelled, or the triangular solve fails.
pub fn solve_with_factors_in_place<T: KernelScalar>(
    factors: MatrixView<'_, T>,
    row_perm: &[usize],
    equilibration: Option<&Equilibration<T::Real>>,
    rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if factors.nrows() != factors.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = factors.nrows();

    if row_perm.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (row_perm.len(), 1),
        });
    }

    if let Some(eq) = equilibration {
        for scales in [&eq.row_scales, &eq.col_scales] {
            if scales.len() != n {
                return Err(SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (scales.len(), 1),
                });
            }

            if scales.iter().any(|&v| !v.is_finite() || v <= T::Real::ZERO) {
                return Err(SolveError::InvalidFactorization);
            }
        }
    }

    crate::owned::check_rhs(n, rhs.shape())?;

    let mut scratch = gemmstone_core::Scratch::Fixed(stack);
    let stack = scratch.try_as_stack(Lu::<T>::solve_scratch_req_for(
        factors.nrows(),
        rhs.ncols(),
        exec,
    ))?;

    validate_row_perm(row_perm, n, stack)?;

    let lu = LuFactors {
        factors,
        row_perm,
        equilibration,
        u_inv_diag: None,
    };

    solve_validated(lu, rhs, trans, exec, stack)
}

fn validate_row_perm(row_perm: &[usize], n: usize, stack: &mut MemStack) -> Result<(), SolveError> {
    if n == 0 {
        return Ok(());
    }

    if n <= 4096 {
        let mut bits = [0u64; 64];

        for &row in row_perm {
            if row >= n {
                return Err(SolveError::InvalidFactorization);
            }

            let word = &mut bits[row >> 6];
            let mask = 1u64 << (row & 63);

            if (*word & mask) != 0 {
                return Err(SolveError::InvalidFactorization);
            }

            *word |= mask;
        }

        return Ok(());
    }

    if stack.can_hold(StackReq::new::<bool>(n)) {
        let (mut seen, _) = stack.make_with::<bool>(n, |_| false);

        for &row in row_perm {
            if row >= n || seen[row] {
                return Err(SolveError::InvalidFactorization);
            }

            seen[row] = true;
        }

        return Ok(());
    }

    for (i, &row) in row_perm.iter().enumerate() {
        if row >= n || row_perm[..i].contains(&row) {
            return Err(SolveError::InvalidFactorization);
        }
    }

    Ok(())
}

pub(super) fn solve_validated<T: KernelScalar>(
    lu: LuFactors<'_, T>,
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = lu.factors.nrows();
    let (m, nrhs) = rhs.shape();

    if m != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: (m, nrhs),
        });
    }

    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    // Validate finiteness and back up original RHS into MemStack so OutOfRange can retry
    // with normalized columns (contiguous fast path for single-RHS unit-stride vectors).
    let (orig, stack) = if nrhs == 1 && rhs.layout().row_stride() == 1 {
        let rhs_slice = rhs
            .as_view()
            .column(0)?
            .as_slice()
            .expect("unit row stride column");

        for &v in rhs_slice {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        stack.make_aligned_with::<T>(n, LANE_ALIGN, |idx| rhs_slice[idx])
    } else {
        for j in 0..nrhs {
            for i in 0..n {
                if !rhs[(i, j)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |idx| rhs[(idx / nrhs, idx % nrhs)])
    };

    let mode = SolveExec { trans, exec };

    // Fast batched attempt across all RHS columns with rhs_scale = 1.
    let batch_res = {
        let (mut work_buf, sub_stack) =
            stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);
        solve_batch_attempt(lu, &orig, &mut work_buf, rhs.reborrow(), mode, sub_stack)
    };

    match batch_res {
        Ok(()) => Ok(()),
        Err(SolveError::OutOfRange) => {
            // Retry column-by-column: keep unscaled first (preserves small components when
            // scales differ across columns), then retry that column with max-norm scaling.
            let (mut col_buf, sub_stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

            for j in 0..nrhs {
                let rhs_col = RhsColumn {
                    orig: &orig,
                    nrhs,
                    col: j,
                };
                let single_res = solve_single_col_attempt(
                    lu,
                    rhs_col,
                    T::Real::ONE,
                    &mut col_buf,
                    rhs.reborrow(),
                    mode,
                    sub_stack,
                );

                match single_res {
                    Ok(()) => {}
                    Err(SolveError::OutOfRange) => {
                        let mut scale = T::Real::ZERO;

                        for i in 0..n {
                            let a = orig[i * nrhs + j].abs();

                            if a > scale {
                                scale = a;
                            }
                        }

                        if scale == T::Real::ZERO || scale == T::Real::ONE {
                            return Err(SolveError::OutOfRange);
                        }

                        solve_single_col_attempt(
                            lu,
                            rhs_col,
                            scale,
                            &mut col_buf,
                            rhs.reborrow(),
                            mode,
                            sub_stack,
                        )?;
                    }
                    Err(e) => return Err(e),
                }
            }

            Ok(())
        }
        Err(e) => Err(e),
    }
}

fn solve_batch_attempt<T: KernelScalar>(
    lu: LuFactors<'_, T>,
    orig: &[T],
    work_buf: &mut [T],
    mut rhs: MatrixViewMut<'_, T>,
    mode: SolveExec<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (n, nrhs) = rhs.shape();
    let SolveExec { trans, exec } = mode;

    if lu.factors.layout().row_stride() == 1 && (nrhs == 1 || (n <= LU_BLOCK && nrhs <= 8)) {
        let work_col = &mut work_buf[..n];

        for col in 0..nrhs {
            let rhs_col = RhsColumn { orig, nrhs, col };
            solve_small_col_major_col(lu, rhs_col, work_col, rhs.reborrow(), trans)?;
        }

        return Ok(());
    }

    let mut work = MatrixViewMut::from_row_major(work_buf, n, nrhs)?;
    let _batch_permit =
        if nrhs >= gemmstone_core::KernelThresholds::DEFAULT.multi_rhs_batch_min && n > 64 {
            exec.record_batch();
            exec.try_acquire_matrix_unit()
        } else {
            None
        };

    match trans {
        ConjTrans::NoTrans => {
            if let Some(eq) = lu.equilibration {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    let s = eq.row_scales[orig_row];

                    for j in 0..nrhs {
                        let v = orig[orig_row * nrhs + j];
                        let w = checked_div_scale(v, s)?;

                        if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                            return Err(SolveError::OutOfRange);
                        }

                        work[(i, j)] = w;
                    }
                }
            } else {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        work[(i, j)] = orig[orig_row * nrhs + j];
                    }
                }
            }

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                lu.factors,
                work.reborrow(),
                exec,
                stack,
            )?;

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                lu.factors,
                work.reborrow(),
                exec,
                stack,
            )?;

            if let Some(eq) = lu.equilibration {
                for i in 0..n {
                    let s = eq.col_scales[i];

                    for j in 0..nrhs {
                        rhs[(i, j)] = checked_div_scale(work[(i, j)], s)?;
                    }
                }
            } else {
                rhs.copy_from(work.as_view())?;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if let Some(eq) = lu.equilibration {
                for i in 0..n {
                    let s = eq.col_scales[i];

                    for j in 0..nrhs {
                        let v = orig[i * nrhs + j];
                        let w = checked_div_scale(v, s)?;

                        if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                            return Err(SolveError::OutOfRange);
                        }

                        work[(i, j)] = w;
                    }
                }
            } else {
                for i in 0..n {
                    for j in 0..nrhs {
                        work[(i, j)] = orig[i * nrhs + j];
                    }
                }
            }

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                trans,
                lu.factors,
                work.reborrow(),
                exec,
                stack,
            )?;

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                trans,
                lu.factors,
                work.reborrow(),
                exec,
                stack,
            )?;

            if let Some(eq) = lu.equilibration {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    let s = eq.row_scales[orig_row];

                    for j in 0..nrhs {
                        rhs[(orig_row, j)] = checked_div_scale(work[(i, j)], s)?;
                    }
                }
            } else {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        rhs[(orig_row, j)] = work[(i, j)];
                    }
                }
            }
        }
    }

    Ok(())
}

/// Fast stride-1 column-major triangular solve for single-RHS and small-dimension multi-RHS
/// systems, reusing cached `u_inv_diag` reciprocals and avoiding `trsm` dispatch & validation
/// overhead while preserving exact overflow/underflow checks.
fn solve_small_col_major_col<T: KernelScalar>(
    lu: LuFactors<'_, T>,
    rhs_col: RhsColumn<'_, T>,
    work: &mut [T],
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    let n = lu.factors.nrows();
    let RhsColumn { orig, nrhs, col } = rhs_col;

    match trans {
        ConjTrans::NoTrans => {
            if let Some(eq) = lu.equilibration {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    let v = orig[orig_row * nrhs + col];
                    let w = checked_div_scale(v, eq.row_scales[orig_row])?;

                    if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                        return Err(SolveError::OutOfRange);
                    }

                    work[i] = w;
                }
            } else if nrhs == 1 {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    work[i] = orig[orig_row];
                }
            } else {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    work[i] = orig[orig_row * nrhs + col];
                }
            }

            // Forward unit-lower solve L * y = P * b (4-column blocked AXPY reducing L1
            // load/store traffic on `work` by 4x while preserving zero-column skipping).
            let mut j = 0usize;
            while j + 4 <= n {
                let c0 = lu
                    .factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let c1 = lu
                    .factors
                    .column(j + 1)?
                    .as_slice()
                    .expect("unit row stride column");
                let c2 = lu
                    .factors
                    .column(j + 2)?
                    .as_slice()
                    .expect("unit row stride column");
                let c3 = lu
                    .factors
                    .column(j + 3)?
                    .as_slice()
                    .expect("unit row stride column");

                let y0 = work[j];
                if !y0.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                let mut y1 = work[j + 1];
                let mut y2 = work[j + 2];
                let mut y3 = work[j + 3];

                if y0 != T::ZERO {
                    let ny0 = -y0;
                    y1 = Arithmetic::mul_add(ny0, c0[j + 1], y1);
                    y2 = Arithmetic::mul_add(ny0, c0[j + 2], y2);
                    y3 = Arithmetic::mul_add(ny0, c0[j + 3], y3);
                }

                if !y1.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                work[j + 1] = y1;

                if y1 != T::ZERO {
                    let ny1 = -y1;
                    y2 = Arithmetic::mul_add(ny1, c1[j + 2], y2);
                    y3 = Arithmetic::mul_add(ny1, c1[j + 3], y3);
                }

                if !y2.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                work[j + 2] = y2;

                if y2 != T::ZERO {
                    let ny2 = -y2;
                    y3 = Arithmetic::mul_add(ny2, c2[j + 3], y3);
                }

                if !y3.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                work[j + 3] = y3;

                if y0 != T::ZERO || y1 != T::ZERO || y2 != T::ZERO || y3 != T::ZERO {
                    let ny0 = -y0;
                    let ny1 = -y1;
                    let ny2 = -y2;
                    let ny3 = -y3;

                    for i in (j + 4)..n {
                        let mut acc = work[i];
                        acc = Arithmetic::mul_add(ny0, c0[i], acc);
                        acc = Arithmetic::mul_add(ny1, c1[i], acc);
                        acc = Arithmetic::mul_add(ny2, c2[i], acc);
                        acc = Arithmetic::mul_add(ny3, c3[i], acc);
                        work[i] = acc;
                    }
                }

                j += 4;
            }

            while j < n {
                let yj = work[j];

                if !yj.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                if yj != T::ZERO {
                    let neg_yj = -yj;
                    let col_j = lu
                        .factors
                        .column(j)?
                        .as_slice()
                        .expect("unit row stride column");

                    for (dst, &l_ij) in work[j + 1..n].iter_mut().zip(&col_j[j + 1..n]) {
                        *dst = Arithmetic::mul_add(neg_yj, l_ij, *dst);
                    }
                }

                j += 1;
            }

            // Backward upper solve U * x = y (4-column blocked AXPY + cached 1/U_jj).
            let mut rem = n;
            while rem >= 4 {
                let j0 = rem - 4;
                let j1 = rem - 3;
                let j2 = rem - 2;
                let j3 = rem - 1;

                let c0 = lu
                    .factors
                    .column(j0)?
                    .as_slice()
                    .expect("unit row stride column");
                let c1 = lu
                    .factors
                    .column(j1)?
                    .as_slice()
                    .expect("unit row stride column");
                let c2 = lu
                    .factors
                    .column(j2)?
                    .as_slice()
                    .expect("unit row stride column");
                let c3 = lu
                    .factors
                    .column(j3)?
                    .as_slice()
                    .expect("unit row stride column");

                let inv3 = lu.u_inv_diag.map_or(T::ZERO, |inv| inv[j3]);
                let x3 = div_diag_cached(work[j3], c3[j3], inv3)?;
                work[j3] = x3;

                let mut w2 = work[j2];
                let mut w1 = work[j1];
                let mut w0 = work[j0];

                if x3 != T::ZERO {
                    let nx3 = -x3;
                    w2 = Arithmetic::mul_add(nx3, c3[j2], w2);
                    w1 = Arithmetic::mul_add(nx3, c3[j1], w1);
                    w0 = Arithmetic::mul_add(nx3, c3[j0], w0);
                }

                let inv2 = lu.u_inv_diag.map_or(T::ZERO, |inv| inv[j2]);
                let x2 = div_diag_cached(w2, c2[j2], inv2)?;
                work[j2] = x2;

                if x2 != T::ZERO {
                    let nx2 = -x2;
                    w1 = Arithmetic::mul_add(nx2, c2[j1], w1);
                    w0 = Arithmetic::mul_add(nx2, c2[j0], w0);
                }

                let inv1 = lu.u_inv_diag.map_or(T::ZERO, |inv| inv[j1]);
                let x1 = div_diag_cached(w1, c1[j1], inv1)?;
                work[j1] = x1;

                if x1 != T::ZERO {
                    let nx1 = -x1;
                    w0 = Arithmetic::mul_add(nx1, c1[j0], w0);
                }

                let inv0 = lu.u_inv_diag.map_or(T::ZERO, |inv| inv[j0]);
                let x0 = div_diag_cached(w0, c0[j0], inv0)?;
                work[j0] = x0;

                if x0 != T::ZERO || x1 != T::ZERO || x2 != T::ZERO || x3 != T::ZERO {
                    let nx0 = -x0;
                    let nx1 = -x1;
                    let nx2 = -x2;
                    let nx3 = -x3;

                    for i in 0..j0 {
                        let mut acc = work[i];
                        acc = Arithmetic::mul_add(nx3, c3[i], acc);
                        acc = Arithmetic::mul_add(nx2, c2[i], acc);
                        acc = Arithmetic::mul_add(nx1, c1[i], acc);
                        acc = Arithmetic::mul_add(nx0, c0[i], acc);
                        work[i] = acc;
                    }
                }

                rem -= 4;
            }

            for j in (0..rem).rev() {
                let col_j = lu
                    .factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let inv_j = lu.u_inv_diag.map_or(T::ZERO, |inv| inv[j]);
                let xj = div_diag_cached(work[j], col_j[j], inv_j)?;
                work[j] = xj;

                if xj == T::ZERO {
                    continue;
                }

                let neg_xj = -xj;

                for (dst, &u_ij) in work[..j].iter_mut().zip(&col_j[..j]) {
                    *dst = Arithmetic::mul_add(neg_xj, u_ij, *dst);
                }
            }

            if let Some(eq) = lu.equilibration {
                if rhs.layout().row_stride() == 1 {
                    let mut rhs_col_mut = rhs.column_mut(col)?;
                    let rhs_slice = rhs_col_mut.as_mut_slice().expect("unit row stride");

                    for i in 0..n {
                        rhs_slice[i] = checked_div_scale(work[i], eq.col_scales[i])?;
                    }
                } else {
                    for i in 0..n {
                        rhs[(i, col)] = checked_div_scale(work[i], eq.col_scales[i])?;
                    }
                }
            } else if rhs.layout().row_stride() == 1 {
                let mut rhs_col_mut = rhs.column_mut(col)?;
                rhs_col_mut
                    .as_mut_slice()
                    .expect("unit row stride")
                    .copy_from_slice(&work[..n]);
            } else {
                for (i, &val) in work[..n].iter().enumerate() {
                    rhs[(i, col)] = val;
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let conj = trans == ConjTrans::ConjTrans;

            if let Some(eq) = lu.equilibration {
                for i in 0..n {
                    let v = orig[i * nrhs + col];
                    let w = checked_div_scale(v, eq.col_scales[i])?;

                    if v.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE {
                        return Err(SolveError::OutOfRange);
                    }

                    work[i] = w;
                }
            } else if nrhs == 1 {
                work[..n].copy_from_slice(&orig[..n]);
            } else {
                for (i, slot) in work[..n].iter_mut().enumerate() {
                    *slot = orig[i * nrhs + col];
                }
            }

            // Forward op(U) * y = b (contiguous dot product down column j + cached 1/op(U_jj)).
            for j in 0..n {
                let col_j = lu
                    .factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let mut sum = work[j];

                for (&u_raw, &wi) in col_j[..j].iter().zip(&work[..j]) {
                    let u_ij = if conj { u_raw.conj() } else { u_raw };
                    sum = Arithmetic::mul_add(-u_ij, wi, sum);
                }

                let diag = if conj { col_j[j].conj() } else { col_j[j] };
                let inv_j = lu
                    .u_inv_diag
                    .map_or(T::ZERO, |inv| if conj { inv[j].conj() } else { inv[j] });
                work[j] = div_diag_cached(sum, diag, inv_j)?;
            }

            // Backward op(L) * x = y (contiguous dot product down column j).
            for j in (0..n).rev() {
                let col_j = lu
                    .factors
                    .column(j)?
                    .as_slice()
                    .expect("unit row stride column");
                let mut sum = work[j];

                for (&l_raw, &wi) in col_j[j + 1..n].iter().zip(&work[j + 1..n]) {
                    let l_ij = if conj { l_raw.conj() } else { l_raw };
                    sum = Arithmetic::mul_add(-l_ij, wi, sum);
                }

                if !sum.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                work[j] = sum;
            }

            if let Some(eq) = lu.equilibration {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    rhs[(orig_row, col)] = checked_div_scale(work[i], eq.row_scales[orig_row])?;
                }
            } else {
                for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                    rhs[(orig_row, col)] = work[i];
                }
            }
        }
    }

    Ok(())
}

fn solve_single_col_attempt<T: KernelScalar>(
    lu: LuFactors<'_, T>,
    rhs_col: RhsColumn<'_, T>,
    rhs_scale: T::Real,
    work_slice: &mut [T],
    mut rhs: MatrixViewMut<'_, T>,
    mode: SolveExec<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = lu.factors.nrows();
    let RhsColumn { orig, nrhs, col } = rhs_col;
    let SolveExec { trans, exec } = mode;

    match trans {
        ConjTrans::NoTrans => {
            for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                let normalized = checked_div_scale(orig[orig_row * nrhs + col], rhs_scale)?;
                work_slice[i] = if let Some(eq) = lu.equilibration {
                    let w = checked_div_scale(normalized, eq.row_scales[orig_row])?;

                    if normalized.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE
                    {
                        return Err(SolveError::OutOfRange);
                    }

                    w
                } else {
                    normalized
                };
            }

            {
                let mut w = MatrixViewMut::from_row_major(work_slice, n, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::NoTrans,
                    lu.factors,
                    w.reborrow(),
                    exec,
                    stack,
                )?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    lu.factors,
                    w,
                    exec,
                    stack,
                )?;
            }

            for i in 0..n {
                let col_scale = lu.equilibration.map_or(T::Real::ONE, |eq| eq.col_scales[i]);
                rhs[(i, col)] = rescale_field(work_slice[i], rhs_scale, col_scale)?;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            for i in 0..n {
                let normalized = checked_div_scale(orig[i * nrhs + col], rhs_scale)?;
                work_slice[i] = if let Some(eq) = lu.equilibration {
                    let w = checked_div_scale(normalized, eq.col_scales[i])?;

                    if normalized.abs() >= T::Real::MIN_POSITIVE && w.abs() < T::Real::MIN_POSITIVE
                    {
                        return Err(SolveError::OutOfRange);
                    }

                    w
                } else {
                    normalized
                };
            }

            {
                let mut w = MatrixViewMut::from_row_major(work_slice, n, 1)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    trans,
                    lu.factors,
                    w.reborrow(),
                    exec,
                    stack,
                )?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    trans,
                    lu.factors,
                    w,
                    exec,
                    stack,
                )?;
            }

            for (i, &orig_row) in lu.row_perm.iter().enumerate() {
                let row_scale = lu
                    .equilibration
                    .map_or(T::Real::ONE, |eq| eq.row_scales[orig_row]);
                rhs[(orig_row, col)] = rescale_field(work_slice[i], rhs_scale, row_scale)?;
            }
        }
    }

    Ok(())
}
