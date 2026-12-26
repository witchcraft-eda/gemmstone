//! Passivity-preserving model-order reduction (`PRIMA`, `SPRIM`, and data-driven `Loewner`).
//!
//! - [`prima_reduce`] implements Odabasioglu–Celik–Pileggi (`PRIMA`) single- and multi-point
//!   passivity-preserving Block-Krylov congruence projection for sparse descriptor systems
//!   $C \dot{x} + G x = B u$, $y = L^H x$.
//! - [`sprim_reduce`] implements Freund (`SPRIM`) block-structure-preserving reduction for
//!   $2 \times 2$ MNA RLC circuits, preserving passivity, skew-symmetric reciprocity, and
//!   block-diagonal susceptance while doubling the number of matched moments.
//! - `loewner_interpolate` (available under the `dense` feature) implements Mayo–Antoulas
//!   data-driven Loewner matrix interpolation from multi-port complex frequency samples.
#![forbid(unsafe_code)]

#[cfg(feature = "dense")]
pub mod loewner;
pub mod prima;
pub mod sprim;

#[cfg(feature = "dense")]
pub use loewner::{LoewnerModel, LoewnerOptions, LoewnerSample, loewner_interpolate};
pub use prima::{PrimaModel, PrimaOptions, prima_reduce};
pub use sprim::{SprimModel, SprimOptions, sprim_reduce};

use crate::compressed::{CompressedMat, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, SparseLuWorkspace};
use crate::spmv::spmm_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, Complex, ConjTrans, Elementary, Executor, Factorization, Float, KernelReal,
    KernelScalar, Magnitude, MatrixView, MemBuffer, SolveError, Zero, checked_div_field,
};
use gemmstone_matrix::Mat;

/// Shift convention for the complete-pivoting Hermitian PSD verifier.
#[derive(Clone, Copy, Debug)]
pub(crate) enum PsdShift<R> {
    /// Shift diagonal by `tol * ‖H‖_F`.
    Relative(R),
    /// Shift diagonal by absolute `tol`.
    #[cfg(feature = "dense")]
    Absolute(R),
}

/// Lift any kernel scalar (`f32`, `f64`, `Complex32`, `Complex64`) into `Complex<T::Real>`.
#[inline]
pub(crate) fn lift_to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

/// Overflow- and underflow-safe Euclidean 2-norm of a slice.
pub(crate) fn vec_norm2<T: KernelScalar>(v: &[T]) -> T::Real {
    let mut max_abs = T::Real::ZERO;

    for &x in v {
        let a = x.abs();

        if !a.is_finite() {
            return a;
        }

        if a > max_abs {
            max_abs = a;
        }
    }

    if max_abs == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let mut sum = T::Real::ZERO;

    for &x in v {
        let s = x.abs() / max_abs;
        sum += s * s;
    }

    max_abs * sum.sqrt()
}

/// Overflow-safe Frobenius norm of a dense matrix view.
pub(crate) fn mat_frobenius_norm<T: KernelScalar>(a: MatrixView<'_, T>) -> T::Real {
    let mut max_abs = T::Real::ZERO;

    for c in 0..a.ncols() {
        for r in 0..a.nrows() {
            let v = a[(r, c)].abs();

            if !v.is_finite() {
                return v;
            }

            if v > max_abs {
                max_abs = v;
            }
        }
    }

    if max_abs == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let mut sum = T::Real::ZERO;

    for c in 0..a.ncols() {
        for r in 0..a.nrows() {
            let s = a[(r, c)].abs() / max_abs;
            sum += s * s;
        }
    }

    max_abs * sum.sqrt()
}

/// Validate that every stored entry in a compressed sparse matrix is finite.
pub(crate) fn check_sparse_finite<T: KernelScalar, I: SparseIndex>(
    a: CompressedView<'_, T, I>,
) -> Result<(), SolveError> {
    for lane in 0..a.major_dim() {
        let (_, vals) = a.lane(lane);

        for &v in vals {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    Ok(())
}

/// Validate that every entry in a dense matrix view is finite.
pub(crate) fn check_dense_finite<T: KernelScalar>(a: MatrixView<'_, T>) -> Result<(), SolveError> {
    for c in 0..a.ncols() {
        for r in 0..a.nrows() {
            if !a[(r, c)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    Ok(())
}

/// One pass of Modified Gram–Schmidt projecting `w` orthogonal to `num_cols` column vectors
/// packed consecutively in `basis` (each of length `n`).
fn mgs_project_pass<T: KernelScalar>(basis: &[T], n: usize, num_cols: usize, w: &mut [T]) {
    for j in 0..num_cols {
        let vj = &basis[j * n..(j + 1) * n];
        let mut dot = T::ZERO;

        for (&vji, &wi) in vj.iter().zip(w.iter()) {
            dot = Arithmetic::mul_add(vji.conj(), wi, dot);
        }

        if dot != T::ZERO {
            let neg_dot = -dot;

            for (&vji, wi) in vj.iter().zip(w.iter_mut()) {
                *wi = Arithmetic::mul_add(neg_dot, vji, *wi);
            }
        }
    }
}

/// Orthonormalize `w` against `num_cols` existing orthonormal columns in `basis` using
/// two-pass DGKS iterated Modified Gram–Schmidt (with an optional third pass on severe
/// cancellation).
///
/// Returns `Ok(true)` if `w` is accepted and normalized in place, or `Ok(false)` if `w` is
/// numerically linearly dependent and deflated.
pub(crate) fn orthonormalize_column<T: KernelScalar>(
    basis: &[T],
    n: usize,
    num_cols: usize,
    w: &mut [T],
    rel_tol: T::Real,
    abs_floor: T::Real,
) -> Result<bool, SolveError> {
    let orig_norm = vec_norm2(w);

    if !orig_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if orig_norm == T::Real::ZERO || orig_norm <= abs_floor {
        return Ok(false);
    }

    let cutoff = (rel_tol * orig_norm).max(abs_floor);

    if num_cols > 0 {
        mgs_project_pass(basis, n, num_cols, w);
        let norm1 = vec_norm2(w);

        if !norm1.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if norm1 == T::Real::ZERO || norm1 <= cutoff {
            return Ok(false);
        }

        // Second pass (DGKS reorthogonalization) guarantees machine-precision orthogonality.
        mgs_project_pass(basis, n, num_cols, w);
        let norm2 = vec_norm2(w);

        if !norm2.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if norm2 == T::Real::ZERO || norm2 <= cutoff {
            return Ok(false);
        }

        let final_norm = if norm2 < T::Real::from_f64(0.5) * norm1 {
            mgs_project_pass(basis, n, num_cols, w);
            let norm3 = vec_norm2(w);

            if !norm3.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if norm3 == T::Real::ZERO || norm3 <= cutoff {
                return Ok(false);
            }

            norm3
        } else {
            norm2
        };

        let scale = T::from_real(final_norm);

        for x in w.iter_mut() {
            *x = checked_div_field(*x, scale)?;
        }

        return Ok(true);
    }

    let scale = T::from_real(orig_norm);

    for x in w.iter_mut() {
        *x = checked_div_field(*x, scale)?;
    }

    Ok(true)
}

/// Orthonormalize the columns of a dense matrix `src` (`rows × cols`) via DGKS iterated MGS
/// with deflation tolerance `deflation_tol`, returning an orthonormal `rows × q` basis.
pub(crate) fn orthonormalize_matrix_columns<T: KernelScalar>(
    src: MatrixView<'_, T>,
    deflation_tol: f64,
) -> Result<Mat<T>, SolveError> {
    let (rows, cols) = src.shape();

    if rows == 0 || cols == 0 {
        return Ok(Mat::try_zeros(rows, 0)?);
    }

    let rel_tol = T::Real::from_f64(deflation_tol);
    let mut col_buf = vec![T::ZERO; rows];
    let mut max_col_norm = T::Real::ZERO;

    for j in 0..cols {
        for r in 0..rows {
            col_buf[r] = src[(r, j)];
        }

        let nrm = vec_norm2(&col_buf);

        if !nrm.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if nrm > max_col_norm {
            max_col_norm = nrm;
        }
    }

    if max_col_norm == T::Real::ZERO {
        return Ok(Mat::try_zeros(rows, 0)?);
    }

    let abs_floor = rel_tol * max_col_norm;
    let max_rank = rows.min(cols);
    let mut basis = Vec::with_capacity(rows * max_rank);
    let mut accepted = 0usize;

    for j in 0..cols {
        if accepted >= max_rank {
            break;
        }

        for r in 0..rows {
            col_buf[r] = src[(r, j)];
        }

        if orthonormalize_column(&basis, rows, accepted, &mut col_buf, rel_tol, abs_floor)? {
            basis.extend_from_slice(&col_buf);
            accepted += 1;
        }
    }

    Ok(Mat::try_from_fn(rows, accepted, |r, c| {
        basis[c * rows + r]
    })?)
}

/// Assemble the shifted CSC matrix `M = G + s0 * C` taking the exact union of sparsity patterns
/// of `G` and `C` (accepting either CSC or CSR inputs).
pub(crate) fn build_shifted_csc<T: KernelScalar, I: SparseIndex>(
    g: CompressedView<'_, T, I>,
    c: CompressedView<'_, T, I>,
    s0: f64,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = g.nrows();
    let s0_t = T::from_real(T::Real::from_f64(s0));

    if g.major() == Major::Col && c.major() == Major::Col {
        let mut ptrs = Vec::with_capacity(n + 1);
        let mut indices = Vec::with_capacity(g.nnz().max(c.nnz()));
        let mut values = Vec::with_capacity(g.nnz().max(c.nnz()));
        ptrs.push(0usize);

        if s0 == 0.0 {
            for col in 0..n {
                let (rows_g, vals_g) = g.lane(col);

                for (&r, &v) in rows_g.iter().zip(vals_g) {
                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    indices.push(r.to_usize());
                    values.push(v);
                }

                ptrs.push(indices.len());
            }
        } else {
            for col in 0..n {
                let (rows_g, vals_g) = g.lane(col);
                let (rows_c, vals_c) = c.lane(col);
                let mut ig = 0usize;
                let mut ic = 0usize;

                while ig < rows_g.len() && ic < rows_c.len() {
                    let rg = rows_g[ig].to_usize();
                    let rc = rows_c[ic].to_usize();

                    if rg < rc {
                        let v = vals_g[ig];

                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        indices.push(rg);
                        values.push(v);
                        ig += 1;
                    } else if rc < rg {
                        let v = s0_t * vals_c[ic];

                        if !v.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        indices.push(rc);
                        values.push(v);
                        ic += 1;
                    } else {
                        let v = Arithmetic::mul_add(s0_t, vals_c[ic], vals_g[ig]);

                        if !v.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }

                        indices.push(rg);
                        values.push(v);
                        ig += 1;
                        ic += 1;
                    }
                }

                while ig < rows_g.len() {
                    let v = vals_g[ig];

                    if !v.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    indices.push(rows_g[ig].to_usize());
                    values.push(v);
                    ig += 1;
                }

                while ic < rows_c.len() {
                    let v = s0_t * vals_c[ic];

                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    indices.push(rows_c[ic].to_usize());
                    values.push(v);
                    ic += 1;
                }

                ptrs.push(indices.len());
            }
        }

        return Ok(CompressedMat::new(Major::Col, n, n, ptrs, indices, values)?);
    }

    let mut col_entries: Vec<Vec<(usize, T)>> = vec![Vec::new(); n];

    for (r, col, &v) in g.iter() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }

        col_entries[col].push((r, v));
    }

    if s0 != 0.0 {
        for (r, col, &v) in c.iter() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let sv = s0_t * v;

            if !sv.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            col_entries[col].push((r, sv));
        }
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    ptrs.push(0usize);

    for entries in &mut col_entries {
        entries.sort_unstable_by_key(|&(r, _)| r);
        let mut idx = 0usize;

        while idx < entries.len() {
            let row = entries[idx].0;
            let mut sum = entries[idx].1;
            idx += 1;

            while idx < entries.len() && entries[idx].0 == row {
                sum += entries[idx].1;
                idx += 1;
            }

            if !sum.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            indices.push(row);
            values.push(sum);
        }

        ptrs.push(indices.len());
    }

    Ok(CompressedMat::new(Major::Col, n, n, ptrs, indices, values)?)
}

/// Build an orthonormal Block-Arnoldi Krylov basis across one or more real expansion points
/// `shifts = [s_0, s_1, ...]` for `(G + s C)^{-1} B`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_krylov_basis<T: KernelScalar, I: SparseIndex>(
    g: CompressedView<'_, T, I>,
    c: CompressedView<'_, T, I>,
    b: MatrixView<'_, T>,
    shifts: &[f64],
    target_order: usize,
    deflation_tol: f64,
    lu_options: LuOptions,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let n = g.nrows();
    let p = b.ncols();
    let target = target_order.min(n);

    if n == 0 || p == 0 || target == 0 || shifts.is_empty() {
        return Ok(Mat::try_zeros(n, 0)?);
    }

    let rel_tol = T::Real::from_f64(deflation_tol);
    let mut global_basis: Vec<T> = Vec::with_capacity(n * target);
    let mut global_cols = 0usize;
    let mut col_buf = vec![T::ZERO; n];
    let num_shifts = shifts.len();

    for (shift_idx, &s0) in shifts.iter().enumerate() {
        exec.check_cancelled()?;

        if global_cols >= target {
            break;
        }

        let rem_cols = target - global_cols;
        let rem_shifts = num_shifts - shift_idx;
        let shift_quota = rem_cols.div_ceil(rem_shifts);

        let shifted = build_shifted_csc(g, c, s0)?;
        let mut lu_ws =
            SparseLuWorkspace::<T, usize>::analyze_with_options(shifted.pattern(), lu_options)?;
        let mut factor_buf = MemBuffer::new(lu_ws.factor_scratch_req(exec));
        let lu = lu_ws.factor(shifted.as_view(), (exec, &mut factor_buf))?;
        let mut solve_buf = MemBuffer::new(lu.solve_scratch_req(p.max(1), exec));

        // Seed block: X_0 = (G + s_0 C)^{-1} B.
        let mut work = Mat::try_from_fn(n, p, |r, j| b[(r, j)])?;
        lu.solve_in_place(work.view_mut(), ConjTrans::NoTrans, exec, &mut solve_buf)?;

        let mut seed_scale = T::Real::ZERO;

        for j in 0..p {
            for r in 0..n {
                col_buf[r] = work[(r, j)];
            }

            let nrm = vec_norm2(&col_buf);

            if !nrm.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if nrm > seed_scale {
                seed_scale = nrm;
            }
        }

        if seed_scale == T::Real::ZERO {
            continue;
        }

        let seed_floor = rel_tol * seed_scale;

        if num_shifts == 1 {
            for j in 0..p {
                if global_cols >= target {
                    break;
                }

                for r in 0..n {
                    col_buf[r] = work[(r, j)];
                }

                if orthonormalize_column(
                    &global_basis,
                    n,
                    global_cols,
                    &mut col_buf,
                    rel_tol,
                    seed_floor,
                )? {
                    global_basis.extend_from_slice(&col_buf);
                    global_cols += 1;
                }
            }

            let mut prev_start = 0usize;
            let mut prev_end = global_cols;
            let mut krylov_step_scale = T::Real::ZERO;

            while global_cols < target && prev_start < prev_end {
                exec.check_cancelled()?;
                let blk_w = prev_end - prev_start;
                let x_prev =
                    Mat::try_from_fn(n, blk_w, |r, j| global_basis[(prev_start + j) * n + r])?;
                let mut w_mat = Mat::try_zeros(n, blk_w)?;

                spmm_with_executor(
                    c,
                    ConjTrans::NoTrans,
                    x_prev.view(),
                    w_mat.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                )?;
                lu.solve_in_place(w_mat.view_mut(), ConjTrans::NoTrans, exec, &mut solve_buf)?;

                let mut step_max = T::Real::ZERO;

                for j in 0..blk_w {
                    for r in 0..n {
                        col_buf[r] = w_mat[(r, j)];
                    }

                    let nrm = vec_norm2(&col_buf);

                    if !nrm.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    if nrm > step_max {
                        step_max = nrm;
                    }
                }

                if step_max > krylov_step_scale {
                    krylov_step_scale = step_max;
                }

                if krylov_step_scale == T::Real::ZERO {
                    break;
                }

                let step_floor = rel_tol * krylov_step_scale;
                let new_start = global_cols;

                for j in 0..blk_w {
                    if global_cols >= target {
                        break;
                    }

                    for r in 0..n {
                        col_buf[r] = w_mat[(r, j)];
                    }

                    if orthonormalize_column(
                        &global_basis,
                        n,
                        global_cols,
                        &mut col_buf,
                        rel_tol,
                        step_floor,
                    )? {
                        global_basis.extend_from_slice(&col_buf);
                        global_cols += 1;
                    }
                }

                prev_start = new_start;
                prev_end = global_cols;
            }
        } else {
            // Multi-point PRIMA: keep a shift-local orthonormal Krylov basis so moment matching
            // at shift s0 is exact, then merge each accepted local vector into the global basis.
            let max_local_cols = n.min(shift_quota.saturating_add(global_cols).saturating_add(p));
            let mut local_basis: Vec<T> = Vec::with_capacity(n * shift_quota.min(n));
            let mut local_cols = 0usize;
            let mut added_for_shift = 0usize;

            for j in 0..p {
                if added_for_shift >= shift_quota || global_cols >= target {
                    break;
                }

                for r in 0..n {
                    col_buf[r] = work[(r, j)];
                }

                if orthonormalize_column(
                    &local_basis,
                    n,
                    local_cols,
                    &mut col_buf,
                    rel_tol,
                    seed_floor,
                )? {
                    local_basis.extend_from_slice(&col_buf);
                    local_cols += 1;

                    if orthonormalize_column(
                        &global_basis,
                        n,
                        global_cols,
                        &mut col_buf,
                        rel_tol,
                        rel_tol,
                    )? {
                        global_basis.extend_from_slice(&col_buf);
                        global_cols += 1;
                        added_for_shift += 1;
                    }
                }
            }

            let mut prev_local_start = 0usize;
            let mut prev_local_end = local_cols;
            let mut krylov_step_scale = T::Real::ZERO;

            while added_for_shift < shift_quota
                && global_cols < target
                && prev_local_start < prev_local_end
                && local_cols < max_local_cols
            {
                exec.check_cancelled()?;
                let blk_w = prev_local_end - prev_local_start;
                let x_prev =
                    Mat::try_from_fn(n, blk_w, |r, j| local_basis[(prev_local_start + j) * n + r])?;
                let mut w_mat = Mat::try_zeros(n, blk_w)?;

                spmm_with_executor(
                    c,
                    ConjTrans::NoTrans,
                    x_prev.view(),
                    w_mat.view_mut(),
                    Accum::Replace,
                    T::ONE,
                    exec,
                )?;
                lu.solve_in_place(w_mat.view_mut(), ConjTrans::NoTrans, exec, &mut solve_buf)?;

                let mut step_max = T::Real::ZERO;

                for j in 0..blk_w {
                    for r in 0..n {
                        col_buf[r] = w_mat[(r, j)];
                    }

                    let nrm = vec_norm2(&col_buf);

                    if !nrm.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    if nrm > step_max {
                        step_max = nrm;
                    }
                }

                if step_max > krylov_step_scale {
                    krylov_step_scale = step_max;
                }

                if krylov_step_scale == T::Real::ZERO {
                    break;
                }

                let step_floor = rel_tol * krylov_step_scale;
                let new_local_start = local_cols;

                for j in 0..blk_w {
                    if added_for_shift >= shift_quota
                        || global_cols >= target
                        || local_cols >= max_local_cols
                    {
                        break;
                    }

                    for r in 0..n {
                        col_buf[r] = w_mat[(r, j)];
                    }

                    if orthonormalize_column(
                        &local_basis,
                        n,
                        local_cols,
                        &mut col_buf,
                        rel_tol,
                        step_floor,
                    )? {
                        local_basis.extend_from_slice(&col_buf);
                        local_cols += 1;

                        if orthonormalize_column(
                            &global_basis,
                            n,
                            global_cols,
                            &mut col_buf,
                            rel_tol,
                            rel_tol,
                        )? {
                            global_basis.extend_from_slice(&col_buf);
                            global_cols += 1;
                            added_for_shift += 1;
                        }
                    }
                }

                prev_local_start = new_local_start;
                prev_local_end = local_cols;
            }
        }
    }

    Ok(Mat::try_from_fn(n, global_cols, |r, c| {
        global_basis[c * n + r]
    })?)
}

/// Solve a small dense complex linear system `A X = B` in place (overwriting `a` and `rhs`)
/// via Gaussian elimination with partial pivoting.
///
/// Requires no external dense solver crate so `PRIMA` and `SPRIM` remain usable without the
/// optional `dense` feature.
pub(crate) fn solve_small_complex_lu<R: KernelReal>(
    a: &mut Mat<Complex<R>>,
    rhs: &mut Mat<Complex<R>>,
) -> Result<(), SolveError>
where
    Complex<R>: KernelScalar<Real = R>,
{
    let q = a.nrows();
    let nrhs = rhs.ncols();

    if a.ncols() != q {
        return Err(SolveError::NonSquare);
    }

    if rhs.nrows() != q {
        return Err(SolveError::DimensionMismatch {
            expected: (q, nrhs),
            actual: rhs.shape(),
        });
    }

    check_dense_finite(a.view())?;
    check_dense_finite(rhs.view())?;

    if q == 0 || nrhs == 0 {
        return Ok(());
    }

    // Forward elimination with partial pivoting.
    for k in 0..q {
        let mut piv = k;
        let mut piv_abs = a[(k, k)].abs();

        for i in (k + 1)..q {
            let cand = a[(i, k)].abs();

            if !cand.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if cand > piv_abs {
                piv_abs = cand;
                piv = i;
            }
        }

        if !piv_abs.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if piv_abs == R::ZERO {
            return Err(SolveError::singular(k));
        }

        if piv != k {
            for j in k..q {
                let tmp = a[(k, j)];
                a[(k, j)] = a[(piv, j)];
                a[(piv, j)] = tmp;
            }

            for c in 0..nrhs {
                let tmp = rhs[(k, c)];
                rhs[(k, c)] = rhs[(piv, c)];
                rhs[(piv, c)] = tmp;
            }
        }

        let diag = a[(k, k)];

        for i in (k + 1)..q {
            let aik = a[(i, k)];

            if aik == Complex::ZERO {
                continue;
            }

            let factor = checked_div_field(aik, diag)?;
            a[(i, k)] = Complex::ZERO;

            for j in (k + 1)..q {
                let updated = a[(i, j)] - factor * a[(k, j)];

                if !updated.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                a[(i, j)] = updated;
            }

            for c in 0..nrhs {
                let updated = rhs[(i, c)] - factor * rhs[(k, c)];

                if !updated.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                rhs[(i, c)] = updated;
            }
        }
    }

    // Back substitution.
    for k in (0..q).rev() {
        let diag = a[(k, k)];

        if diag.abs() == R::ZERO {
            return Err(SolveError::singular(k));
        }

        for c in 0..nrhs {
            let mut sum = rhs[(k, c)];

            for j in (k + 1)..q {
                sum -= a[(k, j)] * rhs[(j, c)];
            }

            let sol = checked_div_field(sum, diag)?;

            if !sol.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            rhs[(k, c)] = sol;
        }
    }

    Ok(())
}

/// Verify whether a Hermitian matrix `h` (`q × q`, assumed already Hermitian) is positive
/// semi-definite under the specified diagonal shift using exact complete-pivoting Cholesky.
pub(crate) fn is_hermitian_matrix_psd<T: KernelScalar>(
    mut h: Mat<T>,
    shift: PsdShift<T::Real>,
) -> bool {
    let q = h.nrows();

    if h.ncols() != q {
        return false;
    }

    if q == 0 {
        return match shift {
            PsdShift::Relative(tol) => tol.is_finite() && tol >= T::Real::ZERO,
            #[cfg(feature = "dense")]
            PsdShift::Absolute(tol) => tol.is_finite() && tol >= T::Real::ZERO,
        };
    }

    let frob = mat_frobenius_norm(h.view());

    if !frob.is_finite() {
        return false;
    }

    let delta = match shift {
        PsdShift::Relative(tol) => {
            if !tol.is_finite() || tol < T::Real::ZERO {
                return false;
            }

            if frob == T::Real::ZERO {
                return true;
            }

            tol * frob
        }
        #[cfg(feature = "dense")]
        PsdShift::Absolute(tol) => {
            if !tol.is_finite() || tol < T::Real::ZERO {
                return false;
            }

            tol
        }
    };

    if !delta.is_finite() {
        return false;
    }

    for i in 0..q {
        let shifted = h[(i, i)].real() + delta;

        if !shifted.is_finite() {
            return false;
        }

        h[(i, i)] = T::from_real(shifted);
    }

    // Complete-pivoting Hermitian Cholesky factorization.
    for k in 0..q {
        let mut piv = k;
        let mut max_diag = h[(k, k)].real();

        if !max_diag.is_finite() || max_diag < T::Real::ZERO {
            return false;
        }

        for i in (k + 1)..q {
            let d = h[(i, i)].real();

            if !d.is_finite() || d < T::Real::ZERO {
                return false;
            }

            if d > max_diag {
                max_diag = d;
                piv = i;
            }
        }

        if max_diag == T::Real::ZERO {
            // All remaining diagonals are zero; matrix is PSD iff all remaining off-diagonals
            // vanish as well.
            for i in k..q {
                for j in (i + 1)..q {
                    if h[(i, j)].abs() > T::Real::ZERO {
                        return false;
                    }
                }
            }

            return true;
        }

        if piv != k {
            // Symmetrically permute rows and columns `k <-> piv` in the active trailing block.
            for j in k..q {
                let tmp = h[(k, j)];
                h[(k, j)] = h[(piv, j)];
                h[(piv, j)] = tmp;
            }

            for i in k..q {
                let tmp = h[(i, k)];
                h[(i, k)] = h[(i, piv)];
                h[(i, piv)] = tmp;
            }
        }

        let pivot_t = T::from_real(max_diag);

        for i in (k + 1)..q {
            let hik = h[(i, k)];

            if hik == T::ZERO {
                continue;
            }

            let Ok(lik) = checked_div_field(hik, pivot_t) else {
                return false;
            };

            let diag_drop = lik.real() * hik.real() + lik.imag() * hik.imag();
            let new_diag = h[(i, i)].real() - diag_drop;

            if !new_diag.is_finite() {
                return false;
            }

            h[(i, i)] = T::from_real(new_diag);

            for j in (k + 1)..i {
                let hjk = h[(j, k)];

                if hjk == T::ZERO {
                    continue;
                }

                let updated = h[(i, j)] - lik * hjk.conj();

                if !updated.is_finite() {
                    return false;
                }

                h[(i, j)] = updated;
                h[(j, i)] = updated.conj();
            }
        }
    }

    true
}

/// Verify whether the Hermitian part `0.5 * (A + A^H)` of a square matrix `A` is positive
/// semi-definite up to a relative shift `tol * ‖0.5 * (A + A^H)‖_F`.
pub(crate) fn is_hermitian_part_psd<T: KernelScalar>(a: MatrixView<'_, T>, tol: T::Real) -> bool {
    let q = a.nrows();

    if a.ncols() != q || !tol.is_finite() || tol < T::Real::ZERO {
        return false;
    }

    let half = T::from_real(T::Real::from_f64(0.5));
    let Ok(sym) = Mat::try_from_fn(q, q, |r, c| {
        if r == c {
            T::from_real(a[(r, r)].real())
        } else {
            half * (a[(r, c)] + a[(c, r)].conj())
        }
    }) else {
        return false;
    };

    is_hermitian_matrix_psd(sym, PsdShift::Relative(tol))
}
