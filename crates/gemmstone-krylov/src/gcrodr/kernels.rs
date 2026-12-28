use super::GcroDrOptions;
use crate::inner_product as dot_conj;
use gemmstone_core::{
    Accum, Arithmetic, Complex, Elementary, Executor, Float, Givens, KernelReal, KernelScalar,
    LANE_ALIGN, LinOp, MemStack, Preconditioner, SolveError, StackReq, VectorView, VectorViewMut,
    Zero,
};

/// L1-friendly row strip length for blocked 4-way basis orthogonalization and linear combinations.
const BASIS_TILE: usize = 1024;

#[inline]
pub(super) fn n_of<T>(slice: &[T]) -> usize {
    slice.len()
}

#[inline]
pub(super) fn max_recycled_dim<T: KernelScalar>(m: usize, k_target: usize) -> usize {
    if T::IS_REAL && k_target > 0 && k_target + 1 < m {
        k_target + 1
    } else {
        k_target
    }
}

fn harmonic_ritz_scratch_req<T: KernelScalar>(n: usize, m: usize, k_max: usize) -> StackReq {
    if k_max == 0 || m == 0 {
        return StackReq::EMPTY;
    }

    let p_max = m;
    let rows_max = m + 1;
    let k_slot = k_max.max(1);

    let base = StackReq::new::<T::Real>(k_slot)
        .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN));

    let qr_sub = StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN))
        .and(StackReq::new::<T::Real>(p_max));

    let schur_reorder = StackReq::new::<(usize, usize)>(p_max)
        .and(StackReq::new::<Complex<T::Real>>(p_max))
        .and(StackReq::new::<usize>(p_max))
        .and(StackReq::new::<bool>(p_max))
        .and(StackReq::new::<(usize, usize, bool)>(p_max));

    let schur_sub = StackReq::new_aligned::<T>(rows_max * p_max, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * p_max, LANE_ALIGN))
        .and(StackReq::new::<T>(p_max).or(schur_reorder));

    let recon_sub = StackReq::new_aligned::<T>(p_max * k_slot, LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(rows_max * k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(rows_max * k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max * k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(rows_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(p_max, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN));

    base.and(qr_sub.or(schur_sub).or(recon_sub))
}

pub(super) fn full_solve_scratch_req<T: KernelScalar>(
    n: usize,
    subspace_dim: usize,
    recycle_dim: usize,
    op_precond_req: StackReq,
    include_refresh: bool,
) -> StackReq {
    let m = subspace_dim.min(n);

    if n == 0 || m == 0 {
        return StackReq::EMPTY;
    }

    let k_target = recycle_dim.min(m.saturating_sub(1));
    let k_max = max_recycled_dim::<T>(m, k_target);
    let k_slot = k_max.max(1);

    let vec_n = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let top = vec_n
        .and(vec_n)
        .and(vec_n)
        .and(vec_n)
        .and(StackReq::new_aligned::<T>((m + 1) * n, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>((m + 1) * m, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>((m + 1) * m, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot * m, LANE_ALIGN))
        .and(StackReq::new::<Givens<T>>(m))
        .and(StackReq::new_aligned::<T>(m + 1, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(m, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(m + 1, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
        .and(StackReq::new_aligned::<T>(m + 1, LANE_ALIGN));

    let hr_req = harmonic_ritz_scratch_req::<T>(n, m, k_max);
    let sub = if include_refresh && k_max > 0 {
        let refresh_req = StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(k_slot * n, LANE_ALIGN))
            .and(vec_n)
            .and(StackReq::new_aligned::<T>(k_slot, LANE_ALIGN))
            .and(op_precond_req);

        op_precond_req.or(hr_req).or(refresh_req)
    } else {
        op_precond_req.or(hr_req)
    };

    top.and(sub)
}

#[inline]
fn is_safe_dot_scale<R: KernelReal>(norm: R) -> bool {
    let lo = R::MIN_POSITIVE * R::from_f64(1e6);
    let hi = R::MAX.sqrt() * R::from_f64(1e-4);

    norm.is_finite() && norm >= lo && norm <= hi
}

/// Compute `out[c] = <basis_c, v>` (conjugate-linear in `basis_c`, linear in `v`) for `c in 0..ncols`
/// over a contiguous column-major basis slab using L1-tiled 4-column unrolled inner products so `v`
/// is loaded from memory once per tile rather than `ncols` times.
pub(super) fn basis_dot_conj_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    v: &[T],
    v_norm: T::Real,
    out: &mut [T],
) -> Result<(), SolveError> {
    if ncols == 0 {
        return Ok(());
    }

    if n == 0 || v_norm == T::Real::ZERO {
        out[..ncols].fill(T::ZERO);

        return Ok(());
    }

    if !is_safe_dot_scale(v_norm) {
        for (c, slot) in out.iter_mut().enumerate().take(ncols) {
            *slot = dot_conj(&basis[c * n..(c + 1) * n], v)?;
        }

        return Ok(());
    }

    out[..ncols].fill(T::ZERO);

    for r0 in (0..n).step_by(BASIS_TILE) {
        let r_end = (r0 + BASIS_TILE).min(n);
        let len = r_end - r0;
        let v_tile = &v[r0..r_end];
        let mut c = 0usize;

        while c + 4 <= ncols {
            let b0 = &basis[c * n + r0..][..len];
            let b1 = &basis[(c + 1) * n + r0..][..len];
            let b2 = &basis[(c + 2) * n + r0..][..len];
            let b3 = &basis[(c + 3) * n + r0..][..len];

            let mut s0 = T::ZERO;
            let mut s1 = T::ZERO;
            let mut s2 = T::ZERO;
            let mut s3 = T::ZERO;

            for ((((&a0, &a1), &a2), &a3), &vr) in b0.iter().zip(b1).zip(b2).zip(b3).zip(v_tile) {
                s0 = Arithmetic::mul_add(a0.conj(), vr, s0);
                s1 = Arithmetic::mul_add(a1.conj(), vr, s1);
                s2 = Arithmetic::mul_add(a2.conj(), vr, s2);
                s3 = Arithmetic::mul_add(a3.conj(), vr, s3);
            }

            out[c] += s0;
            out[c + 1] += s1;
            out[c + 2] += s2;
            out[c + 3] += s3;
            c += 4;
        }

        while c < ncols {
            let bc = &basis[c * n + r0..][..len];
            let mut s = T::ZERO;

            for (&a, &vr) in bc.iter().zip(v_tile) {
                s = Arithmetic::mul_add(a.conj(), vr, s);
            }

            out[c] += s;
            c += 1;
        }
    }

    Ok(())
}

/// Update `dst += basis[:, 0..ncols] * coeffs[0..ncols]` using L1-tiled 4-column unrolled loops
/// over a contiguous column-major basis slab.
pub(super) fn basis_axpy_add_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T],
    dst: &mut [T],
) {
    if n == 0 || ncols == 0 {
        return;
    }

    for r0 in (0..n).step_by(BASIS_TILE) {
        let r_end = (r0 + BASIS_TILE).min(n);
        let len = r_end - r0;
        let d_tile = &mut dst[r0..r_end];
        let mut c = 0usize;

        while c + 4 <= ncols {
            let a0 = coeffs[c];
            let a1 = coeffs[c + 1];
            let a2 = coeffs[c + 2];
            let a3 = coeffs[c + 3];

            if a0 != T::ZERO || a1 != T::ZERO || a2 != T::ZERO || a3 != T::ZERO {
                let b0 = &basis[c * n + r0..][..len];
                let b1 = &basis[(c + 1) * n + r0..][..len];
                let b2 = &basis[(c + 2) * n + r0..][..len];
                let b3 = &basis[(c + 3) * n + r0..][..len];

                for ((((d, &q0), &q1), &q2), &q3) in
                    d_tile.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                {
                    let mut val = *d;
                    val = Arithmetic::mul_add(a0, q0, val);
                    val = Arithmetic::mul_add(a1, q1, val);
                    val = Arithmetic::mul_add(a2, q2, val);
                    val = Arithmetic::mul_add(a3, q3, val);
                    *d = val;
                }
            }

            c += 4;
        }

        while c < ncols {
            let a = coeffs[c];

            if a != T::ZERO {
                let bc = &basis[c * n + r0..][..len];

                for (d, &q) in d_tile.iter_mut().zip(bc) {
                    *d = Arithmetic::mul_add(a, q, *d);
                }
            }

            c += 1;
        }
    }
}

/// Update `dst -= basis[:, 0..ncols] * coeffs[0..ncols]` using L1-tiled 4-column unrolled loops
/// over a contiguous column-major basis slab.
pub(super) fn basis_axpy_sub_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T],
    dst: &mut [T],
) {
    if n == 0 || ncols == 0 {
        return;
    }

    for r0 in (0..n).step_by(BASIS_TILE) {
        let r_end = (r0 + BASIS_TILE).min(n);
        let len = r_end - r0;
        let d_tile = &mut dst[r0..r_end];
        let mut c = 0usize;

        while c + 4 <= ncols {
            let a0 = -coeffs[c];
            let a1 = -coeffs[c + 1];
            let a2 = -coeffs[c + 2];
            let a3 = -coeffs[c + 3];

            if a0 != T::ZERO || a1 != T::ZERO || a2 != T::ZERO || a3 != T::ZERO {
                let b0 = &basis[c * n + r0..][..len];
                let b1 = &basis[(c + 1) * n + r0..][..len];
                let b2 = &basis[(c + 2) * n + r0..][..len];
                let b3 = &basis[(c + 3) * n + r0..][..len];

                for ((((d, &q0), &q1), &q2), &q3) in
                    d_tile.iter_mut().zip(b0).zip(b1).zip(b2).zip(b3)
                {
                    let mut val = *d;
                    val = Arithmetic::mul_add(a0, q0, val);
                    val = Arithmetic::mul_add(a1, q1, val);
                    val = Arithmetic::mul_add(a2, q2, val);
                    val = Arithmetic::mul_add(a3, q3, val);
                    *d = val;
                }
            }

            c += 4;
        }

        while c < ncols {
            let a = -coeffs[c];

            if a != T::ZERO {
                let bc = &basis[c * n + r0..][..len];

                for (d, &q) in d_tile.iter_mut().zip(bc) {
                    *d = Arithmetic::mul_add(a, q, *d);
                }
            }

            c += 1;
        }
    }
}

pub(super) fn validate_system<
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
>(
    op: &A,
    precond: &P,
    rhs_len: usize,
    x_len: usize,
) -> Result<usize, SolveError> {
    if op.ncols() != op.nrows() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();
    if precond.dim() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (precond.dim(), 1),
        });
    }

    if rhs_len != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (rhs_len, 1),
        });
    }

    if x_len != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (x_len, 1),
        });
    }

    Ok(n)
}

pub(super) fn compute_tolerance<R: KernelReal>(
    options: GcroDrOptions<R>,
    b_norm: R,
) -> Result<R, SolveError> {
    let rel = options.rtol * b_norm;
    if !rel.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let tol = options.atol.max(rel);
    if !tol.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok(tol)
}

pub(super) fn compute_true_residual<T: KernelScalar, A: LinOp<T> + ?Sized>(
    op: &A,
    rhs: VectorView<'_, T>,
    x: VectorView<'_, T>,
    r: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    for (slot, &bi) in r.iter_mut().zip(rhs.iter()) {
        *slot = bi;
    }

    op.apply(
        x,
        VectorViewMut::from_slice(r),
        Accum::Add,
        -T::ONE,
        exec,
        stack,
    )
}

#[inline]
pub(super) fn axpy_neg<T: KernelScalar>(dst: &mut [T], alpha: T, src: &[T]) {
    if alpha == T::ZERO {
        return;
    }

    let neg = -alpha;

    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = Arithmetic::mul_add(neg, s, *d);
    }
}

#[inline]
pub(super) fn scale_div_slice<T: KernelScalar>(src: &[T], denom: T::Real, dst: &mut [T]) {
    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let inv = denom.recip();

    if inv.is_finite() && denom >= min_norm && inv >= min_norm {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = val.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = KernelScalar::div_fast(val, denom_t);
        }
    }
}

#[inline]
pub(super) fn scale_div_in_place<T: KernelScalar>(v: &mut [T], denom: T::Real) {
    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let inv = denom.recip();

    if inv.is_finite() && denom >= min_norm && inv >= min_norm {
        for slot in v.iter_mut() {
            *slot = slot.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for slot in v.iter_mut() {
            *slot = KernelScalar::div_fast(*slot, denom_t);
        }
    }
}

pub(super) fn solve_upper_triangular<T: KernelScalar>(
    r_mat: &[T],
    col_stride: usize,
    rhs: &[T],
    k: usize,
    y: &mut [T],
) -> Result<(), SolveError> {
    for i in (0..k).rev() {
        let mut sum = rhs[i];

        for col in (i + 1)..k {
            sum = Arithmetic::mul_add(-r_mat[col * col_stride + i], y[col], sum);
        }

        let diag = r_mat[i * col_stride + i];
        if !diag.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if diag == T::ZERO {
            return Err(SolveError::singular(i));
        }

        let yi = KernelScalar::div_fast(sum, diag);
        if !yi.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        y[i] = yi;
    }

    Ok(())
}
