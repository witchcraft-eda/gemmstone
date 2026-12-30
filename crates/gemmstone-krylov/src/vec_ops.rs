//! `Executor`-parallel, deterministic (`DeterministicFold`), zero-allocation vector and basis
//! primitives shared across CPU Krylov solvers (`cg`, `arnoldi`, `gmres`, `lanczos`,
//! `krylov_schur`, `pipelined_cg`, `pipelined_gmres`, `ca_gmres`).
#![forbid(unsafe_code)]

use crate::{
    StoppingNorm, inner_product as dot_conj_safe, inner_product_scaled_with_norms, norm_inf, norm2,
    stopping_norm,
};
use core::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use gemmstone_core::{
    Arithmetic, DeterministicFold, Elementary, Executor, Float, KernelScalar, Magnitude, MemStack,
    One, Scaled, ScaledDot, SolveError, StackReq, VectorViewMut, Zero,
};

/// Minimum vector length before engaging multi-lane [`Executor`] parallelism on BLAS-1 ops.
pub(crate) const PAR_VEC_MIN: usize = 8192;

/// Canonical fixed leaf length for bit-identical tree reductions across any lane count.
pub(crate) const DET_LEAF_LEN: usize = 4096;

#[inline]
pub(crate) fn can_parallel_vec(n: usize, exec: Executor<'_>) -> bool {
    exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && n >= PAR_VEC_MIN
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0
}

#[inline]
pub(crate) fn can_det_tree_reduce(n: usize, exec: Executor<'_>) -> bool {
    n >= PAR_VEC_MIN
        && (exec.lanes() <= 1
            || (!exec.is_in_parallel_scope()
                && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0))
}

pub(crate) fn par_for_mut<T: Send, F>(
    dst: &mut [T],
    offset: usize,
    min_chunk: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
    cancelled: &AtomicBool,
    f: &F,
) where
    F: Fn(usize, &mut [T]) + Sync,
{
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    if exec.lanes() > 1 && dst.len() > min_chunk {
        let mid = dst.len() / 2;
        let (lo, hi) = dst.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| par_for_mut(lo, offset, min_chunk, e, s, cancelled, f),
            |e, s| par_for_mut(hi, offset + mid, min_chunk, e, s, cancelled, f),
        );
        return;
    }

    if exec.is_cancelled() {
        cancelled.store(true, AtomicOrdering::Relaxed);
        return;
    }

    f(offset, dst);
}

#[inline]
fn dot1_unrolled<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    let mut s0 = T::ZERO;
    let mut s1 = T::ZERO;
    let mut s2 = T::ZERO;
    let mut s3 = T::ZERO;

    let (ac, ar) = a.as_chunks::<4>();
    let (bc, br) = b.as_chunks::<4>();

    for (&[a0, a1, a2, a3], &[b0, b1, b2, b3]) in ac.iter().zip(bc.iter()) {
        s0 = Arithmetic::mul_add(a0.conj(), b0, s0);
        s1 = Arithmetic::mul_add(a1.conj(), b1, s1);
        s2 = Arithmetic::mul_add(a2.conj(), b2, s2);
        s3 = Arithmetic::mul_add(a3.conj(), b3, s3);
    }

    let mut sum = (s0 + s1) + (s2 + s3);

    for (&ai, &bi) in ar.iter().zip(br.iter()) {
        sum = Arithmetic::mul_add(ai.conj(), bi, sum);
    }

    sum
}

#[inline]
fn dot4_unrolled<T: KernelScalar>(w: &[T], v0: &[T], v1: &[T], v2: &[T], v3: &[T]) -> [T; 4] {
    let mut s0a = T::ZERO;
    let mut s0b = T::ZERO;
    let mut s1a = T::ZERO;
    let mut s1b = T::ZERO;
    let mut s2a = T::ZERO;
    let mut s2b = T::ZERO;
    let mut s3a = T::ZERO;
    let mut s3b = T::ZERO;

    let (wc, wr) = w.as_chunks::<2>();
    let (c0, r0) = v0.as_chunks::<2>();
    let (c1, r1) = v1.as_chunks::<2>();
    let (c2, r2) = v2.as_chunks::<2>();
    let (c3, r3) = v3.as_chunks::<2>();

    for ((((&[w0, w1], &[a0, b0]), &[a1, b1]), &[a2, b2]), &[a3, b3]) in
        wc.iter().zip(c0).zip(c1).zip(c2).zip(c3)
    {
        s0a = Arithmetic::mul_add(a0.conj(), w0, s0a);
        s0b = Arithmetic::mul_add(b0.conj(), w1, s0b);
        s1a = Arithmetic::mul_add(a1.conj(), w0, s1a);
        s1b = Arithmetic::mul_add(b1.conj(), w1, s1b);
        s2a = Arithmetic::mul_add(a2.conj(), w0, s2a);
        s2b = Arithmetic::mul_add(b2.conj(), w1, s2b);
        s3a = Arithmetic::mul_add(a3.conj(), w0, s3a);
        s3b = Arithmetic::mul_add(b3.conj(), w1, s3b);
    }

    let mut s0 = s0a + s0b;
    let mut s1 = s1a + s1b;
    let mut s2 = s2a + s2b;
    let mut s3 = s3a + s3b;

    if let (Some(&w0), Some(&a0), Some(&a1), Some(&a2), Some(&a3)) =
        (wr.first(), r0.first(), r1.first(), r2.first(), r3.first())
    {
        s0 = Arithmetic::mul_add(a0.conj(), w0, s0);
        s1 = Arithmetic::mul_add(a1.conj(), w0, s1);
        s2 = Arithmetic::mul_add(a2.conj(), w0, s2);
        s3 = Arithmetic::mul_add(a3.conj(), w0, s3);
    }

    [s0, s1, s2, s3]
}

#[inline]
fn axpy4_slice<T: KernelScalar>(dst: &mut [T], cols: [&[T]; 4], coeffs: [T; 4]) {
    let [v0, v1, v2, v3] = cols;
    let [c0, c1, c2, c3] = coeffs;

    for ((((d, &a0), &a1), &a2), &a3) in dst.iter_mut().zip(v0).zip(v1).zip(v2).zip(v3) {
        let mut acc = *d;
        acc = Arithmetic::mul_add(c0, a0, acc);
        acc = Arithmetic::mul_add(c1, a1, acc);
        acc = Arithmetic::mul_add(c2, a2, acc);
        acc = Arithmetic::mul_add(c3, a3, acc);
        *d = acc;
    }
}

/// Deterministic parallel Hermitian inner product `<a, b>`.
pub(crate) fn par_dot_conj<T: KernelScalar>(
    a: &[T],
    b: &[T],
    exec: Executor<'_>,
) -> Result<T, SolveError> {
    let n = a.len();

    if n != b.len() {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (b.len(), 1),
        });
    }

    if n == 0 {
        return Ok(T::ZERO);
    }

    let sum = if can_det_tree_reduce(n, exec) {
        DeterministicFold::new(DET_LEAF_LEN).reduce_ranges(
            exec,
            MemStack::new(&mut []),
            n,
            || T::ZERO,
            |range, _| dot1_unrolled(&a[range.clone()], &b[range]),
            |x, y| x + y,
        )
    } else {
        dot1_unrolled(a, b)
    };

    if sum.is_finite() {
        Ok(sum)
    } else {
        Ok(dot_conj_safe(a, b)?)
    }
}

pub(crate) type ScaledDotWithNorms<T> =
    (ScaledDot<T>, <T as Magnitude>::Real, <T as Magnitude>::Real);

/// Deterministic parallel `ScaledDot` with infinity norms `(dot, ||a||_∞, ||b||_∞)`.
///
/// Uses a single-pass deterministic tree reduction in working precision when both vectors are in
/// safe normal range, falling back to `inner_product_scaled_with_norms` on extreme scales.
pub(crate) fn par_dot_scaled_with_norms<T: KernelScalar>(
    a: &[T],
    b: &[T],
    exec: Executor<'_>,
) -> Result<ScaledDotWithNorms<T>, SolveError> {
    let n = a.len();

    if !can_det_tree_reduce(n, exec) {
        return Ok(inner_product_scaled_with_norms(a, b)?);
    }

    let (sum, a_inf, b_inf, nonfinite) = DeterministicFold::new(DET_LEAF_LEN).reduce_ranges(
        exec,
        MemStack::new(&mut []),
        n,
        || (T::ZERO, T::Real::ZERO, T::Real::ZERO, false),
        |range, _| {
            let mut s = T::ZERO;
            let mut ma = T::Real::ZERO;
            let mut mb = T::Real::ZERO;
            let mut nf = false;

            for (&ai, &bi) in a[range.clone()].iter().zip(&b[range]) {
                let aa = ai.abs();
                let ba = bi.abs();
                nf |= !aa.is_finite() || !ba.is_finite();

                if aa > ma {
                    ma = aa;
                }

                if ba > mb {
                    mb = ba;
                }

                s = Arithmetic::mul_add(ai.conj(), bi, s);
            }

            (s, ma, mb, nf)
        },
        |(s0, a0, b0, nf0), (s1, a1, b1, nf1)| {
            (
                s0 + s1,
                if a0 >= a1 { a0 } else { a1 },
                if b0 >= b1 { b0 } else { b1 },
                nf0 || nf1,
            )
        },
    );

    let lo = T::Real::MIN_POSITIVE.sqrt() * T::Real::from_f64(1e4);
    let hi = T::Real::MAX.sqrt() * T::Real::from_f64(1e-4);

    if !nonfinite
        && sum.is_finite()
        && (a_inf == T::Real::ZERO || (a_inf >= lo && a_inf <= hi))
        && (b_inf == T::Real::ZERO || (b_inf >= lo && b_inf <= hi))
    {
        let abs_sum = sum.abs();

        if abs_sum == T::Real::ZERO {
            return Ok((
                ScaledDot {
                    scale: Scaled::new(T::Real::ZERO),
                    mantissa: T::ZERO,
                },
                a_inf,
                b_inf,
            ));
        }

        if abs_sum >= lo && abs_sum <= hi {
            return Ok((
                ScaledDot {
                    scale: Scaled::new(T::Real::ONE),
                    mantissa: sum,
                },
                a_inf,
                b_inf,
            ));
        }
    }

    Ok(inner_product_scaled_with_norms(a, b)?)
}

/// Deterministic parallel Euclidean 2-norm `||v||_2`.
pub(crate) fn par_norm2<T: KernelScalar>(v: &[T], exec: Executor<'_>) -> T::Real {
    let n = v.len();

    if !can_det_tree_reduce(n, exec) {
        return norm2(v);
    }

    let (sq, any_nz, nf) = DeterministicFold::new(DET_LEAF_LEN).reduce_ranges(
        exec,
        MemStack::new(&mut []),
        n,
        || (T::Real::ZERO, false, false),
        |range, _| {
            let mut s0 = T::Real::ZERO;
            let mut s1 = T::Real::ZERO;
            let mut nz = false;
            let mut nonfin = false;
            let (chunks, rem) = v[range].as_chunks::<2>();

            for &[a, b] in chunks {
                nonfin |= !a.is_finite() || !b.is_finite();
                nz |= a != T::ZERO || b != T::ZERO;
                s0 += a.abs_sq();
                s1 += b.abs_sq();
            }

            let mut s = s0 + s1;

            for &x in rem {
                nonfin |= !x.is_finite();
                nz |= x != T::ZERO;
                s += x.abs_sq();
            }

            (s, nz, nonfin)
        },
        |(a0, nz0, nf0), (a1, nz1, nf1)| (a0 + a1, nz0 || nz1, nf0 || nf1),
    );

    if nf {
        return norm2(v);
    }

    if !any_nz && sq == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
    let max_sq = T::Real::MAX * T::Real::from_f64(1e-8);

    if sq.is_finite() && sq >= min_sq && sq <= max_sq {
        sq.sqrt()
    } else {
        norm2(v)
    }
}

/// Deterministic parallel infinity norm `||v||_∞`.
pub(crate) fn par_norm_inf<T: KernelScalar>(v: &[T], exec: Executor<'_>) -> T::Real {
    let n = v.len();

    if !can_det_tree_reduce(n, exec) {
        return norm_inf(v);
    }

    let (max_val, saw_nan) = DeterministicFold::new(DET_LEAF_LEN).reduce_ranges(
        exec,
        MemStack::new(&mut []),
        n,
        || (T::Real::ZERO, false),
        |range, _| {
            let mut m = T::Real::ZERO;
            let mut nan = false;

            for &x in &v[range] {
                let a = x.abs();

                if a.is_nan() {
                    nan = true;
                } else if a > m {
                    m = a;
                }
            }

            (m, nan)
        },
        |(m0, n0), (m1, n1)| (if m0 >= m1 { m0 } else { m1 }, n0 || n1),
    );

    if saw_nan {
        T::Real::from_f64(f64::NAN)
    } else {
        max_val
    }
}

/// Deterministic parallel stopping norm (`L2` or `LInf`).
#[inline]
pub(crate) fn par_stopping_norm<T: KernelScalar>(
    v: &[T],
    norm: StoppingNorm,
    exec: Executor<'_>,
) -> T::Real {
    match norm {
        StoppingNorm::L2 => par_norm2(v, exec),
        StoppingNorm::LInf => par_norm_inf(v, exec),
    }
}

/// Parallel `dst[i] = src[i] / denom`.
pub(crate) fn par_scale_div_real<T: KernelScalar>(
    src: &[T],
    denom: T::Real,
    dst: &mut [T],
    exec: Executor<'_>,
) {
    let n = src.len();
    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let inv = denom.recip();
    let use_mul = inv.is_finite() && denom >= min_norm && inv >= min_norm;
    let denom_t = T::from_real(denom);

    if can_parallel_vec(n, exec) {
        let min_chunk = (n / (exec.lanes() * 2)).max(2048);
        let cancelled = AtomicBool::new(false);
        par_for_mut(
            dst,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let s = &src[off..off + chunk.len()];

                if use_mul {
                    for (out, &val) in chunk.iter_mut().zip(s) {
                        *out = val.scale(inv);
                    }
                } else {
                    for (out, &val) in chunk.iter_mut().zip(s) {
                        *out = KernelScalar::div_fast(val, denom_t);
                    }
                }
            },
        );
        return;
    }

    if use_mul {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = val.scale(inv);
        }
    } else {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = KernelScalar::div_fast(val, denom_t);
        }
    }
}

/// Parallel `p[i] = z[i] + beta * p[i]`.
pub(crate) fn par_cg_p_update<T: KernelScalar>(beta: T, z: &[T], p: &mut [T], exec: Executor<'_>) {
    let n = p.len();

    if can_parallel_vec(n, exec) {
        let min_chunk = (n / (exec.lanes() * 2)).max(2048);
        let cancelled = AtomicBool::new(false);
        par_for_mut(
            p,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let zs = &z[off..off + chunk.len()];

                for (pi, &zi) in chunk.iter_mut().zip(zs) {
                    *pi = Arithmetic::mul_add(beta, *pi, zi);
                }
            },
        );
        return;
    }

    for (pi, &zi) in p.iter_mut().zip(z.iter()) {
        *pi = Arithmetic::mul_add(beta, *pi, zi);
    }
}

#[allow(clippy::too_many_arguments)]
fn join_cg_xr<T: KernelScalar>(
    alpha: T,
    neg_alpha: T,
    p: &[T],
    ap: &[T],
    xs: &mut [T],
    rs: &mut [T],
    off: usize,
    min_chunk: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
    cancelled: &AtomicBool,
    x_nf: &AtomicBool,
) {
    if cancelled.load(AtomicOrdering::Relaxed) {
        return;
    }

    if exec.lanes() > 1 && xs.len() > min_chunk {
        let mid = xs.len() / 2;
        let (x_lo, x_hi) = xs.split_at_mut(mid);
        let (r_lo, r_hi) = rs.split_at_mut(mid);
        exec.join(
            stack,
            |e, s| {
                join_cg_xr(
                    alpha, neg_alpha, p, ap, x_lo, r_lo, off, min_chunk, e, s, cancelled, x_nf,
                );
            },
            |e, s| {
                join_cg_xr(
                    alpha,
                    neg_alpha,
                    p,
                    ap,
                    x_hi,
                    r_hi,
                    off + mid,
                    min_chunk,
                    e,
                    s,
                    cancelled,
                    x_nf,
                );
            },
        );
        return;
    }

    let len = xs.len();
    let ps = &p[off..off + len];
    let aps = &ap[off..off + len];
    let mut local_nf = false;

    for (((xi, &pi), ri), &api) in xs.iter_mut().zip(ps).zip(rs.iter_mut()).zip(aps) {
        let xv = Arithmetic::mul_add(alpha, pi, *xi);
        let rv = Arithmetic::mul_add(neg_alpha, api, *ri);
        *xi = xv;
        *ri = rv;
        local_nf |= !xv.is_finite();
    }

    if local_nf {
        x_nf.store(true, AtomicOrdering::Relaxed);
    }
}

/// Parallel fused CG update `x += alpha * p`, `r -= alpha * ap` with deterministic norm reduction
/// and finiteness tracking. Returns `(res_norm, x_nonfinite)`.
pub(crate) fn par_cg_fused_update<T: KernelScalar>(
    alpha: T,
    p: &[T],
    ap: &[T],
    mut x: VectorViewMut<'_, T>,
    r: &mut [T],
    norm: StoppingNorm,
    exec: Executor<'_>,
) -> (T::Real, bool) {
    let n = r.len();
    let neg_alpha = -alpha;

    if can_parallel_vec(n, exec)
        && let Some(xs) = x.as_mut_slice()
    {
        let min_chunk = (n / (exec.lanes() * 2)).max(2048);
        let cancelled = AtomicBool::new(false);
        let x_nf = AtomicBool::new(false);

        join_cg_xr(
            alpha,
            neg_alpha,
            p,
            ap,
            xs,
            r,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &x_nf,
        );

        let x_nonfinite = x_nf.load(AtomicOrdering::Relaxed);

        if x_nonfinite {
            return (T::Real::from_f64(f64::NAN), true);
        }

        let res_norm = par_stopping_norm(r, norm, exec);
        return (res_norm, false);
    }

    let min_sq = T::Real::MIN_POSITIVE * T::Real::from_f64(1e8);
    let max_sq = T::Real::MAX * T::Real::from_f64(1e-8);
    let mut x_nonfinite = false;
    let mut r_nonfinite = false;
    let mut r_any_nonzero = false;
    let mut r_metric = T::Real::ZERO;

    match norm {
        StoppingNorm::L2 => {
            if let Some(xs) = x.as_mut_slice() {
                for (((xi, &pi), ri), &api) in
                    xs.iter_mut().zip(p.iter()).zip(r.iter_mut()).zip(ap.iter())
                {
                    let xv = Arithmetic::mul_add(alpha, pi, *xi);
                    let rv = Arithmetic::mul_add(neg_alpha, api, *ri);
                    *xi = xv;
                    *ri = rv;
                    x_nonfinite |= !xv.is_finite();
                    r_nonfinite |= !rv.is_finite();

                    if rv != T::ZERO {
                        r_any_nonzero = true;
                        r_metric += rv.abs_sq();
                    }
                }
            } else {
                for i in 0..n {
                    let xv = Arithmetic::mul_add(alpha, p[i], x[i]);
                    let rv = Arithmetic::mul_add(neg_alpha, ap[i], r[i]);
                    x[i] = xv;
                    r[i] = rv;
                    x_nonfinite |= !xv.is_finite();
                    r_nonfinite |= !rv.is_finite();

                    if rv != T::ZERO {
                        r_any_nonzero = true;
                        r_metric += rv.abs_sq();
                    }
                }
            }
        }
        StoppingNorm::LInf => {
            if let Some(xs) = x.as_mut_slice() {
                for (((xi, &pi), ri), &api) in
                    xs.iter_mut().zip(p.iter()).zip(r.iter_mut()).zip(ap.iter())
                {
                    let xv = Arithmetic::mul_add(alpha, pi, *xi);
                    let rv = Arithmetic::mul_add(neg_alpha, api, *ri);
                    *xi = xv;
                    *ri = rv;
                    x_nonfinite |= !xv.is_finite();
                    r_nonfinite |= !rv.is_finite();

                    if rv != T::ZERO {
                        r_any_nonzero = true;
                        let m = if T::IS_REAL {
                            rv.real().abs()
                        } else {
                            rv.abs_sq()
                        };

                        if m > r_metric || !m.is_finite() {
                            r_metric = m;
                        }
                    }
                }
            } else {
                for i in 0..n {
                    let xv = Arithmetic::mul_add(alpha, p[i], x[i]);
                    let rv = Arithmetic::mul_add(neg_alpha, ap[i], r[i]);
                    x[i] = xv;
                    r[i] = rv;
                    x_nonfinite |= !xv.is_finite();
                    r_nonfinite |= !rv.is_finite();

                    if rv != T::ZERO {
                        r_any_nonzero = true;
                        let m = if T::IS_REAL {
                            rv.real().abs()
                        } else {
                            rv.abs_sq()
                        };

                        if m > r_metric || !m.is_finite() {
                            r_metric = m;
                        }
                    }
                }
            }
        }
    }

    if x_nonfinite {
        return (T::Real::from_f64(f64::NAN), true);
    }

    if can_det_tree_reduce(n, exec) {
        return (par_stopping_norm(r, norm, exec), false);
    }

    let res_norm = if r_nonfinite {
        stopping_norm(r, norm)
    } else if !r_any_nonzero {
        T::Real::ZERO
    } else {
        match norm {
            StoppingNorm::L2 => {
                if r_metric.is_finite() && r_metric >= min_sq && r_metric <= max_sq {
                    r_metric.sqrt()
                } else {
                    stopping_norm(r, norm)
                }
            }
            StoppingNorm::LInf => {
                if T::IS_REAL {
                    r_metric
                } else if r_metric.is_finite() && r_metric >= min_sq {
                    r_metric.sqrt()
                } else {
                    stopping_norm(r, norm)
                }
            }
        }
    };

    (res_norm, false)
}

/// Deterministic parallel 4-column tiled basis projections `out[0..ncols] = V[:, 0..ncols]ᴴ * w`.
pub(crate) fn par_basis_dot_conj<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    w: &[T],
    out: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if ncols == 0 {
        return Ok(());
    }

    if n == 0 {
        out[..ncols].fill(T::ZERO);
        return Ok(());
    }

    let parallel = can_det_tree_reduce(n, exec);
    let mut c = 0usize;

    while c + 4 <= ncols {
        let v0 = &basis[c * n..(c + 1) * n];
        let v1 = &basis[(c + 1) * n..(c + 2) * n];
        let v2 = &basis[(c + 2) * n..(c + 3) * n];
        let v3 = &basis[(c + 3) * n..(c + 4) * n];

        let projs = if parallel {
            DeterministicFold::new(DET_LEAF_LEN).reduce_ranges(
                exec,
                MemStack::new(&mut []),
                n,
                || [T::ZERO; 4],
                |range, _| {
                    dot4_unrolled(
                        &w[range.clone()],
                        &v0[range.clone()],
                        &v1[range.clone()],
                        &v2[range.clone()],
                        &v3[range],
                    )
                },
                |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]],
            )
        } else {
            dot4_unrolled(w, v0, v1, v2, v3)
        };

        for k in 0..4 {
            if !projs[k].is_finite() {
                return Err(SolveError::NonFinite);
            }

            out[c + k] = projs[k];
        }

        c += 4;
    }

    while c < ncols {
        let vc = &basis[c * n..(c + 1) * n];
        let hij = par_dot_conj(vc, w, exec)?;

        if !hij.is_finite() {
            return Err(SolveError::NonFinite);
        }

        out[c] = hij;
        c += 1;
    }

    Ok(())
}

/// Parallel 4-column tiled linear combination `dst += sign * basis[:, 0..ncols] * coeffs[0..ncols]`.
pub(crate) fn par_basis_axpy<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T],
    negate: bool,
    dst: &mut [T],
    exec: Executor<'_>,
) {
    if n == 0 || ncols == 0 {
        return;
    }

    if can_parallel_vec(n, exec) {
        let min_chunk = (n / (exec.lanes() * 2)).max(2048);
        let cancelled = AtomicBool::new(false);
        par_for_mut(
            dst,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let len = chunk.len();
                let mut c = 0usize;

                while c + 4 <= ncols {
                    let cs = if negate {
                        [-coeffs[c], -coeffs[c + 1], -coeffs[c + 2], -coeffs[c + 3]]
                    } else {
                        [coeffs[c], coeffs[c + 1], coeffs[c + 2], coeffs[c + 3]]
                    };

                    if cs[0] != T::ZERO || cs[1] != T::ZERO || cs[2] != T::ZERO || cs[3] != T::ZERO
                    {
                        let v0 = &basis[c * n + off..c * n + off + len];
                        let v1 = &basis[(c + 1) * n + off..(c + 1) * n + off + len];
                        let v2 = &basis[(c + 2) * n + off..(c + 2) * n + off + len];
                        let v3 = &basis[(c + 3) * n + off..(c + 3) * n + off + len];
                        axpy4_slice(chunk, [v0, v1, v2, v3], cs);
                    }

                    c += 4;
                }

                while c < ncols {
                    let ci = if negate { -coeffs[c] } else { coeffs[c] };

                    if ci != T::ZERO {
                        let vc = &basis[c * n + off..c * n + off + len];

                        for (d, &a) in chunk.iter_mut().zip(vc) {
                            *d = Arithmetic::mul_add(ci, a, *d);
                        }
                    }

                    c += 1;
                }
            },
        );
        return;
    }

    let mut c = 0usize;

    while c + 4 <= ncols {
        let cs = if negate {
            [-coeffs[c], -coeffs[c + 1], -coeffs[c + 2], -coeffs[c + 3]]
        } else {
            [coeffs[c], coeffs[c + 1], coeffs[c + 2], coeffs[c + 3]]
        };

        if cs[0] != T::ZERO || cs[1] != T::ZERO || cs[2] != T::ZERO || cs[3] != T::ZERO {
            let v0 = &basis[c * n..(c + 1) * n];
            let v1 = &basis[(c + 1) * n..(c + 2) * n];
            let v2 = &basis[(c + 2) * n..(c + 3) * n];
            let v3 = &basis[(c + 3) * n..(c + 4) * n];
            axpy4_slice(dst, [v0, v1, v2, v3], cs);
        }

        c += 4;
    }

    while c < ncols {
        let ci = if negate { -coeffs[c] } else { coeffs[c] };

        if ci != T::ZERO {
            let vc = &basis[c * n..(c + 1) * n];

            for (d, &a) in dst.iter_mut().zip(vc) {
                *d = Arithmetic::mul_add(ci, a, *d);
            }
        }

        c += 1;
    }
}

/// Parallel 4-column tiled linear combination with real coefficients
/// `dst += basis[:, 0..ncols] * coeffs[0..ncols]`.
pub(crate) fn par_basis_axpy_real<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T::Real],
    dst: &mut [T],
    exec: Executor<'_>,
) {
    if n == 0 || ncols == 0 {
        return;
    }

    if can_parallel_vec(n, exec) {
        let min_chunk = (n / (exec.lanes() * 2)).max(2048);
        let cancelled = AtomicBool::new(false);
        par_for_mut(
            dst,
            0,
            min_chunk,
            exec,
            MemStack::new(&mut []),
            &cancelled,
            &|off, chunk| {
                let len = chunk.len();
                let mut c = 0usize;

                while c + 4 <= ncols {
                    let cs = [
                        T::from_real(coeffs[c]),
                        T::from_real(coeffs[c + 1]),
                        T::from_real(coeffs[c + 2]),
                        T::from_real(coeffs[c + 3]),
                    ];

                    if cs[0] != T::ZERO || cs[1] != T::ZERO || cs[2] != T::ZERO || cs[3] != T::ZERO
                    {
                        let v0 = &basis[c * n + off..c * n + off + len];
                        let v1 = &basis[(c + 1) * n + off..(c + 1) * n + off + len];
                        let v2 = &basis[(c + 2) * n + off..(c + 2) * n + off + len];
                        let v3 = &basis[(c + 3) * n + off..(c + 3) * n + off + len];
                        axpy4_slice(chunk, [v0, v1, v2, v3], cs);
                    }

                    c += 4;
                }

                while c < ncols {
                    let ci = T::from_real(coeffs[c]);

                    if ci != T::ZERO {
                        let vc = &basis[c * n + off..c * n + off + len];

                        for (d, &a) in chunk.iter_mut().zip(vc) {
                            *d = Arithmetic::mul_add(ci, a, *d);
                        }
                    }

                    c += 1;
                }
            },
        );
        return;
    }

    let mut c = 0usize;

    while c + 4 <= ncols {
        let cs = [
            T::from_real(coeffs[c]),
            T::from_real(coeffs[c + 1]),
            T::from_real(coeffs[c + 2]),
            T::from_real(coeffs[c + 3]),
        ];

        if cs[0] != T::ZERO || cs[1] != T::ZERO || cs[2] != T::ZERO || cs[3] != T::ZERO {
            let v0 = &basis[c * n..(c + 1) * n];
            let v1 = &basis[(c + 1) * n..(c + 2) * n];
            let v2 = &basis[(c + 2) * n..(c + 3) * n];
            let v3 = &basis[(c + 3) * n..(c + 4) * n];
            axpy4_slice(dst, [v0, v1, v2, v3], cs);
        }

        c += 4;
    }

    while c < ncols {
        let ci = T::from_real(coeffs[c]);

        if ci != T::ZERO {
            let vc = &basis[c * n..(c + 1) * n];

            for (d, &a) in dst.iter_mut().zip(vc) {
                *d = Arithmetic::mul_add(ci, a, *d);
            }
        }

        c += 1;
    }
}
