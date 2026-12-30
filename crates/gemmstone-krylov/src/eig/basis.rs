use super::EigenWhich;
use crate::vec_ops::{
    can_parallel_vec, par_basis_axpy, par_basis_axpy_real, par_basis_dot_conj, par_scale_div_real,
};
use crate::{inner_product as dot_conj, norm2 as vec_norm2};
use alloc::vec;
use gemmstone_core::{
    Arithmetic, Complex, Executor, Float, KernelReal, KernelScalar, Magnitude, One, SolveError,
    VectorView, Zero,
};

/// L1-friendly row strip length for blocked 4-way basis orthogonalization and linear combinations.
const BASIS_TILE: usize = 1024;

#[inline]
fn is_safe_dot_pair<R: KernelReal>(norm_a: R, norm_b: R) -> bool {
    let lo = R::MIN_POSITIVE.sqrt() * R::from_f64(1e4);
    let hi = R::MAX.sqrt() * R::from_f64(1e-4);

    norm_a.is_finite()
        && norm_b.is_finite()
        && norm_a >= lo
        && norm_a <= hi
        && norm_b >= lo
        && norm_b <= hi
}

/// Compute `out[c] = <basis_c, v>` (conjugate-linear in `basis_c`, linear in `v`) for `c in 0..ncols`
/// over a contiguous column-major basis slab using L1-tiled 4-column unrolled inner products so `v`
/// is loaded from memory once per tile rather than `ncols` times.
pub(super) fn basis_dot_conj_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    v: &[T],
    basis_norm_range: (T::Real, T::Real),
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

    if !is_safe_dot_pair(basis_norm_range.0, v_norm)
        || !is_safe_dot_pair(basis_norm_range.1, v_norm)
    {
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

/// Update `dst += basis[:, 0..ncols] * coeffs[0..ncols]` with real coefficients using L1-tiled
/// 4-column unrolled loops over a contiguous column-major basis slab.
pub(super) fn basis_axpy_add_real_tiled<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T::Real],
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
            let a0 = T::from_real(coeffs[c]);
            let a1 = T::from_real(coeffs[c + 1]);
            let a2 = T::from_real(coeffs[c + 2]);
            let a3 = T::from_real(coeffs[c + 3]);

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
            let a = T::from_real(coeffs[c]);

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

/// Deterministic SplitMix64 generator for reproducible starting and invariant-subspace vectors.
pub(crate) struct DetRng {
    state: u64,
}

impl DetRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    pub(crate) fn fill_scalar<T: KernelScalar>(&mut self, dst: &mut [T]) {
        for slot in dst.iter_mut() {
            let re = T::Real::from_f64(self.next_unit_f64());
            if T::IS_REAL {
                *slot = T::from_real(re);
            } else {
                let im = T::Real::from_f64(self.next_unit_f64());
                *slot = T::from_real_imag(re, im);
            }
        }
    }
}

/// Draw a deterministic unit vector orthogonal to `v_basis[0..cols * n]` via blocked two-pass
/// DGKS reorthogonalization. Returns `Ok(false)` if no nonzero orthogonal component exists.
pub(super) fn generate_orthogonal_unit<T: KernelScalar>(
    v_basis: &[T],
    n: usize,
    cols: usize,
    dst: &mut [T],
    rng: &mut DetRng,
) -> Result<bool, SolveError> {
    let eps = T::Real::EPSILON;
    let mut proj = vec![T::ZERO; cols];

    for _attempt in 0..4 {
        rng.fill_scalar(dst);
        let init_norm = vec_norm2(dst);
        if init_norm == T::Real::ZERO {
            continue;
        }

        let mut cur_norm = init_norm;

        for _pass in 0..2 {
            basis_dot_conj_tiled(
                v_basis,
                n,
                cols,
                dst,
                (T::Real::ONE, T::Real::ONE),
                cur_norm,
                &mut proj,
            )?;

            if proj.iter().any(|val| !val.is_finite()) {
                return Err(SolveError::NonFinite);
            }

            basis_axpy_sub_tiled(v_basis, n, cols, &proj, dst);
            cur_norm = vec_norm2(dst);
            if cur_norm == T::Real::ZERO {
                break;
            }
        }

        let rem = cur_norm;
        if rem > eps * init_norm * T::Real::from_f64(16.0) {
            let inv = KernelScalar::div_fast(T::Real::ONE, rem);
            for slot in dst.iter_mut() {
                *slot = slot.scale(inv);
            }
            return Ok(true);
        }
    }

    Ok(false)
}

pub(super) fn initialize_start_vector<T: KernelScalar>(
    v0: Option<VectorView<'_, T>>,
    n: usize,
    dst: &mut [T],
    rng: &mut DetRng,
) -> Result<(), SolveError> {
    if let Some(v) = v0 {
        if v.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (v.len(), 1),
            });
        }
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = v[i];
        }
        let norm = vec_norm2(dst);
        if !norm.is_finite() || dst.iter().any(|x| !x.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        if norm == T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "v0",
                requirement: "nonzero initial vector",
            });
        }
        let inv = KernelScalar::div_fast(T::Real::ONE, norm);
        for slot in dst.iter_mut() {
            *slot = slot.scale(inv);
        }
    } else {
        rng.fill_scalar(dst);
        let norm = vec_norm2(dst);
        let inv = KernelScalar::div_fast(T::Real::ONE, norm);
        for slot in dst.iter_mut() {
            *slot = slot.scale(inv);
        }
    }

    Ok(())
}

#[inline]
fn cmp_real<R: KernelReal>(a: R, b: R) -> core::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| {
        if a.is_nan() && b.is_nan() {
            core::cmp::Ordering::Equal
        } else if a.is_nan() {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Less
        }
    })
}

#[inline]
pub(crate) fn compare_real_which<R: KernelReal>(
    a: R,
    b: R,
    which: EigenWhich,
) -> core::cmp::Ordering {
    let key_a = match which {
        EigenWhich::LargestMagnitude => -a.abs(),
        EigenWhich::SmallestMagnitude => a.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -a,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => a,
    };
    let key_b = match which {
        EigenWhich::LargestMagnitude => -b.abs(),
        EigenWhich::SmallestMagnitude => b.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -b,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => b,
    };

    cmp_real(key_a, key_b)
}

#[inline]
pub(super) fn compare_complex_which<R: KernelReal>(
    a: Complex<R>,
    b: Complex<R>,
    which: EigenWhich,
) -> core::cmp::Ordering {
    let key_a = match which {
        EigenWhich::LargestMagnitude => -a.abs(),
        EigenWhich::SmallestMagnitude => a.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -a.re,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => a.re,
    };
    let key_b = match which {
        EigenWhich::LargestMagnitude => -b.abs(),
        EigenWhich::SmallestMagnitude => b.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -b.re,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => b.re,
    };

    cmp_real(key_a, key_b)
        .then_with(|| cmp_real(b.im.abs(), a.im.abs()))
        .then_with(|| cmp_real(b.im, a.im))
}

/// Executor-parallel deterministic variant of [`basis_dot_conj_tiled`].
#[allow(clippy::too_many_arguments)]
pub(super) fn basis_dot_conj_tiled_exec<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    v: &[T],
    basis_norm_range: (T::Real, T::Real),
    v_norm: T::Real,
    out: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    if can_parallel_vec(n, exec)
        && is_safe_dot_pair(basis_norm_range.0, v_norm)
        && is_safe_dot_pair(basis_norm_range.1, v_norm)
    {
        return par_basis_dot_conj(basis, n, ncols, v, out, exec);
    }

    basis_dot_conj_tiled(basis, n, ncols, v, basis_norm_range, v_norm, out)
}

/// Executor-parallel variant of [`basis_axpy_sub_tiled`].
pub(super) fn basis_axpy_sub_tiled_exec<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T],
    dst: &mut [T],
    exec: Executor<'_>,
) {
    if can_parallel_vec(n, exec) {
        par_basis_axpy(basis, n, ncols, coeffs, true, dst, exec);
    } else {
        basis_axpy_sub_tiled(basis, n, ncols, coeffs, dst);
    }
}

/// Executor-parallel variant of [`basis_axpy_add_real_tiled`].
pub(super) fn basis_axpy_add_real_tiled_exec<T: KernelScalar>(
    basis: &[T],
    n: usize,
    ncols: usize,
    coeffs: &[T::Real],
    dst: &mut [T],
    exec: Executor<'_>,
) {
    if can_parallel_vec(n, exec) {
        par_basis_axpy_real(basis, n, ncols, coeffs, dst, exec);
    } else {
        basis_axpy_add_real_tiled(basis, n, ncols, coeffs, dst);
    }
}

/// Executor-parallel variant of [`scale_div_slice_real`].
#[inline]
pub(super) fn scale_div_slice_real_exec<T: KernelScalar>(
    src: &[T],
    denom: T::Real,
    dst: &mut [T],
    exec: Executor<'_>,
) {
    if can_parallel_vec(src.len(), exec) {
        par_scale_div_real(src, denom, dst, exec);
    } else {
        scale_div_slice_real(src, denom, dst);
    }
}

#[inline]
pub(super) fn scale_div_slice_real<T: KernelScalar>(src: &[T], denom: T::Real, dst: &mut [T]) {
    let inv = KernelScalar::div_fast(T::Real::ONE, denom);

    if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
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
