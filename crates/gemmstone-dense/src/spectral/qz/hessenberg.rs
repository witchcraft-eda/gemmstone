//! Stage 1 Hessenberg–Triangular reduction and elementary QZ orthogonal/deflation primitives.

use gemmstone_core::{Executor, Float, KernelScalar, Zero};

use crate::error::SolveError;
use crate::givens::Givens;
use crate::householder::{apply_householder_left, apply_householder_right, householder_column};
use crate::mat::Mat;

/// Simultaneous reduction of `(S, T)` to `(H, R)` (`S` upper Hessenberg, `T` upper triangular)
/// maintaining `Q * S * Z^H = A_0` and `Q * T * Z^H = B_0`.
pub(super) fn reduce_to_hessenberg_triangular<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    work: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();

    // 1. Householder QR on `T` from the left, applying `H_k` to `S` and `H_k^H` on the right of `Q`.
    for k in 0..n {
        exec.check_cancelled()?;

        let tau = householder_column(t.view_mut(), k, k)?;
        if tau != T::ZERO {
            if k + 1 < n {
                let (t_left, t_right) = t.view_mut().split_at_columns(k + 1)?;
                let v_tail = t_left.as_view().slice((k + 1)..n, k..(k + 1))?.column(0)?;
                let dst_t = t_right.into_slice(k..n, 0..(n - k - 1))?;
                apply_householder_left(v_tail, tau, dst_t, &mut work[..(n - k - 1)])?;
            }

            {
                let v_tail = t.view().slice((k + 1)..n, k..(k + 1))?.column(0)?;
                let dst_s = s.view_mut().into_slice(k..n, 0..n)?;
                apply_householder_left(v_tail, tau, dst_s, &mut work[..n])?;
                let dst_q = q.view_mut().into_slice(0..n, k..n)?;
                apply_householder_right(v_tail, tau.conj(), dst_q)?;
            }
        }

        for r in (k + 1)..n {
            t[(r, k)] = T::ZERO;
        }
    }

    for k in 0..n {
        normalize_t_diag_phase(s, t, q, k, n);
    }

    // 2. Givens elimination reducing `S` to upper Hessenberg while preserving upper-triangular `T`.
    for j in 0..n.saturating_sub(2) {
        exec.check_cancelled()?;

        for i in ((j + 2)..n).rev() {
            let x = s[(i - 1, j)];
            let y = s[(i, j)];
            if y == T::ZERO {
                continue;
            }

            let (gl, rl) = Givens::lartg(x, y);
            apply_left_qz_givens(s, t, q, i - 1, i, gl, j, i - 1, n);
            s[(i - 1, j)] = rl;
            s[(i, j)] = T::ZERO;

            let tx = t[(i, i - 1)];
            if tx != T::ZERO {
                let ty = t[(i, i)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
                apply_right_qz_givens(s, t, z, i - 1, i, gr, n, i, n);
                t[(i, i - 1)] = T::ZERO;
                t[(i, i)] = rr;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn apply_left_qz_givens<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    r1: usize,
    r2: usize,
    gl: Givens<T>,
    s_col_start: usize,
    t_col_start: usize,
    n: usize,
) {
    if gl.is_identity() {
        return;
    }

    gl.apply_rows(s.view_mut(), r1, r2, s_col_start..n);
    gl.apply_rows(t.view_mut(), r1, r2, t_col_start..n);
    gl.adjoint().apply_cols(q.view_mut(), r1, r2, 0..n);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn apply_right_qz_givens<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    z: &mut Mat<T>,
    c1: usize,
    c2: usize,
    gr: Givens<T>,
    s_row_end: usize,
    t_row_end: usize,
    n: usize,
) {
    if gr.is_identity() {
        return;
    }

    gr.apply_cols(s.view_mut(), c1, c2, 0..s_row_end);
    gr.apply_cols(t.view_mut(), c1, c2, 0..(t_row_end + 1));
    gr.apply_cols(z.view_mut(), c1, c2, 0..n);
}

/// Rotate row `k` via diagonal unitary phase on `Q` so `T[(k, k)]` becomes real and non-negative.
#[inline]
pub(super) fn normalize_t_diag_phase<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    k: usize,
    n: usize,
) {
    let tkk = t[(k, k)];
    let abs_t = tkk.abs();
    if abs_t == T::Real::ZERO {
        t[(k, k)] = T::ZERO;
        return;
    }

    if tkk.imag() == T::Real::ZERO && tkk.real() >= T::Real::ZERO {
        return;
    }

    let phi = if abs_t.is_subnormal() {
        Givens::lartg(T::ZERO, tkk).0.s.conj()
    } else {
        KernelScalar::div_fast(tkk, T::from_real(abs_t))
    };
    let phi_conj = phi.conj();

    t[(k, k)] = T::from_real(abs_t);
    for col in (k + 1)..n {
        t[(k, col)] = KernelScalar::mul_fast(phi_conj, t[(k, col)]);
    }

    for col in 0..n {
        s[(k, col)] = KernelScalar::mul_fast(phi_conj, s[(k, col)]);
    }

    for row in 0..n {
        q[(row, k)] = KernelScalar::mul_fast(q[(row, k)], phi);
    }
}

/// Chase a zero diagonal entry `T[k, k] == 0` (`l <= k <= iu`) down to `(iu, iu)` and deflate
/// `S[iu, iu - 1] = 0` without dividing by zero (Moler–Stewart infinite-eigenvalue deflation).
pub(super) fn deflate_zero_t_diagonal<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    l: usize,
    k: usize,
    iu: usize,
) {
    let n = s.nrows();
    t[(k, k)] = T::ZERO;

    for j in k..iu {
        let t_top = t[(j, j + 1)];
        let t_bot = t[(j + 1, j + 1)];
        if t_bot != T::ZERO {
            let (gl, rl) = Givens::lartg(t_top, t_bot);
            let s_start = j.saturating_sub(1);
            apply_left_qz_givens(s, t, q, j, j + 1, gl, s_start, j + 1, n);
            t[(j, j + 1)] = rl;
            t[(j + 1, j + 1)] = T::ZERO;
        }

        if j > l {
            let bulge = s[(j + 1, j - 1)];
            if bulge != T::ZERO {
                let target = s[(j + 1, j)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(bulge, target);
                apply_right_qz_givens(s, t, z, j - 1, j, gr, (j + 2).min(n), j - 1, n);
                s[(j + 1, j - 1)] = T::ZERO;
                s[(j + 1, j)] = rr;
            }
        }
    }

    if iu > l {
        let sub = s[(iu, iu - 1)];
        if sub != T::ZERO {
            let diag = s[(iu, iu)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(sub, diag);
            apply_right_qz_givens(s, t, z, iu - 1, iu, gr, (iu + 1).min(n), iu - 1, n);
            s[(iu, iu - 1)] = T::ZERO;
            s[(iu, iu)] = rr;
        }
    }

    t[(iu, iu)] = T::ZERO;
}

#[inline]
pub(super) fn make_complex_field<T: KernelScalar>(re: T::Real, im: T::Real) -> T {
    T::from_real_imag(re, im)
}

/// Normalize IEEE-754 signed negative zero (`-0.0`) to `+0.0` so downstream sign checks
/// (such as LAPACK `dlctes` / `slctes` using `SIGN(1.0, alpha)`) treat zero consistently.
#[inline]
pub(super) fn canonicalize_zero<T: KernelScalar>(v: T) -> T {
    if v == T::ZERO {
        T::ZERO
    } else if v.real() == T::Real::ZERO || v.imag() == T::Real::ZERO {
        let re = if v.real() == T::Real::ZERO {
            T::Real::ZERO
        } else {
            v.real()
        };
        let im = if v.imag() == T::Real::ZERO {
            T::Real::ZERO
        } else {
            v.imag()
        };
        make_complex_field(re, im)
    } else {
        v
    }
}
