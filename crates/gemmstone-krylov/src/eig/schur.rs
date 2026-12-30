use super::EigenWhich;
use super::basis::compare_complex_which;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, Complex, Elementary, Float, Givens, KernelReal, KernelScalar, Magnitude, One,
    SolveError, Zero, lanv2_real_canonical,
};

#[inline]
pub(crate) fn to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

fn small_hessenberg_reduce<T: KernelScalar>(h: &mut [T], m: usize) -> Vec<T> {
    let mut u = vec![T::ZERO; m * m];
    for i in 0..m {
        u[i * m + i] = T::ONE;
    }
    if m <= 2 {
        return u;
    }

    let mut v = vec![T::ZERO; m];

    for k in 0..(m - 2) {
        let start = k + 1;
        let len = m - start;

        let mut norm_sq = T::Real::ZERO;
        for r in 0..len {
            norm_sq += h[k * m + start + r].abs_sq();
        }
        let x_norm = norm_sq.sqrt();
        if x_norm == T::Real::ZERO {
            continue;
        }

        let alpha = h[k * m + start];
        let alpha_abs = alpha.abs();
        let phase = if alpha_abs == T::Real::ZERO {
            T::ONE
        } else {
            alpha.scale(KernelScalar::div_fast(T::Real::ONE, alpha_abs))
        };
        let beta = -phase.scale(x_norm);
        let v0 = alpha - beta;
        let v0_abs = v0.abs();
        if v0_abs == T::Real::ZERO {
            continue;
        }

        v[0] = T::ONE;
        let mut v_sq = T::Real::ONE;
        for r in 1..len {
            let vr = KernelScalar::div_fast(h[k * m + start + r], v0);
            v[r] = vr;
            v_sq += vr.abs_sq();
        }
        let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), v_sq);

        // Left multiply: H <- (I - tau v v^H) H on rows start..m, cols k..m.
        for c in k..m {
            let mut dot = T::ZERO;
            for r in 0..len {
                dot = Arithmetic::mul_add(v[r].conj(), h[c * m + start + r], dot);
            }
            let s = dot.scale(tau);
            for r in 0..len {
                h[c * m + start + r] = Arithmetic::mul_add(-v[r], s, h[c * m + start + r]);
            }
        }
        h[k * m + start] = beta;
        for r in 1..len {
            h[k * m + start + r] = T::ZERO;
        }

        // Right multiply: H <- H (I - tau v v^H) on rows 0..m, cols start..m.
        for row in 0..m {
            let mut dot = T::ZERO;
            for c in 0..len {
                dot = Arithmetic::mul_add(h[(start + c) * m + row], v[c], dot);
            }
            let s = dot.scale(tau);
            for c in 0..len {
                h[(start + c) * m + row] =
                    Arithmetic::mul_add(-s, v[c].conj(), h[(start + c) * m + row]);
            }
        }

        // Accumulate U <- U (I - tau v v^H).
        for row in 0..m {
            let mut dot = T::ZERO;
            for c in 0..len {
                dot = Arithmetic::mul_add(u[(start + c) * m + row], v[c], dot);
            }
            let s = dot.scale(tau);
            for c in 0..len {
                u[(start + c) * m + row] =
                    Arithmetic::mul_add(-s, v[c].conj(), u[(start + c) * m + row]);
            }
        }
    }

    u
}

fn standardize_small_real_2x2<T: KernelScalar>(h: &mut [T], u: &mut [T], m: usize, k: usize) {
    let (rot, aa, bb, cc, dd) = lanv2_real_canonical(
        h[k * m + k].real(),
        h[(k + 1) * m + k].real(),
        h[k * m + (k + 1)].real(),
        h[(k + 1) * m + (k + 1)].real(),
    );
    let g = Givens::<T>::from_real(rot.c, rot.s);

    if !g.is_identity() {
        for c in (k + 2)..m {
            let (a, b) = g.apply_2(h[c * m + k], h[c * m + k + 1]);
            h[c * m + k] = a;
            h[c * m + k + 1] = b;
        }
        let g_adj = g.adjoint();
        for r in 0..k {
            let (a, b) = g_adj.apply_2_right(h[k * m + r], h[(k + 1) * m + r]);
            h[k * m + r] = a;
            h[(k + 1) * m + r] = b;
        }
        for r in 0..m {
            let (a, b) = g_adj.apply_2_right(u[k * m + r], u[(k + 1) * m + r]);
            u[k * m + r] = a;
            u[(k + 1) * m + r] = b;
        }
    }

    h[k * m + k] = T::from_real(aa);
    h[(k + 1) * m + k] = T::from_real(bb);
    h[k * m + (k + 1)] = T::from_real(cc);
    h[(k + 1) * m + (k + 1)] = T::from_real(dd);
}

fn householder_small_real_3<R: KernelReal>(v: &[R; 3], len: usize) -> ([R; 3], R, R) {
    let mut norm_sq = R::ZERO;
    for &entry in v.iter().take(len) {
        norm_sq += entry * entry;
    }
    let norm = norm_sq.sqrt();
    if norm == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, R::ZERO);
    }

    let alpha = if v[0] >= R::ZERO { -norm } else { norm };
    let v0 = v[0] - alpha;
    if v0 == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, alpha);
    }

    let mut refl = [R::ZERO; 3];
    refl[0] = R::ONE;
    let mut r_sq = R::ONE;
    for k in 1..len {
        refl[k] = KernelScalar::div_fast(v[k], v0);
        r_sq += refl[k] * refl[k];
    }
    let tau = KernelScalar::div_fast(R::from_f64(2.0), r_sq);
    (refl, tau, alpha)
}

fn small_schur_qr_real<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
) -> Result<(), SolveError> {
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(m.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let max_total = 60 * m.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = m.saturating_sub(1);

    while iu > 0 {
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = h[(i - 1) * m + i].abs();
            if sub <= small_num {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
            let mut tst = h[(i - 1) * m + (i - 1)].abs() + h[i * m + i].abs();
            if tst == T::Real::ZERO {
                if i >= 2 {
                    tst += h[(i - 2) * m + (i - 1)].abs();
                }
                if i + 1 < m {
                    tst += h[i * m + (i + 1)].abs();
                }
            }
            if sub <= eps * tst {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu = iu.saturating_sub(1);
            block_iter = 0;
            continue;
        }
        if l + 1 == iu {
            standardize_small_real_2x2(h, u, m, l);
            if iu < 2 {
                break;
            }
            iu -= 2;
            block_iter = 0;
            continue;
        }

        if total_iter >= max_total {
            return Err(SolveError::ConvergenceFailure);
        }
        total_iter += 1;
        block_iter += 1;

        let (s, t_det) = if block_iter.is_multiple_of(10) {
            let ex = h[(iu - 1) * m + iu].abs()
                + if iu >= 2 {
                    h[(iu - 2) * m + (iu - 1)].abs()
                } else {
                    T::Real::ZERO
                };
            let shift_a = T::Real::from_f64(0.75) * ex + h[iu * m + iu].real();
            let shift_d = shift_a;
            let shift_b = -T::Real::from_f64(0.4375) * ex;
            let shift_c = ex;
            (shift_a + shift_d, shift_a * shift_d - shift_b * shift_c)
        } else {
            let a = h[(iu - 1) * m + (iu - 1)].real();
            let b = h[iu * m + (iu - 1)].real();
            let c = h[(iu - 1) * m + iu].real();
            let d = h[iu * m + iu].real();
            (a + d, a * d - b * c)
        };

        let mut v = [T::Real::ZERO; 3];
        let mut start = l;
        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[cand * m + cand].real();
            let h10 = h[cand * m + (cand + 1)].real();
            let h01 = h[(cand + 1) * m + cand].real();
            let h11 = h[(cand + 1) * m + (cand + 1)].real();
            let h21 = h[(cand + 1) * m + (cand + 2)].real();

            v[0] = (h00 * h00 - s * h00 + t_det) + h01 * h10;
            v[1] = h10 * (h00 + h11 - s);
            v[2] = h10 * h21;
            let scale = v[0].abs() + v[1].abs() + v[2].abs();
            if scale > T::Real::ZERO {
                let inv = KernelScalar::div_fast(T::Real::ONE, scale);
                v[0] *= inv;
                v[1] *= inv;
                v[2] *= inv;
            }
            start = cand;
            if cand == l {
                break;
            }
            let lhs = h[(cand - 1) * m + cand].abs() * (v[1].abs() + v[2].abs());
            let rhs =
                eps * v[0].abs() * (h[(cand - 1) * m + (cand - 1)].abs() + h00.abs() + h11.abs());
            if lhs <= rhs {
                break;
            }
        }

        for k in start..iu {
            let nr = (iu - k + 1).min(3);
            if k > start {
                v[0] = h[(k - 1) * m + k].real();
                v[1] = h[(k - 1) * m + (k + 1)].real();
                v[2] = if nr == 3 {
                    h[(k - 1) * m + (k + 2)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau, alpha) = householder_small_real_3(&v, nr);
            if tau == T::Real::ZERO {
                continue;
            }

            if k > start {
                h[(k - 1) * m + k] = T::from_real(alpha);
                h[(k - 1) * m + (k + 1)] = T::ZERO;
                if nr == 3 {
                    h[(k - 1) * m + (k + 2)] = T::ZERO;
                }
            } else if start > l {
                let factor = T::Real::ONE - tau * refl[0] * refl[0];
                h[(start - 1) * m + start] = h[(start - 1) * m + start].scale(factor);
            }

            let r_end = (k + nr + 1).min(iu + 1);
            for c in k..m {
                let mut dot = T::ZERO;
                for r in 0..nr {
                    dot += h[c * m + (k + r)].scale(refl[r]);
                }
                let scaled = dot.scale(tau);
                for r in 0..nr {
                    h[c * m + (k + r)] -= scaled.scale(refl[r]);
                }
            }
            for row in 0..r_end {
                let mut dot = T::ZERO;
                for c in 0..nr {
                    dot += h[(k + c) * m + row].scale(refl[c]);
                }
                let scaled = dot.scale(tau);
                for c in 0..nr {
                    h[(k + c) * m + row] -= scaled.scale(refl[c]);
                }
            }
            for row in 0..m {
                let mut dot = T::ZERO;
                for c in 0..nr {
                    dot += u[(k + c) * m + row].scale(refl[c]);
                }
                let scaled = dot.scale(tau);
                for c in 0..nr {
                    u[(k + c) * m + row] -= scaled.scale(refl[c]);
                }
            }
        }
    }

    // Zero strict lower triangle below subdiagonal.
    for c in 0..m {
        for r in (c + 2)..m {
            h[c * m + r] = T::ZERO;
        }
    }

    Ok(())
}

fn complex_sqrt_t<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();
    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }
    let mag = z.abs();
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);
    if re >= T::Real::ZERO {
        let u = ((mag + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, two * u)
        };
        T::from_real_imag(u, v)
    } else {
        let v_mag = ((mag - re) * half).sqrt();
        let v = if im >= T::Real::ZERO { v_mag } else { -v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), two * v_mag)
        };
        T::from_real_imag(u, v)
    }
}

fn small_schur_qr_complex<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
) -> Result<(), SolveError> {
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(m.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let half = T::Real::from_f64(0.5);
    let max_total = 60 * m.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = m.saturating_sub(1);

    while iu > 0 {
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = h[(i - 1) * m + i].abs();
            if sub <= small_num {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
            let tst = h[(i - 1) * m + (i - 1)].abs() + h[i * m + i].abs();
            if sub <= eps * tst.max(small_num) {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu = iu.saturating_sub(1);
            block_iter = 0;
            continue;
        }

        if total_iter >= max_total {
            return Err(SolveError::ConvergenceFailure);
        }
        total_iter += 1;
        block_iter += 1;

        let shift = if block_iter.is_multiple_of(10) {
            let ex = h[(iu - 1) * m + iu].abs();
            h[iu * m + iu]
                + T::from_real_imag(T::Real::from_f64(0.75) * ex, T::Real::from_f64(0.4375) * ex)
        } else {
            let a = h[(iu - 1) * m + (iu - 1)];
            let b = h[iu * m + (iu - 1)];
            let c = h[(iu - 1) * m + iu];
            let d = h[iu * m + iu];
            let tr = (a + d).scale(half);
            let diff = (a - d).scale(half);
            let disc = complex_sqrt_t(diff * diff + b * c);
            let lam1 = tr + disc;
            let lam2 = tr - disc;
            if (lam1 - d).abs() <= (lam2 - d).abs() {
                lam1
            } else {
                lam2
            }
        };

        let mut x = h[l * m + l] - shift;
        let mut y = h[l * m + (l + 1)];

        for k in l..iu {
            let (rot, r) = Givens::lartg(x, y);
            if k > l {
                h[(k - 1) * m + k] = r;
                h[(k - 1) * m + (k + 1)] = T::ZERO;
            }

            for c in k..m {
                let (a, b) = rot.apply_2(h[c * m + k], h[c * m + k + 1]);
                h[c * m + k] = a;
                h[c * m + k + 1] = b;
            }

            let rot_h = rot.adjoint();
            let row_end = (k + 3).min(iu + 1);
            for row in 0..row_end {
                let (a, b) = rot_h.apply_2_right(h[k * m + row], h[(k + 1) * m + row]);
                h[k * m + row] = a;
                h[(k + 1) * m + row] = b;
            }
            for row in 0..m {
                let (a, b) = rot_h.apply_2_right(u[k * m + row], u[(k + 1) * m + row]);
                u[k * m + row] = a;
                u[(k + 1) * m + row] = b;
            }

            if k + 1 < iu {
                x = h[k * m + (k + 1)];
                y = h[k * m + (k + 2)];
            }
        }
    }

    for c in 0..m {
        for r in (c + 1)..m {
            h[c * m + r] = T::ZERO;
        }
    }

    Ok(())
}

pub(super) fn small_schur_blocks<T: KernelScalar>(t: &[T], m: usize) -> Vec<(usize, usize)> {
    let mut blocks = Vec::with_capacity(m);
    let mut i = 0usize;
    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }
    blocks
}

pub(super) fn small_schur_eigenvalues<T: KernelScalar>(t: &[T], m: usize) -> Vec<Complex<T::Real>> {
    let mut out = Vec::with_capacity(m);
    let half = T::Real::from_f64(0.5);
    let mut i = 0usize;

    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            let a = t[i * m + i].real();
            let b = t[(i + 1) * m + i].real();
            let c = t[i * m + (i + 1)].real();
            let d = t[(i + 1) * m + (i + 1)].real();
            let tr = (a + d) * half;
            let dh = (a - d) * half;
            let disc = dh * dh + b * c;
            if disc < T::Real::ZERO {
                let im = (-disc).sqrt();
                out.push(Complex::from_cartesian(tr, im));
                out.push(Complex::from_cartesian(tr, -im));
            } else {
                let root = disc.sqrt();
                out.push(Complex::from_cartesian(tr + root, T::Real::ZERO));
                out.push(Complex::from_cartesian(tr - root, T::Real::ZERO));
            }
            i += 2;
        } else {
            out.push(to_complex(t[i * m + i]));
            i += 1;
        }
    }

    out
}

fn solve_tiny_4x4<R: KernelReal>(
    mut a: [[R; 4]; 4],
    mut b: [R; 4],
    d: usize,
    tol: R,
) -> Option<[R; 4]> {
    let mut col_perm = [0usize, 1, 2, 3];

    for k in 0..d {
        let mut pr = k;
        let mut pc = k;
        let mut pmax = R::ZERO;
        for (r, row) in a.iter().enumerate().take(d).skip(k) {
            for (c, &val) in row.iter().enumerate().take(d).skip(k) {
                if val.abs() > pmax {
                    pmax = val.abs();
                    pr = r;
                    pc = c;
                }
            }
        }
        if !pmax.is_finite() || pmax <= tol {
            return None;
        }
        if pr != k {
            a.swap(k, pr);
            b.swap(k, pr);
        }
        if pc != k {
            for row in a.iter_mut().take(d) {
                row.swap(k, pc);
            }
            col_perm.swap(k, pc);
        }

        let diag = a[k][k];
        for r in (k + 1)..d {
            let f = KernelScalar::div_fast(a[r][k], diag);
            a[r][k] = R::ZERO;
            for c in (k + 1)..d {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }

    let mut y = [R::ZERO; 4];
    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum -= a[k][c] * y[c];
        }
        y[k] = KernelScalar::div_fast(sum, a[k][k]);
        if !y[k].is_finite() {
            return None;
        }
    }

    let mut x = [R::ZERO; 4];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }
    Some(x)
}

pub(super) fn swap_small_schur_blocks<T: KernelScalar>(
    t: &mut [T],
    u: &mut [T],
    m: usize,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    if n1 == 1 && n2 == 1 {
        let t00 = t[j1 * m + j1];
        let t01 = t[(j1 + 1) * m + j1];
        let t11 = t[(j1 + 1) * m + (j1 + 1)];
        let (rot, _) = Givens::lartg(t01, t11 - t00);

        for c in j1..m {
            let (a, b) = rot.apply_2(t[c * m + j1], t[c * m + j1 + 1]);
            t[c * m + j1] = a;
            t[c * m + j1 + 1] = b;
        }
        let rot_h = rot.adjoint();
        for r in 0..=(j1 + 1) {
            let (a, b) = rot_h.apply_2_right(t[j1 * m + r], t[(j1 + 1) * m + r]);
            t[j1 * m + r] = a;
            t[(j1 + 1) * m + r] = b;
        }
        for r in 0..m {
            let (a, b) = rot_h.apply_2_right(u[j1 * m + r], u[(j1 + 1) * m + r]);
            u[j1 * m + r] = a;
            u[(j1 + 1) * m + r] = b;
        }
        t[j1 * m + (j1 + 1)] = T::ZERO;
        return Ok(());
    }

    // Real (1, 2), (2, 1), or (2, 2) swap via 4x4 Sylvester + orthogonal Householder QR.
    let dim = n1 + n2;
    let d = n1 * n2;
    let mut sys = [[T::Real::ZERO; 4]; 4];
    let mut rhs = [T::Real::ZERO; 4];
    let mut lmax = T::Real::ZERO;
    for r in 0..dim {
        for c in 0..dim {
            lmax = lmax.max(t[(j1 + c) * m + (j1 + r)].abs());
        }
    }
    let tol = T::Real::EPSILON * lmax.max(T::Real::ONE) * T::Real::from_f64(16.0);

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let row = q_idx * n1 + p_idx;
            rhs[row] = t[(j1 + n1 + q_idx) * m + (j1 + p_idx)].real();
            for rr in 0..n1 {
                sys[row][q_idx * n1 + rr] += t[(j1 + rr) * m + (j1 + p_idx)].real();
            }
            for ss in 0..n2 {
                sys[row][ss * n1 + p_idx] -= t[(j1 + n1 + q_idx) * m + (j1 + n1 + ss)].real();
            }
        }
    }

    let x_vec = solve_tiny_4x4(sys, rhs, d, tol).ok_or(SolveError::ConvergenceFailure)?;

    let mut w = [[T::Real::ZERO; 2]; 4];
    let mut w_max = T::Real::ONE;
    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let val = x_vec[q_idx * n1 + p_idx];
            w[p_idx][q_idx] = val;
            w_max = w_max.max(val.abs());
        }
        w[n1 + q_idx][q_idx] = -T::Real::ONE;
    }
    for row in w.iter_mut().take(dim) {
        for entry in row.iter_mut().take(n2) {
            *entry = KernelScalar::div_fast(*entry, w_max);
        }
    }

    let mut q_loc = [[T::Real::ZERO; 4]; 4];
    for (i, row) in q_loc.iter_mut().enumerate().take(dim) {
        row[i] = T::Real::ONE;
    }
    for col in 0..n2 {
        let mut nsq = T::Real::ZERO;
        for row in w.iter().take(dim).skip(col) {
            nsq += row[col] * row[col];
        }
        let nrm = nsq.sqrt();
        if nrm == T::Real::ZERO {
            continue;
        }
        let sgn = if w[col][col] >= T::Real::ZERO {
            T::Real::ONE
        } else {
            -T::Real::ONE
        };
        let mut v = [T::Real::ZERO; 4];
        v[col] = w[col][col] + sgn * nrm;
        let mut vsq = v[col] * v[col];
        for r in (col + 1)..dim {
            v[r] = w[r][col];
            vsq += v[r] * v[r];
        }
        if vsq == T::Real::ZERO {
            continue;
        }
        let beta = KernelScalar::div_fast(T::Real::from_f64(2.0), vsq);

        for c in col..n2 {
            let mut dot = T::Real::ZERO;
            for r in col..dim {
                dot += v[r] * w[r][c];
            }
            let s = beta * dot;
            for r in col..dim {
                w[r][c] -= s * v[r];
            }
        }
        for row in q_loc.iter_mut().take(dim) {
            let mut dot = T::Real::ZERO;
            for r in col..dim {
                dot += row[r] * v[r];
            }
            let s = beta * dot;
            for r in col..dim {
                row[r] -= s * v[r];
            }
        }
    }

    // Apply Q_loc^T on left of T, Q_loc on right of T and U.
    for c in j1..m {
        let mut tmp = [T::ZERO; 4];
        for (i, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(T::from_real(q_row[i]), t[c * m + j1 + p], acc);
            }
            *dst = acc;
        }
        for (i, &val) in tmp.iter().enumerate().take(dim) {
            t[c * m + j1 + i] = val;
        }
    }
    for r in 0..(j1 + dim) {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(t[(j1 + p) * m + r], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(dim) {
            t[(j1 + j) * m + r] = val;
        }
    }
    for r in 0..m {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(u[(j1 + p) * m + r], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(dim) {
            u[(j1 + j) * m + r] = val;
        }
    }

    for r in n2..dim {
        for c in 0..n2 {
            t[(j1 + c) * m + (j1 + r)] = T::ZERO;
        }
    }
    if T::IS_REAL {
        if n2 == 2 {
            standardize_small_real_2x2(t, u, m, j1);
        }
        if n1 == 2 {
            standardize_small_real_2x2(t, u, m, j1 + n2);
        }
    }

    Ok(())
}

pub(crate) struct SmallOrderedSchur<T: KernelScalar> {
    pub(crate) u: Vec<T>,
    pub(crate) k_keep: usize,
}

/// Compute ordered Schur decomposition `H = U T U^H`, moving the `k_want` highest-priority
/// blocks (respecting 2x2 real blocks) to the top-left of `T`.
pub(super) fn small_schur_and_order<T: KernelScalar>(
    h: &mut [T],
    m: usize,
    k_want: usize,
    which: EigenWhich,
) -> Result<SmallOrderedSchur<T>, SolveError> {
    small_schur_and_order_with_shift(h, m, k_want, which, None)
}

/// Compare two complex Ritz values using optional shift proximity `|λ - σ|` (closest first)
/// before falling back to `which`.
pub(crate) fn compare_complex_target<R: KernelReal>(
    a: Complex<R>,
    b: Complex<R>,
    which: EigenWhich,
    shift: Option<Complex<R>>,
) -> core::cmp::Ordering {
    if let Some(sigma) = shift {
        let da = (a - sigma).abs();
        let db = (b - sigma).abs();

        let ord = da.partial_cmp(&db).unwrap_or(core::cmp::Ordering::Equal);
        if ord != core::cmp::Ordering::Equal {
            return ord;
        }
    }

    compare_complex_which(a, b, which)
}

/// Compute ordered Schur decomposition `H = U T U^H`, moving the `k_want` highest-priority
/// blocks under `(which, shift)` to the top-left of `T`.
pub(crate) fn small_schur_and_order_with_shift<T: KernelScalar>(
    h: &mut [T],
    m: usize,
    k_want: usize,
    which: EigenWhich,
    shift: Option<Complex<T::Real>>,
) -> Result<SmallOrderedSchur<T>, SolveError> {
    let mut u = small_hessenberg_reduce(h, m);
    if T::IS_REAL {
        small_schur_qr_real(h, &mut u, m)?;
    } else {
        small_schur_qr_complex(h, &mut u, m)?;
    }

    let raw_blocks = small_schur_blocks(h, m);
    let eigs = small_schur_eigenvalues(h, m);

    // Rank blocks by their best-scoring eigenvalue under `(which, shift)`.
    let mut ranked: Vec<usize> = (0..raw_blocks.len()).collect();
    ranked.sort_by(|&a, &b| {
        let ea = eigs[raw_blocks[a].0];
        let eb = eigs[raw_blocks[b].0];
        compare_complex_target(ea, eb, which, shift)
    });

    let mut selected = vec![false; raw_blocks.len()];
    let mut picked_dim = 0usize;
    for &b_idx in &ranked {
        if picked_dim >= k_want {
            break;
        }
        let sz = raw_blocks[b_idx].1;
        // Avoid filling the entire m x m matrix when restarting so at least 1 step remains.
        if picked_dim + sz == m && k_want < m && picked_dim > 0 {
            continue;
        }
        selected[b_idx] = true;
        picked_dim += sz;
    }

    let mut blocks: Vec<(usize, usize, bool)> = raw_blocks
        .into_iter()
        .enumerate()
        .map(|(idx, (start, sz))| (start, sz, selected[idx]))
        .collect();

    let mut target_block = 0usize;
    let mut moved_dim = 0usize;
    for b in 0..blocks.len() {
        if !blocks[b].2 {
            continue;
        }
        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;
            if swap_small_schur_blocks(h, &mut u, m, j1, n1, n2).is_err() {
                break;
            }
            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);
            cur = prev;
        }
        moved_dim += blocks[cur].1;
        target_block += 1;
    }

    Ok(SmallOrderedSchur {
        u,
        k_keep: moved_dim,
    })
}

/// Solve a safeguarded 2x2 complex linear system for real Schur 2x2 block back-substitution.
fn solve_complex_2x2_safe<R: KernelReal>(
    mut a: [[Complex<R>; 2]; 2],
    mut b: [Complex<R>; 2],
    smin: R,
) -> [Complex<R>; 2] {
    let mut perm = [0usize, 1];
    let floor = smin.max(R::MIN_POSITIVE);

    for k in 0..2 {
        let mut pr = k;
        let mut pc = k;
        let mut pmax = R::ZERO;
        for (r, row) in a.iter().enumerate().skip(k) {
            for (c, &val) in row.iter().enumerate().skip(k) {
                if val.abs() > pmax {
                    pmax = val.abs();
                    pr = r;
                    pc = c;
                }
            }
        }
        if pr != k {
            a.swap(k, pr);
            b.swap(k, pr);
        }
        if pc != k {
            for row in &mut a {
                row.swap(k, pc);
            }
            perm.swap(k, pc);
        }
        if a[k][k].abs() < floor {
            a[k][k] = Complex::from_cartesian(floor, R::ZERO);
        }
        if k == 0 {
            let f = KernelScalar::div_fast(a[1][0], a[0][0]);
            a[1][0] = Complex::ZERO;
            a[1][1] = Arithmetic::mul_add(-f, a[0][1], a[1][1]);
            b[1] = Arithmetic::mul_add(-f, b[0], b[1]);
        }
    }

    let y1 = KernelScalar::div_fast(b[1], a[1][1]);
    let y0 = KernelScalar::div_fast(Arithmetic::mul_add(-a[0][1], y1, b[0]), a[0][0]);
    let mut x = [Complex::ZERO; 2];
    x[perm[0]] = y0;
    x[perm[1]] = y1;
    x
}

pub(crate) struct SmallSchurEigenpairs<R: KernelReal> {
    pub(crate) eigenvalues: Vec<Complex<R>>,
    pub(crate) eigenvectors: Vec<Complex<R>>,
}

/// Compute right eigenvectors `Z = U * Y` (`m × m` col-major in `Complex<T::Real>`) of an
/// already-computed Schur form `(T, U)`.
pub(crate) fn small_schur_right_eigenvectors<T: KernelScalar>(
    t: &[T],
    u: &[T],
    m: usize,
) -> SmallSchurEigenpairs<T::Real> {
    let blocks = small_schur_blocks(t, m);
    let eigs = small_schur_eigenvalues(t, m);

    let mut t_norm = T::Real::ZERO;
    for &entry in t {
        t_norm = t_norm.max(entry.abs());
    }
    let smin_base = T::Real::EPSILON * t_norm.max(T::Real::ONE);

    let mut y_col = vec![Complex::<T::Real>::ZERO; m];
    let mut z_out = vec![Complex::<T::Real>::ZERO; m * m];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        y_col.fill(Complex::ZERO);
        let lambda = eigs[j];

        if nb == 1 {
            y_col[j] = Complex::ONE;
        } else {
            let a = t[j * m + j].real();
            let b = t[(j + 1) * m + j].real();
            let c = t[j * m + (j + 1)].real();
            let d = t[(j + 1) * m + (j + 1)].real();
            let r00 = Complex::from_cartesian(a, T::Real::ZERO) - lambda;
            let r01 = Complex::from_cartesian(b, T::Real::ZERO);
            let r10 = Complex::from_cartesian(c, T::Real::ZERO);
            let r11 = Complex::from_cartesian(d, T::Real::ZERO) - lambda;

            if r00.abs_sq() + r01.abs_sq() >= r10.abs_sq() + r11.abs_sq() {
                y_col[j] = -r01;
                y_col[j + 1] = r00;
            } else {
                y_col[j] = -r11;
                y_col[j + 1] = r10;
            }
            let nrm = (y_col[j].abs_sq() + y_col[j + 1].abs_sq()).sqrt();
            if nrm > T::Real::ZERO {
                let inv = KernelScalar::div_fast(T::Real::ONE, nrm);
                y_col[j] = y_col[j].scale(inv);
                y_col[j + 1] = y_col[j + 1].scale(inv);
            } else {
                y_col[j] = Complex::ONE;
            }
        }

        let smin = smin_base.max(T::Real::EPSILON * lambda.abs());
        for &(i, mb) in blocks[..b_idx].iter().rev() {
            if mb == 1 {
                let mut rhs = Complex::ZERO;
                for col in (i + 1)..(j + nb) {
                    rhs = Arithmetic::mul_add(-to_complex(t[col * m + i]), y_col[col], rhs);
                }
                let mut diag = to_complex(t[i * m + i]) - lambda;
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin.max(T::Real::MIN_POSITIVE), T::Real::ZERO);
                }
                y_col[i] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::ZERO; 2];
                for col in (i + 2)..(j + nb) {
                    rhs[0] = Arithmetic::mul_add(-to_complex(t[col * m + i]), y_col[col], rhs[0]);
                    rhs[1] =
                        Arithmetic::mul_add(-to_complex(t[col * m + i + 1]), y_col[col], rhs[1]);
                }
                let mat = [
                    [
                        to_complex(t[i * m + i]) - lambda,
                        to_complex(t[(i + 1) * m + i]),
                    ],
                    [
                        to_complex(t[i * m + i + 1]),
                        to_complex(t[(i + 1) * m + i + 1]) - lambda,
                    ],
                ];
                let sol = solve_complex_2x2_safe(mat, rhs, smin);
                y_col[i] = sol[0];
                y_col[i + 1] = sol[1];
            }
        }

        // Back-transform z = U * y_col and normalize.
        let mut norm_sq = T::Real::ZERO;
        for row in 0..m {
            let mut sum = Complex::ZERO;
            for (k, &yk) in y_col.iter().enumerate().take(j + nb) {
                sum = Arithmetic::mul_add(to_complex(u[k * m + row]), yk, sum);
            }
            z_out[j * m + row] = sum;
            norm_sq += sum.abs_sq();
        }
        let nrm = norm_sq.sqrt();
        if nrm > T::Real::ZERO {
            let inv = KernelScalar::div_fast(T::Real::ONE, nrm);
            for row in 0..m {
                z_out[j * m + row] = z_out[j * m + row].scale(inv);
                if nb == 2 {
                    z_out[(j + 1) * m + row] = z_out[j * m + row].conj();
                }
            }
        }
    }

    SmallSchurEigenpairs {
        eigenvalues: eigs,
        eigenvectors: z_out,
    }
}
