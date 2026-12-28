use gemmstone_core::{
    Arithmetic, Complex, Elementary, Float, Givens, KernelReal, KernelScalar, LANE_ALIGN,
    Magnitude, MemStack, One, SolveError, Zero, lanv2_real_canonical,
};

/// Compute thin Householder QR `A = Q * R` into `q_out` (`rows × cols`) and `r_out` (`cols × cols`)
/// for a tall `(rows × cols)` column-major matrix (`rows >= cols`) using `stack` (zero heap allocations).
pub(super) fn small_householder_qr_tall_in_place<T: KernelScalar>(
    a: &[T],
    rows: usize,
    cols: usize,
    q_out: &mut [T],
    r_out: &mut [T],
    stack: &mut MemStack,
) {
    let (mut r_work, stack) = stack.make_aligned_with::<T>(rows * cols, LANE_ALIGN, |idx| a[idx]);
    let (mut v_store, stack) = stack.make_aligned_with::<T>(rows * cols, LANE_ALIGN, |_| T::ZERO);
    let (mut taus, _) = stack.make_with::<T::Real>(cols, |_| T::Real::ZERO);

    for j in 0..cols {
        let len = rows - j;
        let mut tail_sq = T::Real::ZERO;

        for r in 1..len {
            tail_sq += r_work[j * rows + j + r].abs_sq();
        }

        if tail_sq == T::Real::ZERO {
            taus[j] = T::Real::ZERO;
            continue;
        }

        let x0 = r_work[j * rows + j];
        let x0_abs = x0.abs();
        let x_norm = x0_abs.hypot(tail_sq.sqrt());
        let phase = if x0_abs == T::Real::ZERO {
            T::ONE
        } else {
            x0.scale(KernelScalar::div_fast(T::Real::ONE, x0_abs))
        };
        let beta = -phase.scale(x_norm);
        let v0 = x0 - beta;

        if v0.abs() == T::Real::ZERO {
            taus[j] = T::Real::ZERO;
            continue;
        }

        let v_col = &mut v_store[j * rows + j..j * rows + rows];
        v_col[0] = T::ONE;
        let mut v_sq = T::Real::ONE;

        for r in 1..len {
            let vr = KernelScalar::div_fast(r_work[j * rows + j + r], v0);
            v_col[r] = vr;
            v_sq += vr.abs_sq();
        }

        let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), v_sq);
        taus[j] = tau;

        r_work[j * rows + j] = beta;
        for r in 1..len {
            r_work[j * rows + j + r] = T::ZERO;
        }

        for c in (j + 1)..cols {
            let mut dot = T::ZERO;

            for r in 0..len {
                dot = Arithmetic::mul_add(v_col[r].conj(), r_work[c * rows + j + r], dot);
            }

            let scaled = dot.scale(tau);

            for r in 0..len {
                r_work[c * rows + j + r] =
                    Arithmetic::mul_add(-v_col[r], scaled, r_work[c * rows + j + r]);
            }
        }
    }

    r_out[..cols * cols].fill(T::ZERO);

    for c in 0..cols {
        for r in 0..=c {
            r_out[c * cols + r] = r_work[c * rows + r];
        }
    }

    q_out[..rows * cols].fill(T::ZERO);

    for c in 0..cols {
        q_out[c * rows + c] = T::ONE;
    }

    for j in (0..cols).rev() {
        let tau = taus[j];
        if tau == T::Real::ZERO {
            continue;
        }

        let len = rows - j;
        let v_col = &v_store[j * rows + j..j * rows + rows];

        for c in j..cols {
            let mut dot = T::ZERO;

            for r in 0..len {
                dot = Arithmetic::mul_add(v_col[r].conj(), q_out[c * rows + j + r], dot);
            }

            let scaled = dot.scale(tau);

            for r in 0..len {
                q_out[c * rows + j + r] =
                    Arithmetic::mul_add(-v_col[r], scaled, q_out[c * rows + j + r]);
            }
        }
    }
}

#[inline]
fn to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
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

fn small_hessenberg_reduce_in_place<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
    stack: &mut MemStack,
) {
    u[..m * m].fill(T::ZERO);
    for i in 0..m {
        u[i * m + i] = T::ONE;
    }

    if m <= 2 {
        return;
    }

    let (mut v, _) = stack.make_with::<T>(m, |_| T::ZERO);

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
        if v0.abs() == T::Real::ZERO {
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
            let shift_b = -T::Real::from_f64(0.4375) * ex;
            (shift_a + shift_a, shift_a * shift_a - shift_b * ex)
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

fn small_schur_blocks_into<T: KernelScalar>(
    t: &[T],
    m: usize,
    out: &mut [(usize, usize)],
) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;

    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            out[count] = (i, 2);
            count += 1;
            i += 2;
        } else {
            out[count] = (i, 1);
            count += 1;
            i += 1;
        }
    }

    count
}

fn small_schur_eigenvalues_into<T: KernelScalar>(t: &[T], m: usize, out: &mut [Complex<T::Real>]) {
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
                out[i] = Complex::from_cartesian(tr, im);
                out[i + 1] = Complex::from_cartesian(tr, -im);
            } else {
                let root = disc.sqrt();
                out[i] = Complex::from_cartesian(tr + root, T::Real::ZERO);
                out[i + 1] = Complex::from_cartesian(tr - root, T::Real::ZERO);
            }

            i += 2;
        } else {
            out[i] = to_complex(t[i * m + i]);
            i += 1;
        }
    }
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

fn swap_small_schur_blocks<T: KernelScalar>(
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

/// Compute ordered Schur decomposition `S = U T Uᴴ` into `u_out`, moving up to `k_want`
/// highest-magnitude eigenvalue blocks to the top-left without splitting real `2 × 2` conjugate
/// pairs (expanding to `k_eff = k_want + 1` whenever a dominant `2 × 2` block lands at
/// `picked_dim == k_want - 1` and `k_want + 1 < subspace_dim`). Returns the retained dimension
/// `k_keep` using zero heap allocations.
pub(super) fn small_schur_largest_mag_in_place<T: KernelScalar>(
    s: &mut [T],
    u_out: &mut [T],
    m: usize,
    k_want: usize,
    subspace_dim: usize,
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    small_hessenberg_reduce_in_place(s, u_out, m, stack);

    if T::IS_REAL {
        small_schur_qr_real(s, u_out, m)?;
    } else {
        small_schur_qr_complex(s, u_out, m)?;
    }

    let (mut raw_blocks, stack) = stack.make_with::<(usize, usize)>(m, |_| (0, 0));
    let (mut eigs, stack) = stack.make_with::<Complex<T::Real>>(m, |_| Complex::ZERO);
    let (mut ranked, stack) = stack.make_with::<usize>(m, |idx| idx);
    let (mut selected, stack) = stack.make_with::<bool>(m, |_| false);
    let (mut blocks, _) = stack.make_with::<(usize, usize, bool)>(m, |_| (0, 0, false));

    let num_blocks = small_schur_blocks_into(s, m, &mut raw_blocks);
    small_schur_eigenvalues_into(s, m, &mut eigs);

    // Zero-allocation stable insertion sort ranking Schur blocks by descending magnitude.
    for i in 1..num_blocks {
        let key = ranked[i];
        let ek = eigs[raw_blocks[key].0];
        let mut j = i;

        while j > 0 {
            let prev = ranked[j - 1];
            let ep = eigs[raw_blocks[prev].0];
            let ord = cmp_real(ek.abs(), ep.abs())
                .then_with(|| cmp_real(ek.im.abs(), ep.im.abs()))
                .then_with(|| cmp_real(ek.im, ep.im));

            if ord == core::cmp::Ordering::Greater {
                ranked[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }

        ranked[j] = key;
    }

    let can_expand_pair = k_want + 1 < subspace_dim;
    let mut picked_dim = 0usize;

    for &b_idx in ranked.iter().take(num_blocks) {
        if picked_dim >= k_want {
            break;
        }

        let sz = raw_blocks[b_idx].1;
        if picked_dim + sz > k_want {
            if sz == 2 && picked_dim + 2 == k_want + 1 && can_expand_pair {
                selected[b_idx] = true;
                break;
            }
            continue;
        }

        selected[b_idx] = true;
        picked_dim += sz;
    }

    for idx in 0..num_blocks {
        let (start, sz) = raw_blocks[idx];
        blocks[idx] = (start, sz, selected[idx]);
    }

    let mut target_block = 0usize;
    let mut moved_dim = 0usize;

    for b in 0..num_blocks {
        if !blocks[b].2 {
            continue;
        }

        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;

            if swap_small_schur_blocks(s, u_out, m, j1, n1, n2).is_err() {
                break;
            }

            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);
            cur = prev;
        }

        if cur == target_block {
            moved_dim += blocks[cur].1;
            target_block += 1;
        }
    }

    Ok(moved_dim)
}
