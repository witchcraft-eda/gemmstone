//! Extended-precision `~105`-bit real Schur decomposition via Hessenberg + Francis double-shift QR.

use alloc::{vec, vec::Vec};
use gemmstone_core::{MatrixView, One, Zero};

use crate::error::SolveError;
use crate::mat::Mat;

use super::householder::dd_householder_column;
use super::{
    DD_EPS, DD_SMALL_NUM, DoubleDouble, dd_copy_checked, dd_identity, dd_is_finite, dd_matmul,
    dd_matmul_trans, dd_max, dd_min, dd_pow2_exponent, dd_zeros,
};

/// Scaling factor `2^-480` used by [`dd_lanv2`] to guard `2 × 2` norms against overflow.
const DD_SAFMN2: DoubleDouble = DoubleDouble::ONE.shifted(-480);

/// Inverse scaling factor `2^480` paired with [`DD_SAFMN2`].
const DD_SAFMX2: DoubleDouble = DoubleDouble::ONE.shifted(480);

/// Compute a 2- or 3-element real Householder reflector `(v, tau, alpha)` in [`DoubleDouble`]
/// mapping `x[0..nr]` to `[alpha, 0, ...]` via `(I - tau * v * v^T) x`.
fn dd_householder_small(
    x: &[DoubleDouble; 3],
    nr: usize,
) -> ([DoubleDouble; 3], DoubleDouble, DoubleDouble) {
    let mut scale = dd_max(x[0].abs(), x[1].abs());

    if nr == 3 {
        scale = dd_max(scale, x[2].abs());
    }

    if scale.is_zero() {
        return (
            [DoubleDouble::ZERO; 3],
            DoubleDouble::ZERO,
            DoubleDouble::ZERO,
        );
    }

    let x0 = x[0] / scale;
    let x1 = x[1] / scale;
    let x2 = if nr == 3 {
        x[2] / scale
    } else {
        DoubleDouble::ZERO
    };

    let tail_sq = x1 * x1 + x2 * x2;

    if tail_sq.is_zero() {
        return ([DoubleDouble::ZERO; 3], DoubleDouble::ZERO, x[0]);
    }

    let norm = (x0 * x0 + tail_sq).sqrt();
    let beta = if x0 >= DoubleDouble::ZERO {
        -norm
    } else {
        norm
    };
    let v0 = x0 - beta;
    let vtv = v0 * v0 + tail_sq;
    let tau = DoubleDouble::from(2.0) / vtv;

    ([v0, x1, x2], tau, scale * beta)
}

/// Canonical `2 × 2` real Schur standardization (`LAPACK dlanv2`) in [`DoubleDouble`] precision.
///
/// Computes orthogonal `G = [[cs, sn], [-sn, cs]]` such that
/// `G [[a, b], [c, d]] G^T = [[aa, bb], [cc, dd]]`, guaranteeing either:
/// - Real eigenvalues with `cc == 0`, OR
/// - Complex conjugate pair with `aa == dd`, `bb != 0`, `cc != 0`, and opposite signs on `bb`, `cc`.
fn dd_lanv2(
    mut a: DoubleDouble,
    mut b: DoubleDouble,
    mut c: DoubleDouble,
    mut d: DoubleDouble,
) -> (
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
    DoubleDouble,
) {
    if c.is_zero() {
        return (
            DoubleDouble::ONE,
            DoubleDouble::ZERO,
            a,
            b,
            DoubleDouble::ZERO,
            d,
        );
    }

    if b.is_zero() {
        return (
            DoubleDouble::ZERO,
            DoubleDouble::ONE,
            d,
            -c,
            DoubleDouble::ZERO,
            a,
        );
    }

    let same_sign_bc = (b >= DoubleDouble::ZERO) == (c >= DoubleDouble::ZERO);

    if a == d && !same_sign_bc {
        return (DoubleDouble::ONE, DoubleDouble::ZERO, a, b, c, d);
    }

    let max_abs = dd_max(dd_max(a.abs(), b.abs()), dd_max(c.abs(), d.abs()));
    let rescale_exp = if max_abs.rounded() > 1.0e200 {
        a = a.shifted(-3);
        b = b.shifted(-3);
        c = c.shifted(-3);
        d = d.shifted(-3);
        3
    } else {
        0
    };

    let mut temp = a - d;
    let p = temp.halved();
    let ab = b.abs();
    let ac = c.abs();
    let bcmax = dd_max(ab, ac);
    let bcmis = if same_sign_bc {
        dd_min(ab, ac)
    } else {
        -dd_min(ab, ac)
    };
    let scale = dd_max(p.abs(), bcmax);
    let z = (p / scale) * p + (bcmax / scale) * bcmis;

    if z >= DoubleDouble::from(4.0) * DD_EPS * scale {
        // Real eigenvalues: compute exact upper-triangular entries and rotation.
        let root = scale.sqrt() * z.sqrt();
        let z_shifted = if p >= DoubleDouble::ZERO {
            p + root
        } else {
            p - root
        };
        a = d + z_shifted;
        d -= (bcmax / z_shifted) * bcmis;
        let tau = c.hypot(z_shifted);
        let cs = z_shifted / tau;
        let sn = c / tau;
        b -= c;
        c = DoubleDouble::ZERO;

        return (
            cs,
            sn,
            a.shifted(rescale_exp),
            b.shifted(rescale_exp),
            c,
            d.shifted(rescale_exp),
        );
    }

    // Complex conjugate or near-coincident real pair: equalize diagonal `a == d`.
    let mut sigma = b + c;

    for _ in 0..20 {
        let sc = dd_max(temp.abs(), sigma.abs());

        if sc >= DD_SAFMX2 {
            sigma *= DD_SAFMN2;
            temp *= DD_SAFMN2;
        } else if sc <= DD_SAFMN2 && sc > DoubleDouble::ZERO {
            sigma *= DD_SAFMX2;
            temp *= DD_SAFMX2;
        } else {
            break;
        }
    }

    let p_scaled = temp.halved();
    let tau = sigma.hypot(temp);

    if tau.is_zero() {
        let mid = (a + d).halved();

        return (
            DoubleDouble::ONE,
            DoubleDouble::ZERO,
            mid.shifted(rescale_exp),
            b.shifted(rescale_exp),
            c.shifted(rescale_exp),
            mid.shifted(rescale_exp),
        );
    }

    let mut cs = ((DoubleDouble::ONE + sigma.abs() / tau).halved()).sqrt();
    let sn_mag = -p_scaled / (tau * cs);
    let mut sn = if sigma >= DoubleDouble::ZERO {
        sn_mag
    } else {
        -sn_mag
    };

    // Compute [aa, bb; cc, dd] = [a, b; c, d] * [cs, -sn; sn, cs]
    let aa = a * cs + b * sn;
    let bb = -a * sn + b * cs;
    let cc = c * cs + d * sn;
    let dd = -c * sn + d * cs;

    // Compute [a, b; c, d] = [cs, sn; -sn, cs] * [aa, bb; cc, dd]
    a = aa * cs + cc * sn;
    b = bb * cs + dd * sn;
    c = -aa * sn + cc * cs;
    d = -bb * sn + dd * cs;

    let mid = (a + d).halved();
    a = mid;
    d = mid;

    if !c.is_zero() {
        if !b.is_zero() {
            if (b >= DoubleDouble::ZERO) == (c >= DoubleDouble::ZERO) {
                // Actually real eigenvalues: compose a second rotation to zero `c`.
                let sab = b.abs().sqrt();
                let sac = c.abs().sqrt();
                let p_eig = if c >= DoubleDouble::ZERO {
                    sab * sac
                } else {
                    -(sab * sac)
                };
                let inv_tau = DoubleDouble::ONE / (b + c).abs().sqrt();

                a = mid + p_eig;
                d = mid - p_eig;
                b -= c;
                c = DoubleDouble::ZERO;

                let cs1 = sab * inv_tau;
                let sn1 = sac * inv_tau;
                let new_cs = cs * cs1 - sn * sn1;
                sn = cs * sn1 + sn * cs1;
                cs = new_cs;
            }
        } else {
            b = -c;
            c = DoubleDouble::ZERO;
            let old_cs = cs;
            cs = -sn;
            sn = old_cs;
        }
    }

    (
        cs,
        sn,
        a.shifted(rescale_exp),
        b.shifted(rescale_exp),
        c.shifted(rescale_exp),
        d.shifted(rescale_exp),
    )
}

/// Apply [`dd_lanv2`] similarity standardization to the `2 × 2` block at `(k, k + 1)`.
fn dd_standardize_2x2(h: &mut Mat<DoubleDouble>, q: &mut Mat<DoubleDouble>, k: usize, n: usize) {
    let (cs, sn, aa, bb, cc, dd) =
        dd_lanv2(h[(k, k)], h[(k, k + 1)], h[(k + 1, k)], h[(k + 1, k + 1)]);

    if !(sn.is_zero() && cs == DoubleDouble::ONE) {
        // Left-multiply rows (k, k + 1) of H across trailing columns by G.
        for col in (k + 2)..n {
            let x = h[(k, col)];
            let y = h[(k + 1, col)];
            h[(k, col)] = cs * x + sn * y;
            h[(k + 1, col)] = -sn * x + cs * y;
        }

        // Right-multiply columns (k, k + 1) of H across leading rows by G^T.
        for row in 0..k {
            let x = h[(row, k)];
            let y = h[(row, k + 1)];
            h[(row, k)] = cs * x + sn * y;
            h[(row, k + 1)] = -sn * x + cs * y;
        }

        // Accumulate Q <- Q * G^T.
        for row in 0..n {
            let x = q[(row, k)];
            let y = q[(row, k + 1)];
            q[(row, k)] = cs * x + sn * y;
            q[(row, k + 1)] = -sn * x + cs * y;
        }
    }

    h[(k, k)] = aa;
    h[(k, k + 1)] = bb;
    h[(k + 1, k)] = cc;
    h[(k + 1, k + 1)] = dd;
}

/// Reduce square matrix `h` to upper Hessenberg form `Q_0^T A Q_0` in place, accumulating `q`.
fn dd_hessenberg_reduce(
    h: &mut Mat<DoubleDouble>,
    q: &mut Mat<DoubleDouble>,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let mut v_tail = vec![DoubleDouble::ZERO; n];

    for k in 0..n.saturating_sub(2) {
        let tau = dd_householder_column(h, k + 1, k)?;

        if tau.is_zero() {
            continue;
        }

        for r in (k + 2)..n {
            v_tail[r] = h[(r, k)];
            h[(r, k)] = DoubleDouble::ZERO;
        }

        // Left update: H[(k+1)..n, (k+1)..n] <- (I - tau v v^T) H[(k+1)..n, (k+1)..n].
        for c in (k + 1)..n {
            let mut dot = h[(k + 1, c)];

            for (r, &vr) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                dot += vr * h[(r, c)];
            }

            let w = tau * dot;
            h[(k + 1, c)] -= w;

            for (r, &vr) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                h[(r, c)] -= w * vr;
            }
        }

        // Right update: H[0..n, (k+1)..n] <- H[0..n, (k+1)..n] (I - tau v v^T).
        for r in 0..n {
            let mut dot = h[(r, k + 1)];

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                dot += h[(r, c)] * vc;
            }

            let w = tau * dot;
            h[(r, k + 1)] -= w;

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                h[(r, c)] -= w * vc;
            }
        }

        // Accumulate Q <- Q (I - tau v v^T).
        for r in 0..n {
            let mut dot = q[(r, k + 1)];

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                dot += q[(r, c)] * vc;
            }

            let w = tau * dot;
            q[(r, k + 1)] -= w;

            for (c, &vc) in v_tail.iter().enumerate().take(n).skip(k + 2) {
                q[(r, c)] -= w * vc;
            }
        }
    }

    Ok(())
}

/// Francis double-shift implicit QR iteration (`dlahqr`) in [`DoubleDouble`] precision.
fn dd_schur_iterate(
    h: &mut Mat<DoubleDouble>,
    q: &mut Mat<DoubleDouble>,
    scale_exp: i32,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let defl_tol = DoubleDouble::from(4.0) * DD_EPS;
    let dat1 = DoubleDouble::from(0.75);
    let dat2 = DoubleDouble::from(-0.4375);
    let alt1 = DoubleDouble::from(0.618_033_988_749_894_9);
    let alt2 = DoubleDouble::from(-0.381_966_011_250_105_1);
    let max_total_iter = 120 * n.max(10);
    let mut total_iter = 0usize;
    let mut iter_block = 0usize;
    let mut iu = n - 1;

    while iu > 0 {
        let mut l = 0usize;

        for i in (1..=iu).rev() {
            let sub = h[(i, i - 1)].abs();

            if sub <= DD_SMALL_NUM {
                h[(i, i - 1)] = DoubleDouble::ZERO;
                l = i;
                break;
            }

            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();

            if tst.is_zero() {
                if i >= 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }

                if i + 1 < n {
                    tst += h[(i + 1, i)].abs();
                }
            }

            if sub <= dd_max(defl_tol * tst, DD_SMALL_NUM) {
                h[(i, i - 1)] = DoubleDouble::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu -= 1;
            iter_block = 0;
            continue;
        }

        if l == iu - 1 {
            dd_standardize_2x2(h, q, l, n);

            if l == 0 {
                break;
            }

            iu = l - 1;
            iter_block = 0;
            continue;
        }

        iter_block += 1;
        total_iter += 1;

        if total_iter > max_total_iter {
            return Err(SolveError::ConvergenceFailure);
        }

        let (h11, h22, h12, h21) = if iter_block.is_multiple_of(10) {
            let s = h[(iu, iu - 1)].abs() + h[(iu - 1, iu - 2)].abs();
            let diag = dat1 * s + h[(iu, iu)];
            (diag, diag, dat2 * s, s)
        } else if iter_block % 20 == 15 {
            let s = h[(iu, iu - 1)].abs() + h[(iu - 1, iu - 2)].abs();
            let diag = alt1 * s + h[(iu, iu)];
            (diag, diag, alt2 * s, s)
        } else if iter_block % 10 == 5 {
            let s = h[(l + 1, l)].abs() + h[(l + 2, l + 1)].abs();
            let diag = dat1 * s + h[(l, l)];
            (diag, diag, dat2 * s, s)
        } else {
            (
                h[(iu - 1, iu - 1)],
                h[(iu, iu)],
                h[(iu - 1, iu)],
                h[(iu, iu - 1)],
            )
        };

        let mut m = l;
        let mut v = [DoubleDouble::ZERO; 3];

        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[(cand, cand)];
            let h01 = h[(cand, cand + 1)];
            let h10 = h[(cand + 1, cand)];
            let s = h11 - h00;
            let t = h22 - h00;
            let q_val = h[(cand + 1, cand + 1)] - h00 - s - t;
            let r = h[(cand + 2, cand + 1)];

            let m_scale = dd_max(
                dd_max(dd_max(s.abs(), t.abs()), dd_max(h12.abs(), h21.abs())),
                dd_max(dd_max(h10.abs(), h01.abs()), dd_max(q_val.abs(), r.abs())),
            );

            let (p_s, q_s, r_s) = if m_scale.is_zero() {
                (DoubleDouble::ONE, DoubleDouble::ZERO, DoubleDouble::ZERO)
            } else {
                let ss = s / m_scale;
                let ts = t / m_scale;
                let h12s = h12 / m_scale;
                let h21s = h21 / m_scale;
                let h10s = h10 / m_scale;
                let h01s = h01 / m_scale;
                let qs = q_val / m_scale;
                let rs = r / m_scale;

                (ss * ts - h12s * h21s + h01s * h10s, qs * h10s, rs * h10s)
            };

            let sum = p_s.abs() + q_s.abs() + r_s.abs();

            if !dd_is_finite(sum) {
                return Err(SolveError::NonFinite);
            }

            if sum.is_zero() {
                v = [DoubleDouble::ONE, DoubleDouble::ZERO, DoubleDouble::ZERO];
            } else {
                v = [p_s / sum, q_s / sum, r_s / sum];
            }

            m = cand;

            if cand == l {
                break;
            }

            let lhs = h[(cand, cand - 1)].abs() * (v[1].abs() + v[2].abs());
            let rhs = DD_EPS
                * v[0].abs()
                * (h[(cand - 1, cand - 1)].abs() + h00.abs() + h[(cand + 1, cand + 1)].abs());

            if lhs <= rhs {
                break;
            }
        }

        for k in m..iu {
            let nr = (iu - k + 1).min(3);

            if k > m {
                v[0] = h[(k, k - 1)];
                v[1] = h[(k + 1, k - 1)];
                v[2] = if nr == 3 {
                    h[(k + 2, k - 1)]
                } else {
                    DoubleDouble::ZERO
                };
            }

            let (refl, tau, alpha) = dd_householder_small(&v, nr);

            if tau.is_zero() {
                continue;
            }

            if k > m {
                h[(k, k - 1)] = alpha;
                h[(k + 1, k - 1)] = DoubleDouble::ZERO;

                if nr == 3 {
                    h[(k + 2, k - 1)] = DoubleDouble::ZERO;
                }
            } else if m > l {
                let factor = DoubleDouble::ONE - tau * refl[0] * refl[0];
                h[(m, m - 1)] *= factor;
            }

            if nr == 3 {
                let (v0, v1, v2) = (refl[0], refl[1], refl[2]);
                let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);

                for c in k..n {
                    let dot = h[(k, c)] * v0 + h[(k + 1, c)] * v1 + h[(k + 2, c)] * v2;
                    h[(k, c)] -= dot * t0;
                    h[(k + 1, c)] -= dot * t1;
                    h[(k + 2, c)] -= dot * t2;
                }

                let r_end = (k + 4).min(iu + 1);

                for r in 0..r_end {
                    let dot = h[(r, k)] * v0 + h[(r, k + 1)] * v1 + h[(r, k + 2)] * v2;
                    h[(r, k)] -= dot * t0;
                    h[(r, k + 1)] -= dot * t1;
                    h[(r, k + 2)] -= dot * t2;
                }

                for r in 0..n {
                    let dot = q[(r, k)] * v0 + q[(r, k + 1)] * v1 + q[(r, k + 2)] * v2;
                    q[(r, k)] -= dot * t0;
                    q[(r, k + 1)] -= dot * t1;
                    q[(r, k + 2)] -= dot * t2;
                }
            } else {
                let (v0, v1) = (refl[0], refl[1]);
                let (t0, t1) = (tau * v0, tau * v1);

                for c in k..n {
                    let dot = h[(k, c)] * v0 + h[(k + 1, c)] * v1;
                    h[(k, c)] -= dot * t0;
                    h[(k + 1, c)] -= dot * t1;
                }

                let r_end = iu + 1;

                for r in 0..r_end {
                    let dot = h[(r, k)] * v0 + h[(r, k + 1)] * v1;
                    h[(r, k)] -= dot * t0;
                    h[(r, k + 1)] -= dot * t1;
                }

                for r in 0..n {
                    let dot = q[(r, k)] * v0 + q[(r, k + 1)] * v1;
                    q[(r, k)] -= dot * t0;
                    q[(r, k + 1)] -= dot * t1;
                }
            }
        }
    }

    // Zero strict lower triangle below the first subdiagonal and unscale T.
    for i in 0..n {
        for j in 0..n {
            if i > j + 1 {
                h[(i, j)] = DoubleDouble::ZERO;
            } else if scale_exp != 0 {
                let scaled = h[(i, j)].shifted(scale_exp);

                if !dd_is_finite(scaled) {
                    return Err(SolveError::OutOfRange);
                }

                h[(i, j)] = scaled;
            }
        }
    }

    // Re-check standardized 2x2 blocks after rescaling.
    let mut i = 0usize;

    while i + 1 < n {
        if !h[(i + 1, i)].is_zero() {
            if h[(i, i + 1)].is_zero() {
                dd_standardize_2x2(h, q, i, n);
            }

            i += 2;
        } else {
            i += 1;
        }
    }

    Ok(())
}

/// Extended-precision `~105`-bit real Schur decomposition (`A = Q T Q^T`).
///
/// [`Self::q`] is orthogonal (`Q^T Q = I`) and [`Self::t`] is real quasi-upper-triangular with
/// `1 × 1` blocks for real eigenvalues and standardized `2 × 2` blocks for complex-conjugate
/// eigenvalue pairs.
#[derive(Clone, Debug)]
pub struct DdSchur {
    q: Mat<DoubleDouble>,
    t: Mat<DoubleDouble>,
}

impl DdSchur {
    /// Compute the real Schur decomposition `A = Q T Q^T` of square matrix `a`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if `a`
    /// contains non-finite entries, [`SolveError::ConvergenceFailure`] if Francis QR iteration
    /// does not converge, or [`SolveError::OutOfRange`] if scaling overflows.
    pub fn compute(a: MatrixView<'_, DoubleDouble>) -> Result<Self, SolveError> {
        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let n = a.nrows();

        if n == 0 {
            return Ok(Self {
                q: dd_zeros(0, 0)?,
                t: dd_zeros(0, 0)?,
            });
        }

        let mut h = dd_copy_checked(a)?;
        let mut q = dd_identity(n)?;
        let mut max_abs = DoubleDouble::ZERO;
        let mut strictly_upper = true;

        for c in 0..n {
            for r in 0..n {
                let v = h[(r, c)];
                let a_abs = v.abs();

                if r > c && !v.is_zero() {
                    strictly_upper = false;
                }

                if a_abs > max_abs {
                    max_abs = a_abs;
                }
            }
        }

        if strictly_upper || max_abs.is_zero() {
            return Ok(Self { q, t: h });
        }

        let scale_exp = dd_pow2_exponent(max_abs).unwrap_or(0);

        if scale_exp != 0 {
            for c in 0..n {
                for r in 0..n {
                    h[(r, c)] = h[(r, c)].shifted(-scale_exp);
                }
            }
        }

        dd_hessenberg_reduce(&mut h, &mut q)?;
        dd_schur_iterate(&mut h, &mut q, scale_exp)?;

        Ok(Self { q, t: h })
    }

    /// Borrow the orthogonal Schur vector matrix `Q` (`A = Q T Q^T`).
    #[inline]
    pub fn q(&self) -> MatrixView<'_, DoubleDouble> {
        self.q.view()
    }

    /// Borrow the real quasi-upper-triangular Schur matrix `T`.
    #[inline]
    pub fn t(&self) -> MatrixView<'_, DoubleDouble> {
        self.t.view()
    }

    /// Extract all `n` eigenvalues as `(real, imag)` pairs from the `1 × 1` and `2 × 2` diagonal
    /// blocks of `T`.
    #[must_use]
    pub fn eigenvalues(&self) -> Vec<(DoubleDouble, DoubleDouble)> {
        let n = self.nrows();
        let mut out = Vec::with_capacity(n);
        let mut i = 0usize;

        while i < n {
            if i + 1 < n && !self.t[(i + 1, i)].is_zero() {
                let a = self.t[(i, i)];
                let b = self.t[(i, i + 1)];
                let c = self.t[(i + 1, i)];
                let d = self.t[(i + 1, i + 1)];
                let tr_half = (a + d).halved();
                let diff_half = (a - d).halved();
                let scale = dd_max(dd_max(diff_half.abs(), b.abs()), c.abs());

                if scale.is_zero() {
                    out.push((tr_half, DoubleDouble::ZERO));
                    out.push((tr_half, DoubleDouble::ZERO));
                } else {
                    let dh = diff_half / scale;
                    let bs = b / scale;
                    let cs = c / scale;
                    let disc = dh * dh + bs * cs;

                    if disc < DoubleDouble::ZERO {
                        let imag = scale * (-disc).sqrt();
                        out.push((tr_half, imag));
                        out.push((tr_half, -imag));
                    } else {
                        let root = scale * disc.sqrt();
                        out.push((tr_half + root, DoubleDouble::ZERO));
                        out.push((tr_half - root, DoubleDouble::ZERO));
                    }
                }

                i += 2;
            } else {
                out.push((self.t[(i, i)], DoubleDouble::ZERO));
                i += 1;
            }
        }

        out
    }

    /// Reconstruct `Q T Q^T` in [`DoubleDouble`] precision.
    #[must_use]
    pub fn reconstruct(&self) -> Mat<DoubleDouble> {
        let qt = dd_matmul(self.q.view(), self.t.view())
            .expect("Schur Q and T always have matching square dimensions");

        dd_matmul_trans(qt.view(), false, self.q.view(), true)
            .expect("Schur QT and Q^T always have matching square dimensions")
    }

    /// Matrix order `n`.
    #[inline]
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.t.nrows()
    }
}
