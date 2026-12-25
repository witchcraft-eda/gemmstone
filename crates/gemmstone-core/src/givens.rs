//! Canonical overflow- and subnormal-safe real & complex Givens plane rotations
//! (`LAPACK dlartg / zlartg`, `dlanv2`, and symmetric `2×2` Jacobi helpers).
//!
//! Shared across SVD bidiagonal QR, Float Schur (`dlanv2`), Generalized Schur (`QZ`),
//! Hermitian tridiagonal QR/QL, and Arnoldi-Hessenberg Krylov least-squares solvers.
use crate::Magnitude;

use crate::Float;
use crate::{Elementary, KernelReal, KernelScalar, MatrixViewMut, One, Zero};
use std::ops::Range;

/// Givens plane rotation `G = [[c, s], [−conj(s), c]]`.
/// A unitary rotation has real `c` and satisfies `c² + |s|² = 1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Givens<T: KernelScalar> {
    /// Real cosine component.
    pub c: T::Real,
    /// Real or complex sine component.
    pub s: T,
}

impl<T: KernelScalar> Default for Givens<T> {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl<T: KernelScalar> Givens<T> {
    /// Identity rotation (`c = 1`, `s = 0`).
    pub const IDENTITY: Self = Self {
        c: T::Real::ONE,
        s: T::ZERO,
    };

    /// Construct a Givens rotation from `(c, s)`.
    #[inline]
    pub const fn new(c: T::Real, s: T) -> Self {
        Self { c, s }
    }

    /// Construct a purely real Givens rotation embedded in `T`.
    #[inline]
    pub fn from_real(c: T::Real, s: T::Real) -> Self {
        Self {
            c,
            s: T::from_real(s),
        }
    }

    /// Returns `true` iff `self` is the exact identity rotation (`c == 1 && s == 0`).
    #[inline]
    pub fn is_identity(self) -> bool {
        self.s == T::ZERO && self.c == T::Real::ONE
    }

    /// Conjugate-transpose (inverse) rotation `Gᴴ = [[c, −s], [conj(s), c]]`.
    #[inline]
    pub fn adjoint(self) -> Self {
        Self {
            c: self.c,
            s: -self.s,
        }
    }

    /// Elementwise complex-conjugated rotation `conj(G) = [[c, conj(s)], [−s, c]]`.
    #[inline]
    pub fn conj(self) -> Self {
        Self {
            c: self.c,
            s: self.s.conj(),
        }
    }

    /// Compute a unitary rotation `(G, r)` satisfying `G [f, g]ᵀ = [r, 0]ᵀ`
    /// with `G.c ≥ 0`. For nonzero `f`, the result `r` has the phase of `f`.
    /// Scaling protects intermediate values, but `r` can still overflow if
    /// its components exceed the scalar range.
    ///
    /// ```
    /// use gemmstone_core::Givens;
    ///
    /// let (rotation, r) = Givens::lartg(3.0_f64, 4.0);
    /// let (x, y) = rotation.apply_2(3.0, 4.0);
    /// assert_eq!(r, 5.0);
    /// assert!((x - r).abs() < 1e-14 && y.abs() < 1e-14);
    /// ```
    #[inline]
    pub fn lartg(f: T, g: T) -> (Self, T) {
        if f.real().is_nan() || f.imag().is_nan() || g.real().is_nan() || g.imag().is_nan() {
            let nan = T::Real::from_f64(f64::NAN);
            let nan_t = T::from_real(nan);
            return (Self { c: nan, s: nan_t }, nan_t);
        }
        if g == T::ZERO {
            return (Self::IDENTITY, f);
        }
        let f_scale = f.real().abs().max(f.imag().abs());
        let scale = f_scale.max(g.real().abs()).max(g.imag().abs());
        if scale == T::Real::ZERO {
            return (Self::IDENTITY, T::ZERO);
        }
        let scale_t = T::from_real(scale);
        if f == T::ZERO {
            let gs = KernelScalar::div_fast(g, scale_t);
            let g_norm_s = gs.abs();
            let s = KernelScalar::div_fast(gs.conj(), T::from_real(g_norm_s));
            let r = T::from_real(scale * g_norm_s);
            return (
                Self {
                    c: T::Real::ZERO,
                    s,
                },
                r,
            );
        }

        let fs = KernelScalar::div_fast(f, scale_t);
        let gs = KernelScalar::div_fast(g, scale_t);
        let f_abs_s = fs.abs();
        let norm_s = (fs.abs_sq() + gs.abs_sq()).sqrt();
        let c = KernelScalar::div_fast(f_abs_s, norm_s);
        // The common scale can round f to zero or lose its complex phase.
        // Scale f independently before normalizing its direction.
        let phase = KernelScalar::div_fast(f, T::from_real(f_scale));
        let sign_f = KernelScalar::div_fast(phase, T::from_real(phase.abs()));
        let s = KernelScalar::mul_fast(
            sign_f,
            KernelScalar::div_fast(gs.conj(), T::from_real(norm_s)),
        );
        // Compute `(sign_f * norm_s) * scale` so complex inputs whose components are `<= MAX`
        // stay finite even when `hypot(Re(r), Im(r)) > MAX`.
        let r = sign_f.scale(norm_s).scale(scale);
        (Self { c, s }, r)
    }

    /// Compute a right Givens rotation `(G_R, r)` eliminating `x` into `y` on a `1 × 2` row:
    /// `[x, y] G_R = [0, r]`
    /// when applied via [`Self::apply_cols`].
    #[inline]
    pub fn lartg_eliminate_first_col(x: T, y: T) -> (Self, T) {
        if x == T::ZERO {
            return (Self::IDENTITY, y);
        }
        let (gl, r_conj) = Self::lartg(y.conj(), x.conj());
        (
            Self {
                c: gl.c,
                s: gl.s.conj(),
            },
            r_conj.conj(),
        )
    }

    /// Compute a right Givens rotation `(G_R, r)` eliminating `y` into `x` on a `1 × 2` row:
    /// `[x, y] G_R = [r, 0]`
    /// when applied via [`Self::apply_cols`].
    #[inline]
    pub fn lartg_eliminate_second_col(x: T, y: T) -> (Self, T) {
        if y == T::ZERO {
            return (Self::IDENTITY, x);
        }
        let (gl, r_conj) = Self::lartg(x.conj(), y.conj());
        (Self { c: gl.c, s: -gl.s }, r_conj.conj())
    }

    /// Apply left action `G [x, y]ᵀ = [c x + s y, −conj(s) x + c y]ᵀ`.
    #[inline]
    pub fn apply_2(self, x: T, y: T) -> (T, T) {
        let nx = crate::Arithmetic::mul_add(self.s, y, x.scale(self.c));
        let ny = crate::Arithmetic::mul_add(-self.s.conj(), x, y.scale(self.c));
        (nx, ny)
    }

    /// Apply right action `[x, y] G = [c x − conj(s) y, s x + c y]`.
    #[inline]
    pub fn apply_2_right(self, x: T, y: T) -> (T, T) {
        let nx = crate::Arithmetic::mul_add(-self.s.conj(), y, x.scale(self.c));
        let ny = crate::Arithmetic::mul_add(self.s, x, y.scale(self.c));
        (nx, ny)
    }

    /// Left-multiply rows `(r1, r2)` across `cols` by `G`:
    /// `mat[[r1, r2], cols] <- G * mat[[r1, r2], cols]`.
    #[inline]
    pub fn apply_rows(
        self,
        mut mat: MatrixViewMut<'_, T>,
        r1: usize,
        r2: usize,
        cols: Range<usize>,
    ) {
        if self.is_identity() || cols.is_empty() || r1 == r2 {
            return;
        }
        let s = self.s;
        let neg_s_conj = -s.conj();
        let c = self.c;
        for col in cols {
            let x = mat[(r1, col)];
            let y = mat[(r2, col)];
            mat[(r1, col)] = crate::Arithmetic::mul_add(s, y, x.scale(c));
            mat[(r2, col)] = crate::Arithmetic::mul_add(neg_s_conj, x, y.scale(c));
        }
    }

    /// Right-multiply columns `(c1, c2)` across `rows` by `G`:
    /// `mat[rows, [c1, c2]] <- mat[rows, [c1, c2]] * G`.
    ///
    /// Note: to accumulate `Q <- Q * G^H` after a left row rotation `A <- G * A`, call
    /// `g.adjoint().apply_cols(q, r1, r2, 0..n)`.
    #[inline]
    pub fn apply_cols(
        self,
        mut mat: MatrixViewMut<'_, T>,
        c1: usize,
        c2: usize,
        rows: Range<usize>,
    ) {
        if self.is_identity() || rows.is_empty() || c1 == c2 {
            return;
        }
        let s = self.s;
        let neg_s_conj = -s.conj();
        let c = self.c;
        for row in rows {
            let x = mat[(row, c1)];
            let y = mat[(row, c2)];
            mat[(row, c1)] = crate::Arithmetic::mul_add(neg_s_conj, y, x.scale(c));
            mat[(row, c2)] = crate::Arithmetic::mul_add(s, x, y.scale(c));
        }
    }
}

/// Compute orthogonal Givens rotation and exact canonical `2 × 2` real Schur block
/// `G * [[a, b], [c, d]] * G^T = [[aa, bb], [cc, dd]]` following LAPACK `dlanv2`.
///
/// Guarantees either:
/// - Real eigenvalues: `cc == 0` (upper triangular), OR
/// - Complex conjugate pair: `aa == dd` (bitwise equal), `bb != 0`, `cc != 0`, and
///   `bb` and `cc` have strictly opposite signs.
pub fn lanv2_real_canonical<R: KernelReal>(
    mut a: R,
    mut b: R,
    mut c: R,
    mut d: R,
) -> (Givens<R>, R, R, R, R) {
    let half = R::from_f64(0.5);
    let four = R::from_f64(4.0);
    let eps = R::EPSILON;

    if a.is_nan() || b.is_nan() || c.is_nan() || d.is_nan() {
        let nan = R::from_f64(f64::NAN);
        return (Givens::new(nan, nan), nan, nan, nan, nan);
    }

    if c == R::ZERO {
        return (Givens::IDENTITY, a, b, R::ZERO, d);
    }
    if b == R::ZERO {
        return (Givens::new(R::ZERO, R::ONE), d, -c, R::ZERO, a);
    }
    let same_sign_bc = (b >= R::ZERO) == (c >= R::ZERO);
    if a == d && !same_sign_bc {
        return (Givens::IDENTITY, a, b, c, d);
    }

    // Power-of-two scaling prevents overflow in `a - d`, `b + c`, `a + d`, and `2×2`
    // similarity products when entries exceed `MAX / 8`, with zero mantissa rounding error.
    let max_abs = a.abs().max(b.abs()).max(c.abs()).max(d.abs());
    let eighth = R::from_f64(0.125);
    let rescale = if max_abs > R::MAX * eighth && max_abs.is_finite() {
        a *= eighth;
        b *= eighth;
        c *= eighth;
        d *= eighth;
        R::from_f64(8.0)
    } else {
        R::ONE
    };

    let mut temp = a - d;
    let p = half * temp;
    let ab = b.abs();
    let ac = c.abs();
    let bcmax = ab.max(ac);
    let bcmis = if same_sign_bc {
        ab.min(ac)
    } else {
        -ab.min(ac)
    };
    let scale = p.abs().max(bcmax);
    let z = KernelScalar::div_fast(p, scale) * p + KernelScalar::div_fast(bcmax, scale) * bcmis;

    if z >= four * eps * scale {
        // Real eigenvalues: compute exact upper-triangular entries and rotation.
        let root = scale.sqrt() * z.sqrt();
        let z_shifted = if p >= R::ZERO { p + root } else { p - root };
        a = d + z_shifted;
        d -= KernelScalar::div_fast(bcmax, z_shifted) * bcmis;
        let tau = c.hypot(z_shifted);
        let cs = KernelScalar::div_fast(z_shifted, tau);
        let sn = KernelScalar::div_fast(c, tau);
        b -= c;
        c = R::ZERO;
        return (
            Givens::new(cs, sn),
            a * rescale,
            b * rescale,
            c,
            d * rescale,
        );
    }

    // Complex conjugate or near-coincident real pair: equalize diagonal `a == d`.
    let safmn2 = if std::mem::size_of::<R>() <= 4 {
        // 2^floor(log2(f32::MIN_POSITIVE / f32::EPSILON) / 2) = 2^-52
        R::from_f64(f64::from_bits(((1023 - 52) as u64) << 52))
    } else {
        // 2^floor(log2(f64::MIN_POSITIVE / f64::EPSILON) / 2) = 2^-485
        R::from_f64(f64::from_bits(((1023 - 485) as u64) << 52))
    };
    let safmx2 = KernelScalar::div_fast(R::ONE, safmn2);

    let mut sigma = b + c;
    for _ in 0..20 {
        let sc = temp.abs().max(sigma.abs());
        if sc >= safmx2 {
            sigma *= safmn2;
            temp *= safmn2;
        } else if sc <= safmn2 && sc > R::ZERO {
            sigma *= safmx2;
            temp *= safmx2;
        } else {
            break;
        }
    }
    let p_scaled = half * temp;
    let tau = sigma.hypot(temp);
    if tau == R::ZERO {
        let mid = a.midpoint(d);
        return (
            Givens::IDENTITY,
            mid * rescale,
            b * rescale,
            c * rescale,
            mid * rescale,
        );
    }
    let mut cs = (half * (R::ONE + KernelScalar::div_fast(sigma.abs(), tau))).sqrt();
    let sn_mag = KernelScalar::div_fast(-p_scaled, tau * cs);
    let mut sn = if sigma >= R::ZERO { sn_mag } else { -sn_mag };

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

    let mid = a.midpoint(d);
    a = mid;
    d = mid;

    if c != R::ZERO {
        if b != R::ZERO {
            if (b >= R::ZERO) == (c >= R::ZERO) {
                // Actually real eigenvalues: compose a second rotation to zero `c`.
                let sab = b.abs().sqrt();
                let sac = c.abs().sqrt();
                let p_eig = if c >= R::ZERO {
                    sab * sac
                } else {
                    -(sab * sac)
                };
                let inv_tau = KernelScalar::div_fast(R::ONE, (b + c).abs().sqrt());
                a = mid + p_eig;
                d = mid - p_eig;
                b -= c;
                c = R::ZERO;
                let cs1 = sab * inv_tau;
                let sn1 = sac * inv_tau;
                let new_cs = cs * cs1 - sn * sn1;
                sn = cs * sn1 + sn * cs1;
                cs = new_cs;
            }
        } else {
            b = -c;
            c = R::ZERO;
            let old_cs = cs;
            cs = -sn;
            sn = old_cs;
        }
    }

    (
        Givens::new(cs, sn),
        a * rescale,
        b * rescale,
        c * rescale,
        d * rescale,
    )
}

/// Compute orthogonal Givens rotation standardizing real `2 × 2` block `[[a, b], [c, d]]`
/// into real Schur canonical form (LAPACK `dlanv2`).
///
/// Returns `(G, should_zero_subdiagonal)` for similarity transform `G * B * G^T`.
pub fn lanv2_real<R: KernelReal>(a: R, b: R, c: R, d: R) -> (Givens<R>, bool) {
    let (rot, _, _, cc, _) = lanv2_real_canonical(a, b, c, d);
    (rot, cc == R::ZERO)
}

/// Compute exact `2 × 2` symmetric Jacobi rotation `(c, s)` diagonalizing real symmetric
/// `[[m11, m12], [m12, m22]]` via `J^T * M * J` with `J = [[c, s], [-s, c]] = Givens::new(c, s)`.
///
/// Column 0 of `J` (`[c, -s]^T`) corresponds to the eigenvalue near `m11`, and column 1
/// (`[s, c]^T`) to the eigenvalue near `m22`.
#[inline]
pub fn sym_jacobi_2x2<R: KernelReal>(m11: R, m12: R, m22: R) -> Givens<R> {
    if m11.is_nan() || m12.is_nan() || m22.is_nan() {
        let nan = R::from_f64(f64::NAN);
        return Givens::new(nan, nan);
    }
    if m12 == R::ZERO {
        return Givens::IDENTITY;
    }
    let half = R::from_f64(0.5);
    let quarter_max = R::MAX * R::from_f64(0.25);
    let max_abs = m11.abs().max(m12.abs()).max(m22.abs());
    // Avoid overflow in `m22 - m11` and `2 * m12` when entries exceed `MAX / 4`.
    let (diff, two_m12) = if max_abs > quarter_max && max_abs.is_finite() {
        (m22 * half - m11 * half, m12)
    } else {
        (m22 - m11, R::from_f64(2.0) * m12)
    };
    let tau = KernelScalar::div_fast(diff, two_m12);
    let t_ang = if tau.is_finite() {
        if tau.abs() > quarter_max {
            KernelScalar::div_fast(half, tau)
        } else if tau >= R::ZERO {
            KernelScalar::div_fast(R::ONE, tau + R::ONE.hypot(tau))
        } else {
            KernelScalar::div_fast(-R::ONE, -tau + R::ONE.hypot(tau))
        }
    } else {
        KernelScalar::div_fast(half * two_m12, diff)
    };
    let c = KernelScalar::div_fast(R::ONE, R::ONE.hypot(t_ang));
    let s = t_ang * c;
    Givens::new(c, s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Complex;

    #[test]
    fn lartg_propagates_nan_inputs_instead_of_identity() {
        for (f, g) in [
            (f64::NAN, f64::NAN),
            (0.0_f64, f64::NAN),
            (f64::NAN, 0.0_f64),
            (f64::NAN, 1.0_f64),
        ] {
            let (rot, r) = Givens::lartg(f, g);
            assert!(
                rot.c.is_nan() && rot.s.is_nan() && r.is_nan(),
                "lartg({f}, {g}) must propagate NaN, got ({rot:?}, {r})"
            );
        }

        let (rot_c, r_c) =
            Givens::lartg(Complex::new(0.0_f64, 0.0), Complex::new(0.0_f64, f64::NAN));
        assert!(rot_c.c.is_nan() && rot_c.s.is_nan() && r_c.is_nan());
    }

    #[test]
    fn sym_jacobi_2x2_does_not_overflow_above_half_max() {
        let s = 0.8 * f64::MAX;
        let rot = sym_jacobi_2x2(-s, s, s);
        assert!(rot.c.is_finite() && rot.s.is_finite());
        assert!((rot.c * rot.c + rot.s * rot.s - 1.0).abs() < 1e-14);
        // Scale-invariant reference on [[-1, 1], [1, 1]].
        let expected = sym_jacobi_2x2(-1.0_f64, 1.0, 1.0);
        assert!((rot.c - expected.c).abs() < 1e-14);
        assert!((rot.s - expected.s).abs() < 1e-14);

        let s32 = 0.8 * f32::MAX;
        let rot32 = sym_jacobi_2x2(0.0_f32, s32, s32);
        let exp32 = sym_jacobi_2x2(0.0_f32, 1.0, 1.0);
        assert!((rot32.c - exp32.c).abs() < 1e-6);
        assert!((rot32.s - exp32.s).abs() < 1e-6);
    }

    #[test]
    fn lanv2_real_canonical_does_not_overflow_above_half_max() {
        // Real-eigenvalue 2x2 block with entries > MAX / 2 whose eigenvalues stay < MAX.
        let s = 0.4 * f64::MAX;
        let (rot, aa, bb, cc, dd) = lanv2_real_canonical(2.0 * s, s, s, -2.0 * s);
        assert!(rot.c.is_finite() && rot.s.is_finite());
        assert!(aa.is_finite() && bb.is_finite() && cc == 0.0 && dd.is_finite());
        let (erot, eaa, ebb, ecc, edd) = lanv2_real_canonical(2.0_f64, 1.0, 1.0, -2.0);
        assert!((rot.c - erot.c).abs() < 1e-14 && (rot.s - erot.s).abs() < 1e-14);
        assert!((aa / s - eaa).abs() < 1e-14);
        assert!((bb / s - ebb).abs() < 1e-14);
        assert_eq!(ecc, 0.0);
        assert!((dd / s - edd).abs() < 1e-14);

        // Complex-conjugate 2x2 block with entries > MAX / 2 (previously overflowed `a + d` and `b + c`).
        let s2 = 0.6 * f64::MAX;
        let (rot2, a2, b2, c2, d2) = lanv2_real_canonical(1.25 * s2, s2, -s2, s2);
        assert!(rot2.c.is_finite() && rot2.s.is_finite());
        assert!(a2.is_finite() && b2.is_finite() && c2.is_finite() && d2.is_finite());
        assert_eq!(a2, d2);
        assert!(b2 * c2 < 0.0);
    }
}
