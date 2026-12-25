//! Kernel-supported storage types and working-precision arithmetic.
use broomstick_complex::{Complex, ComplexFactor};
use broomstick_core::{Arithmetic, Float};
use broomstick_sum::ProductElement;

mod private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl<R: super::KernelReal> Sealed for super::Complex<R> {}
}

/// The four scalar representations supported by the linear algebra kernels.
///
/// Generic arithmetic can instead use [`broomstick_core::Field`]. This sealed
/// bound also guarantees dispatch support and an extended-range reduction.
///
/// ```compile_fail
/// use gemmstone_core::KernelScalar;
/// fn product<T: broomstick_core::Field>(x: T, y: T) -> T {
///     KernelScalar::mul_fast(x, y)
/// }
/// ```
pub trait KernelScalar: private::Sealed + Arithmetic<Real: KernelReal> + ProductElement {
    /// `true` for real kernel scalars (`f32`, `f64`), `false` for complex (`Complex32`, `Complex64`).
    const IS_REAL: bool;

    /// Construct a scalar from real and imaginary components (ignoring `im` for real scalars).
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self;

    /// Direct product for inner loops. Prefer `*` for complex values near overflow.
    fn mul_fast(self, rhs: Self) -> Self;

    /// Working-precision quotient, using Smith's formula for complex values.
    fn div_fast(self, rhs: Self) -> Self;
}

/// The two supported real kernel precisions.
pub trait KernelReal: Float + private::Sealed + ComplexFactor {
    /// `true` for `f32`, `false` for `f64`.
    const IS_F32: bool;
}
impl KernelReal for f32 {
    const IS_F32: bool = true;
}
impl KernelReal for f64 {
    const IS_F32: bool = false;
}

impl<T: KernelReal> KernelScalar for T {
    const IS_REAL: bool = true;

    #[inline]
    fn from_real_imag(re: Self::Real, _im: Self::Real) -> Self {
        re
    }

    #[inline]
    fn mul_fast(self, rhs: Self) -> Self {
        self * rhs
    }

    #[inline]
    fn div_fast(self, rhs: Self) -> Self {
        self / rhs
    }
}

impl<T: KernelReal> KernelScalar for Complex<T> {
    const IS_REAL: bool = false;

    #[inline]
    fn from_real_imag(re: Self::Real, im: Self::Real) -> Self {
        Complex { re, im }
    }

    #[inline]
    fn mul_fast(self, rhs: Self) -> Self {
        let re = self.re.mul_add(rhs.re, -(self.im * rhs.im));
        let im = self.re.mul_add(rhs.im, self.im * rhs.re);
        Complex { re, im }
    }

    #[inline]
    fn div_fast(self, rhs: Self) -> Self {
        let (mut a, mut b) = (self.re, self.im);
        let (mut c, mut d) = (rhs.re, rhs.im);

        let half = T::from_f64(0.5);
        let half_max = T::MAX * half;
        let ab = a.abs().max(b.abs());
        let cd = c.abs().max(d.abs());
        if !ab.is_finite() || !cd.is_finite() {
            return self / rhs;
        }

        // A purely real or imaginary divisor needs no cross products.
        // Halving both components when only one is huge can erase an
        // exactly representable subnormal in the other component.
        if d == T::ZERO && c != T::ZERO {
            return Complex::new(a / c, b / c);
        }
        if c == T::ZERO && d != T::ZERO {
            return Complex::new(b / d, -a / d);
        }

        let mut post_scale = T::ONE;
        if cd > half_max {
            a *= half;
            b *= half;
            c *= half;
            d *= half;
        } else if ab > half_max {
            a *= half;
            b *= half;
            post_scale = T::ONE + T::ONE;
        }

        let out = if c.abs() >= d.abs() {
            let r = d / c;
            let denom = d.mul_add(r, c);
            let br = b * r;
            let ar = a * r;
            if r == T::ZERO
                || !r.is_finite()
                || denom.abs() < T::MIN_POSITIVE
                || (b != T::ZERO && br.abs() < T::MIN_POSITIVE)
                || (a != T::ZERO && ar.abs() < T::MIN_POSITIVE)
            {
                return self / rhs;
            }
            Complex {
                re: b.mul_add(r, a) / denom,
                im: (-a).mul_add(r, b) / denom,
            }
        } else {
            let r = c / d;
            let denom = c.mul_add(r, d);
            let ar = a * r;
            let br = b * r;
            if r == T::ZERO
                || !r.is_finite()
                || denom.abs() < T::MIN_POSITIVE
                || (a != T::ZERO && ar.abs() < T::MIN_POSITIVE)
                || (b != T::ZERO && br.abs() < T::MIN_POSITIVE)
            {
                return self / rhs;
            }
            Complex {
                re: a.mul_add(r, b) / denom,
                im: b.mul_add(r, -a) / denom,
            }
        };

        if post_scale != T::ONE {
            Complex {
                re: out.re * post_scale,
                im: out.im * post_scale,
            }
        } else {
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_division_handles_infinite_denominators() {
        fn check<T: KernelReal>() {
            let one = Complex::new(T::ONE, T::ZERO);
            for z in [
                Complex::new(T::INFINITY, T::ONE),
                Complex::new(T::ONE, -T::INFINITY),
            ] {
                assert_eq!(one.div_fast(z), one / z);
            }
            assert_eq!(T::ONE.div_fast(T::INFINITY), T::ZERO);
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn complex_field_fma_and_smith_div() {
        let a = Complex::from_cartesian(3.0_f64, 4.0);
        let b = Complex::from_cartesian(1.0_f64, -2.0);
        let c = Complex::from_cartesian(5.0_f64, 6.0);
        let ma = Arithmetic::mul_add(a, b, c);
        assert_eq!(ma, Complex::from_cartesian(16.0, 4.0));

        let big = Complex::from_cartesian(1e200_f64, 1e200);
        let q = KernelScalar::div_fast(Complex::from_cartesian(2.0e200_f64, 0.0), big);
        assert!((q.re - 1.0).abs() < 1e-14);
        assert!((q.im + 1.0).abs() < 1e-14);

        let near_max = Complex::from_cartesian(0.75 * f64::MAX, 0.75 * f64::MAX);
        let one = KernelScalar::div_fast(near_max, near_max);
        assert!(
            (one.re - 1.0).abs() < 1e-14 && one.im.abs() < 1e-14,
            "got {one:?}"
        );

        let near_max32 = Complex::from_cartesian(0.75 * f32::MAX, 0.75 * f32::MAX);
        let one32 = KernelScalar::div_fast(near_max32, near_max32);
        assert!(
            (one32.re - 1.0).abs() < 1e-6 && one32.im.abs() < 1e-6,
            "got {one32:?}"
        );

        let q_num = KernelScalar::div_fast(near_max, Complex::from_cartesian(2.0, 2.0));
        assert!((q_num.re - 0.375 * f64::MAX).abs() / f64::MAX < 1e-14);
        assert!(q_num.im.abs() < 1e-14);

        let q1 = KernelScalar::div_fast(
            Complex::from_cartesian(10.0_f64, 0.0),
            Complex::from_cartesian(3.0, 4.0),
        );
        assert!((q1.re - 1.2).abs() < 1e-15);
        assert!((q1.im + 1.6).abs() < 1e-15);

        let q2 = KernelScalar::div_fast(
            Complex::from_cartesian(10.0_f64, 0.0),
            Complex::from_cartesian(4.0, 3.0),
        );
        assert!((q2.re - 1.6).abs() < 1e-15);
        assert!((q2.im + 1.2).abs() < 1e-15);
    }

    #[test]
    fn complex_div_fast_avoids_baudin_smith_underflow() {
        let num = Complex::new(0.0_f64, 1e-250);
        let den = Complex::new(1e-200_f64, 1e-320);
        let q = KernelScalar::div_fast(num, den);
        let exact = num / den;
        // `1e-320_f64` is subnormal (~9.9998887e-321), so compare against the exact quotient.
        assert!(q.re > 0.9e-170 && q.re < 1.1e-170, "got {q:?}");
        assert!((q.re - exact.re).abs() <= 1e-13 * exact.re.abs());
        assert!((q.im - exact.im).abs() <= 1e-13 * exact.im.abs());

        // Also check `checked_div_field` does not falsely report OutOfRange.
        let checked = crate::checked_div_field(num, den).unwrap();
        assert_eq!(checked, q);

        // And the symmetric `|c| < |d|` branch plus `r == 0` underflow branch.
        let num2 = Complex::new(1e-250_f64, 0.0);
        let den2 = Complex::new(1e-320_f64, 1e-200);
        let exact2 = num2 / den2;
        let q2 = crate::checked_div_field(num2, den2).unwrap();
        assert!(q2.re > 0.9e-170 && q2.re < 1.1e-170, "got {q2:?}");
        assert!((q2.re - exact2.re).abs() <= 1e-13 * exact2.re.abs());
        assert!((q2.im - exact2.im).abs() <= 1e-13 * exact2.im.abs());

        let num3 = Complex::new(0.0_f64, 1e250);
        let den3 = Complex::new(1e100_f64, 1e-250);
        let q3 = crate::checked_div_field(num3, den3).unwrap();
        assert!((q3.re - 1e-200).abs() / 1e-200 < 1e-13, "got {q3:?}");
        assert!((q3.im - 1e150).abs() / 1e150 < 1e-13, "got {q3:?}");
    }
}
