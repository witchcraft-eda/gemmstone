//! Conservative magnitude checks for kernels that can scale before or after a dot product.

pub use broomstick_core::ProductBounds;

use crate::KernelScalar;
use crate::ProductAccumulator;

/// Check whether a scaled dot product needs exponent-range protection.
/// Unit scaling preserves the ordinary working-precision reduction path.
#[inline]
pub fn needs_extended<T: KernelScalar, A: KernelScalar<Real = T::Real>>(
    alpha: T,
    depth: usize,
    mut values: impl Iterator<Item = A>,
    mut x: impl Iterator<Item = T>,
) -> bool {
    if alpha == T::ONE || alpha == -T::ONE {
        return false;
    }
    let bounds = ProductBounds::for_dot(alpha, depth);
    !alpha.is_finite() || values.any(|v| !bounds.contains(v)) || x.any(|v| !bounds.contains(v))
}

/// Accumulate products before they can overflow or underflow when folded into
/// a coefficient. For infinite alpha the order is explicitly alpha * (A * x).
#[inline]
pub fn add_entry<T: KernelScalar>(sum: &mut ProductAccumulator<T>, alpha: T, v: T, x: T) {
    if alpha.is_finite() {
        sum.add_triple_product(alpha, v, x);
    } else {
        sum.add_product(v, x);
    }
}

/// Round an extended row once. Nonfinite scales are applied after the dot product.
#[inline]
pub fn finish_row<T: KernelScalar>(sum: ProductAccumulator<T>, alpha: T) -> T {
    let value = sum.rounded();
    if alpha.is_finite() {
        value
    } else {
        alpha * value
    }
}

/// Evaluate a scaled row with extended-range products before rounding.
pub fn extended_row<T: KernelScalar>(alpha: T, entries: impl Iterator<Item = (T, T)>) -> T {
    let mut sum = ProductAccumulator::new();
    for (v, x) in entries {
        add_entry(&mut sum, alpha, v, x);
    }
    finish_row(sum, alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Complex;

    macro_rules! check_boundaries {
        ($name:ident, $float:ty) => {
            #[test]
            fn $name() {
                let tiny = <$float>::from_bits(1);
                for alpha in [
                    0.75,
                    -8.0,
                    <$float>::MIN_POSITIVE,
                    <$float>::MAX,
                    tiny,
                    <$float>::NAN,
                ] {
                    let bounds = ProductBounds::for_dot(alpha, 257);
                    let check = |x: $float| {
                        let expected = bounds.lower() <= bounds.upper()
                            && (x == 0.0 || (bounds.lower()..=bounds.upper()).contains(&x.abs()));
                        assert_eq!(bounds.contains(x), expected, "{alpha:?}, {x:?}");
                        assert_eq!(bounds.contains(Complex::new(0.0, x)), expected);
                    };
                    for x in [
                        0.0,
                        tiny,
                        <$float>::MIN_POSITIVE,
                        <$float>::MAX,
                        <$float>::INFINITY,
                        <$float>::NAN,
                    ] {
                        check(x);
                        check(-x);
                    }
                    for limit in [bounds.lower(), bounds.upper()] {
                        for x in [limit.next_down(), limit, limit.next_up()] {
                            check(x);
                            check(-x);
                        }
                    }
                }
            }
        };
    }

    check_boundaries!(f32_matches_float_comparisons_at_boundaries, f32);
    check_boundaries!(f64_matches_float_comparisons_at_boundaries, f64);

    #[test]
    fn scaling_and_depth_change_the_safe_band() {
        let bounds = ProductBounds::for_dot(0.25_f64, 8);
        assert!(bounds.contains(0.0));
        assert!(bounds.contains(Complex::new(-1.0, 0.0)));
        assert!(!bounds.contains(6e153));
        assert!(!bounds.contains(Complex::new(1.0, f64::NAN)));
        let tiny = ProductBounds::for_dot(2.0_f64.powi(-76), 4);
        assert!(!tiny.contains(2.0_f64.powi(-500)));
        assert!(!ProductBounds::for_dot(f32::INFINITY, 1).contains(0.0_f32));
        assert!(!ProductBounds::for_dot(f32::from_bits(1), 1).contains(1.0_f32));
    }
}
