//! Conservative magnitude checks for kernels that can scale before or after a dot product.

use crate::ProductAccumulator;
use crate::{KernelReal, KernelScalar};

/// Operand range for a scaled dot product in working precision.
///
/// Use the same bounds for **both** inputs. A value outside this range
/// signals that the kernel may need wider intermediates. Passing the check
/// does not guarantee relative accuracy under cancellation.
#[derive(Clone, Copy, Debug)]
pub struct ProductBounds<R> {
    lower: R,
    upper: R,
}

impl<R: KernelReal> ProductBounds<R> {
    /// Bound both `alpha * dot(a, b)` and `dot(alpha * a, b)` for up to
    /// `depth` products, accounting for the Cartesian terms of complex values.
    /// Non-finite or subnormal scale components force the extended-range path.
    #[inline]
    pub fn for_dot<T: KernelScalar<Real = R>>(alpha: T, depth: usize) -> Self {
        let mut min_scale = R::ONE;
        let mut max_scale = R::ONE;
        for component in [alpha.real().abs(), alpha.imag().abs()] {
            if component != R::ZERO {
                if !component.is_normal() {
                    return Self {
                        lower: R::ONE,
                        upper: R::ZERO,
                    };
                }
                min_scale = min_scale.min(component);
                max_scale = max_scale.max(component);
            }
        }
        // Each nonzero triple product must remain normal. Reserve headroom
        // for the whole sum, not just one term, before and after scaling.
        Self {
            lower: (R::MIN_POSITIVE / min_scale).sqrt(),
            upper: (R::MAX / R::from_f64(depth.max(1) as f64) / max_scale).sqrt()
                * R::from_f64(0.25),
        }
    }

    /// Check both components. The comparisons are independent so contiguous
    /// matrix scans can test several elements per instruction.
    #[inline]
    pub fn contains<T: KernelScalar<Real = R>>(&self, value: T) -> bool {
        // An empty interval forces the extended-range path, even for zeros.
        if self.lower > self.upper {
            return false;
        }

        // Nonnegative IEEE bits sort as unsigned integers, with infinity and
        // NaNs above every finite upper bound. Subtracting the lower bound
        // folds both comparisons into one. Smaller magnitudes wrap past the
        // span, except that we always allow zero in a valid interval.
        macro_rules! contains_components {
            ($float:ty) => {{
                let bits = |x: R| (x.to_f64() as $float).to_bits();
                let lower = bits(self.lower);
                let span = bits(self.upper).wrapping_sub(lower);
                let inside = |v: R| {
                    let magnitude = bits(v.abs());
                    (magnitude == 0) | (magnitude.wrapping_sub(lower) <= span)
                };
                inside(value.real()) & inside(value.imag())
            }};
        }

        // KernelReal is sealed to f32 and f64. Use the native lane width for
        // each precision. Finite f32 values round trip through f64 exactly.
        if size_of::<R>() == size_of::<f32>() {
            contains_components!(f32)
        } else {
            contains_components!(f64)
        }
    }
}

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
                        let expected = bounds.lower <= bounds.upper
                            && (x == 0.0 || (bounds.lower..=bounds.upper).contains(&x.abs()));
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
                    for limit in [bounds.lower, bounds.upper] {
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
