//! Integration tests for checked real and complex scaling and rescaling operations.

use gemmstone_core::{Complex, SolveError, checked_div_scale, checked_mul_scale, rescale_field};

#[test]
fn surviving_component_cannot_mask_loss_of_the_other() {
    let tiny = f64::from_bits(1);
    for value in [
        Complex::new(1., tiny),
        Complex::new(tiny, 1.),
        Complex::new(1., 3. * tiny),
    ] {
        assert_eq!(checked_div_scale(value, 2.), Err(SolveError::OutOfRange));
        assert_eq!(checked_mul_scale(value, 0.5), Err(SolveError::OutOfRange));
        assert_eq!(rescale_field(value, 1., 2.), Err(SolveError::OutOfRange));
    }
    let extreme = Complex::new(f64::MAX, tiny);
    assert_eq!(checked_div_scale(extreme, 1.).unwrap(), extreme);
    assert_eq!(
        gemmstone_core::KernelScalar::div_fast(extreme, Complex::new(0., 1.)),
        Complex::new(tiny, -f64::MAX)
    );
    let exact = Complex::new(1., 2. * tiny);
    assert_eq!(
        checked_div_scale(exact, 2.).unwrap(),
        Complex::new(0.5, tiny)
    );
    assert_eq!(rescale_field(exact, f64::MAX, f64::MAX).unwrap(), exact);
}

#[test]
fn out_of_range_ratios_can_still_produce_normal_answers() {
    let lo = f64::MIN_POSITIVE;
    let hi = 2.0_f64.powi(1000);
    assert_eq!(rescale_field(hi, lo, hi).unwrap(), lo);
    assert_eq!(rescale_field(lo, hi, lo).unwrap(), hi);
    assert_eq!(rescale_field(hi, 0., lo).unwrap(), 0.);
    assert_eq!(
        rescale_field(hi, f64::INFINITY, 1.),
        Err(SolveError::NonFinite)
    );
}
