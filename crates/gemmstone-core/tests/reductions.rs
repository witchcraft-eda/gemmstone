//! Integration tests for strided Hermitian dot products and overflow-safe Euclidean norms.

use gemmstone_core::{
    Accuracy, Complex64, SolveError, VectorView,
    reduction::{dot, norm2},
};

#[test]
fn hermitian_products_respect_logical_order_and_skip_padding() {
    let c = Complex64::from_cartesian;
    let data = [c(0., 4.), c(f64::NAN, f64::INFINITY), c(3., 0.)];
    let weights = [c(2., 0.), c(1., 0.)];
    let x = VectorView::from_strided_with_origin(&data, 2, 2, -2).unwrap();
    let y = VectorView::from_slice(&weights);
    for policy in [Accuracy::Fast, Accuracy::Compensated, Accuracy::Extended] {
        assert_eq!(dot(x, y, policy).unwrap(), c(6., -4.));
        assert_eq!(norm2(x, policy), 5.);
    }
}

#[test]
fn checked_dot_distinguishes_shape_input_and_overflow() {
    let x = VectorView::from_slice(&[f64::MAX]);
    let y = VectorView::from_slice(&[2.]);
    for policy in [Accuracy::Fast, Accuracy::Compensated, Accuracy::Extended] {
        assert!(matches!(
            dot(x, VectorView::from_slice(&[]), policy),
            Err(SolveError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            dot(x, VectorView::from_slice(&[f64::NAN]), policy),
            Err(SolveError::NonFinite)
        ));
        assert!(matches!(dot(x, y, policy), Err(SolveError::OutOfRange)));
    }
}
