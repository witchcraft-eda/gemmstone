//! Integration tests for dense matrix storage ownership, layout transfer, and strided validation.

use gemmstone_core::LayoutError;
use gemmstone_core::{Layout, ShapeError};
use gemmstone_dense::Mat;

#[test]
fn transfer_retains_allocation_layout_and_padding() {
    for mut matrix in [
        Mat::<f64>::zeros(2, 3),
        Mat::zeros_col_major(2, 3),
        Mat::zeros_padded(2, 3, 7).unwrap(),
        Mat::zeros_col_major_padded(2, 3, 4).unwrap(),
    ] {
        matrix.as_buffer_mut().fill(-1.);
        matrix[(1, 2)] = 7.;
        let ptr = matrix.as_buffer().as_ptr();
        let physical = matrix.as_buffer().to_vec();
        let layout = matrix.layout();
        let (descriptor, data) = matrix.into_parts();
        assert_eq!(data.as_ptr(), ptr);
        let rebuilt = Mat::from_parts(descriptor, data).unwrap();
        assert_eq!(rebuilt.as_buffer().as_ptr(), ptr);
        assert_eq!(rebuilt.layout(), layout);
        assert_eq!(rebuilt.as_buffer(), physical);
        assert_eq!(rebuilt[(1, 2)], 7.);
    }
}

#[test]
fn adopting_storage_requires_disjoint_in_bounds_nonnegative_offsets() {
    let data = || vec![0.; 4].into_boxed_slice();
    let layout = Layout::strided(2, 2, 1, 1).unwrap();
    assert_eq!(
        Mat::from_layout(layout, data()).unwrap_err(),
        ShapeError::Layout(LayoutError::OverlappingElements)
    );
    assert!(Mat::from_layout(Layout::strided(2, 2, 3, 1).unwrap(), data()).is_err());
    assert_eq!(
        Mat::from_layout(Layout::strided(2, 2, -2, 1).unwrap(), data()).unwrap_err(),
        ShapeError::Layout(LayoutError::NegativeOffset)
    );
}
