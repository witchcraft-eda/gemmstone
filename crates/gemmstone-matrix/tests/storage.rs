//! Integration tests for packed and padded `Mat` and `Col` storage construction, resizing, and
//! allocation failure handling.

use gemmstone_core::{MatrixView, VectorView};
use gemmstone_matrix::{Col, Mat, ShapeError, mat};

#[test]
fn packed_buffers_require_exactly_the_logical_entries() {
    for len in [3, 5] {
        let expected = ShapeError::LengthMismatch {
            expected: 4,
            actual: len,
        };

        assert_eq!(
            Mat::from_row_major_vec(2, 2, vec![0; len]),
            Err(expected.clone())
        );
        assert_eq!(Mat::from_col_major_vec(2, 2, vec![0; len]), Err(expected));
    }

    let padded = Mat::<f64>::zeros_col_major_padded(2, 2, 4).unwrap();
    let (layout, buffer) = padded.clone().into_parts();
    assert_eq!(Mat::from_parts(layout, buffer).unwrap(), padded);
}

#[test]
fn literals_move_non_copy_values_once_in_row_order() {
    let mut index = 0;
    let mut next = || {
        index += 1;
        index.to_string()
    };

    let matrix = mat![[next(), next(), next()], [next(), next(), next()]];
    assert_eq!(index, 6);
    assert_eq!(
        matrix.as_col_major_slice().unwrap(),
        ["1", "4", "2", "5", "3", "6"]
    );

    let empty: Mat<f64> = mat![[], []];
    assert_eq!(empty.shape(), (2, 0));
}

#[test]
fn invalid_resize_preserves_the_original_storage() {
    let mut matrix = mat![[1.0_f64, 2.0], [3.0, 4.0]];
    let original = matrix.clone();
    let capacity = matrix.capacity();

    let result = matrix.try_resize_with(usize::MAX, 2, |_, _| unreachable!());
    assert!(matches!(result, Err(ShapeError::DimensionOverflow { .. })));

    let elements = isize::MAX as usize / size_of::<f64>() + 1;
    let result = matrix.try_resize_with(elements, 1, |_, _| unreachable!());
    assert_eq!(result, Err(ShapeError::AllocationFailed { elements }));
    assert_eq!(matrix, original);
    assert_eq!(matrix.capacity(), capacity);

    matrix.try_resize_with(1, 3, |_, j| j as f64).unwrap();
    assert_eq!(matrix, mat![[0., 1., 2.]]);
    assert_eq!(matrix.capacity(), capacity);
}

#[test]
fn failed_view_copies_preserve_existing_storage() {
    let elements = isize::MAX as usize / size_of::<f64>() + 1;
    let expected = ShapeError::AllocationFailed { elements };
    let vector = VectorView::from_strided(&[1.0_f64], elements, 0).unwrap();
    let view = vector.as_matrix();

    let mut col = Col::from_vec(vec![2., 3.]);
    let mut mat = mat![[4., 5.]];

    assert_eq!(Col::try_from_view(vector), Err(expected.clone()));
    assert_eq!(Mat::try_from_view(view), Err(expected.clone()));
    assert_eq!(col.try_resize_and_copy_from(vector), Err(expected.clone()));
    assert_eq!(mat.try_resize_and_copy_from(view), Err(expected));
    assert_eq!(col.as_slice(), [2., 3.]);
    assert_eq!(mat, mat![[4., 5.]]);
}

#[test]
fn oversized_outputs_fail_even_for_empty_inputs() {
    let elements = isize::MAX as usize / size_of::<f64>() + 1;
    let expected = ShapeError::AllocationFailed { elements };
    let left = MatrixView::<f64>::from_col_major(&[], elements, 0).unwrap();
    let right = MatrixView::from_row_major(&[], 0, 1).unwrap();

    assert_eq!(Mat::try_mul_views(left, right), Err(expected.clone()));
    assert_eq!(
        Mat::try_mul_view_vec(left, VectorView::from_slice(&[])),
        Err(expected.clone())
    );
    assert_eq!(
        Mat::<f64>::zeros_padded(1, 1, elements),
        Err(expected.clone())
    );
    assert_eq!(
        Mat::<f64>::zeros_col_major_padded(1, 1, elements),
        Err(expected.clone())
    );
    assert_eq!(Col::<f64>::try_zeros(elements), Err(expected));
}
