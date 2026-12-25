//! Integration tests verifying fixed-size LU rejects mismatched workspace and vector dimensions
//! before modifying output buffers.

use gemmstone_fixed::{Lu, SolveError};
#[test]
fn reject_mismatched_workspace_and_vectors_before_writing() {
    let a = [[2.0_f64, 0.0], [0.0, 4.0]];
    assert!(matches!(
        Lu::factorize(a, [0.; 1], [0; 2]),
        Err(SolveError::DimensionMismatch)
    ));
    assert!(matches!(
        Lu::factorize(a, [0.; 2], [0; 1]),
        Err(SolveError::DimensionMismatch)
    ));
    let lu = Lu::factorize(a, [0.; 2], [0; 2]).unwrap();
    let mut out = [9.; 2];
    assert_eq!(
        lu.solve(&[1.], &mut out),
        Err(SolveError::DimensionMismatch)
    );
    assert_eq!(
        lu.solve(&[1., 2.], &mut out[..1]),
        Err(SolveError::DimensionMismatch)
    );
    assert_eq!(out, [9.; 2]);
}
