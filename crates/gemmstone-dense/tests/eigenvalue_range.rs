//! Integration tests verifying Schur and QZ eigenvalues stay finite near floating-point overflow.

use gemmstone_dense::{Executor::Seq, Mat, MemBuffer, MemStack, Qz, Schur};

fn large_pair() -> Mat<f64> {
    Mat::from_row_major_vec(2, 2, vec![1e308, -1e307, 1e307, 1e308]).unwrap()
}

#[test]
fn real_schur_eigenvalues_stay_finite() {
    let mut mem = MemBuffer::new(Schur::<f64>::compute_scratch_req(2, Seq));
    let eig = Schur::compute(large_pair().view(), Seq, MemStack::new(&mut mem))
        .unwrap()
        .eigenvalues();
    assert_eq!(eig[0].im, -eig[1].im);
    assert!(
        eig.iter()
            .all(|v| (v.re / 1e308 - 1.).abs() < 1e-14 && (v.im.abs() / 1e307 - 1.).abs() < 1e-14),
        "{eig:?}"
    );
}

#[test]
fn qz_eigenvalues_stay_finite() {
    let mut mem = MemBuffer::new(Qz::<f64>::compute_scratch_req(2, Seq));
    let eig = Qz::compute(
        large_pair().view(),
        Mat::identity(2).view(),
        Seq,
        MemStack::new(&mut mem),
    )
    .unwrap()
    .finite_eigenvalues(0.0);
    assert_eq!(eig.len(), 2);
    assert_eq!(eig[0].im, -eig[1].im);
    assert!(
        eig.iter()
            .all(|v| (v.re / 1e308 - 1.).abs() < 1e-14 && (v.im.abs() / 1e307 - 1.).abs() < 1e-14),
        "{eig:?}"
    );
}
