use super::schur::small_householder_qr_tall_in_place;
use super::{GcroDr, GcroDrOptions};
use alloc::vec;
use gemmstone_core::{
    Accum, Complex, Executor, IdentityPreconditioner, LANE_ALIGN, LinOp, Magnitude, MemBuffer,
    MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_matrix::Mat;

#[test]
fn options_validation_enforces_invariants() {
    assert!(GcroDrOptions::<f64>::default().validate().is_ok());

    let bad_sub = GcroDrOptions::<f64>::default()
        .with_subspace_dim(0)
        .with_recycle_dim(0);
    assert!(matches!(
        bad_sub.validate(),
        Err(SolveError::InvalidOption {
            name: "subspace_dim",
            ..
        })
    ));

    let bad_rec = GcroDrOptions::<f64>::default()
        .with_subspace_dim(10)
        .with_recycle_dim(10);
    assert!(matches!(
        bad_rec.validate(),
        Err(SolveError::InvalidOption {
            name: "recycle_dim",
            ..
        })
    ));

    let bad_rtol = GcroDrOptions::<f64>::default().with_rtol(-1.0);
    assert!(matches!(
        bad_rtol.validate(),
        Err(SolveError::InvalidOption { name: "rtol", .. })
    ));
}

#[test]
fn small_qr_tall_satisfies_orthonormality_and_factorization() {
    let rows = 6usize;
    let cols = 5usize;
    let mut a = vec![Complex::<f64>::ZERO; rows * cols];

    for c in 0..cols {
        for r in 0..rows {
            a[c * rows + r] = Complex::new(
                ((r + 1) as f64) * 0.7 - ((c + 1) as f64) * 0.3,
                ((r * c + 1) as f64) * 0.25,
            );
        }
    }

    let mut q = vec![Complex::<f64>::ZERO; rows * cols];
    let mut r = vec![Complex::<f64>::ZERO; cols * cols];
    let qr_req = StackReq::new_aligned::<Complex<f64>>(rows * cols, LANE_ALIGN)
        .and(StackReq::new_aligned::<Complex<f64>>(
            rows * cols,
            LANE_ALIGN,
        ))
        .and(StackReq::new::<f64>(cols));
    let mut qr_buf = MemBuffer::new(qr_req);

    small_householder_qr_tall_in_place(&a, rows, cols, &mut q, &mut r, MemStack::new(&mut qr_buf));

    for i in 0..cols {
        for j in 0..cols {
            let mut dot = Complex::<f64>::ZERO;
            for row in 0..rows {
                dot += q[i * rows + row].conj() * q[j * rows + row];
            }
            let expected = if i == j {
                Complex::<f64>::ONE
            } else {
                Complex::<f64>::ZERO
            };
            assert!((dot - expected).abs() < 1e-13);
        }
    }

    for c in 0..cols {
        for row in 0..rows {
            let mut prod = Complex::<f64>::ZERO;
            for k in 0..=c {
                prod += q[k * rows + row] * r[c * cols + k];
            }
            assert!((prod - a[c * rows + row]).abs() < 1e-13);
        }
    }
}

#[test]
fn small_system_converges_and_builds_subspace() {
    let a = Mat::from_row_major_vec(
        4,
        4,
        vec![
            4.0_f64, 1.0, 0.0, 0.2, -0.5, 5.0, 0.8, 0.0, 0.0, -0.4, 3.0, 0.5, 0.1, 0.0, -0.3, 6.0,
        ],
    )
    .unwrap();
    let precond = IdentityPreconditioner::new(4);
    let rhs = [1.0_f64, -2.0, 3.0, 0.5];

    let mut solver = GcroDr::new(
        GcroDrOptions::default()
            .with_subspace_dim(4)
            .with_recycle_dim(2)
            .with_rtol(1e-12),
    );

    let (x, outcome) = solver
        .solve_with_outcome(&a, &precond, VectorView::from_slice(&rhs), Executor::Seq)
        .unwrap();

    assert!(outcome.is_converged());
    assert!(outcome.residual() < 1e-11);
    // `a` has smallest real eigenvalue ~3.0 followed by a complex conjugate pair ~4.5 +/- 0.5i,
    // so `recycle_dim = 2` expands cleanly to `k_eff = 3 < subspace_dim = 4`.
    assert!(solver.recycled_dim() > 0 && solver.recycled_dim() <= 3);

    let mut check = [0.0_f64; 4];
    let mut buf = MemBuffer::new(a.apply_scratch_req(Executor::Seq));
    a.apply(
        x.view(),
        VectorViewMut::from_slice(&mut check),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    for i in 0..4 {
        assert!((check[i] - rhs[i]).abs() < 1e-11);
    }
}
