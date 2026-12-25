//! Integration tests for Arnoldi decomposition and shift-invert eigenpair solvers.

use gemmstone_core::{
    Accum, Complex, Executor, IdentityPreconditioner, LinOp, Magnitude, MemBuffer, MemStack,
    Preconditioner, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{
    Arnoldi, ShiftInvertOptions, shift_invert_eigenpair, shift_invert_eigenpair_with_inverse,
};
use gemmstone_matrix::Mat;

#[test]
fn arnoldi_decomposition_satisfies_exact_krylov_relation_and_orthonormality() {
    let n = 8usize;
    let a = Mat::from_fn(n, n, |r, c| {
        if r == c {
            (r as f64) + 1.5
        } else if r + 1 == c {
            -0.4
        } else if c + 1 == r {
            0.7
        } else if r == 0 && c == n - 1 {
            0.25
        } else {
            0.0
        }
    });
    let v0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7).sin() + 0.3).collect();
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let decomp = Arnoldi::decompose(&a, VectorView::from_slice(&v0), 5, Executor::Seq, &mut buf)
        .expect("arnoldi");
    assert_eq!(decomp.nrows(), n);
    assert_eq!(decomp.steps(), 5);
    assert!(!decomp.invariant_subspace());

    let v = decomp.basis();
    let h = decomp.hessenberg();

    // 1. Check `V_{k+1}^T V_{k+1} == I_{k+1}`.
    for i in 0..=5 {
        for j in 0..=5 {
            let dot: f64 = (0..n).map(|r| v[(r, i)] * v[(r, j)]).sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((dot - want).abs() < 1e-13, "orthogonality ({i},{j}): {dot}");
        }
    }

    // 2. Check `A V_k == V_{k+1} H_bar`.
    for j in 0..5 {
        for r in 0..n {
            let av: f64 = (0..n).map(|c| a[(r, c)] * v[(c, j)]).sum();
            let vh: f64 = (0..=5).map(|i| v[(r, i)] * h[(i, j)]).sum();
            assert!(
                (av - vh).abs() < 1e-13,
                "Arnoldi relation ({r},{j}): {av} vs {vh}"
            );
        }
    }

    // 3. Invariant subspace detection on a block-diagonal 2D Krylov subspace.
    let block = Mat::from_row_major_vec(
        4,
        4,
        vec![
            2.0_f64, 1.0, 0.0, 0.0, //
            0.0, 3.0, 0.0, 0.0, //
            0.0, 0.0, 5.0, 1.0, //
            0.0, 0.0, 0.0, 6.0, //
        ],
    )
    .unwrap();
    let seed = [1.0_f64, 0.5, 0.0, 0.0];
    let inv_d = Arnoldi::decompose(
        &block,
        VectorView::from_slice(&seed),
        4,
        Executor::Seq,
        &mut buf,
    )
    .unwrap();
    assert!(inv_d.invariant_subspace());
    assert_eq!(inv_d.steps(), 2);
    assert_eq!(inv_d.residual_norm(), 0.0);
}

#[test]
fn shift_invert_eigenpair_converges_matrix_free_and_with_explicit_inverse() {
    struct UpperTriInv<'a> {
        a: &'a Mat<f64>,
        shift: f64,
    }
    impl Preconditioner<f64> for UpperTriInv<'_> {
        fn dim(&self) -> usize {
            self.a.nrows()
        }
        fn apply(
            &self,
            r: VectorView<'_, f64>,
            mut z: VectorViewMut<'_, f64>,
            _exec: Executor<'_>,
            _stack: &mut MemStack,
        ) -> Result<(), SolveError> {
            let n = self.a.nrows();
            for i in (0..n).rev() {
                let mut sum = r[i];
                for j in (i + 1)..n {
                    sum -= self.a[(i, j)] * z[j];
                }
                z[i] = sum / (self.a[(i, i)] - self.shift);
            }
            Ok(())
        }
    }

    struct DiagComplexOp([Complex<f64>; 3]);
    impl LinOp<Complex<f64>> for DiagComplexOp {
        fn nrows(&self) -> usize {
            3
        }
        fn ncols(&self) -> usize {
            3
        }
        fn apply(
            &self,
            x: VectorView<'_, Complex<f64>>,
            mut y: VectorViewMut<'_, Complex<f64>>,
            accum: Accum,
            alpha: Complex<f64>,
            _exec: Executor<'_>,
            _stack: &mut MemStack,
        ) -> Result<(), SolveError> {
            for i in 0..3 {
                let v = alpha * self.0[i] * x[i];
                if accum == Accum::Replace {
                    y[i] = v;
                } else {
                    y[i] += v;
                }
            }
            Ok(())
        }
    }

    // Upper-triangular matrix with well-separated real eigenvalues {0.2, 1.0, 2.5, 5.0, 9.0}.
    // Target shift near `1.0` (e.g. Floquet multiplier `1 - 1e-4`) must isolate `λ = 1.0`.
    let n = 5usize;
    let diag = [0.2_f64, 1.0, 2.5, 5.0, 9.0];
    let a = Mat::from_fn(n, n, |r, c| {
        if r == c {
            diag[r]
        } else if r < c {
            0.15 / ((c - r) as f64)
        } else {
            0.0
        }
    });
    let shift = 1.0 - 1e-4;
    let v0 = [1.0_f64, 0.8, 0.6, 0.4, 0.2];
    let mut buf = MemBuffer::new(StackReq::EMPTY);

    // 1. Matrix-free GMRES shift-invert.
    let precond = IdentityPreconditioner::new(n);
    let out = shift_invert_eigenpair(
        &a,
        &precond,
        shift,
        VectorView::from_slice(&v0),
        ShiftInvertOptions::default().with_rtol(1e-11),
        Executor::Seq,
        &mut buf,
    )
    .expect("matrix-free shift-invert");
    assert!(out.converged, "did not converge: {out:?}");
    assert!(
        (out.eigenvalue - 1.0).abs() < 1e-11,
        "got {}",
        out.eigenvalue
    );
    assert!(out.residual < 1e-11);

    // 2. Explicit shifted inverse preconditioner `(A - shift I)^{-1}` (exact upper-triangular solve).
    let inv = UpperTriInv { a: &a, shift };
    let out2 = shift_invert_eigenpair_with_inverse(
        &a,
        &inv,
        VectorView::from_slice(&v0),
        ShiftInvertOptions::default().with_rtol(1e-13),
        Executor::Seq,
        &mut buf,
    )
    .expect("direct shift-invert");
    assert!(out2.converged);
    assert!((out2.eigenvalue - 1.0).abs() < 1e-13);
    assert!(out2.residual < 1e-13);

    // 3. Complex64 shift-invert check targeting a complex eigenvalue `2.0 + 3.0i`.
    let c = Complex::from_cartesian;
    let cop = DiagComplexOp([c(-1.0, 0.5), c(2.0, 3.0), c(5.0, -2.0)]);
    let cseed = [c(1.0, 0.0), c(0.5, 0.5), c(1.0, -0.5)];
    let cout = shift_invert_eigenpair(
        &cop,
        &IdentityPreconditioner::new(3),
        c(2.01, 2.98),
        VectorView::from_slice(&cseed),
        ShiftInvertOptions::default().with_rtol(1e-12),
        Executor::Seq,
        &mut buf,
    )
    .expect("complex shift-invert");
    assert!(cout.converged);
    assert!((cout.eigenvalue - c(2.0, 3.0)).abs() < 1e-12);
}
