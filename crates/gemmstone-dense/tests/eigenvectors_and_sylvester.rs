//! Integration tests for Schur and QZ eigenvectors, Schur reordering, and Sylvester/Lyapunov solvers.

use gemmstone_core::{Complex, Complex64, Magnitude};
use gemmstone_dense::{
    GeneralizedSchur, Mat, QzOptions, Schur, SolveError, solve_lyapunov, solve_sylvester,
};

fn mat_to_complex(a: &Mat<f64>) -> Mat<Complex64> {
    Mat::from_fn(a.nrows(), a.ncols(), |r, c| Complex64::new(a[(r, c)], 0.0))
}

fn col_norm2(m: &Mat<Complex64>, col: usize) -> f64 {
    let mut sum = 0.0_f64;
    for r in 0..m.nrows() {
        let a = m[(r, col)].abs();
        sum += a * a;
    }
    sum.sqrt()
}

#[test]
fn schur_right_and_left_eigenvectors_real_mixed_blocks_and_complex() {
    // Real 6x6 matrix with two 2x2 complex-conjugate blocks + two 1x1 real eigenvalues,
    // coupled via non-zero upper-triangular blocks and scrambled by an orthogonal similarity.
    let base = Mat::from_rows([
        [3.0_f64, 1.2, -0.5, 0.8, 0.3, -0.4],
        [0.0, -1.0, 2.5, 0.7, -0.6, 0.2],
        [0.0, -2.5, -1.0, -0.4, 0.9, 0.1],
        [0.0, 0.0, 0.0, -4.0, 0.5, -0.3],
        [0.0, 0.0, 0.0, 0.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 0.0, -3.0, 2.0],
    ]);
    // Householder reflection H = I - 2 u u^T / ||u||^2 to make A dense.
    let u = [1.0_f64, -2.0, 0.5, 1.5, -0.75, 1.25];
    let u_sq: f64 = u.iter().map(|x| x * x).sum();
    let h = Mat::from_fn(6, 6, |i, j| {
        (if i == j { 1.0 } else { 0.0 }) - 2.0 * u[i] * u[j] / u_sq
    });
    let a = &(&h * &base) * &h;

    let schur = Schur::new(a.view()).unwrap();
    let eigs = schur.eigenvalues();
    let vr = schur.right_eigenvectors().unwrap();
    let vl = schur.left_eigenvectors().unwrap();

    let ac = mat_to_complex(&a);
    let norm_a = a.norm_frobenius();

    for (j, &lam) in eigs.iter().enumerate() {
        assert!((col_norm2(&vr, j) - 1.0).abs() < 1e-13);
        assert!((col_norm2(&vl, j) - 1.0).abs() < 1e-13);

        // Right eigenpair residual: ||A v_j - lam v_j||_2
        let mut r_sq = 0.0_f64;
        for i in 0..6 {
            let mut av = Complex64::new(0.0, 0.0);
            for k in 0..6 {
                av += ac[(i, k)] * vr[(k, j)];
            }
            let diff = (av - lam * vr[(i, j)]).abs();
            r_sq += diff * diff;
        }
        assert!(
            r_sq.sqrt() <= 1e-12 * norm_a,
            "real Schur right eigenvector col {j} residual {:.2e}",
            r_sq.sqrt()
        );

        // Left eigenpair residual: ||u_j^H A - lam u_j^H||_2
        let mut l_sq = 0.0_f64;
        for k in 0..6 {
            let mut uha = Complex64::new(0.0, 0.0);
            for i in 0..6 {
                uha += vl[(i, j)].conj() * ac[(i, k)];
            }
            let diff = (uha - lam * vl[(k, j)].conj()).abs();
            l_sq += diff * diff;
        }
        assert!(
            l_sq.sqrt() <= 1e-12 * norm_a,
            "real Schur left eigenvector col {j} residual {:.2e}",
            l_sq.sqrt()
        );
    }

    // Complex 4x4 non-Hermitian matrix.
    let z = Complex64::new;
    let az = Mat::from_rows([
        [z(2.0, 1.0), z(0.5, -0.3), z(-0.2, 0.4), z(0.1, 0.2)],
        [z(-0.4, 0.2), z(-1.5, 2.0), z(0.6, -0.1), z(0.3, -0.5)],
        [z(0.2, -0.1), z(0.1, 0.4), z(3.0, -1.0), z(-0.7, 0.3)],
        [z(-0.3, 0.5), z(0.2, -0.2), z(0.4, 0.1), z(-2.0, -1.5)],
    ]);
    let schur_z = Schur::new(az.view()).unwrap();
    let eigs_z = schur_z.eigenvalues();
    let vr_z = schur_z.right_eigenvectors().unwrap();
    let vl_z = schur_z.left_eigenvectors().unwrap();
    let norm_az = az.norm_frobenius();

    for (j, &lam) in eigs_z.iter().enumerate() {
        assert!((col_norm2(&vr_z, j) - 1.0).abs() < 1e-13);
        assert!((col_norm2(&vl_z, j) - 1.0).abs() < 1e-13);

        let mut r_sq = 0.0_f64;
        let mut l_sq = 0.0_f64;
        for i in 0..4 {
            let mut av = z(0.0, 0.0);
            let mut uha = z(0.0, 0.0);
            for k in 0..4 {
                av += az[(i, k)] * vr_z[(k, j)];
                uha += vl_z[(k, j)].conj() * az[(k, i)];
            }
            r_sq += (av - lam * vr_z[(i, j)]).abs().powi(2);
            l_sq += (uha - lam * vl_z[(i, j)].conj()).abs().powi(2);
        }
        assert!(r_sq.sqrt() <= 1e-12 * norm_az);
        assert!(l_sq.sqrt() <= 1e-12 * norm_az);
    }
}

#[test]
fn schur_reorder_swaps_all_block_combinations_preserving_similarity() {
    // Real 6x6 matrix with interleaved unstable (re > 0) and stable (re < 0) 1x1 and 2x2 blocks,
    // forcing (1,1), (1,2), (2,1), and (2,2) swaps when moving `re < 0` eigenvalues to top-left.
    let a = Mat::from_rows([
        [3.0_f64, 0.5, -0.2, 0.4, 0.1, -0.3],
        [0.0, 1.5, 2.0, -0.5, 0.2, 0.4],
        [0.0, -2.0, 1.5, 0.3, -0.6, 0.1],
        [0.0, 0.0, 0.0, -2.5, 0.7, -0.2],
        [0.0, 0.0, 0.0, 0.0, -1.0, 3.5],
        [0.0, 0.0, 0.0, 0.0, -3.5, -1.0],
    ]);

    let schur = Schur::new(a.view()).unwrap();
    let (reordered, m) = schur.reorder(|lam| lam.re < 0.0).unwrap();
    assert_eq!(m, 3, "expected 1 real + 1 conjugate pair with re < 0");

    let eigs = reordered.eigenvalues();
    for (idx, &lam) in eigs.iter().enumerate() {
        if idx < m {
            assert!(
                lam.re < 0.0,
                "leading eig {idx} = {lam:?} should have re < 0"
            );
        } else {
            assert!(
                lam.re > 0.0,
                "trailing eig {idx} = {lam:?} should have re > 0"
            );
        }
    }

    let q = Mat::from_view(reordered.q());
    let t = Mat::from_view(reordered.t());
    let qtq = q.transpose() * &q;
    let recon = &(&q * &t) * q.transpose();
    assert!((&qtq - &Mat::identity(6)).norm_frobenius() < 1e-12);
    assert!((&recon - &a).norm_frobenius() < 1e-12 * a.norm_frobenius());

    // Complex Schur reordering (select imaginary part > 0).
    let z = Complex64::new;
    let az = Mat::from_rows([
        [z(1.0, -2.0), z(0.5, 0.3), z(-0.1, 0.2), z(0.4, -0.1)],
        [z(0.2, -0.1), z(-2.0, 3.0), z(0.3, 0.4), z(-0.2, 0.5)],
        [z(-0.3, 0.2), z(0.1, -0.2), z(4.0, -1.0), z(0.6, 0.1)],
        [z(0.1, 0.1), z(-0.4, 0.3), z(0.2, -0.5), z(-1.0, 2.5)],
    ]);
    let sz = Schur::new(az.view()).unwrap();
    let (rz, mz) = sz.reorder(|lam| lam.im > 0.0).unwrap();
    assert_eq!(mz, 2);
    let ez = rz.eigenvalues();
    assert!(ez[0].im > 0.0 && ez[1].im > 0.0 && ez[2].im < 0.0 && ez[3].im < 0.0);

    let qz = Mat::from_view(rz.q());
    let tz = Mat::from_view(rz.t());
    assert!((&(qz.adjoint() * &qz) - &Mat::identity(4)).norm_frobenius() < 1e-12);
    assert!((&(&(&qz * &tz) * qz.adjoint()) - &az).norm_frobenius() < 1e-12 * az.norm_frobenius());
}

#[test]
fn qz_right_and_left_eigenvectors_handle_balanced_real_and_complex_pencils() {
    // Real 4x4 pencil with a 2x2 complex-conjugate pair + two 1x1 eigenvalues, scaled across 10^10.
    let a0 = Mat::from_rows([
        [-1.0_f64, 0.5, -0.25, 0.3],
        [0.0, -2.0, 3.0, -0.4],
        [0.0, -3.0, -2.0, 0.6],
        [0.0, 0.0, 0.0, 4.0],
    ]);
    let b0 = Mat::from_rows([
        [2.0_f64, 0.2, -0.1, 0.15],
        [0.0, 1.5, 0.0, -0.2],
        [0.0, 0.0, 1.5, 0.1],
        [0.0, 0.0, 0.0, 2.5],
    ]);
    let dr = [1e-5_f64, 1.0, 1e5, 1e-2];
    let dc = [1e4_f64, 1e-3, 1e-5, 1e2];
    let a = Mat::from_fn(4, 4, |i, j| dr[i] * a0[(i, j)] * dc[j]);
    let b = Mat::from_fn(4, 4, |i, j| dr[i] * b0[(i, j)] * dc[j]);

    let qz =
        GeneralizedSchur::new_with_options(a.view(), b.view(), QzOptions::default().balance(true))
            .unwrap();
    let vr = qz.right_eigenvectors().unwrap();
    let vl = qz.left_eigenvectors().unwrap();
    let ac = mat_to_complex(&a);
    let bc = mat_to_complex(&b);
    let norm_a = a.norm_frobenius();
    let norm_b = b.norm_frobenius();

    for (j, &(alpha, beta_r)) in qz.eigenvalues().iter().enumerate() {
        let beta = Complex::from_cartesian(beta_r, 0.0);
        let scale = (beta_r * norm_a + alpha.abs() * norm_b).max(1.0);
        assert!((col_norm2(&vr, j) - 1.0).abs() < 1e-13);
        assert!((col_norm2(&vl, j) - 1.0).abs() < 1e-13);

        let mut r_sq = 0.0_f64;
        let mut l_sq = 0.0_f64;
        for i in 0..4 {
            let mut av = Complex64::new(0.0, 0.0);
            let mut bv = Complex64::new(0.0, 0.0);
            let mut uha = Complex64::new(0.0, 0.0);
            let mut uhb = Complex64::new(0.0, 0.0);
            for k in 0..4 {
                av += ac[(i, k)] * vr[(k, j)];
                bv += bc[(i, k)] * vr[(k, j)];
                uha += vl[(k, j)].conj() * ac[(k, i)];
                uhb += vl[(k, j)].conj() * bc[(k, i)];
            }
            r_sq += (beta * av - alpha * bv).abs().powi(2);
            l_sq += (beta * uha - alpha * uhb).abs().powi(2);
        }
        assert!(
            r_sq.sqrt() <= 1e-10 * scale,
            "balanced QZ right eigenvector {j} residual {:.2e}",
            r_sq.sqrt() / scale
        );
        assert!(
            l_sq.sqrt() <= 1e-10 * scale,
            "balanced QZ left eigenvector {j} residual {:.2e}",
            l_sq.sqrt() / scale
        );
    }

    // Complex 3x3 pencil.
    let z = Complex64::new;
    let az = Mat::from_rows([
        [z(2.0, 1.0), z(0.4, -0.2), z(-0.3, 0.5)],
        [z(0.1, 0.3), z(-1.0, 2.0), z(0.5, -0.4)],
        [z(-0.2, 0.1), z(0.3, -0.1), z(3.0, -1.5)],
    ]);
    let bz = Mat::from_rows([
        [z(1.5, 0.2), z(0.1, -0.1), z(0.2, 0.0)],
        [z(-0.1, 0.2), z(2.0, -0.3), z(0.1, 0.2)],
        [z(0.0, -0.1), z(0.2, 0.1), z(1.8, 0.4)],
    ]);
    let qz_z = GeneralizedSchur::new(az.view(), bz.view()).unwrap();
    let vr_z = qz_z.right_eigenvectors().unwrap();
    let vl_z = qz_z.left_eigenvectors().unwrap();
    let scale_z = az.norm_frobenius() + bz.norm_frobenius();

    for (j, &(alpha, beta_r)) in qz_z.eigenvalues().iter().enumerate() {
        let beta = Complex::from_cartesian(beta_r, 0.0);
        let denom = (beta_r * scale_z + alpha.abs() * scale_z).max(1.0);
        let mut r_sq = 0.0_f64;
        let mut l_sq = 0.0_f64;
        for i in 0..3 {
            let mut av = z(0.0, 0.0);
            let mut bv = z(0.0, 0.0);
            let mut uha = z(0.0, 0.0);
            let mut uhb = z(0.0, 0.0);
            for k in 0..3 {
                av += az[(i, k)] * vr_z[(k, j)];
                bv += bz[(i, k)] * vr_z[(k, j)];
                uha += vl_z[(k, j)].conj() * az[(k, i)];
                uhb += vl_z[(k, j)].conj() * bz[(k, i)];
            }
            r_sq += (beta * av - alpha * bv).abs().powi(2);
            l_sq += (beta * uha - alpha * uhb).abs().powi(2);
        }
        assert!(r_sq.sqrt() <= 1e-12 * denom);
        assert!(l_sq.sqrt() <= 1e-12 * denom);
    }
}

#[test]
fn sylvester_and_lyapunov_solvers_real_complex_and_singular_detection() {
    // 1. Real rectangular Sylvester A X + X B = C where both A (5x5) and B (4x4) have
    //    2x2 complex-conjugate Schur blocks.
    let a = Mat::from_rows([
        [-2.0_f64, 3.0, 0.4, -0.2, 0.1],
        [-3.0, -2.0, 0.5, 0.3, -0.4],
        [0.2, -0.1, -4.0, 0.6, 0.2],
        [0.1, 0.3, -0.2, -1.5, 2.5],
        [-0.3, 0.2, 0.1, -2.5, -1.5],
    ]);
    let b = Mat::from_rows([
        [-3.0_f64, 2.0, -0.3, 0.4],
        [-2.0, -3.0, 0.5, -0.1],
        [0.1, -0.2, -5.0, 0.7],
        [0.2, 0.1, -0.3, -1.0],
    ]);
    let x_true = Mat::from_fn(5, 4, |i, j| ((i * 3 + j * 5) as f64 - 7.0) * 0.25);
    let c = &(&a * &x_true) + &(&x_true * &b);

    let x = solve_sylvester(a.view(), b.view(), c.view()).unwrap();
    let res = &(&(&a * &x) + &(&x * &b)) - &c;
    assert!(res.norm_frobenius() < 1e-12 * c.norm_frobenius());
    assert!((&x - &x_true).norm_frobenius() < 1e-12 * x_true.norm_frobenius());

    // 2. Real Lyapunov A X + X A^T = Q with symmetric Q => symmetric X.
    let q_sym = Mat::from_fn(5, 5, |i, j| {
        if i == j {
            -(i as f64 + 2.0)
        } else {
            -0.2 / (1.0 + i.abs_diff(j) as f64)
        }
    });
    let x_lyap = solve_lyapunov(a.view(), q_sym.view()).unwrap();
    let res_lyap = &(&(&a * &x_lyap) + &(&x_lyap * a.transpose())) - &q_sym;
    assert!(res_lyap.norm_frobenius() < 1e-12 * q_sym.norm_frobenius());
    assert!((&x_lyap - &x_lyap.transpose()).norm_frobenius() < 1e-12 * x_lyap.norm_frobenius());

    // 3. Complex Sylvester and Lyapunov.
    let z = Complex64::new;
    let az = Mat::from_rows([
        [z(-2.0, 1.0), z(0.5, -0.3), z(0.1, 0.2)],
        [z(-0.2, 0.4), z(-3.0, -1.5), z(0.3, 0.1)],
        [z(0.1, -0.2), z(-0.3, 0.2), z(-1.5, 2.0)],
    ]);
    let qz = Mat::from_rows([
        [z(-2.0, 0.0), z(0.3, -0.4), z(-0.1, 0.2)],
        [z(0.3, 0.4), z(-3.0, 0.0), z(0.2, -0.5)],
        [z(-0.1, -0.2), z(0.2, 0.5), z(-4.0, 0.0)],
    ]);
    let xz = solve_lyapunov(az.view(), qz.view()).unwrap();
    let res_z = &(&(&az * &xz) + &(&xz * az.adjoint())) - &qz;
    assert!(res_z.norm_frobenius() < 1e-12 * qz.norm_frobenius());

    // 4. Singular spectrum: A and -B share eigenvalue 2.0 => returns Singular error.
    let a_sing = Mat::from_rows([[2.0_f64, 1.0], [0.0, 3.0]]);
    let b_sing = Mat::from_rows([[-2.0_f64, 0.0], [0.0, 1.0]]);
    let c_sing = Mat::ones(2, 2);
    let err = solve_sylvester(a_sing.view(), b_sing.view(), c_sing.view()).unwrap_err();
    assert!(matches!(err, SolveError::Numeric(_)));
}
