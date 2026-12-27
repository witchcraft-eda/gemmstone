//! Tests for multi-eigenpair matrix-free eigensolvers: `thick_restart_lanczos` and
//! `implicitly_restarted_arnoldi`.

use gemmstone_core::{Complex64, Executor, FnLinOp, Magnitude};
use gemmstone_krylov::{
    EigenWhich, SparseEigenOptions, implicitly_restarted_arnoldi, thick_restart_lanczos,
};
use gemmstone_matrix::Mat;

#[test]
fn thick_restart_lanczos_extracts_largest_and_smallest_laplacian_modes() {
    let n = if cfg!(miri) { 12usize } else { 48usize };

    // 1D Dirichlet Laplacian: eigenvalues are 2 - 2 cos(k pi / (n + 1)), k = 1..=n.
    let laplacian = FnLinOp::<f64, _>::symmetric(n, move |x, mut y| {
        for i in 0..n {
            let mut val = 2.0 * x[i];
            if i > 0 {
                val -= x[i - 1];
            }
            if i + 1 < n {
                val -= x[i + 1];
            }
            y[i] = val;
        }
        Ok(())
    });

    let mut exact: Vec<f64> = (1..=n)
        .map(|k| 2.0 - 2.0 * (std::f64::consts::PI * k as f64 / (n + 1) as f64).cos())
        .collect();
    exact.sort_by(f64::total_cmp);

    let nev = 4usize;
    let ncv = if cfg!(miri) { 10 } else { 14 };

    // Smallest algebraic eigenvalues.
    let opts_sa = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::SmallestAlgebraic)
        .with_tol(1e-10)
        .with_max_restarts(200);
    let res_sa = thick_restart_lanczos(&laplacian, None, opts_sa, Executor::Seq).unwrap();
    assert!(
        res_sa.all_converged(),
        "SA residuals: {:?}",
        res_sa.residuals
    );
    for j in 0..nev {
        assert!(
            (res_sa.eigenvalues[j] - exact[j]).abs() < 1e-8,
            "SA mismatch at {j}: got {}, expected {}",
            res_sa.eigenvalues[j],
            exact[j]
        );
        assert!(res_sa.residuals[j] < 1e-9);
    }

    // Largest magnitude eigenvalues.
    let opts_lm = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-10)
        .with_max_restarts(200);
    let res_lm = thick_restart_lanczos(&laplacian, None, opts_lm, Executor::Seq).unwrap();
    assert!(
        res_lm.all_converged(),
        "LM residuals: {:?}",
        res_lm.residuals
    );
    for j in 0..nev {
        let want = exact[n - 1 - j];
        assert!(
            (res_lm.eigenvalues[j] - want).abs() < 1e-8,
            "LM mismatch at {j}: got {}, expected {want}",
            res_lm.eigenvalues[j]
        );
        assert!(res_lm.residuals[j] < 1e-9);
    }
}

#[test]
fn thick_restart_lanczos_handles_complex_hermitian_operator() {
    let n = if cfg!(miri) { 10usize } else { 28usize };

    // Complex Hermitian tridiagonal: diag(k + 1) + offdiag(-0.5 + 0.25i) / (-0.5 - 0.25i).
    let op = FnLinOp::<Complex64, _>::hermitian(n, move |x, mut y| {
        let up = Complex64::new(-0.5, 0.25);
        let lo = up.conj();
        for i in 0..n {
            let mut sum = Complex64::new((i + 1) as f64, 0.0) * x[i];
            if i > 0 {
                sum += lo * x[i - 1];
            }
            if i + 1 < n {
                sum += up * x[i + 1];
            }
            y[i] = sum;
        }
        Ok(())
    });

    let nev = 3usize;
    let opts = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(if cfg!(miri) { 8 } else { 12 })
        .with_which(EigenWhich::SmallestReal)
        .with_tol(1e-10)
        .with_max_restarts(200);
    let res = thick_restart_lanczos(&op, None, opts, Executor::Seq).unwrap();
    assert!(
        res.all_converged(),
        "Hermitian residuals: {:?}",
        res.residuals
    );

    // Verify orthonormality of eigenvectors V^H V == I.
    for i in 0..nev {
        assert!(res.residuals[i] < 1e-8);
        for j in 0..nev {
            let mut dot = Complex64::new(0.0, 0.0);
            for r in 0..n {
                dot += res.eigenvectors[(r, i)].conj() * res.eigenvectors[(r, j)];
            }
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - Complex64::new(expected, 0.0)).abs() < 1e-10);
        }
    }
}

#[test]
fn implicitly_restarted_arnoldi_solves_real_nonsymmetric_with_complex_conjugate_pairs() {
    let n = if cfg!(miri) { 10usize } else { 30usize };

    // Block matrix with known real + complex conjugate eigenvalues, mixed with a banded nonsymmetric part.
    let a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            let k = i as f64;
            if i < 2 { 12.0 } else { 2.0 - 0.15 * k }
        } else if i == 0 && j == 1 {
            5.0
        } else if i == 1 && j == 0 {
            -5.0
        } else if j == i + 1 && i >= 2 {
            0.4
        } else if i == j + 1 && j >= 2 {
            -0.2
        } else {
            0.0
        }
    });

    let nev = 4usize;
    let opts = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(if cfg!(miri) { 8 } else { 12 })
        .with_which(EigenWhich::LargestReal)
        .with_tol(1e-10)
        .with_max_restarts(200);

    let res = implicitly_restarted_arnoldi(&a.view(), None, opts, Executor::Seq).unwrap();
    assert!(
        res.all_converged(),
        "Real IRA residuals: {:?}",
        res.residuals
    );

    // Top two eigenvalues must be the complex conjugate pair 12 +/- 5i.
    assert!((res.eigenvalues[0].re - 12.0).abs() < 1e-8);
    assert!((res.eigenvalues[0].im.abs() - 5.0).abs() < 1e-8);
    assert!((res.eigenvalues[1].re - 12.0).abs() < 1e-8);
    assert!((res.eigenvalues[1].im + res.eigenvalues[0].im).abs() < 1e-8);

    for (j, &residual) in res.residuals.iter().enumerate().take(nev) {
        assert!(residual < 1e-8, "residual {j} = {residual}");
    }
}

#[test]
fn implicitly_restarted_arnoldi_solves_complex_nonsymmetric_operator() {
    let n = if cfg!(miri) { 8usize } else { 24usize };

    let op = FnLinOp::<Complex64, _>::square(n, move |x, mut y| {
        for i in 0..n {
            let diag = Complex64::new((i + 1) as f64, 0.5 * ((i % 5) as f64 - 2.0));
            let mut sum = diag * x[i];
            if i + 1 < n {
                sum += Complex64::new(0.3, -0.2) * x[i + 1];
            }
            if i > 0 {
                sum += Complex64::new(-0.15, 0.1) * x[i - 1];
            }
            y[i] = sum;
        }
        Ok(())
    });

    let nev = 3usize;
    let opts = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(if cfg!(miri) { 7 } else { 10 })
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-10)
        .with_max_restarts(200);

    let res = implicitly_restarted_arnoldi(&op, None, opts, Executor::Seq).unwrap();
    assert!(
        res.all_converged(),
        "Complex IRA residuals: {:?}",
        res.residuals
    );

    for j in 0..nev {
        assert!(res.residuals[j] < 1e-8);
        if j + 1 < nev {
            assert!(res.eigenvalues[j].abs() + 1e-8 >= res.eigenvalues[j + 1].abs());
        }
    }
}

#[test]
fn krylov_schur_locking_converges_mixed_fast_conjugate_and_clustered_modes() {
    let n = if cfg!(miri) { 14usize } else { 72usize };

    // Fast-converging dominant 2x2 conjugate pair (20 +/- 8i) + isolated real mode (14.0)
    // + tightly clustered modes (4.00, 3.92, 3.84) requiring many restart cycles with locking.
    let a = Mat::from_fn(n, n, |i, j| {
        if i == 0 && j == 0 {
            20.0_f64
        } else if i == 0 && j == 1 {
            8.0
        } else if i == 1 && j == 0 {
            -8.0
        } else if i == 1 && j == 1 {
            20.0
        } else if i == 2 && j == 2 {
            14.0
        } else if i == 3 && j == 3 {
            4.00
        } else if i == 4 && j == 4 {
            3.92
        } else if i == 5 && j == 5 {
            3.84
        } else if i == j {
            3.2 - 0.05 * ((i - 6) as f64)
        } else if j == i + 1 && i >= 6 {
            0.25
        } else if i == j + 1 && j >= 6 {
            -0.15
        } else if i < 6 && j >= 6 && (i + j) % 7 == 0 {
            0.12
        } else {
            0.0
        }
    });

    let nev = 6usize;
    let opts = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(if cfg!(miri) { 10 } else { 14 })
        .with_which(EigenWhich::LargestReal)
        .with_tol(1e-11)
        .with_max_restarts(250);

    let res = implicitly_restarted_arnoldi(&a.view(), None, opts, Executor::Seq).unwrap();
    assert!(
        res.all_converged(),
        "Locked real IRA failed to converge all 6 modes: residuals={:?}",
        res.residuals
    );

    // 20 +/- 8i, 14.0, 4.00, 3.92, 3.84
    assert!((res.eigenvalues[0].re - 20.0).abs() < 1e-9);
    assert!((res.eigenvalues[0].im.abs() - 8.0).abs() < 1e-9);
    assert!((res.eigenvalues[1].re - 20.0).abs() < 1e-9);
    assert!((res.eigenvalues[1].im + res.eigenvalues[0].im).abs() < 1e-9);
    assert!((res.eigenvalues[2].re - 14.0).abs() < 1e-9);
    assert!(res.eigenvalues[2].im.abs() < 1e-9);
    assert!((res.eigenvalues[3].re - 4.00).abs() < 1e-8);
    assert!((res.eigenvalues[4].re - 3.92).abs() < 1e-8);
    assert!((res.eigenvalues[5].re - 3.84).abs() < 1e-8);

    for (j, &r) in res.residuals.iter().enumerate() {
        assert!(r < 1e-9, "mode {j} residual too large: {r:.3e}");
    }

    // Complex non-Hermitian operator with fast-locking leading modes and clustered secondary modes.
    let nc = if cfg!(miri) { 12usize } else { 56usize };
    let ac = Mat::from_fn(nc, nc, |i, j| {
        if i == j {
            match i {
                0 => Complex64::new(16.0, 5.0),
                1 => Complex64::new(-12.0, 4.0),
                2 => Complex64::new(4.10, -1.2),
                3 => Complex64::new(3.98, 1.1),
                4 => Complex64::new(3.88, -0.9),
                _ => Complex64::new(2.8 - 0.04 * ((i - 5) as f64), 0.3 * ((i % 4) as f64 - 1.5)),
            }
        } else if j == i + 1 && i >= 5 {
            Complex64::new(0.2, -0.15)
        } else if i == j + 1 && j >= 5 {
            Complex64::new(-0.1, 0.12)
        } else if i < 5 && j >= 5 && (i + j) % 6 == 0 {
            Complex64::new(0.08, -0.06)
        } else {
            Complex64::new(0.0, 0.0)
        }
    });

    let opts_c = SparseEigenOptions::<f64>::new(5)
        .with_ncv(if cfg!(miri) { 9 } else { 12 })
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-11)
        .with_max_restarts(250);

    let res_c = implicitly_restarted_arnoldi(&ac.view(), None, opts_c, Executor::Seq).unwrap();
    assert!(
        res_c.all_converged(),
        "Locked complex IRA failed to converge: residuals={:?}",
        res_c.residuals
    );

    for (j, &r) in res_c.residuals.iter().enumerate() {
        assert!(r < 1e-9, "complex mode {j} residual too large: {r:.3e}");
    }
}
