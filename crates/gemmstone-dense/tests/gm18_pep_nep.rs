//! Integration tests for dense Polynomial (`PEP`) and Nonlinear (`NEP`) eigensolvers.
use gemmstone_dense::pep::{
    NepContourOptions, NepNewtonOptions, PepOptions, solve_nep_contour, solve_nep_newton,
    solve_pep, solve_pep_with_options,
};
use gemmstone_dense::{
    Arithmetic, Complex, Elementary, Float, GeneralizedEigen, KernelScalar, Lu, Magnitude, Mat,
    MatrixView, SolveError,
};

type Complex32 = Complex<f32>;
type Complex64 = Complex<f64>;

fn mat_mul_c64(a: MatrixView<'_, Complex64>, b: MatrixView<'_, Complex64>) -> Mat<Complex64> {
    let (m, k) = a.shape();
    let n = b.ncols();
    let mut out = Mat::<Complex64>::zeros(m, n);

    for i in 0..m {
        for j in 0..n {
            let mut sum = Complex64::ZERO;

            for p in 0..k {
                sum = Arithmetic::mul_add(a[(i, p)], b[(p, j)], sum);
            }

            out[(i, j)] = sum;
        }
    }

    out
}

fn invert_c64(a: MatrixView<'_, Complex64>) -> Mat<Complex64> {
    let n = a.nrows();
    let lu = Lu::new(a).expect("invertible similarity transform");
    let eye = Mat::<Complex64>::identity(n);
    lu.solve(eye.view()).expect("solve inverse")
}

fn frob_c64<T: KernelScalar>(m: MatrixView<'_, T>) -> f64 {
    let mut s = 0.0_f64;

    for i in 0..m.nrows() {
        for j in 0..m.ncols() {
            let v = m[(i, j)].abs().to_f64();
            s += v * v;
        }
    }

    s.sqrt()
}

fn independent_pep_backward_error<T: KernelScalar>(
    coeffs: &[MatrixView<'_, T>],
    lam: Complex64,
    x: &[Complex64],
) -> f64 {
    let n = x.len();
    let mut res = vec![Complex64::ZERO; n];
    let mut denom = 0.0_f64;
    let mut lam_pow = Complex64::new(1.0, 0.0);
    let mut abs_pow = 1.0_f64;

    for mat in coeffs {
        denom += abs_pow * frob_c64(*mat);

        for (i, slot) in res.iter_mut().enumerate() {
            let mut row_dot = Complex64::ZERO;

            for (j, &xj) in x.iter().enumerate() {
                let aij = Complex64::new(mat[(i, j)].real().to_f64(), mat[(i, j)].imag().to_f64());
                row_dot = Arithmetic::mul_add(aij, xj, row_dot);
            }

            *slot = Arithmetic::mul_add(lam_pow, row_dot, *slot);
        }

        lam_pow *= lam;
        abs_pow *= lam.abs();
    }

    let r_norm = res.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
    let x_norm = x.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
    r_norm / (denom * x_norm)
}

fn match_spectrum(computed: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(computed.len(), expected.len());
    let mut used = vec![false; expected.len()];
    let mut max_err = 0.0_f64;

    for &c in computed {
        let mut best_idx = 0usize;
        let mut best_dist = f64::INFINITY;

        for (j, &e) in expected.iter().enumerate() {
            if used[j] {
                continue;
            }

            let d = (c - e).abs();

            if d < best_dist {
                best_dist = d;
                best_idx = j;
            }
        }

        used[best_idx] = true;
        max_err = max_err.max(best_dist);
    }

    max_err
}

#[test]
fn pep_quadratic_damped_system_across_all_four_scalar_types() {
    // 4-DOF damped mechanical / RLC quadratic system: (K + λ C + λ² M) x = 0.
    let k_f64 = Mat::from_rows([
        [6.0_f64, -2.0, 0.0, 0.0],
        [-2.0, 5.0, -1.5, 0.0],
        [0.0, -1.5, 4.5, -1.0],
        [0.0, 0.0, -1.0, 3.0],
    ]);
    let c_f64 = Mat::from_rows([
        [0.8_f64, -0.2, 0.0, 0.0],
        [-0.2, 0.6, -0.1, 0.0],
        [0.0, -0.1, 0.5, -0.15],
        [0.0, 0.0, -0.15, 0.4],
    ]);
    let m_f64 = Mat::from_rows([
        [2.0_f64, 0.3, 0.0, 0.0],
        [0.3, 1.8, 0.2, 0.0],
        [0.0, 0.2, 1.5, 0.1],
        [0.0, 0.0, 0.1, 1.2],
    ]);

    // f64
    let res_f64 = solve_pep(&[k_f64.view(), c_f64.view(), m_f64.view()]).expect("f64 quadratic");
    assert_eq!(res_f64.eigenvalues.len(), 8);
    assert_eq!(res_f64.alpha.len(), 8);
    assert_eq!(res_f64.beta.len(), 8);
    assert_eq!(res_f64.eigenvectors.shape(), (4, 8));

    let max_berr_f64 = res_f64.backward_errors.iter().copied().fold(0.0, f64::max);
    assert!(
        max_berr_f64 < 1e-12,
        "f64 max backward error = {max_berr_f64:.3e}"
    );

    for j in 0..8 {
        let x: Vec<Complex64> = (0..4).map(|i| res_f64.eigenvectors[(i, j)]).collect();
        let norm = x.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-12, "eigenvector {j} norm = {norm}");
        let ind = independent_pep_backward_error(
            &[k_f64.view(), c_f64.view(), m_f64.view()],
            res_f64.eigenvalues[j],
            &x,
        );
        assert!(ind < 1e-12, "independent f64 berr[{j}] = {ind:.3e}");
        // Physically damped passive system: all modes lie in the open left half-plane.
        assert!(res_f64.eigenvalues[j].re < 0.0);
    }

    // f32
    let k_f32 = Mat::<f32>::from_fn(4, 4, |i, j| k_f64[(i, j)] as f32);
    let c_f32 = Mat::<f32>::from_fn(4, 4, |i, j| c_f64[(i, j)] as f32);
    let m_f32 = Mat::<f32>::from_fn(4, 4, |i, j| m_f64[(i, j)] as f32);

    let res_f32 = solve_pep(&[k_f32.view(), c_f32.view(), m_f32.view()]).expect("f32 quadratic");
    assert_eq!(res_f32.eigenvalues.len(), 8);

    let max_berr_f32 = res_f32.backward_errors.iter().copied().fold(0.0, f64::max);
    assert!(
        max_berr_f32 < 1e-5,
        "f32 max backward error = {max_berr_f32:.3e}"
    );

    let eigs_f32_as_c64: Vec<Complex64> = res_f32
        .eigenvalues
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    let diff_f32 = match_spectrum(&eigs_f32_as_c64, &res_f64.eigenvalues);
    assert!(diff_f32 < 2e-5, "f32 vs f64 spectrum diff = {diff_f32:.3e}");

    // Complex64 (non-Hermitian gyroscopic / RF damping)
    let k_c64 = Mat::<Complex64>::from_fn(4, 4, |i, j| {
        let im = if i != j {
            0.15 * ((i as f64) - (j as f64))
        } else {
            0.0
        };
        Complex64::new(k_f64[(i, j)], im)
    });
    let c_c64 = Mat::<Complex64>::from_fn(4, 4, |i, j| {
        let im = if i == j {
            0.25
        } else {
            -0.05 * ((i + j) as f64)
        };
        Complex64::new(c_f64[(i, j)], im)
    });
    let m_c64 = Mat::<Complex64>::from_fn(4, 4, |i, j| Complex64::new(m_f64[(i, j)], 0.0));

    let res_c64 = solve_pep(&[k_c64.view(), c_c64.view(), m_c64.view()]).expect("c64 quadratic");
    assert_eq!(res_c64.eigenvalues.len(), 8);

    let max_berr_c64 = res_c64.backward_errors.iter().copied().fold(0.0, f64::max);
    assert!(
        max_berr_c64 < 1e-12,
        "c64 max backward error = {max_berr_c64:.3e}"
    );

    // Complex32
    let k_c32 = Mat::<Complex32>::from_fn(4, 4, |i, j| {
        Complex32::new(k_c64[(i, j)].re as f32, k_c64[(i, j)].im as f32)
    });
    let c_c32 = Mat::<Complex32>::from_fn(4, 4, |i, j| {
        Complex32::new(c_c64[(i, j)].re as f32, c_c64[(i, j)].im as f32)
    });
    let m_c32 = Mat::<Complex32>::from_fn(4, 4, |i, j| {
        Complex32::new(m_c64[(i, j)].re as f32, m_c64[(i, j)].im as f32)
    });

    let res_c32 = solve_pep(&[k_c32.view(), c_c32.view(), m_c32.view()]).expect("c32 quadratic");
    assert_eq!(res_c32.eigenvalues.len(), 8);

    let max_berr_c32 = res_c32.backward_errors.iter().copied().fold(0.0, f64::max);
    assert!(
        max_berr_c32 < 1e-5,
        "c32 max backward error = {max_berr_c32:.3e}"
    );

    let eigs_c32_as_c64: Vec<Complex64> = res_c32
        .eigenvalues
        .iter()
        .map(|z| Complex64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    let diff_c32 = match_spectrum(&eigs_c32_as_c64, &res_c64.eigenvalues);
    assert!(diff_c32 < 2e-5, "c32 vs c64 spectrum diff = {diff_c32:.3e}");
}

#[test]
fn pep_degree_one_matches_generalized_eigen() {
    let a0 = Mat::from_rows([[-2.0_f64, -1.0, 0.5], [0.2, -3.0, -4.0], [0.0, 4.0, -3.0]]);
    let a1 = Mat::from_rows([[1.5_f64, 0.2, 0.0], [0.0, 2.0, -0.3], [0.1, 0.0, 1.8]]);

    let pep = solve_pep(&[a0.view(), a1.view()]).expect("degree 1 pep");
    let neg_a0 = Mat::<f64>::from_fn(3, 3, |i, j| -a0[(i, j)]);
    let oracle = GeneralizedEigen::new(neg_a0.view(), a1.view()).expect("oracle geig");
    let expected = oracle.finite_eigenvalues(1e-12);

    assert_eq!(pep.eigenvalues.len(), 3);
    assert!(match_spectrum(&pep.eigenvalues, &expected) < 1e-12);
    assert!(pep.backward_errors.iter().all(|&b| b < 1e-13));
}

#[test]
fn pep_cubic_badly_scaled_betcke_balancing() {
    // Construct a 3x3 cubic polynomial P(λ) = Q diag(p_i(λ)) Q⁻¹ with exact roots at scale 1e4
    // so ‖A_0‖ ~ 1e12, ‖A_1‖ ~ 1e8, ‖A_2‖ ~ 1e4, ‖A_3‖ ~ 1.
    let roots: [[Complex64; 3]; 3] = [
        [
            Complex64::new(-1.0e4, 0.0),
            Complex64::new(-2.0e4, 1.5e4),
            Complex64::new(-2.0e4, -1.5e4),
        ],
        [
            Complex64::new(-0.5e4, 0.8e4),
            Complex64::new(-0.5e4, -0.8e4),
            Complex64::new(-3.0e4, 0.0),
        ],
        [
            Complex64::new(-1.2e4, 0.0),
            Complex64::new(-2.5e4, 0.0),
            Complex64::new(-4.0e4, 0.0),
        ],
    ];

    let q = Mat::from_rows([
        [
            Complex64::new(1.0, 0.0),
            Complex64::new(0.4, 0.0),
            Complex64::new(-0.2, 0.0),
        ],
        [
            Complex64::new(-0.3, 0.0),
            Complex64::new(1.2, 0.0),
            Complex64::new(0.5, 0.0),
        ],
        [
            Complex64::new(0.2, 0.0),
            Complex64::new(-0.4, 0.0),
            Complex64::new(0.9, 0.0),
        ],
    ]);
    let q_inv = invert_c64(q.view());

    let mut coeffs_c64 = [
        Mat::<Complex64>::zeros(3, 3),
        Mat::<Complex64>::zeros(3, 3),
        Mat::<Complex64>::zeros(3, 3),
        Mat::<Complex64>::zeros(3, 3),
    ];

    for (i, &[r0, r1, r2]) in roots.iter().enumerate() {
        // (λ - r0)(λ - r1)(λ - r2) = -r0 r1 r2 + (r0 r1 + r1 r2 + r0 r2) λ - (r0 + r1 + r2) λ² + λ³
        coeffs_c64[0][(i, i)] = -(r0 * r1 * r2);
        coeffs_c64[1][(i, i)] = r0 * r1 + r1 * r2 + r0 * r2;
        coeffs_c64[2][(i, i)] = -(r0 + r1 + r2);
        coeffs_c64[3][(i, i)] = Complex64::new(1.0, 0.0);
    }

    let coeffs_f64: Vec<Mat<f64>> = coeffs_c64
        .iter()
        .map(|d| {
            let full = mat_mul_c64(mat_mul_c64(q.view(), d.view()).view(), q_inv.view());
            Mat::<f64>::from_fn(3, 3, |i, j| full[(i, j)].re)
        })
        .collect();
    let views: Vec<MatrixView<'_, f64>> = coeffs_f64.iter().map(Mat::view).collect();
    let expected: Vec<Complex64> = roots.iter().flatten().copied().collect();

    let res = solve_pep_with_options(&views, PepOptions::default().with_balance(true))
        .expect("balanced cubic pep");

    assert_eq!(res.eigenvalues.len(), 9);
    let max_berr = res.backward_errors.iter().copied().fold(0.0, f64::max);
    assert!(
        max_berr < 1e-12,
        "balanced cubic max backward error = {max_berr:.3e}"
    );

    let rel_eig_err = match_spectrum(&res.eigenvalues, &expected) / 1e4;
    assert!(
        rel_eig_err < 1e-11,
        "balanced cubic relative eig error = {rel_eig_err:.3e}"
    );
}

#[test]
fn pep_singular_leading_coefficient_separates_infinite_eigenvalues() {
    // 4x4 quadratic with rank-2 leading coefficient A_2 (last two rows/cols algebraic):
    // Block (0..2): standard quadratic -> 4 finite eigenvalues.
    // Block (2..4): linear A_0 + λ A_1 (A_2 == 0) with nonsingular A_1 -> 2 finite + 2 infinite!
    // Total: 6 finite eigenvalues + 2 infinite eigenvalues out of 8.
    let a0 = Mat::from_rows([
        [5.0_f64, -1.0, 0.3, 0.0],
        [-1.0, 4.0, 0.0, -0.2],
        [0.0, 0.0, 6.0, -1.0],
        [0.0, 0.0, 2.0, 5.0],
    ]);
    let a1 = Mat::from_rows([
        [1.5_f64, 0.2, 0.1, 0.0],
        [0.2, 1.2, 0.0, 0.1],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let a2 = Mat::from_rows([
        [1.0_f64, 0.1, 0.0, 0.0],
        [0.1, 2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);

    let res = solve_pep_with_options(
        &[a0.view(), a1.view(), a2.view()],
        PepOptions::default().with_infinite_tol(1e-12),
    )
    .expect("singular leading coeff pep");

    assert_eq!(res.alpha.len(), 8);
    assert_eq!(res.beta.len(), 8);
    assert_eq!(
        res.eigenvalues.len(),
        6,
        "expected exactly 6 finite eigenvalues"
    );

    let max_beta = res.beta.iter().copied().fold(0.0_f64, f64::max);
    let inf_count = res
        .alpha
        .iter()
        .zip(&res.beta)
        .filter(|&(a, &b)| b <= 1e-12 * max_beta && a.abs() > 0.0)
        .count();
    assert_eq!(inf_count, 2, "expected exactly 2 infinite eigenvalues");

    let max_berr = res.backward_errors.iter().copied().fold(0.0, f64::max);
    assert!(max_berr < 1e-12, "singular-A2 finite berr = {max_berr:.3e}");
}

#[test]
fn nep_delay_differential_contour_and_newton_refinement() {
    // 3x3 coupled delay-differential nonlinear eigenproblem:
    //   T(λ) = -λ I + A_0 + e^{-τ λ} A_1,  τ = 1.0
    // Constructed via similarity transform T(λ) = Q diag(d_i(λ)) Q⁻¹ so exact scalar roots can be
    // verified independently while T(λ) is a full non-diagonal complex matrix function.
    let tau = 1.0_f64;
    let diag_a0 = [
        Complex64::new(-0.5, 0.0),
        Complex64::new(-1.0, 0.2),
        Complex64::new(0.2, -0.3),
    ];
    let diag_a1 = [
        Complex64::new(-1.2, 0.0),
        Complex64::new(-0.8, -0.3),
        Complex64::new(-1.5, 0.4),
    ];

    let q = Mat::from_rows([
        [
            Complex64::new(1.0, 0.1),
            Complex64::new(0.3, -0.2),
            Complex64::new(-0.2, 0.1),
        ],
        [
            Complex64::new(-0.2, 0.3),
            Complex64::new(1.1, 0.0),
            Complex64::new(0.4, 0.2),
        ],
        [
            Complex64::new(0.15, -0.1),
            Complex64::new(-0.3, 0.25),
            Complex64::new(0.95, -0.15),
        ],
    ]);
    let q_inv = invert_c64(q.view());

    let mut d0 = Mat::<Complex64>::zeros(3, 3);
    let mut d1 = Mat::<Complex64>::zeros(3, 3);

    for i in 0..3 {
        d0[(i, i)] = diag_a0[i];
        d1[(i, i)] = diag_a1[i];
    }

    let a0 = mat_mul_c64(mat_mul_c64(q.view(), d0.view()).view(), q_inv.view());
    let a1 = mat_mul_c64(mat_mul_c64(q.view(), d1.view()).view(), q_inv.view());

    let eval_t = |lam: Complex64| -> Mat<Complex64> {
        let exp_term = Elementary::exp(Complex64::new(-tau * lam.re, -tau * lam.im));
        Mat::<Complex64>::from_fn(3, 3, |i, j| {
            let mut val = Arithmetic::mul_add(exp_term, a1[(i, j)], a0[(i, j)]);

            if i == j {
                val -= lam;
            }

            val
        })
    };

    let eval_dt = |lam: Complex64| -> Mat<Complex64> {
        let coeff = Complex64::new(-tau, 0.0)
            * Elementary::exp(Complex64::new(-tau * lam.re, -tau * lam.im));
        Mat::<Complex64>::from_fn(3, 3, |i, j| {
            let mut val = coeff * a1[(i, j)];

            if i == j {
                val -= Complex64::new(1.0, 0.0);
            }

            val
        })
    };

    // Extract all roots inside an ellipse centered at (-0.5, 0.0) with semi-axes (1.5, 2.2).
    // For each scalar channel `d_i(λ) = -λ + a0_i + a1_i e^{-λ}`, verify that Beyn finds every
    // principal root inside this ellipse simultaneously.
    let opts = NepContourOptions::for_dim(3)
        .with_center(Complex64::new(-0.5, 0.0))
        .with_radii(1.5, 2.2)
        .with_quadrature_nodes(48)
        .with_rank_tol(1e-10);

    let contour_res = solve_nep_contour(3, eval_t, opts).expect("beyn contour nep");

    // This symmetric ellipse encloses 6 roots (> matrix dimension n = 3): adaptive block-Hankel
    // Beyn recovers all 6 roots simultaneously to < 1e-11 residual!
    assert_eq!(
        contour_res.eigenvalues.len(),
        6,
        "expected all 6 roots (2 branches per channel) in symmetric ellipse, got {:?} (sv = {:?})",
        contour_res.eigenvalues,
        contour_res.singular_values
    );
    let max_sym_res = contour_res.residuals.iter().copied().fold(0.0, f64::max);
    assert!(
        max_sym_res < 1e-11,
        "multi-root Beyn max residual = {max_sym_res:.3e}"
    );

    // Narrow to an upper-half ellipse capturing one distinct root from each of the 3 channels!
    let opts_upper = NepContourOptions::for_dim(3)
        .with_center(Complex64::new(-0.2, 1.4))
        .with_radii(1.2, 1.0)
        .with_quadrature_nodes(48)
        .with_rank_tol(1e-10);

    let upper_res = solve_nep_contour(3, eval_t, opts_upper).expect("upper ellipse beyn");
    assert_eq!(
        upper_res.eigenvalues.len(),
        3,
        "expected 3 roots in upper ellipse, got {:?} (sv = {:?})",
        upper_res.eigenvalues,
        upper_res.singular_values
    );

    let max_contour_res = upper_res.residuals.iter().copied().fold(0.0, f64::max);
    assert!(
        max_contour_res < 1e-11,
        "Beyn contour max residual = {max_contour_res:.3e}"
    );

    // Independently check each root satisfies at least one scalar characteristic equation `d_i(λ) = 0`.
    for &lam in &upper_res.eigenvalues {
        let exp_l = Elementary::exp(Complex64::new(-tau * lam.re, -tau * lam.im));
        let min_char = (0..3)
            .map(|i| (-lam + diag_a0[i] + diag_a1[i] * exp_l).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_char < 1e-11,
            "root {lam:?} failed scalar DDE equation: min_char = {min_char:.3e}"
        );
    }

    // Refine each root from a perturbed initial guess using safeguarded Ruhe Newton (`v0 = None`).
    for &root in &upper_res.eigenvalues {
        let guess = root + Complex64::new(0.06, -0.05);
        let newton_res = solve_nep_newton(
            3,
            eval_t,
            eval_dt,
            guess,
            None,
            NepNewtonOptions::default().with_tol(1e-14),
        )
        .expect("nep newton refinement");

        assert!(
            newton_res.converged,
            "Newton failed to converge for {root:?}"
        );
        assert!(
            newton_res.iterations < 10,
            "expected quadratic convergence (< 10 iters), took {}",
            newton_res.iterations
        );
        assert!(
            newton_res.residual < 1e-14,
            "Newton residual = {:.3e}",
            newton_res.residual
        );
        assert!(
            (newton_res.eigenvalue - root).abs() < 1e-12,
            "Newton drifted from {root:?} to {:?}",
            newton_res.eigenvalue
        );
    }

    // Empty contour far into the right half-plane (no roots where Re(λ) ~ 8): must return 0 roots.
    let empty_opts = NepContourOptions::for_dim(3)
        .with_circle(Complex64::new(8.0, 0.0), 1.0)
        .with_quadrature_nodes(32);
    let empty_res = solve_nep_contour(3, eval_t, empty_opts).expect("empty contour");
    assert!(
        empty_res.eigenvalues.is_empty(),
        "expected empty contour, got {:?}",
        empty_res.eigenvalues
    );
}

#[test]
fn nep_general_non_diagonal_coupled_dde_contour_and_newton() {
    // Non-normal, non-diagonalizable-by-constant-Q coupled 4x4 delay-differential system:
    //   T(λ) = -λ I + A_0 + e^{-τ λ} A_1
    let tau = 0.5_f64;
    let a0 = Mat::from_rows([
        [-2.0_f64, 0.8, 0.0, 0.1],
        [-0.5, -1.5, 0.7, 0.0],
        [0.0, -0.6, -2.5, 0.9],
        [0.2, 0.0, -0.4, -1.8],
    ]);
    let a1 = Mat::from_rows([
        [-0.6_f64, 0.2, -0.1, 0.0],
        [0.3, -0.9, 0.1, 0.2],
        [-0.1, 0.4, -0.7, -0.2],
        [0.0, -0.2, 0.3, -0.5],
    ]);

    let eval_t = |lam: Complex64| -> Mat<Complex64> {
        let e = Elementary::exp(Complex64::new(-tau * lam.re, -tau * lam.im));
        Mat::<Complex64>::from_fn(4, 4, |i, j| {
            let mut v = Complex64::new(a0[(i, j)], 0.0) + e.scale(a1[(i, j)]);

            if i == j {
                v -= lam;
            }

            v
        })
    };

    let eval_dt = |lam: Complex64| -> Mat<Complex64> {
        let e = Elementary::exp(Complex64::new(-tau * lam.re, -tau * lam.im)).scale(-tau);
        Mat::<Complex64>::from_fn(4, 4, |i, j| {
            let mut v = e.scale(a1[(i, j)]);

            if i == j {
                v -= Complex64::new(1.0, 0.0);
            }

            v
        })
    };

    let contour_opts = NepContourOptions::for_dim(4)
        .with_circle(Complex64::new(-2.0, 0.0), 2.5)
        .with_quadrature_nodes(48)
        .with_rank_tol(1e-10);

    let contour = solve_nep_contour(4, eval_t, contour_opts).expect("coupled 4x4 DDE contour");
    assert_eq!(
        contour.eigenvalues.len(),
        4,
        "expected 4 principal modes of 4x4 DDE inside disk, got {:?}",
        contour.eigenvalues
    );

    for (j, &res) in contour.residuals.iter().enumerate() {
        assert!(res < 1e-11, "coupled DDE contour residual[{j}] = {res:.3e}");
    }

    // Refine first root with explicit initial eigenvector `v0 = Some(...)`.
    let v0: Vec<Complex64> = (0..4).map(|i| contour.eigenvectors[(i, 0)]).collect();
    let refined = solve_nep_newton(
        4,
        eval_t,
        eval_dt,
        contour.eigenvalues[0] + Complex64::new(0.03, 0.02),
        Some(&v0),
        NepNewtonOptions::default().with_tol(1e-14),
    )
    .expect("coupled DDE newton with v0");

    assert!(refined.converged);
    assert!(refined.iterations < 8);
    assert!(refined.residual < 1e-14);
}

#[test]
fn pep_and_nep_validate_invalid_inputs() {
    let m2 = Mat::<f64>::identity(2);
    let m3 = Mat::<f64>::identity(3);
    let rect = Mat::<f64>::zeros(2, 3);
    let bad = Mat::from_rows([[f64::NAN, 0.0], [0.0, 1.0]]);

    assert!(matches!(
        solve_pep(&[m2.view()]),
        Err(SolveError::InvalidOption { name: "coeffs", .. })
    ));
    assert_eq!(
        solve_pep(&[rect.view(), rect.view()]).unwrap_err(),
        SolveError::NonSquare
    );
    assert!(matches!(
        solve_pep(&[m2.view(), m3.view()]),
        Err(SolveError::DimensionMismatch { .. })
    ));
    assert_eq!(
        solve_pep(&[bad.view(), m2.view()]).unwrap_err(),
        SolveError::NonFinite
    );
    assert!(matches!(
        solve_pep_with_options(
            &[m2.view(), m2.view()],
            PepOptions::default().with_infinite_tol(-1.0)
        ),
        Err(SolveError::InvalidOption {
            name: "infinite_tol",
            ..
        })
    ));

    let empty = Mat::<f64>::zeros(0, 0);
    let empty_pep = solve_pep(&[empty.view(), empty.view()]).expect("empty pep");
    assert!(empty_pep.eigenvalues.is_empty());

    assert!(matches!(
        solve_nep_newton(
            0,
            |_| Mat::<Complex64>::zeros(0, 0),
            |_| Mat::<Complex64>::zeros(0, 0),
            Complex64::ZERO,
            None,
            NepNewtonOptions::default(),
        ),
        Err(SolveError::InvalidOption { name: "n", .. })
    ));
    assert!(matches!(
        solve_nep_contour(
            2,
            |_| Mat::<Complex64>::identity(2),
            NepContourOptions::default().with_quadrature_nodes(1),
        ),
        Err(SolveError::InvalidOption {
            name: "quadrature_nodes",
            ..
        })
    ));
}
