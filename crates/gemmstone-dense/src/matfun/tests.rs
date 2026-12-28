use super::*;
use crate::expm::expm;
use crate::mat::Mat;
use gemmstone_core::{
    Arithmetic, Complex, Executor, Float, KernelScalar, Magnitude, NumericError, SolveWorkspace,
};

fn mat_mul<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    let (m, k) = a.shape();
    let (kb, n) = b.shape();
    assert_eq!(k, kb);

    Mat::from_fn(m, n, |r, c| {
        let mut sum = T::ZERO;

        for l in 0..k {
            sum = Arithmetic::mul_add(a[(r, l)], b[(l, c)], sum);
        }

        sum
    })
}

fn rel_err_fro<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
    let diff = Mat::from_fn(a.nrows(), a.ncols(), |r, c| a[(r, c)] - b[(r, c)]);
    let denom = b.norm_frobenius().to_f64().max(1.0);
    diff.norm_frobenius().to_f64() / denom
}

#[test]
fn sqrtm_spd_complex_eigs_non_normal_and_all_four_types() {
    // Real SPD.
    let spd = Mat::from_rows([[4.0_f64, 1.0, 0.5], [1.0, 5.0, 1.5], [0.5, 1.5, 6.0]]);

    let s_spd = sqrtm(spd.view()).expect("SPD sqrtm");
    let sq_spd = mat_mul(&s_spd, &s_spd);

    assert!(rel_err_fro(&sq_spd, &spd) < 1e-13);

    // Real matrix with complex-conjugate eigenvalues (2×2 Schur block).
    let rot_scale = Mat::from_rows([
        [1.0_f64, -3.0, 0.4, -0.2],
        [3.0, 1.0, -0.5, 0.7],
        [0.0, 0.0, -1.0, -4.0],
        [0.0, 0.0, 4.0, -1.0],
    ]);

    let s_rot = sqrtm(rot_scale.view()).expect("2x2 Schur block sqrtm");
    let sq_rot = mat_mul(&s_rot, &s_rot);

    assert!(rel_err_fro(&sq_rot, &rot_scale) < 1e-13);

    // Non-normal upper triangular matrix.
    let non_normal = Mat::from_rows([[4.0_f64, 5.0, -3.0], [0.0, 4.0, 6.0], [0.0, 0.0, 9.0]]);

    let s_nn = sqrtm(non_normal.view()).expect("non-normal sqrtm");
    let sq_nn = mat_mul(&s_nn, &s_nn);

    assert!(rel_err_fro(&sq_nn, &non_normal) < 1e-13);

    // f32 with 2×2 real Schur block.
    let a32 = Mat::from_rows([[0.5_f32, -2.0, 0.3], [2.0, 0.5, -0.4], [0.0, 0.0, 3.0]]);

    let s32 = sqrtm(a32.view()).expect("f32 sqrtm");
    let sq32 = mat_mul(&s32, &s32);

    assert!(rel_err_fro(&sq32, &a32) < 5e-6);

    // Complex<f64> including a negative real eigenvalue on the principal branch cut.
    let ac64 = Mat::from_rows([
        [Complex::new(-4.0_f64, 0.0), Complex::new(1.0, -2.0)],
        [Complex::new(0.0, 0.0), Complex::new(3.0, 4.0)],
    ]);

    let sc64 = sqrtm(ac64.view()).expect("Complex64 sqrtm");
    let sqc64 = mat_mul(&sc64, &sc64);

    assert!(rel_err_fro(&sqc64, &ac64) < 1e-13);
    assert!((sc64[(0, 0)] - Complex::new(0.0, 2.0)).abs() < 1e-13);

    // Complex<f32>.
    let ac32 = Mat::from_rows([
        [Complex::new(1.0_f32, 2.0), Complex::new(-0.5, 1.0)],
        [Complex::new(0.4, -0.3), Complex::new(-2.0, 1.5)],
    ]);

    let sc32 = sqrtm(ac32.view()).expect("Complex32 sqrtm");
    let sqc32 = mat_mul(&sc32, &sc32);

    assert!(rel_err_fro(&sqc32, &ac32) < 5e-6);
}

#[test]
fn sqrtm_workspace_reuse_and_error_cases() {
    let req = sqrtm_scratch_req::<f64>(3, Executor::Seq);
    let mut ctx = SolveWorkspace::prepared(Executor::Seq, req).expect("prepared scratch");
    let mut ws = SqrtmWorkspace::<f64>::new();
    let mut out = Mat::<f64>::zeros(3, 3);

    let a1 = Mat::from_rows([[2.0_f64, -1.0, 0.5], [1.0, 2.0, -0.25], [0.0, 0.25, 3.0]]);
    let a2 = Mat::from_rows([[5.0_f64, 0.5, -1.0], [-0.5, 4.0, 0.75], [0.2, -0.3, 6.0]]);

    ws.compute_into(a1.view(), out.view_mut(), &mut ctx)
        .expect("first sqrtm");
    assert!(rel_err_fro(&mat_mul(&out, &out), &a1) < 1e-13);

    ws.compute_into(a2.view(), out.view_mut(), &mut ctx)
        .expect("warm sqrtm reuse");
    assert!(rel_err_fro(&mat_mul(&out, &out), &a2) < 1e-13);

    // Negative real eigenvalue must fail with OutOfRange on real T.
    let neg_real = Mat::from_rows([[-2.0_f64, 0.0], [0.0, 3.0]]);
    assert_eq!(sqrtm(neg_real.view()).unwrap_err(), SolveError::OutOfRange);

    // Non-diagonalizable zero Jordan block has no square root.
    let nilpotent = Mat::from_rows([[0.0_f64, 1.0], [0.0, 0.0]]);
    assert!(matches!(
        sqrtm(nilpotent.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // Diagonalizable zero matrix has square root zero.
    let zero = Mat::<f64>::zeros(3, 3);
    assert_eq!(sqrtm(zero.view()).expect("zero sqrtm"), zero);
}

#[test]
fn logm_roundtrips_real_complex_non_normal_and_errors() {
    // Real matrix with complex-conjugate eigenvalues (`2×2` Schur blocks).
    let a_real = Mat::from_rows([
        [0.8_f64, -2.5, 0.6, -0.3],
        [2.5, 0.8, -0.4, 0.9],
        [0.1, -0.2, 1.5, 1.2],
        [0.0, 0.1, -0.8, 1.5],
    ]);

    let l_real = logm(a_real.view()).expect("real logm");
    let exp_l = expm(l_real.view()).expect("expm(logm(A))");

    assert!(rel_err_fro(&exp_l, &a_real) < 1e-12);

    // Non-normal / Jordan-block matrix (`A` with repeated eigenvalue 2.0 and superdiagonal 1s).
    let jordan = Mat::from_rows([
        [2.0_f64, 1.0, 0.25, 0.0],
        [0.0, 2.0, 1.0, 0.5],
        [0.0, 0.0, 2.0, 1.0],
        [0.0, 0.0, 0.0, 2.0],
    ]);

    let l_jordan = logm(jordan.view()).expect("Jordan logm");
    let exp_lj = expm(l_jordan.view()).expect("expm(logm(J))");

    assert!(rel_err_fro(&exp_lj, &jordan) < 1e-12);

    // `logm(expm(B)) ≈ B` when `|Im(λ(B))| < pi`.
    let b = Mat::from_rows([[0.3_f64, -1.2, 0.5], [1.2, 0.3, -0.7], [0.0, 0.2, -0.4]]);

    let eb = expm(b.view()).expect("expm(B)");
    let log_eb = logm(eb.view()).expect("logm(expm(B))");

    assert!(rel_err_fro(&log_eb, &b) < 1e-12);

    // f32 roundtrip.
    let a32 = Mat::from_rows([[1.2_f32, -1.8, 0.4], [1.8, 1.2, -0.5], [0.0, 0.0, 2.5]]);

    let l32 = logm(a32.view()).expect("f32 logm");
    let exp_l32 = expm(l32.view()).expect("f32 expm(logm)");

    assert!(rel_err_fro(&exp_l32, &a32) < 2e-5);

    // Complex<f64> including a negative real eigenvalue (principal branch `ln|λ| + iπ`).
    let ac64 = Mat::from_rows([
        [Complex::new(-3.0_f64, 0.0), Complex::new(0.5, -1.0)],
        [Complex::new(0.0, 0.0), Complex::new(1.5, -2.0)],
    ]);

    let lc64 = logm(ac64.view()).expect("Complex64 logm");
    let exp_lc64 = expm(lc64.view()).expect("Complex64 expm(logm)");

    assert!(rel_err_fro(&exp_lc64, &ac64) < 1e-12);
    let expected_branch = Complex::new(3.0_f64.ln(), core::f64::consts::PI);
    assert!((lc64[(0, 0)] - expected_branch).abs() < 1e-13);

    // Complex<f32> roundtrip.
    let bc32 = Mat::from_rows([
        [Complex::new(0.2_f32, 0.9), Complex::new(-0.4, 0.5)],
        [Complex::new(0.3, -0.2), Complex::new(-0.3, -0.8)],
    ]);

    let ebc32 = expm(bc32.view()).expect("Complex32 expm");
    let log_ebc32 = logm(ebc32.view()).expect("Complex32 logm(expm)");

    assert!(rel_err_fro(&log_ebc32, &bc32) < 2e-5);

    // Real negative / zero eigenvalues rejected with OutOfRange.
    let neg_real = Mat::from_rows([[-1.0_f64, 0.0], [0.0, 2.0]]);
    assert_eq!(logm(neg_real.view()).unwrap_err(), SolveError::OutOfRange);

    let zero_real = Mat::from_rows([[0.0_f64, 1.0], [0.0, 2.0]]);
    assert_eq!(logm(zero_real.view()).unwrap_err(), SolveError::OutOfRange);

    // Complex zero eigenvalue rejected with Singular.
    let zero_c64 = Mat::from_rows([
        [Complex::new(2.0_f64, 1.0), Complex::new(1.0, 0.0)],
        [Complex::ZERO, Complex::ZERO],
    ]);
    assert!(matches!(
        logm(zero_c64.view()),
        Err(SolveError::Numeric(NumericError::Singular { pivot: 1 }))
    ));
}

#[test]
fn signm_indefinite_non_normal_and_imaginary_axis_errors() {
    // Real indefinite non-normal matrix with 2 RHP and 1 LHP eigenvalues (trace(S) == 1).
    let a = Mat::from_rows([[2.0_f64, 5.0, -3.0], [0.0, -4.0, 7.0], [0.0, 0.0, 3.0]]);

    let s = signm(a.view()).expect("real signm");
    let s2 = mat_mul(&s, &s);
    let a_s = mat_mul(&a, &s);
    let s_a = mat_mul(&s, &a);
    let trace = s[(0, 0)] + s[(1, 1)] + s[(2, 2)];

    assert!(rel_err_fro(&s2, &Mat::identity(3)) < 1e-13);
    assert!(rel_err_fro(&a_s, &s_a) < 1e-13);
    assert!((trace - 1.0).abs() < 1e-13);

    // Complex non-normal matrix with 1 RHP and 2 LHP eigenvalues (trace(S) == -1).
    let ac = Mat::from_rows([
        [
            Complex::new(1.5_f64, 2.0),
            Complex::new(-1.0, 3.0),
            Complex::new(0.5, -0.5),
        ],
        [
            Complex::ZERO,
            Complex::new(-2.0, -1.5),
            Complex::new(2.0, 1.0),
        ],
        [Complex::ZERO, Complex::ZERO, Complex::new(-0.5, 4.0)],
    ]);

    let sc = signm(ac.view()).expect("complex signm");
    let sc2 = mat_mul(&sc, &sc);
    let trace_c = sc[(0, 0)] + sc[(1, 1)] + sc[(2, 2)];

    assert!(rel_err_fro(&sc2, &Mat::identity(3)) < 1e-13);
    assert!((trace_c - Complex::new(-1.0, 0.0)).abs() < 1e-13);

    // Purely imaginary eigenvalues (`±i`) must fail with Singular or ConvergenceFailure.
    let imag_axis = Mat::from_rows([[0.0_f64, -1.0], [1.0, 0.0]]);
    let err = signm(imag_axis.view()).unwrap_err();
    assert!(matches!(
        err,
        SolveError::Numeric(NumericError::Singular { .. } | NumericError::ConvergenceFailure)
    ));

    // Purely imaginary eigenvalues that oscillate rather than immediately hitting zero.
    let imag_osc = Mat::from_rows([
        [Complex::new(1.0_f64, 0.0), Complex::ZERO, Complex::ZERO],
        [Complex::ZERO, Complex::new(0.0, 1.0), Complex::ZERO],
        [Complex::ZERO, Complex::ZERO, Complex::new(0.0, 3.0)],
    ]);
    let err2 = signm(imag_osc.view()).unwrap_err();
    assert!(matches!(
        err2,
        SolveError::Numeric(NumericError::Singular { .. } | NumericError::ConvergenceFailure)
    ));
}

#[test]
fn powm_and_powm_int_identities() {
    let a = Mat::from_rows([[3.0_f64, -1.0, 0.4], [1.0, 3.0, -0.3], [0.0, 0.2, 4.0]]);

    let p0 = powm(a.view(), 0.0).expect("A^0");
    let p1 = powm(a.view(), 1.0).expect("A^1");
    let p2 = powm(a.view(), 2.0).expect("A^2");
    let pm1 = powm(a.view(), -1.0).expect("A^-1");
    let pm2 = powm(a.view(), -2.0).expect("A^-2");
    let p_half = powm(a.view(), 0.5).expect("A^0.5");
    let p_qtr = powm(a.view(), 0.25).expect("A^0.25");
    let p_15 = powm(a.view(), 1.5).expect("A^1.5");
    let pm_half = powm(a.view(), -0.5).expect("A^-0.5");
    let root = sqrtm(a.view()).expect("sqrtm(A)");

    assert_eq!(p0, Mat::identity(3));
    assert_eq!(p1, a);
    assert!(rel_err_fro(&p2, &mat_mul(&a, &a)) < 1e-13);
    assert!(rel_err_fro(&mat_mul(&a, &pm1), &Mat::identity(3)) < 1e-13);
    assert!(rel_err_fro(&mat_mul(&p2, &pm2), &Mat::identity(3)) < 1e-13);
    assert!(rel_err_fro(&p_half, &root) < 1e-14);
    assert!(rel_err_fro(&mat_mul(&p_qtr, &p_qtr), &p_half) < 1e-12);
    assert!(rel_err_fro(&p_15, &mat_mul(&a, &p_half)) < 1e-12);
    assert!(rel_err_fro(&mat_mul(&p_half, &pm_half), &Mat::identity(3)) < 1e-13);

    // `(A^p)^q ≈ A^(p*q)` for fractional exponents.
    let p_03 = powm(a.view(), 0.3).expect("A^0.3");
    let p_03_then_07 = powm(p_03.view(), 0.7).expect("(A^0.3)^0.7");
    let p_021 = powm(a.view(), 0.21).expect("A^0.21");

    assert!(rel_err_fro(&p_03_then_07, &p_021) < 1e-12);

    // Integer powers including negative powers on matrices with negative eigenvalues.
    let neg_eig = Mat::from_rows([[-2.0_f64, 1.0], [0.0, 3.0]]);
    let p3 = powm_int(neg_eig.view(), 3).expect("A^3");
    let pm3 = powm_int(neg_eig.view(), -3).expect("A^-3");

    assert!(rel_err_fro(&mat_mul(&p3, &pm3), &Mat::identity(2)) < 1e-13);
    assert!(rel_err_fro(&powm(neg_eig.view(), 3.0).expect("powm int fast path"), &p3) < 1e-14);
}
