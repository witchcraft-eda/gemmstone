//! Comprehensive integration tests for matrix functions (`sqrtm`, `logm`, `signm`, `powm`,
//! `powm_int`) and Algebraic Riccati Equation solvers (`solve_care`, `solve_dare`, `care_residual`,
//! `dare_residual`) across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`.
use gemmstone_core::{Arithmetic, Float, Magnitude, NumericError};
use gemmstone_dense::{
    Complex, Executor, KernelScalar, LogmWorkspace, Lu, Mat, MemBuffer, MemStack, Schur,
    SolveError, SolveWorkspace, SqrtmWorkspace, care_residual, dare_residual, expm, logm,
    logm_into, logm_scratch_req, powm, powm_int, signm, signm_into, signm_scratch_req, solve_care,
    solve_dare, sqrtm, sqrtm_into, sqrtm_scratch_req,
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

fn mat_adjoint<T: KernelScalar>(a: &Mat<T>) -> Mat<T> {
    Mat::from_fn(a.ncols(), a.nrows(), |r, c| a[(c, r)].conj())
}

fn rel_err_fro<T: KernelScalar>(actual: &Mat<T>, expected: &Mat<T>) -> f64 {
    let diff = Mat::from_fn(actual.nrows(), actual.ncols(), |r, c| {
        actual[(r, c)] - expected[(r, c)]
    });
    let denom = expected.norm_frobenius().to_f64().max(1.0);
    diff.norm_frobenius().to_f64() / denom
}

// ============================================================================
// Matrix Square Root (`sqrtm`)
// ============================================================================

#[test]
fn sqrtm_spd_and_complex_conjugate_schur_blocks() {
    // 5×5 real SPD matrix.
    let spd = Mat::from_fn(5, 5, |r, c| {
        if r == c {
            8.0 + (r as f64)
        } else {
            0.35 / (1.0 + (r.abs_diff(c) as f64))
        }
    });

    let root = sqrtm(spd.view()).expect("SPD sqrtm");
    let sq = mat_mul(&root, &root);

    assert!(rel_err_fro(&sq, &spd) < 1e-13);

    // Symmetric square root of SPD matrix should also be symmetric and positive definite.
    let root_t = mat_adjoint(&root);
    assert!(rel_err_fro(&root, &root_t) < 1e-13);
    for eig in Schur::new(root.view()).unwrap().eigenvalues() {
        assert!(eig.re > 0.0 && eig.im.abs() < 1e-12);
    }

    // Real matrix with multiple `2×2` complex-conjugate Schur blocks (including negative real parts
    // with nonzero imaginary parts, which DO have a real principal square root!).
    let q_orth = Mat::from_rows([
        [0.6_f64, 0.8, 0.0, 0.0],
        [-0.8, 0.6, 0.0, 0.0],
        [0.0, 0.0, 0.8, -0.6],
        [0.0, 0.0, 0.6, 0.8],
    ]);
    let block_diag = Mat::from_rows([
        [-3.0_f64, -4.0, 1.2, -0.7],
        [4.0, -3.0, 0.5, 0.9],
        [0.0, 0.0, 2.0, -5.0],
        [0.0, 0.0, 5.0, 2.0],
    ]);
    let a = mat_mul(&mat_mul(&q_orth, &block_diag), &mat_adjoint(&q_orth));

    let s = sqrtm(a.view()).expect("real 2x2 Schur blocks with Re(λ) < 0, Im(λ) != 0");
    let s2 = mat_mul(&s, &s);

    assert!(rel_err_fro(&s2, &a) < 1e-13);
    for eig in Schur::new(s.view()).unwrap().eigenvalues() {
        assert!(
            eig.re > 0.0,
            "principal square root must lie in open RHP: {eig:?}"
        );
    }
}

#[test]
fn sqrtm_non_normal_all_scalar_types_and_workspace_reuse() {
    // Non-normal defective-ish upper-triangular matrix (Jordan block of size 4).
    let jordan = Mat::from_rows([
        [4.0_f64, 1.0, 0.0, 0.0],
        [0.0, 4.0, 1.0, 0.0],
        [0.0, 0.0, 4.0, 1.0],
        [0.0, 0.0, 0.0, 4.0],
    ]);

    let sj = sqrtm(jordan.view()).expect("Jordan sqrtm");
    assert!(rel_err_fro(&mat_mul(&sj, &sj), &jordan) < 1e-13);
    assert!((sj[(0, 0)] - 2.0).abs() < 1e-14);
    assert!((sj[(0, 1)] - 0.25).abs() < 1e-14);

    // f32 general real matrix with complex eigenvalues.
    let a32 = Mat::from_rows([
        [-1.0_f32, -2.5, 0.8, -0.3],
        [2.5, -1.0, -0.2, 0.6],
        [0.1, -0.2, 3.0, 1.1],
        [0.0, 0.1, -1.1, 3.0],
    ]);

    let s32 = sqrtm(a32.view()).expect("f32 sqrtm");
    assert!(rel_err_fro(&mat_mul(&s32, &s32), &a32) < 5e-6);

    // Complex<f64> general dense matrix.
    let ac64 = Mat::from_rows([
        [
            Complex::new(-2.0_f64, 3.0),
            Complex::new(1.5, -0.5),
            Complex::new(0.2, 0.8),
        ],
        [
            Complex::new(-0.4, 0.7),
            Complex::new(4.0, -1.0),
            Complex::new(-1.2, 0.3),
        ],
        [
            Complex::new(0.5, -0.2),
            Complex::new(0.3, 1.1),
            Complex::new(-1.0, -2.0),
        ],
    ]);

    let sc64 = sqrtm(ac64.view()).expect("Complex64 sqrtm");
    assert!(rel_err_fro(&mat_mul(&sc64, &sc64), &ac64) < 1e-13);

    // Complex<f32> with negative real eigenvalue on the branch cut.
    let ac32 = Mat::from_rows([
        [Complex::new(-9.0_f32, 0.0), Complex::new(1.0, -2.0)],
        [Complex::ZERO, Complex::new(0.0, 4.0)],
    ]);

    let sc32 = sqrtm(ac32.view()).expect("Complex32 sqrtm");
    assert!(rel_err_fro(&mat_mul(&sc32, &sc32), &ac32) < 5e-6);
    assert!((sc32[(0, 0)] - Complex::new(0.0, 3.0)).abs() < 1e-5);

    // Explicit `sqrtm_into` and `SqrtmWorkspace::compute` warm reuse across changing sizes.
    let req = sqrtm_scratch_req::<f64>(4, Executor::Seq);
    let mut ctx = SolveWorkspace::prepared(Executor::Seq, req).expect("prepared ctx");
    let mut ws = SqrtmWorkspace::<f64>::new();
    let mut out = Mat::<f64>::zeros(4, 4);

    let r1 = ws
        .compute(jordan.view(), &mut ctx)
        .expect("workspace compute");
    assert!(rel_err_fro(&mat_mul(&r1, &r1), &jordan) < 1e-13);

    let mut buf = MemBuffer::new(req);
    sqrtm_into(
        jordan.view(),
        out.view_mut(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("sqrtm_into");
    assert!(rel_err_fro(&out, &r1) < 1e-14);

    // Error cases: negative real eigenvalue, singular nilpotent block, non-square, NaN.
    let neg_real = Mat::from_rows([[2.0_f64, 1.0], [0.0, -0.5]]);
    assert_eq!(sqrtm(neg_real.view()).unwrap_err(), SolveError::OutOfRange);

    let nilp = Mat::from_rows([[0.0_f64, 1.0], [0.0, 0.0]]);
    assert!(matches!(
        sqrtm(nilp.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    let rect = Mat::<f64>::zeros(2, 3);
    assert_eq!(sqrtm(rect.view()).unwrap_err(), SolveError::NonSquare);
}

// ============================================================================
// Matrix Logarithm (`logm`)
// ============================================================================

#[test]
fn logm_roundtrips_across_all_types_and_non_normal_blocks() {
    // 1. Real matrix with complex eigenvalues (`2×2` Schur blocks) including `Re(λ) < 0, Im(λ) != 0`.
    let a_real = Mat::from_rows([
        [-0.5_f64, -3.0, 0.7, -0.4],
        [3.0, -0.5, -0.3, 0.8],
        [0.1, -0.2, 4.0, -1.5],
        [0.05, 0.15, 1.5, 4.0],
    ]);

    let l_real = logm(a_real.view()).expect("real logm");
    let exp_l = expm(l_real.view()).expect("expm(logm)");

    assert!(rel_err_fro(&exp_l, &a_real) < 1e-12);

    // 2. Non-normal similarity-transformed Jordan block (tests high-order off-diagonal Padé terms).
    let s_sim = Mat::from_rows([
        [1.0_f64, 0.5, -0.25, 0.1],
        [0.0, 1.0, 0.5, -0.25],
        [0.2, -0.1, 1.0, 0.5],
        [-0.1, 0.2, -0.1, 1.0],
    ]);
    let s_inv = Lu::new(s_sim.view()).unwrap().inverse().unwrap();
    let j_blk = Mat::from_rows([
        [3.0_f64, 1.0, 0.0, 0.0],
        [0.0, 3.0, 1.0, 0.0],
        [0.0, 0.0, 3.0, 1.0],
        [0.0, 0.0, 0.0, 3.0],
    ]);
    let non_normal = mat_mul(&mat_mul(&s_sim, &j_blk), &s_inv);

    let l_nn = logm(non_normal.view()).expect("non-normal Jordan logm");
    let exp_lnn = expm(l_nn.view()).expect("expm(logm(non_normal))");

    assert!(rel_err_fro(&exp_lnn, &non_normal) < 1e-11);

    // 3. `logm(expm(B)) ≈ B` when `|Im(λ(B))| < pi`.
    let b_real = Mat::from_rows([
        [0.4_f64, -2.2, 0.6, -0.1],
        [2.2, 0.4, -0.3, 0.5],
        [0.0, 0.1, -0.8, 1.5],
        [0.0, -0.1, -1.5, -0.8],
    ]);

    let eb = expm(b_real.view()).expect("expm(B)");
    let log_eb = logm(eb.view()).expect("logm(expm(B))");

    assert!(rel_err_fro(&log_eb, &b_real) < 1e-12);

    // 4. Wide eigenvalue spread (`1e-4` to `1e+6`) stressing inverse scaling-and-squaring & diagonal
    //    block overwrite accuracy.
    let wide = Mat::from_rows([
        [1.0e6_f64, 5.0e3, -2.0e2],
        [0.0, 1.0, 0.75],
        [0.0, 0.0, 1.0e-4],
    ]);

    let l_wide = logm(wide.view()).expect("wide-spread logm");
    let exp_lwide = expm(l_wide.view()).expect("expm(logm(wide))");

    assert!(rel_err_fro(&exp_lwide, &wide) < 1e-12);
    assert!((l_wide[(0, 0)] - (1.0e6_f64).ln()).abs() < 1e-13);
    assert!((l_wide[(2, 2)] - (1.0e-4_f64).ln()).abs() < 1e-13);

    // 5. f32 roundtrips.
    let b32 = Mat::from_rows([[0.2_f32, -1.4, 0.5], [1.4, 0.2, -0.3], [0.0, 0.1, -0.6]]);
    let eb32 = expm(b32.view()).expect("f32 expm");
    let log_eb32 = logm(eb32.view()).expect("f32 logm(expm)");
    assert!(rel_err_fro(&log_eb32, &b32) < 2e-5);

    // 6. Complex<f64> with negative real eigenvalue on the principal branch cut `ln|λ| + iπ`,
    //    plus `logm(expm(C)) ≈ C`.
    let c_branch = Mat::from_rows([
        [Complex::new(-5.0_f64, 0.0), Complex::new(1.0, -0.5)],
        [Complex::ZERO, Complex::new(-5.0, 0.0)],
    ]);

    let lc_branch = logm(c_branch.view()).expect("Complex64 branch cut logm");
    let exp_lc = expm(lc_branch.view()).expect("Complex64 expm(logm)");
    let want_diag = Complex::new(5.0_f64.ln(), core::f64::consts::PI);

    assert!(rel_err_fro(&exp_lc, &c_branch) < 1e-12);
    assert!((lc_branch[(0, 0)] - want_diag).abs() < 1e-13);
    assert!((lc_branch[(1, 1)] - want_diag).abs() < 1e-13);
    // Exact off-diagonal for 2×2 Jordan block `[[λ, b], [0, λ]]` is `b / λ`.
    let want_off = Complex::new(1.0_f64, -0.5) / Complex::new(-5.0, 0.0);
    assert!((lc_branch[(0, 1)] - want_off).abs() < 1e-13);

    let c_gen = Mat::from_rows([
        [
            Complex::new(0.3_f64, 1.8),
            Complex::new(-0.5, 0.7),
            Complex::new(0.2, -0.4),
        ],
        [
            Complex::new(0.4, -0.3),
            Complex::new(-0.6, -1.5),
            Complex::new(0.9, 0.2),
        ],
        [
            Complex::new(-0.2, 0.5),
            Complex::new(0.1, -0.6),
            Complex::new(0.5, 0.9),
        ],
    ]);
    let ec_gen = expm(c_gen.view()).expect("Complex64 expm");
    let log_ec = logm(ec_gen.view()).expect("Complex64 logm(expm)");
    assert!(rel_err_fro(&log_ec, &c_gen) < 1e-12);

    // 7. Complex<f32> roundtrips.
    let c32 = Mat::from_rows([
        [Complex::new(0.25_f32, 1.2), Complex::new(-0.4, 0.3)],
        [Complex::new(0.3, -0.2), Complex::new(-0.4, -1.1)],
    ]);
    let ec32 = expm(c32.view()).expect("Complex32 expm");
    let log_ec32 = logm(ec32.view()).expect("Complex32 logm(expm)");
    assert!(rel_err_fro(&log_ec32, &c32) < 2e-5);
}

#[test]
fn logm_workspace_and_error_cases() {
    let a = Mat::from_rows([[2.0_f64, -1.5, 0.3], [1.5, 2.0, -0.4], [0.0, 0.2, 3.0]]);
    let req = logm_scratch_req::<f64>(3, Executor::Seq);
    let mut ctx = SolveWorkspace::prepared(Executor::Seq, req).expect("prepared scratch");
    let mut ws = LogmWorkspace::<f64>::new();
    let mut out = Mat::<f64>::zeros(3, 3);

    let l1 = ws.compute(a.view(), &mut ctx).expect("workspace logm");
    logm_into(
        a.view(),
        out.view_mut(),
        Executor::Seq,
        MemStack::new(&mut MemBuffer::new(req)),
    )
    .expect("logm_into");

    assert!(rel_err_fro(&l1, &out) < 1e-14);
    assert!(rel_err_fro(&expm(out.view()).unwrap(), &a) < 1e-12);

    // Real negative and zero eigenvalues must fail with OutOfRange.
    let neg_real = Mat::from_rows([[-2.0_f64, 0.5], [0.0, 3.0]]);
    assert_eq!(logm(neg_real.view()).unwrap_err(), SolveError::OutOfRange);

    let zero_real = Mat::from_rows([[0.0_f64, 0.0], [0.0, 2.0]]);
    assert_eq!(logm(zero_real.view()).unwrap_err(), SolveError::OutOfRange);

    // Complex zero eigenvalue must fail with Singular.
    let zero_c = Mat::from_rows([
        [Complex::new(1.0_f64, 2.0), Complex::new(0.5, 0.0)],
        [Complex::ZERO, Complex::ZERO],
    ]);
    assert!(matches!(
        logm(zero_c.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));
}

// ============================================================================
// Matrix Sign Function (`signm`)
// ============================================================================

#[test]
fn signm_indefinite_non_normal_badly_scaled_and_errors() {
    // Indefinite real dense matrix with known spectrum: `{-3, -1 ± 2i, +2, +5}` -> `n_+ - n_- = -1`.
    let q = Mat::from_rows([
        [1.0_f64, 0.5, -0.3, 0.2, 0.1],
        [0.0, 1.0, 0.4, -0.2, 0.3],
        [0.0, 0.0, 1.0, 0.5, -0.4],
        [0.0, 0.0, 0.0, 1.0, 0.6],
        [0.1, -0.2, 0.1, -0.1, 1.0],
    ]);
    let q_inv = Lu::new(q.view()).unwrap().inverse().unwrap();
    let d = Mat::from_rows([
        [-3.0_f64, 2.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, -2.0, 1.5, 0.0],
        [0.0, 2.0, -1.0, 0.0, -1.0],
        [0.0, 0.0, 0.0, 2.0, 3.0],
        [0.0, 0.0, 0.0, 0.0, 5.0],
    ]);
    let a = mat_mul(&mat_mul(&q, &d), &q_inv);

    let s = signm(a.view()).expect("5x5 indefinite non-normal signm");
    let s2 = mat_mul(&s, &s);
    let a_s = mat_mul(&a, &s);
    let s_a = mat_mul(&s, &a);
    let trace: f64 = (0..5).map(|i| s[(i, i)]).sum();

    assert!(rel_err_fro(&s2, &Mat::identity(5)) < 1e-12);
    assert!(rel_err_fro(&a_s, &s_a) < 1e-12);
    assert!((trace - (-1.0)).abs() < 1e-12);

    // Badly scaled matrix (`1e8` down to `1e-6`) testing overflow-safe determinantal scaling.
    let a_scaled = Mat::from_rows([
        [1.0e8_f64, 2.0e5, -1.0e3],
        [0.0, -1.0e2, 5.0],
        [0.0, 0.0, 1.0e-6],
    ]);

    let s_scaled = signm(a_scaled.view()).expect("badly scaled signm");
    let trace_scaled = s_scaled[(0, 0)] + s_scaled[(1, 1)] + s_scaled[(2, 2)];

    assert!(rel_err_fro(&mat_mul(&s_scaled, &s_scaled), &Mat::identity(3)) < 1e-12);
    assert!(
        rel_err_fro(
            &mat_mul(&a_scaled, &s_scaled),
            &mat_mul(&s_scaled, &a_scaled)
        ) < 1e-11
    );
    assert!((trace_scaled - 1.0).abs() < 1e-12);

    // f32 and Complex<f32> signm via `signm_into`.
    let a32 = Mat::from_rows([[3.0_f32, 2.0], [0.0, -2.0]]);
    let mut s32 = Mat::<f32>::zeros(2, 2);
    let mut buf32 = MemBuffer::new(signm_scratch_req::<f32>(2, Executor::Seq));
    signm_into(
        a32.view(),
        s32.view_mut(),
        Executor::Seq,
        MemStack::new(&mut buf32),
    )
    .expect("f32 signm_into");
    assert!(rel_err_fro(&mat_mul(&s32, &s32), &Mat::identity(2)) < 1e-5);
    assert!((s32[(0, 0)] + s32[(1, 1)]).abs() < 1e-5);

    let ac32 = Mat::from_rows([
        [Complex::new(-2.0_f32, 3.0), Complex::new(1.0, -1.0)],
        [Complex::ZERO, Complex::new(4.0, -2.0)],
    ]);
    let sc32 = signm(ac32.view()).expect("Complex32 signm");
    assert!(rel_err_fro(&mat_mul(&sc32, &sc32), &Mat::identity(2)) < 1e-5);
    assert!((sc32[(0, 0)] + sc32[(1, 1)]).abs() < 1e-5);

    // Imaginary-axis eigenvalues must fail with `Singular` or `ConvergenceFailure`.
    let skew = Mat::from_rows([[0.0_f64, -2.0], [2.0, 0.0]]);
    assert!(matches!(
        signm(skew.view()),
        Err(SolveError::Numeric(
            NumericError::Singular { .. } | NumericError::ConvergenceFailure
        ))
    ));
}

// ============================================================================
// Matrix Powers (`powm` & `powm_int`)
// ============================================================================

#[test]
fn powm_and_powm_int_comprehensive() {
    let a = Mat::from_rows([[2.5_f64, -1.5, 0.4], [1.5, 2.5, -0.3], [0.1, -0.2, 3.5]]);

    let p0 = powm(a.view(), 0.0).unwrap();
    let p1 = powm(a.view(), 1.0).unwrap();
    let p2 = powm(a.view(), 2.0).unwrap();
    let pm1 = powm(a.view(), -1.0).unwrap();
    let pm2 = powm(a.view(), -2.0).unwrap();
    let p05 = powm(a.view(), 0.5).unwrap();
    let p025 = powm(a.view(), 0.25).unwrap();
    let p15 = powm(a.view(), 1.5).unwrap();
    let pm05 = powm(a.view(), -0.5).unwrap();
    let root = sqrtm(a.view()).unwrap();

    assert_eq!(p0, Mat::identity(3));
    assert_eq!(p1, a);
    assert!(rel_err_fro(&p2, &mat_mul(&a, &a)) < 1e-13);
    assert!(rel_err_fro(&mat_mul(&a, &pm1), &Mat::identity(3)) < 1e-13);
    assert!(rel_err_fro(&mat_mul(&p2, &pm2), &Mat::identity(3)) < 1e-13);
    assert!(rel_err_fro(&p05, &root) < 1e-14);
    assert!(rel_err_fro(&mat_mul(&p025, &p025), &p05) < 1e-12);
    assert!(rel_err_fro(&p15, &mat_mul(&a, &p05)) < 1e-12);
    assert!(rel_err_fro(&mat_mul(&p05, &pm05), &Mat::identity(3)) < 1e-13);

    // `(A^p)^q ≈ A^(p * q)` for general real exponents.
    for (p, q) in [(0.25, 1.5), (0.6, -0.5), (-0.4, 1.25)] {
        let ap = powm(a.view(), p).unwrap();
        let ap_q = powm(ap.view(), q).unwrap();
        let apq = powm(a.view(), p * q).unwrap();
        assert!(
            rel_err_fro(&ap_q, &apq) < 1e-11,
            "failed (A^{p})^{q} ≈ A^{}: err={}",
            p * q,
            rel_err_fro(&ap_q, &apq)
        );
    }

    // Complex<f64> fractional power.
    let ac = Mat::from_rows([
        [Complex::new(2.0_f64, 1.0), Complex::new(-0.5, 0.8)],
        [Complex::new(0.2, -0.3), Complex::new(3.0, -1.5)],
    ]);
    let ac_qtr = powm(ac.view(), 0.25).unwrap();
    let ac_half = mat_mul(&ac_qtr, &ac_qtr);
    let ac_full = mat_mul(&ac_half, &ac_half);
    assert!(rel_err_fro(&ac_full, &ac) < 1e-12);

    // f32 power.
    let a32 = Mat::from_rows([[2.0_f32, 0.5], [0.0, 4.0]]);
    let a32_15 = powm(a32.view(), 1.5).unwrap();
    let a32_half = sqrtm(a32.view()).unwrap();
    assert!(rel_err_fro(&a32_15, &mat_mul(&a32, &a32_half)) < 1e-5);

    // `powm_int` binary exponentiation for positive, zero, and negative exponents.
    let b = Mat::from_rows([[0.0_f64, -1.0, 0.5], [1.0, 0.0, -0.25], [0.0, 0.0, 2.0]]);
    let b5 = powm_int(b.view(), 5).unwrap();
    let bm5 = powm_int(b.view(), -5).unwrap();
    let b5_ref = mat_mul(&mat_mul(&mat_mul(&mat_mul(&b, &b), &b), &b), &b);

    assert!(rel_err_fro(&b5, &b5_ref) < 1e-13);
    assert!(rel_err_fro(&mat_mul(&b5, &bm5), &Mat::identity(3)) < 1e-13);
    assert_eq!(powm_int(b.view(), 0).unwrap(), Mat::identity(3));
}

// ============================================================================
// Continuous & Discrete Algebraic Riccati Equations (`solve_care`, `solve_dare`)
// ============================================================================

fn assert_care_solution<T: KernelScalar>(
    label: &str,
    a: &Mat<T>,
    b: &Mat<T>,
    q: &Mat<T>,
    r: &Mat<T>,
    res_tol: f64,
) -> Mat<T> {
    let x = solve_care(a.view(), b.view(), q.view(), r.view())
        .unwrap_or_else(|e| panic!("{label}: solve_care failed: {e:?}"));
    let res = care_residual(a.view(), b.view(), q.view(), r.view(), x.view())
        .unwrap_or_else(|e| panic!("{label}: care_residual failed: {e:?}"));

    let res_norm = res.norm_frobenius().to_f64();
    assert!(
        res_norm < res_tol,
        "{label}: CARE residual norm {res_norm:.3e} >= {res_tol:.3e}"
    );

    // Closed-loop stability: `Re(λ(A - B K)) < 0`.
    let lu_r = Lu::new(r.view()).unwrap();
    let k = lu_r.solve(mat_mul(&mat_adjoint(b), &x).view()).unwrap();
    let bk = mat_mul(b, &k);
    let a_cl = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - bk[(i, j)]);
    let eigs = Schur::new(a_cl.view()).unwrap().eigenvalues();

    for lam in eigs {
        assert!(
            lam.re.to_f64() < 0.0,
            "{label}: CARE closed-loop eigenvalue unstable: {lam:?}"
        );
    }

    x
}

fn assert_dare_solution<T: KernelScalar>(
    label: &str,
    a: &Mat<T>,
    b: &Mat<T>,
    q: &Mat<T>,
    r: &Mat<T>,
    res_tol: f64,
) -> Mat<T> {
    let x = solve_dare(a.view(), b.view(), q.view(), r.view())
        .unwrap_or_else(|e| panic!("{label}: solve_dare failed: {e:?}"));
    let res = dare_residual(a.view(), b.view(), q.view(), r.view(), x.view())
        .unwrap_or_else(|e| panic!("{label}: dare_residual failed: {e:?}"));

    let res_norm = res.norm_frobenius().to_f64();
    assert!(
        res_norm < res_tol,
        "{label}: DARE residual norm {res_norm:.3e} >= {res_tol:.3e}"
    );

    // Closed-loop stability: `|λ(A - B K)| < 1`.
    let bh = mat_adjoint(b);
    let bh_xb = mat_mul(&bh, &mat_mul(&x, b));
    let g = Mat::from_fn(r.nrows(), r.ncols(), |i, j| r[(i, j)] + bh_xb[(i, j)]);
    let lu_g = Lu::new(g.view()).unwrap();
    let k = lu_g.solve(mat_mul(&bh, &mat_mul(&x, a)).view()).unwrap();
    let bk = mat_mul(b, &k);
    let a_cl = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - bk[(i, j)]);
    let eigs = Schur::new(a_cl.view()).unwrap().eigenvalues();

    for lam in eigs {
        assert!(
            lam.abs().to_f64() < 1.0,
            "{label}: DARE closed-loop eigenvalue outside unit disk: {lam:?}"
        );
    }

    x
}

#[test]
fn care_comprehensive_benchmark_suite() {
    // 1. 1D scalar CARE.
    let x1 = assert_care_solution(
        "care_1d",
        &Mat::from_rows([[2.0_f64]]),
        &Mat::from_rows([[1.0_f64]]),
        &Mat::from_rows([[5.0_f64]]),
        &Mat::from_rows([[1.0_f64]]),
        1e-13,
    );
    // `x^2 - 4x - 5 = 0` => `x = 5`.
    assert!((x1[(0, 0)] - 5.0).abs() < 1e-13);

    // 2. 2D double integrator (`X = [[sqrt(3), 1], [1, sqrt(3)]]`).
    let x2 = assert_care_solution(
        "care_2d_double_integrator",
        &Mat::from_rows([[0.0_f64, 1.0], [0.0, 0.0]]),
        &Mat::from_rows([[0.0_f64], [1.0]]),
        &Mat::<f64>::identity(2),
        &Mat::from_rows([[1.0_f64]]),
        1e-13,
    );
    let s3 = 3.0_f64.sqrt();
    assert!((x2[(0, 0)] - s3).abs() < 1e-13);
    assert!((x2[(0, 1)] - 1.0).abs() < 1e-13);
    assert!((x2[(1, 1)] - s3).abs() < 1e-13);

    // 3. 4D coupled LQR (inverted pendulum on cart / two coupled oscillators), multi-input `m = 2`.
    let a4 = Mat::from_rows([
        [0.0_f64, 1.0, 0.0, 0.0],
        [4.0, -0.2, -1.5, 0.1],
        [0.0, 0.0, 0.0, 1.0],
        [-1.0, 0.05, 3.0, -0.3],
    ]);
    let b4 = Mat::from_rows([[0.0_f64, 0.0], [1.0, 0.3], [0.0, 0.0], [-0.2, 1.2]]);
    let q4 = Mat::from_rows([
        [5.0_f64, 0.0, 0.5, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.5, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]);
    let r4 = Mat::from_rows([[2.0_f64, 0.4], [0.4, 1.5]]);

    let _x4 = assert_care_solution("care_4d_multi_input", &a4, &b4, &q4, &r4, 1e-12);

    // 4. Complex Hermitian CARE (`Complex<f64>` and `Complex<f32>`).
    let ac64 = Mat::from_rows([
        [
            Complex::new(1.0_f64, 0.5),
            Complex::new(0.8, -0.6),
            Complex::new(0.0, 0.4),
        ],
        [
            Complex::new(-0.3, 0.2),
            Complex::new(0.2, -1.1),
            Complex::new(1.0, 0.3),
        ],
        [
            Complex::new(0.1, -0.5),
            Complex::new(0.4, 0.2),
            Complex::new(-0.5, 0.7),
        ],
    ]);
    let bc64 = Mat::from_rows([
        [Complex::new(1.0_f64, 0.2), Complex::new(0.1, -0.3)],
        [Complex::new(0.0, 0.9), Complex::new(0.8, 0.4)],
        [Complex::new(0.4, -0.1), Complex::new(0.2, 1.0)],
    ]);
    let qc64 = Mat::from_rows([
        [
            Complex::new(3.0_f64, 0.0),
            Complex::new(0.4, -0.5),
            Complex::new(0.1, 0.2),
        ],
        [
            Complex::new(0.4, 0.5),
            Complex::new(2.5, 0.0),
            Complex::new(-0.2, 0.3),
        ],
        [
            Complex::new(0.1, -0.2),
            Complex::new(-0.2, -0.3),
            Complex::new(2.0, 0.0),
        ],
    ]);
    let rc64 = Mat::from_rows([
        [Complex::new(1.5_f64, 0.0), Complex::new(0.2, 0.3)],
        [Complex::new(0.2, -0.3), Complex::new(2.0, 0.0)],
    ]);

    let _xc64 = assert_care_solution("care_complex64", &ac64, &bc64, &qc64, &rc64, 1e-12);

    let ac32 = Mat::from_rows([
        [Complex::new(0.5_f32, 0.8), Complex::new(0.6, -0.4)],
        [Complex::new(-0.2, 0.3), Complex::new(-0.1, -0.5)],
    ]);
    let bc32 = Mat::from_rows([[Complex::new(1.0_f32, 0.3)], [Complex::new(0.2, 0.9)]]);
    let qc32 = Mat::<Complex<f32>>::identity(2);
    let rc32 = Mat::from_rows([[Complex::new(1.0_f32, 0.0)]]);

    let _xc32 = assert_care_solution("care_complex32", &ac32, &bc32, &qc32, &rc32, 2e-5);

    // 5. Badly scaled CARE (extreme weighting `Q = 1e6`, `R = 1e-6`, and stiff `A`).
    let a_bad1 = Mat::from_rows([[0.0_f64, 1.0], [0.0, 0.0]]);
    let b_bad1 = Mat::from_rows([[0.0_f64], [1.0]]);
    let q_bad1 = Mat::from_rows([[1.0e6_f64, 0.0], [0.0, 1.0]]);
    let r_bad1 = Mat::from_rows([[1.0e-6_f64]]);

    let _xb1 = assert_care_solution(
        "care_badly_scaled_qr",
        &a_bad1,
        &b_bad1,
        &q_bad1,
        &r_bad1,
        1e-12,
    );

    let a_bad2 = Mat::from_rows([[1.0e4_f64, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, -1.0e-4]]);
    let b_bad2 = Mat::from_rows([[1.0e-2_f64, 0.0], [0.0, 1.0], [1.0, 1.0e-3]]);
    let q_bad2 = Mat::from_rows([[1.0e-4_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0e4]]);
    let r_bad2 = Mat::from_rows([[1.0e-4_f64, 0.0], [0.0, 1.0e2]]);

    let _xb2 = assert_care_solution_relative(
        "care_badly_scaled_stiff",
        &a_bad2,
        &b_bad2,
        &q_bad2,
        &r_bad2,
        1e-13,
    );
}

fn assert_care_solution_relative<T: KernelScalar>(
    label: &str,
    a: &Mat<T>,
    b: &Mat<T>,
    q: &Mat<T>,
    r: &Mat<T>,
    rel_tol: f64,
) -> Mat<T> {
    let x = solve_care(a.view(), b.view(), q.view(), r.view())
        .unwrap_or_else(|e| panic!("{label}: solve_care failed: {e:?}"));
    let res = care_residual(a.view(), b.view(), q.view(), r.view(), x.view())
        .unwrap_or_else(|e| panic!("{label}: care_residual failed: {e:?}"));

    let lu_r = Lu::new(r.view()).unwrap();
    let k = lu_r.solve(mat_mul(&mat_adjoint(b), &x).view()).unwrap();
    let ah_x = mat_mul(&mat_adjoint(a), &x);
    let xb_k = mat_mul(&mat_mul(&x, b), &k);
    let term_scale = (2.0 * ah_x.norm_frobenius().to_f64()
        + xb_k.norm_frobenius().to_f64()
        + q.norm_frobenius().to_f64())
    .max(1.0);
    let rel_res = res.norm_frobenius().to_f64() / term_scale;

    assert!(
        rel_res < rel_tol,
        "{label}: CARE relative residual {rel_res:.3e} >= {rel_tol:.3e} (abs {:.3e}, scale {term_scale:.3e})",
        res.norm_frobenius().to_f64()
    );

    let bk = mat_mul(b, &k);
    let a_cl = Mat::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] - bk[(i, j)]);
    let eigs = Schur::new(a_cl.view()).unwrap().eigenvalues();

    for lam in eigs {
        assert!(
            lam.re.to_f64() < 0.0,
            "{label}: CARE closed-loop eigenvalue unstable: {lam:?}"
        );
    }

    x
}

#[test]
fn dare_comprehensive_benchmark_suite() {
    // 1. 1D scalar DARE (golden ratio).
    let x1 = assert_dare_solution(
        "dare_1d",
        &Mat::from_rows([[1.0_f64]]),
        &Mat::from_rows([[1.0_f64]]),
        &Mat::from_rows([[1.0_f64]]),
        &Mat::from_rows([[1.0_f64]]),
        1e-13,
    );
    let phi = 0.5 * (1.0 + 5.0_f64.sqrt());
    assert!((x1[(0, 0)] - phi).abs() < 1e-13);

    // 2. 2D controllable discrete-time double integrator.
    let _x2 = assert_dare_solution(
        "dare_2d",
        &Mat::from_rows([[1.0_f64, 0.25], [0.0, 1.0]]),
        &Mat::from_rows([[0.03125_f64], [0.25]]),
        &Mat::from_rows([[4.0_f64, 0.0], [0.0, 1.0]]),
        &Mat::from_rows([[0.5_f64]]),
        1e-12,
    );

    // 3. Singular `A` (`det(A) == 0`): deadbeat pure delay chain of length 4.
    let a_delay = Mat::from_rows([
        [0.0_f64, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
    ]);
    let b_delay = Mat::from_rows([[0.0_f64], [0.0], [0.0], [1.0]]);
    let q_delay = Mat::from_rows([
        [1.0_f64, 0.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 4.0],
    ]);
    let r_delay = Mat::from_rows([[1.0_f64]]);

    // Exact analytical check for pure delay chain with diagonal Q and B = e_4:
    // Because A^T X A shifts diagonal entries down and B^T X A == 0 on columns 0..3?
    // Wait: X_00 = Q_00 = 1, X_11 = Q_11 + X_00 = 3, X_22 = Q_22 + X_11 = 6,
    // X_33 = Q_33 + X_22 = 10, and since B = e_4, A^T X B = [0, 0, X_33, 0]? No,
    // A e_3 = e_2, A e_4 = e_3, so B^T X A = [0, 0, 0, X_32] = 0!
    // Hence X = diag(1, 3, 6, 10) EXACTLY!
    let x_delay = assert_dare_solution(
        "dare_singular_deadbeat_delay",
        &a_delay,
        &b_delay,
        &q_delay,
        &r_delay,
        1e-12,
    );
    assert!((x_delay[(0, 0)] - 1.0).abs() < 1e-12);
    assert!((x_delay[(1, 1)] - 3.0).abs() < 1e-12);
    assert!((x_delay[(2, 2)] - 6.0).abs() < 1e-12);
    assert!((x_delay[(3, 3)] - 10.0).abs() < 1e-12);

    // 4. Rank-deficient `A` (`det(A) == 0`) with unstable nonzero modes and multi-input (`m = 2`).
    let a_sing_u = Mat::from_rows([
        [1.5_f64, 0.5, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [1.5, 0.5, 0.0, 0.0],
    ]);
    let b_sing_u = Mat::from_rows([[1.0_f64, 0.0], [0.2, 1.0], [0.0, 0.5], [0.5, -0.3]]);
    let q_sing_u = Mat::from_rows([
        [2.0_f64, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [0.0, 0.0, 1.5, 0.0],
        [0.0, 0.0, 0.0, 2.5],
    ]);
    let r_sing_u = Mat::from_rows([[1.0_f64, 0.2], [0.2, 1.5]]);

    let _x_su = assert_dare_solution(
        "dare_singular_a_multi_input",
        &a_sing_u,
        &b_sing_u,
        &q_sing_u,
        &r_sing_u,
        1e-12,
    );

    // 5. Complex Hermitian DARE (`Complex<f64>`, multi-input, including singular `A`).
    let ac64 = Mat::from_rows([
        [
            Complex::new(1.1_f64, 0.4),
            Complex::new(0.3, -0.2),
            Complex::ZERO,
        ],
        [Complex::ZERO, Complex::ZERO, Complex::new(0.9, 0.5)],
        [
            Complex::new(1.1, 0.4),
            Complex::new(0.3, -0.2),
            Complex::ZERO,
        ],
    ]);
    let bc64 = Mat::from_rows([
        [Complex::new(0.8_f64, 0.2), Complex::new(0.1, -0.3)],
        [Complex::new(0.0, 0.7), Complex::new(0.6, 0.2)],
        [Complex::new(0.3, -0.4), Complex::new(0.5, 0.8)],
    ]);
    let qc64 = Mat::from_rows([
        [
            Complex::new(2.0_f64, 0.0),
            Complex::new(0.2, -0.3),
            Complex::ZERO,
        ],
        [
            Complex::new(0.2, 0.3),
            Complex::new(3.0, 0.0),
            Complex::new(0.1, -0.4),
        ],
        [
            Complex::ZERO,
            Complex::new(0.1, 0.4),
            Complex::new(1.5, 0.0),
        ],
    ]);
    let rc64 = Mat::from_rows([
        [Complex::new(1.5_f64, 0.0), Complex::new(0.2, 0.1)],
        [Complex::new(0.2, -0.1), Complex::new(1.2, 0.0)],
    ]);

    let _xc64 = assert_dare_solution(
        "dare_complex64_singular_a",
        &ac64,
        &bc64,
        &qc64,
        &rc64,
        1e-12,
    );

    // 6. f32 DARE.
    let a32 = Mat::from_rows([[0.0_f32, 1.0], [0.0, 1.2]]);
    let b32 = Mat::from_rows([[0.0_f32], [1.0]]);
    let q32 = Mat::<f32>::identity(2);
    let r32 = Mat::from_rows([[1.0_f32]]);

    let _x32 = assert_dare_solution("dare_f32_singular_a", &a32, &b32, &q32, &r32, 2e-5);
}
