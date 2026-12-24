//! Regression tests derived from external open-source numerical linear algebra test suites:
//! - Netlib Reference LAPACK 3.12.1 (`TESTING/LIN` and `TESTING/EIG`)
//! - Nicholas J. Higham's *Test Matrix Toolbox* (`ACM TOMS 745` / MATLAB `gallery`)

use gemmstone_core::Float;
use gemmstone_core::{Elementary, Executor, MemBuffer, MemStack, VectorView, VectorViewMut};
use gemmstone_dense::{
    Cholesky, ColPivQr, Complex, ConjTrans, HermitianEigen, KernelReal, KernelScalar, Lu, Mat,
    MixedLu, MixedLuOptions, Qr, Qz, Schur, Side, Svd, SvdJob, Zero, matrix_hermitian_norm_1,
    matrix_norm_1,
};

// ---------------------------------------------------------------------------
// Regression 1: Complex & real `rcond_1` near overflow and underflow
// (Netlib LAPACK `CGE`/`ZGE` type 11, `CPO`/`ZPO` type 9)
// ---------------------------------------------------------------------------

fn check_rcond_extreme_scale<T: KernelScalar>(n: usize, scale: T::Real) {
    // Build a diagonally dominant Hermitian positive-definite matrix scaled by `scale`.
    // For complex `T`, include nonzero off-diagonal imaginary parts so complex pivot divisions
    // exercise both real and imaginary components near `MAX` and `MIN_POSITIVE`.
    let mut a = Mat::<T>::zeros(n, n);
    let diag_base = T::Real::from_f64((n as f64) + 2.0);
    let is_complex = std::mem::size_of::<T>() != std::mem::size_of::<T::Real>();
    for i in 0..n {
        a[(i, i)] = T::from_real(diag_base * scale);
        for j in (i + 1)..n {
            let re = T::Real::from_f64(0.15 / ((j - i) as f64 + 1.0)) * scale;
            let val = if is_complex {
                let im = T::Real::from_f64(0.07 / ((j - i) as f64 + 2.0)) * scale;
                make_complex::<T>(re, im)
            } else {
                T::from_real(re)
            };
            a[(i, j)] = val;
            a[(j, i)] = val.conj();
        }
    }

    let a_norm_1 = matrix_norm_1(a.view()).unwrap();
    let mut lu_buf = MemBuffer::new(Lu::<T>::factor_scratch_req(n, Executor::Seq));
    let lu = Lu::factor_with_scratch(
        a.view(),
        gemmstone_dense::LuOptions::default()
            .equilibrate(false)
            .pivot_tolerance(T::Real::ZERO),
        Executor::Seq,
        MemStack::new(&mut lu_buf),
    )
    .unwrap();
    let mut rc_buf = MemBuffer::new(Lu::<T>::rcond_scratch_req(n, Executor::Seq));
    let rc_lu = lu
        .estimate_rcond_1(a_norm_1, Executor::Seq, MemStack::new(&mut rc_buf))
        .unwrap();
    assert!(
        rc_lu > T::Real::from_f64(0.25) && rc_lu <= T::Real::from_f64(1.0),
        "LU rcond failed at scale={:?}: got {:?}",
        scale.to_f64(),
        rc_lu.to_f64()
    );

    let h_norm_1 = matrix_hermitian_norm_1(a.view(), Side::Lower).unwrap();
    let mut ch_buf = MemBuffer::new(Cholesky::<T>::factor_scratch_req(n, Executor::Seq));
    let chol = Cholesky::factor(
        a.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut ch_buf),
    )
    .unwrap();
    let mut chc_buf = MemBuffer::new(Cholesky::<T>::rcond_scratch_req(n, Executor::Seq));
    let rc_chol = chol
        .estimate_rcond_1(h_norm_1, Executor::Seq, MemStack::new(&mut chc_buf))
        .unwrap();
    assert!(
        rc_chol > T::Real::from_f64(0.25) && rc_chol <= T::Real::from_f64(1.0),
        "Cholesky rcond failed at scale={:?}: got {:?}",
        scale.to_f64(),
        rc_chol.to_f64()
    );
}

#[inline]
fn make_complex<T: KernelScalar>(re: T::Real, im: T::Real) -> T {
    let mut out = T::from_real(re);
    if let Some(c) = (&mut out as &mut dyn std::any::Any).downcast_mut::<Complex<f32>>() {
        c.im = im.to_f64() as f32;
    } else if let Some(c) = (&mut out as &mut dyn std::any::Any).downcast_mut::<Complex<f64>>() {
        c.im = im.to_f64();
    }
    out
}

#[test]
fn rcond_complex_and_real_near_overflow_and_underflow() {
    for &n in &[1usize, 2, 5, 10] {
        check_rcond_extreme_scale::<f64>(n, 1e305);
        check_rcond_extreme_scale::<f64>(n, 1e-302);
        check_rcond_extreme_scale::<Complex<f64>>(n, 1e305);
        check_rcond_extreme_scale::<Complex<f64>>(n, 1e-302);

        check_rcond_extreme_scale::<f32>(n, 1e35);
        check_rcond_extreme_scale::<f32>(n, 1e-33);
        check_rcond_extreme_scale::<Complex<f32>>(n, 1e35);
        check_rcond_extreme_scale::<Complex<f32>>(n, 1e-33);
    }
}

// ---------------------------------------------------------------------------
// Regression 2: `HermitianEigen` convergence on large clustered spectra
// (Netlib LAPACK `SEP` `JTYPE = 10` at `N >= 62` and Higham `pei(64, 1e-8)`)
// ---------------------------------------------------------------------------

fn check_clustered_hermitian_eigen<T: KernelScalar>(n: usize, cluster_val: T::Real) {
    // Construct A = Q * diag(1, ±cluster_val, ..., ±cluster_val) * Q^H using a dense
    // Householder unitary Q = I - 2 u u^H / ||u||^2 (mirrors LAPACK SEP JTYPE=10).
    let is_complex = std::mem::size_of::<T>() != std::mem::size_of::<T::Real>();
    let mut u = Vec::with_capacity(n);
    let mut norm_sq = T::Real::ZERO;
    for i in 0..n {
        let re = T::Real::from_f64(((i as f64 * 1.37 + 0.5).sin()) + 0.3);
        let ui = if is_complex {
            let im = T::Real::from_f64(((i as f64 * 2.11 + 1.1).cos()) * 0.6);
            make_complex::<T>(re, im)
        } else {
            T::from_real(re)
        };
        norm_sq += ui.abs_sq();
        u.push(ui);
    }
    let two_over_norm = T::Real::from_f64(2.0) / norm_sq;

    // Build explicit Q = I - (2/||u||^2) u u^H
    let mut q = Mat::<T>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let delta = if i == j {
                T::from_real(T::Real::from_f64(1.0))
            } else {
                T::ZERO
            };
            q[(i, j)] = delta - (u[i] * u[j].conj()).scale(two_over_norm);
        }
    }

    let mut target_eigs = Vec::with_capacity(n);
    target_eigs.push(T::Real::from_f64(1.0));
    for i in 1..n {
        let sgn = if i % 2 == 0 { 1.0 } else { -1.0 };
        target_eigs.push(cluster_val * T::Real::from_f64(sgn));
    }

    // A = Q * diag(target_eigs) * Q^H
    let mut a = Mat::<T>::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = T::ZERO;
            for k in 0..n {
                sum += (q[(i, k)] * q[(j, k)].conj()).scale(target_eigs[k]);
            }
            if i == j {
                a[(i, i)] = T::from_real(sum.real());
            } else {
                a[(i, j)] = sum;
                a[(j, i)] = sum.conj();
            }
        }
    }

    let eig = HermitianEigen::new(a.view(), Side::Lower)
        .expect("HermitianEigen must converge on large clustered spectrum");
    let vals = eig.eigenvalues();
    assert!(vals.windows(2).all(|w| w[0] <= w[1]));

    // Check reconstruction ||A - V diag(λ) V^H||_F / ||A||_F and unitarity ||I - V^H V||_F
    let v = eig.eigenvectors();
    let mut a_frob_sq = T::Real::ZERO;
    let mut err_sq = T::Real::ZERO;
    let mut orth_sq = T::Real::ZERO;
    for i in 0..n {
        for j in 0..n {
            a_frob_sq += a[(i, j)].abs_sq();
            let mut recon = T::ZERO;
            let mut vhv = T::ZERO;
            for k in 0..n {
                recon += (v[(i, k)] * v[(j, k)].conj()).scale(vals[k]);
                vhv += v[(k, i)].conj() * v[(k, j)];
            }
            err_sq += (a[(i, j)] - recon).abs_sq();
            let eye = if i == j {
                T::from_real(T::Real::from_f64(1.0))
            } else {
                T::ZERO
            };
            orth_sq += (vhv - eye).abs_sq();
        }
    }
    let tol = T::Real::from_f64(250.0 * n as f64) * T::Real::EPSILON;
    let rel_err = err_sq.sqrt() / a_frob_sq.sqrt();
    let orth_err = orth_sq.sqrt();
    assert!(
        rel_err < tol && orth_err < tol,
        "n={n}: rel_err={:?}, orth_err={:?}, tol={:?}",
        rel_err.to_f64(),
        orth_err.to_f64(),
        tol.to_f64()
    );
}

#[test]
fn hermitian_eigen_clustered_spectrum_n64_all_precisions() {
    check_clustered_hermitian_eigen::<f64>(64, f64::EPSILON);
    check_clustered_hermitian_eigen::<f64>(70, f64::EPSILON);
    check_clustered_hermitian_eigen::<f32>(64, f32::EPSILON);
    check_clustered_hermitian_eigen::<Complex<f64>>(64, f64::EPSILON);
    check_clustered_hermitian_eigen::<Complex<f32>>(64, f32::EPSILON);
}

// ---------------------------------------------------------------------------
// Regression 3: Float `Schur` 2x2 blocks satisfy LAPACK `dlanv2` exact canonical form
// (Netlib LAPACK `SES`/`DES` tests 1, 4, 7)
// ---------------------------------------------------------------------------

fn check_real_schur_canonical<R: KernelReal>(a: &Mat<R>) {
    let n = a.nrows();
    let schur = Schur::new(a.view()).unwrap();
    let t = schur.t();
    let eigs = schur.complex_eigenvalues();
    assert_eq!(eigs.len(), n);

    let mut i = 0;
    while i < n {
        if i + 1 < n && t[(i + 1, i)] != R::ZERO {
            // Must not have consecutive nonzero subdiagonals
            if i + 2 < n {
                assert_eq!(
                    t[(i + 2, i + 1)],
                    R::ZERO,
                    "consecutive nonzero subdiagonals at {i}"
                );
            }
            let t11 = t[(i, i)];
            let t12 = t[(i, i + 1)];
            let t21 = t[(i + 1, i)];
            let t22 = t[(i + 1, i + 1)];
            assert_eq!(
                t11, t22,
                "LAPACK canonical 2x2 Schur form requires exact T(i,i) == T(i+1,i+1)"
            );
            assert_ne!(t12, R::ZERO, "2x2 Schur block must have nonzero T(i,i+1)");
            assert_ne!(
                t12 > R::ZERO,
                t21 > R::ZERO,
                "2x2 Schur block must have opposite signs on T(i,i+1) and T(i+1,i)"
            );
            let wi_expected = t21.abs().sqrt() * t12.abs().sqrt();
            let wi_tol = R::from_f64(16.0) * R::EPSILON * wi_expected.max(R::MIN_POSITIVE);
            assert!((eigs[i].im - wi_expected).abs() <= wi_tol);
            assert!((eigs[i + 1].im + wi_expected).abs() <= wi_tol);
            assert_eq!(eigs[i].re, t11);
            assert_eq!(eigs[i + 1].re, t22);
            i += 2;
        } else {
            assert_eq!(eigs[i].im, R::ZERO);
            assert_eq!(eigs[i].re, t[(i, i)]);
            i += 1;
        }
    }
}

#[test]
fn real_schur_2x2_blocks_strict_lapack_canonical_form() {
    // Deterministic pseudorandom matrices with abundant complex-conjugate pairs,
    // across both f32 and f64 and extreme scales.
    for &n in &[2usize, 3, 5, 12, 24] {
        for &scale in &[1.0_f64, 1e-120, 1e120] {
            let mut a64 = Mat::<f64>::zeros(n, n);
            let mut state = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678;
            for i in 0..n {
                for j in 0..n {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
                    a64[(i, j)] = u * scale;
                }
            }
            check_real_schur_canonical(&a64);
        }
        for &scale in &[1.0_f32, 1e-20, 1e20] {
            let mut a32 = Mat::<f32>::zeros(n, n);
            let mut state = (n as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ 0xdead_beef;
            for i in 0..n {
                for j in 0..n {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let u = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                    a32[(i, j)] = u * scale;
                }
            }
            check_real_schur_canonical(&a32);
        }
    }
}

// ---------------------------------------------------------------------------
// Regression 4: `Qz` canonicalizes `-0.0` and splits extreme `f32` real 2x2 blocks
// (Netlib LAPACK `SGS` `N=2 JTYPE=22` and `DGS`/`SGS` deflated zeros)
// ---------------------------------------------------------------------------

#[test]
fn qz_no_negative_zero_and_f32_extreme_2x2_real_block_splits() {
    // 1. Diagonal pencil with zero and negative eigenvalues must not leave `-0.0` on S or T.
    let a = Mat::from_row_major_vec(2, 2, vec![0.0_f64, 0.0, 0.0, -1.0]).unwrap();
    let b = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();
    let qz = Qz::new(a.view(), b.view()).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            let sv = qz.s()[(i, j)];
            let tv = qz.t()[(i, j)];
            if sv == 0.0 {
                assert!(!sv.is_sign_negative(), "S[({i},{j})] was -0.0");
            }
            if tv == 0.0 {
                assert!(!tv.is_sign_negative(), "T[({i},{j})] was -0.0");
            }
        }
    }

    // 2. Extreme (large, small) f32 2x2 pencil with real eigenvalues that previously
    //    escaped `try_split_real_2x2` with `S[1, 0] != 0` and `im == 0` (SGS N=2 JTYPE=22).
    let a32 = Mat::from_row_major_vec(
        2,
        2,
        vec![
            2.806_268_4e23_f32,
            5.628_121e16,
            -2.848_878e23,
            -5.530_964e16,
        ],
    )
    .unwrap();
    let b32 = Mat::from_row_major_vec(2, 2, vec![2.322_189_8e-24_f32, 0.0, 0.0, 2.163_524_6e-31])
        .unwrap();
    let qz32 = Qz::new(a32.view(), b32.view()).unwrap();
    let eigs = qz32.eigenvalues();
    assert_eq!(eigs.len(), 2);
    if qz32.s()[(1, 0)] != 0.0 {
        assert_ne!(
            eigs[0].0.im, 0.0,
            "2x2 QZ block with S(1,0) != 0 must have nonzero imaginary eigenvalue part"
        );
    } else {
        assert_eq!(eigs[0].0.im, 0.0);
        assert_eq!(eigs[1].0.im, 0.0);
    }
}

// ---------------------------------------------------------------------------
// Higham Test Matrix Toolbox (`ACM TOMS 745` / MATLAB `gallery`) adversarial suite
// ---------------------------------------------------------------------------

fn mat_inf_norm(a: &Mat<f64>) -> f64 {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)].abs()).sum::<f64>())
        .fold(0.0f64, f64::max)
}

fn mat_frob_norm(a: &Mat<f64>) -> f64 {
    let mut s = 0.0;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            s += a[(i, j)] * a[(i, j)];
        }
    }
    s.sqrt()
}

fn matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let (m, k, n) = (a.nrows(), a.ncols(), b.ncols());
    let mut c = Mat::<f64>::zeros(m, n);
    for i in 0..m {
        for j in 0..n {
            let mut s = 0.0;
            for p in 0..k {
                s += a[(i, p)] * b[(p, j)];
            }
            c[(i, j)] = s;
        }
    }
    c
}

fn transpose(a: &Mat<f64>) -> Mat<f64> {
    let mut t = Mat::<f64>::zeros(a.ncols(), a.nrows());
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            t[(j, i)] = a[(i, j)];
        }
    }
    t
}

fn diff_frob(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut s = 0.0;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let d = a[(i, j)] - b[(i, j)];
            s += d * d;
        }
    }
    s.sqrt()
}

fn orth_err(q: &Mat<f64>) -> f64 {
    let qtq = matmul(&transpose(q), q);
    let k = qtq.nrows();
    let mut s = 0.0;
    for i in 0..k {
        for j in 0..k {
            let d = qtq[(i, j)] - if i == j { 1.0 } else { 0.0 };
            s += d * d;
        }
    }
    s.sqrt()
}

fn matvec(a: &Mat<f64>, x: &[f64]) -> Vec<f64> {
    (0..a.nrows())
        .map(|i| (0..a.ncols()).map(|j| a[(i, j)] * x[j]).sum())
        .collect()
}

fn rel_backward_err(a: &Mat<f64>, x: &[f64], b: &[f64]) -> f64 {
    let ax = matvec(a, x);
    let r_inf = ax
        .iter()
        .zip(b)
        .map(|(ai, bi)| (ai - bi).abs())
        .fold(0.0f64, f64::max);
    let x_inf = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let b_inf = b.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    r_inf / (mat_inf_norm(a) * x_inf + b_inf).max(f64::MIN_POSITIVE)
}

fn hilbert(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = 1.0 / (i + j + 1) as f64;
        }
    }
    a
}

fn wilkinson(n: usize) -> Mat<f64> {
    let m = (n - 1) / 2;
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        a[(i, i)] = (i as isize - m as isize).unsigned_abs() as f64;
        if i + 1 < n {
            a[(i, i + 1)] = 1.0;
            a[(i + 1, i)] = 1.0;
        }
    }
    a
}

fn kahan(n: usize, theta: f64) -> Mat<f64> {
    let (s, c) = (theta.sin(), theta.cos());
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        let si = s.powi(i as i32);
        a[(i, i)] = si;
        for j in (i + 1)..n {
            a[(i, j)] = -c * si;
        }
    }
    a
}

fn frank(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if j >= i {
                a[(i, j)] = (n - j) as f64;
            } else if i == j + 1 {
                a[(i, j)] = (n - i) as f64;
            }
        }
    }
    a
}

fn grcar(n: usize, k: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        a[(i, i)] = 1.0;
        if i > 0 {
            a[(i, i - 1)] = -1.0;
        }
        for d in 1..=k {
            if i + d < n {
                a[(i, i + d)] = 1.0;
            }
        }
    }
    a
}

fn forsythe(n: usize, alpha: f64) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..(n - 1) {
        a[(i, i + 1)] = 1.0;
    }
    a[(n - 1, 0)] = alpha;
    a
}

fn lauchli(n: usize, mu: f64) -> Mat<f64> {
    let mut a = Mat::zeros(n + 1, n);
    for j in 0..n {
        a[(0, j)] = 1.0;
        a[(j + 1, j)] = mu;
    }
    a
}

fn clement(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..(n - 1) {
        a[(i, i + 1)] = (i + 1) as f64;
        a[(i + 1, i)] = (n - 1 - i) as f64;
    }
    a
}

fn pascal(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        a[(i, 0)] = 1.0;
        a[(0, i)] = 1.0;
    }
    for i in 1..n {
        for j in 1..n {
            a[(i, j)] = a[(i - 1, j)] + a[(i, j - 1)];
        }
    }
    a
}

fn moler(n: usize, alpha: f64) -> Mat<f64> {
    let mut u = Mat::zeros(n, n);
    for i in 0..n {
        u[(i, i)] = 1.0;
        for j in (i + 1)..n {
            u[(i, j)] = alpha;
        }
    }
    matmul(&transpose(&u), &u)
}

fn lotkin(n: usize) -> Mat<f64> {
    let mut a = hilbert(n);
    for j in 0..n {
        a[(0, j)] = 1.0;
    }
    a
}

fn dorr(n: usize, theta: f64) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    let h = 1.0 / (n + 1) as f64;
    let m = n.div_ceil(2);
    let term = theta / (h * h);
    for i in 0..n {
        let diag_shift = (0.5 - (i + 1) as f64 * h) / h;
        if i < m {
            if i > 0 {
                a[(i, i - 1)] = -term;
            }
            a[(i, i)] = 2.0 * term + diag_shift;
            if i + 1 < n {
                a[(i, i + 1)] = -term - diag_shift;
            }
        } else {
            if i > 0 {
                a[(i, i - 1)] = -term + diag_shift;
            }
            a[(i, i)] = 2.0 * term - diag_shift;
            if i + 1 < n {
                a[(i, i + 1)] = -term;
            }
        }
    }
    a
}

fn lehmer(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = (i.min(j) + 1) as f64 / (i.max(j) + 1) as f64;
        }
    }
    a
}

fn pei(n: usize, alpha: f64) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = if i == j { alpha + 1.0 } else { 1.0 };
        }
    }
    a
}

fn fiedler(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = (i as f64 - j as f64).abs();
        }
    }
    a
}

fn redheffer(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if j == 0 || (j + 1) % (i + 1) == 0 {
                a[(i, j)] = 1.0;
            }
        }
    }
    a
}

fn prolate(n: usize, w: f64) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let d = (i as isize - j as isize).unsigned_abs();
            a[(i, j)] = if d == 0 {
                2.0 * w
            } else {
                let x = std::f64::consts::PI * d as f64;
                (2.0 * w * x).sin() / x
            };
        }
    }
    a
}

fn gfpp(n: usize) -> Mat<f64> {
    let mut a = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if j == n - 1 || i == j {
                a[(i, j)] = 1.0;
            } else if i > j {
                a[(i, j)] = -1.0;
            }
        }
    }
    a
}

#[test]
fn higham_test_matrix_toolbox_dense_suite() {
    struct Case {
        name: &'static str,
        mat: Mat<f64>,
        sym: bool,
        spd: bool,
        numerically_indef_ok: bool,
        rank_def_ok: bool,
    }

    let cases = [
        Case {
            name: "hilbert(8)",
            mat: hilbert(8),
            sym: true,
            spd: true,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "hilbert(12)",
            mat: hilbert(12),
            sym: true,
            spd: true,
            numerically_indef_ok: true,
            rank_def_ok: false,
        },
        Case {
            name: "wilkinson(21)",
            mat: wilkinson(21),
            sym: true,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "wilkinson(65)",
            mat: wilkinson(65),
            sym: true,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "kahan(32,1.2)",
            mat: kahan(32, 1.2),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "kahan(64,1.2)",
            mat: kahan(64, 1.2),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "frank(12)",
            mat: frank(12),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "frank(20)",
            mat: frank(20),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "grcar(32,3)",
            mat: grcar(32, 3),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "forsythe(32,1e-10)",
            mat: forsythe(32, 1e-10),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "lauchli(32,1e-7)",
            mat: lauchli(32, 1e-7),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "clement(32)",
            mat: clement(32),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: true,
        },
        Case {
            name: "pascal(10)",
            mat: pascal(10),
            sym: true,
            spd: true,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "pascal(14)",
            mat: pascal(14),
            sym: true,
            spd: true,
            numerically_indef_ok: true,
            rank_def_ok: false,
        },
        Case {
            name: "moler(24,-1)",
            mat: moler(24, -1.0),
            sym: true,
            spd: true,
            numerically_indef_ok: true,
            rank_def_ok: false,
        },
        Case {
            name: "lotkin(12)",
            mat: lotkin(12),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "dorr(32,1e-3)",
            mat: dorr(32, 1e-3),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "lehmer(32)",
            mat: lehmer(32),
            sym: true,
            spd: true,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "pei(64,1e-8)",
            mat: pei(64, 1e-8),
            sym: true,
            spd: true,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "fiedler(32)",
            mat: fiedler(32),
            sym: true,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "redheffer(32)",
            mat: redheffer(32),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
        Case {
            name: "prolate(32,0.25)",
            mat: prolate(32, 0.25),
            sym: true,
            spd: true,
            numerically_indef_ok: true,
            rank_def_ok: false,
        },
        Case {
            name: "gfpp(40)",
            mat: gfpp(40),
            sym: false,
            spd: false,
            numerically_indef_ok: false,
            rank_def_ok: false,
        },
    ];

    for case in &cases {
        let (m, n) = (case.mat.nrows(), case.mat.ncols());
        let afrob = mat_frob_norm(&case.mat).max(1e-300);
        let x_true: Vec<f64> = (0..n)
            .map(|i| 1.0 + ((i % 7) as f64 - 3.0) * 0.23)
            .collect();
        let b = matvec(&case.mat, &x_true);
        let tol = 100.0 * (m.max(n) as f64) * f64::EPSILON;

        // QR
        if m >= n {
            let mut qbuf = MemBuffer::new(Qr::<f64>::factor_scratch_req(m, n, Executor::Seq));
            let qr = Qr::factor(case.mat.view(), Executor::Seq, MemStack::new(&mut qbuf)).unwrap();
            let mut obuf = MemBuffer::new(Qr::<f64>::solve_scratch_req(m, n, n, Executor::Seq));
            let mut q = Mat::zeros(m, n);
            for i in 0..n {
                q[(i, i)] = 1.0;
            }
            qr.apply_q_in_place(q.view_mut(), Executor::Seq, MemStack::new(&mut obuf))
                .unwrap();
            let f_view = qr.factors();
            let mut r = Mat::zeros(n, n);
            for i in 0..n {
                for j in i..n {
                    r[(i, j)] = f_view[(i, j)];
                }
            }
            assert!(
                diff_frob(&matmul(&q, &r), &case.mat) / afrob < tol && orth_err(&q) < tol,
                "QR failed on {}",
                case.name
            );
        }

        // ColPivQr
        if m >= n {
            let mut cbuf = MemBuffer::new(ColPivQr::<f64>::factor_scratch_req(m, n, Executor::Seq));
            let cpqr =
                ColPivQr::factor(case.mat.view(), Executor::Seq, MemStack::new(&mut cbuf)).unwrap();
            let mut obuf =
                MemBuffer::new(ColPivQr::<f64>::apply_q_scratch_req(m, n, n, Executor::Seq));
            let q = cpqr
                .q_thin(Executor::Seq, MemStack::new(&mut obuf))
                .unwrap();
            let r = cpqr.r();
            let perm = cpqr.col_perm();
            let mut ap = Mat::zeros(m, n);
            for i in 0..m {
                for j in 0..n {
                    ap[(i, j)] = case.mat[(i, perm[j])];
                }
            }
            assert!(
                diff_frob(&matmul(&q, &r), &ap) / afrob < tol && orth_err(&q) < tol,
                "ColPivQr failed on {}",
                case.name
            );
            for i in 0..(n - 1) {
                assert!(
                    r[(i + 1, i + 1)].abs() <= r[(i, i)].abs() * (1.0 + 1e-12) + 1e-13 * afrob,
                    "ColPivQr R diagonal not monotonic on {}",
                    case.name
                );
            }
        }

        // SVD
        {
            let mut sbuf = MemBuffer::new(Svd::<f64>::compute_scratch_req(
                m,
                n,
                SvdJob::Thin,
                Executor::Seq,
            ));
            let svd = Svd::compute(
                case.mat.view(),
                SvdJob::Thin,
                Executor::Seq,
                MemStack::new(&mut sbuf),
            )
            .unwrap();
            let k = m.min(n);
            let u_v = svd.u();
            let vt_v = svd.vh();
            let s = svd.singular_values();
            let mut u = Mat::zeros(m, k);
            let mut vt = Mat::zeros(k, n);
            let mut us = Mat::zeros(m, k);
            for i in 0..m {
                for j in 0..k {
                    u[(i, j)] = u_v[(i, j)];
                    us[(i, j)] = u_v[(i, j)] * s[j];
                }
            }
            for i in 0..k {
                for j in 0..n {
                    vt[(i, j)] = vt_v[(i, j)];
                }
            }
            assert!(
                diff_frob(&matmul(&us, &vt), &case.mat) / afrob < tol
                    && orth_err(&u) < tol
                    && orth_err(&transpose(&vt)) < tol
                    && s.windows(2).all(|w| w[0] >= w[1] && w[1] >= 0.0),
                "SVD failed on {}",
                case.name
            );
        }

        if m != n {
            continue;
        }

        // LU + rcond
        {
            let mut lbuf = MemBuffer::new(Lu::<f64>::factor_scratch_req(n, Executor::Seq));
            match Lu::factor_with_scratch(
                case.mat.view(),
                gemmstone_dense::LuOptions::default()
                    .equilibrate(false)
                    .pivot_tolerance(0.0),
                Executor::Seq,
                MemStack::new(&mut lbuf),
            ) {
                Ok(lu) => {
                    let mut x = b.clone();
                    let mut sbuf =
                        MemBuffer::new(Lu::<f64>::solve_scratch_req(n, 1, Executor::Seq));
                    lu.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut x),
                        ConjTrans::NoTrans,
                        Executor::Seq,
                        MemStack::new(&mut sbuf),
                    )
                    .unwrap();
                    let be = rel_backward_err(&case.mat, &x, &b);
                    let lim = if case.name == "gfpp(40)" { 1e-2 } else { tol };
                    assert!(be < lim, "LU backward error {be:.2e} on {}", case.name);

                    let anorm1 = matrix_norm_1(case.mat.view()).unwrap();
                    let mut rbuf = MemBuffer::new(Lu::<f64>::rcond_scratch_req(n, Executor::Seq));
                    let rc = lu
                        .estimate_rcond_1(anorm1, Executor::Seq, MemStack::new(&mut rbuf))
                        .unwrap();
                    assert!((0.0..=1.0).contains(&rc) && rc.is_finite());
                }
                Err(e) => assert!(
                    case.rank_def_ok,
                    "LU failed unexpectedly on {}: {e:?}",
                    case.name
                ),
            }
        }

        // MixedLu
        if !case.rank_def_ok && !case.name.starts_with("gfpp") {
            let mut x = vec![0.0; n];
            let opts = MixedLuOptions {
                force_mixed: true,
                ..MixedLuOptions::default()
            };
            let mut mbuf =
                MemBuffer::new(MixedLu::<f64>::solve_scratch_req(n, opts, Executor::Seq));
            let rep = MixedLu::solve_equilibrated_with_options(
                case.mat.view(),
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                opts,
                Executor::Seq,
                MemStack::new(&mut mbuf),
            )
            .unwrap();
            let be = rel_backward_err(&case.mat, &x, &b);
            assert!(
                be < 10.0 * tol && rep.converged,
                "MixedLu failed on {}: be={be:.2e}, rep={rep:?}",
                case.name
            );
        }

        // Cholesky (SPD cases)
        if case.spd {
            let mut cbuf = MemBuffer::new(Cholesky::<f64>::factor_scratch_req(n, Executor::Seq));
            match Cholesky::factor(
                case.mat.view(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut cbuf),
            ) {
                Ok(chol) => {
                    let mut x = b.clone();
                    let mut sbuf =
                        MemBuffer::new(Cholesky::<f64>::solve_scratch_req(n, 1, Executor::Seq));
                    chol.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut x),
                        Executor::Seq,
                        MemStack::new(&mut sbuf),
                    )
                    .unwrap();
                    assert!(
                        rel_backward_err(&case.mat, &x, &b) < tol,
                        "Cholesky solve failed on {}",
                        case.name
                    );
                }
                Err(e) => assert!(
                    case.numerically_indef_ok,
                    "Cholesky failed unexpectedly on {}: {e:?}",
                    case.name
                ),
            }
        }

        // HermitianEigen (symmetric cases)
        if case.sym {
            let mut ebuf =
                MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(n, Executor::Seq));
            let eig = HermitianEigen::compute(
                case.mat.view(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut ebuf),
            )
            .unwrap();
            let v_v = eig.eigenvectors();
            let vals = eig.eigenvalues();
            let mut v = Mat::zeros(n, n);
            let mut vd = Mat::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    v[(i, j)] = v_v[(i, j)];
                    vd[(i, j)] = v_v[(i, j)] * vals[j];
                }
            }
            assert!(
                diff_frob(&matmul(&vd, &transpose(&v)), &case.mat) / afrob < tol
                    && orth_err(&v) < tol
                    && vals.windows(2).all(|w| w[0] <= w[1]),
                "HermitianEigen failed on {}",
                case.name
            );
        }

        // Schur (all square cases)
        {
            let mut sbuf = MemBuffer::new(Schur::<f64>::compute_scratch_req(n, Executor::Seq));
            let schur =
                Schur::compute(case.mat.view(), Executor::Seq, MemStack::new(&mut sbuf)).unwrap();
            let (qv, tv) = (schur.q(), schur.t());
            let mut q = Mat::zeros(n, n);
            let mut t = Mat::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    q[(i, j)] = qv[(i, j)];
                    t[(i, j)] = tv[(i, j)];
                }
            }
            assert!(
                diff_frob(&matmul(&matmul(&q, &t), &transpose(&q)), &case.mat) / afrob < tol
                    && orth_err(&q) < tol,
                "Schur failed on {}",
                case.name
            );
            check_real_schur_canonical(&case.mat);
            if case.name == "clement(32)" {
                let mut eigs: Vec<f64> = schur
                    .complex_eigenvalues()
                    .into_iter()
                    .map(|c| c.re)
                    .collect();
                eigs.sort_by(f64::total_cmp);
                let expected: Vec<f64> =
                    (0..n).map(|k| -((n - 1) as f64) + 2.0 * k as f64).collect();
                let max_err = eigs
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(max_err < 1e-9, "Clement(32) eigenvalue error {max_err:.2e}");
            }
        }
    }
}
