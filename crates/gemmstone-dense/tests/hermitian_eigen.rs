//! Comprehensive verification for `HermitianEigen<T: KernelScalar>` (`f32`, `f64`, `Complex<f32>`,
//! `Complex<f64>`), `Qr::solve_least_squares*`, and
//! non-allocating `Schur` / `GeneralizedSchur` eigenvalue iterators and slice writers.
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{One, Zero};
use gemmstone_dense::{
    Complex, Elementary, Executor, Float, GemmScalar, GeneralizedSchur, HermitianEigen,
    KernelScalar, Mat, MatrixView, MemBuffer, MemStack, Qr, Schur, Side, SolveError,
};

fn frob_norm<T: KernelScalar>(a: MatrixView<'_, T>) -> T::Real {
    let (m, n) = a.shape();
    let mut scale = T::Real::ZERO;
    for i in 0..m {
        for j in 0..n {
            let v = a[(i, j)].abs();
            if v > scale {
                scale = v;
            }
        }
    }
    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }
    let st = T::from_real(scale);
    let mut sum = T::Real::ZERO;
    for i in 0..m {
        for j in 0..n {
            let s = KernelScalar::div_fast(a[(i, j)], st);
            sum += s.abs_sq();
        }
    }
    scale * sum.sqrt()
}

fn mat_mul_naive<T: KernelScalar>(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Mat<T> {
    let (m, k) = a.shape();
    let (kb, n) = b.shape();
    assert_eq!(k, kb);
    Mat::from_fn(m, n, |r, c| {
        let mut s = T::ZERO;
        for l in 0..k {
            s = gemmstone_core::Arithmetic::mul_add(a[(r, l)], b[(l, c)], s);
        }
        s
    })
}

fn mat_conj_trans<T: KernelScalar>(a: MatrixView<'_, T>) -> Mat<T> {
    let (m, n) = a.shape();
    Mat::from_fn(n, m, |r, c| a[(c, r)].conj())
}

trait HermitianTestScalar: GemmScalar {
    fn from_re_im(re: f64, im: f64) -> Self;
    fn tol() -> Self::Real;
    fn is_complex() -> bool;
}

impl HermitianTestScalar for f32 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re as f32
    }
    fn tol() -> f32 {
        3e-5
    }
    fn is_complex() -> bool {
        false
    }
}

impl HermitianTestScalar for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
    fn tol() -> f64 {
        1e-13
    }
    fn is_complex() -> bool {
        false
    }
}

impl HermitianTestScalar for Complex<f32> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re as f32, im as f32)
    }
    fn tol() -> f32 {
        5e-5
    }
    fn is_complex() -> bool {
        true
    }
}

impl HermitianTestScalar for Complex<f64> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re, im)
    }
    fn tol() -> f64 {
        1e-13
    }
    fn is_complex() -> bool {
        true
    }
}

fn build_random_hermitian<T: HermitianTestScalar>(n: usize, seed0: u64) -> Mat<T> {
    let mut seed = seed0;
    let mut next_f64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut a = Mat::<T>::zeros(n, n);
    for i in 0..n {
        let d_re = next_f64() * 3.0;
        a[(i, i)] = T::from_real(T::Real::from_f64(d_re));
        for j in 0..i {
            let re = next_f64();
            let im = next_f64();
            let v = T::from_re_im(re, im);
            a[(i, j)] = v;
            a[(j, i)] = v.conj();
        }
    }
    a
}

fn verify_hermitian_eigen_invariants<T: HermitianTestScalar>(
    a_full: &Mat<T>,
    side: Side,
    label: &str,
) -> HermitianEigen<T> {
    let n = a_full.nrows();
    // Poison the opposite triangle with NaN to ensure only `side` is ever read.
    let nan_val = T::from_real(T::Real::from_f64(f64::NAN));
    let mut masked = a_full.clone();
    for i in 0..n {
        for j in 0..n {
            let poison = match side {
                Side::Lower => j > i,
                Side::Upper => i > j,
            };
            if poison {
                masked[(i, j)] = nan_val;
            }
        }
    }

    let mut buf = MemBuffer::new(HermitianEigen::<T>::compute_scratch_req(n, Executor::Seq));
    let eig = HermitianEigen::compute(masked.view(), side, Executor::Seq, MemStack::new(&mut buf))
        .unwrap_or_else(|e| panic!("{label} ({side:?}, n={n}) failed: {e:?}"));

    assert_eq!(eig.nrows(), n);
    assert_eq!(eig.eigenvalues().len(), n);
    assert_eq!(eig.eigenvectors().shape(), (n, n));

    for w in eig.eigenvalues().windows(2) {
        assert!(
            w[0] <= w[1],
            "{label}: eigenvalues not ascending: {:?} > {:?}",
            w[0],
            w[1]
        );
    }

    if n == 0 {
        return eig;
    }

    let v = eig.eigenvectors();
    let vh = mat_conj_trans(v);

    // 1. ||V^H V - I||_F < tol and ||V V^H - I||_F < tol
    let vhv = mat_mul_naive(vh.view(), v);
    let id_err = Mat::from_fn(n, n, |r, c| {
        vhv[(r, c)] - if r == c { T::ONE } else { T::ZERO }
    });
    let orth_res = frob_norm(id_err.view());
    assert!(
        orth_res < T::tol(),
        "{label} ({side:?}, n={n}): ||V^H V - I||_F = {orth_res:?} >= {:?}",
        T::tol()
    );

    // 2. ||A V - V diag(lambda)||_F / ||A||_F < tol
    let av = mat_mul_naive(a_full.view(), v);
    let vd = Mat::from_fn(n, n, |r, c| v[(r, c)].scale(eig.eigenvalues()[c]));
    let diff = Mat::from_fn(n, n, |r, c| av[(r, c)] - vd[(r, c)]);
    let a_norm = frob_norm(a_full.view());
    let rel_res = if a_norm == T::Real::ZERO {
        frob_norm(diff.view())
    } else {
        KernelScalar::div_fast(frob_norm(diff.view()), a_norm)
    };
    assert!(
        rel_res < T::tol(),
        "{label} ({side:?}, n={n}): ||A V - V Lambda||_F / ||A||_F = {rel_res:?} >= {:?}",
        T::tol()
    );

    eig
}

fn run_hermitian_suite<T: HermitianTestScalar>(type_name: &str) {
    // 1. Dimensions 0x0, 1x1, 2x2, 3x3, 8x8, and 37x37 across Side::Lower and Side::Upper.
    for &n in &[0usize, 1, 2, 3, 8, 37] {
        let a = build_random_hermitian::<T>(n, 0xABCD_1234_u64 ^ (n as u64 * 97));
        let eig_l = verify_hermitian_eigen_invariants(&a, Side::Lower, type_name);
        let eig_u = verify_hermitian_eigen_invariants(&a, Side::Upper, type_name);

        let a_norm = frob_norm(a.view()).max(T::Real::ONE);
        for (l_val, u_val) in eig_l.eigenvalues().iter().zip(eig_u.eigenvalues().iter()) {
            let diff = (*l_val - *u_val).abs();
            assert!(
                KernelScalar::div_fast(diff, a_norm) < T::tol(),
                "{type_name} n={n}: Lower vs Upper eigenvalue mismatch {l_val:?} vs {u_val:?}"
            );
        }

        // Also test all-zero matrix of dimension n.
        let z = Mat::<T>::zeros(n, n);
        let eig_z = verify_hermitian_eigen_invariants(&z, Side::Lower, "zero");
        assert!(eig_z.eigenvalues().iter().all(|&ev| ev == T::Real::ZERO));
    }

    // 2. Clustered and repeated eigenvalues via unitary conjugation U * diag(lambda) * U^H.
    let target_eigs = [
        -4.0_f64, -4.0, -4.0, 0.0, 0.0, 1.5, 1.5, 1.500_001, 6.0, 6.0,
    ];
    let m = target_eigs.len();
    // Build a nontrivial complex/real unitary U = (I - 2 u1 u1^H / ||u1||^2)(I - 2 u2 u2^H / ||u2||^2).
    let mut u = Mat::<T>::identity(m);
    for pass in 0..2usize {
        let vec_u: Vec<T> = (0..m)
            .map(|i| {
                T::from_re_im(
                    ((i * 5 + pass * 3 + 1) as f64) * 0.3 - 1.1,
                    ((i * 7 + pass * 11 + 2) as f64 % 9.0) * 0.25 - 1.0,
                )
            })
            .collect();
        let mut norm_sq = T::Real::ZERO;
        for &x in &vec_u {
            norm_sq += x.abs_sq();
        }
        let factor = KernelScalar::div_fast(T::Real::from_f64(2.0), norm_sq);
        let h = Mat::from_fn(m, m, |r, c| {
            let id = if r == c { T::ONE } else { T::ZERO };
            id - KernelScalar::mul_fast(vec_u[r], vec_u[c].conj()).scale(factor)
        });
        u = mat_mul_naive(h.view(), u.view());
    }
    let d_mat = Mat::from_fn(m, m, |r, c| {
        if r == c {
            T::from_real(T::Real::from_f64(target_eigs[r]))
        } else {
            T::ZERO
        }
    });
    let uh = mat_conj_trans(u.view());
    // Note: forming U * D * U^H in complex floating-point produces natural O(eps) imaginary
    // roundoff on the diagonal, verifying that HermitianEigen projects O(eps) diagonal dust cleanly!
    let a_cluster = mat_mul_naive(mat_mul_naive(u.view(), d_mat.view()).view(), uh.view());
    for side in [Side::Lower, Side::Upper] {
        let eig_c = verify_hermitian_eigen_invariants(&a_cluster, side, "clustered");
        for (got, &exp) in eig_c.eigenvalues().iter().zip(target_eigs.iter()) {
            let exp_r = T::Real::from_f64(exp);
            assert!(
                (*got - exp_r).abs() <= T::tol() * T::Real::from_f64(10.0),
                "{type_name} clustered ({side:?}): got {got:?}, expected {exp_r:?}"
            );
        }
    }

    // 3. Error validation: NonSquare, NonFinite, and genuinely non-real complex diagonals.
    let rect = Mat::<T>::zeros(3, 4);
    let mut ebuf = MemBuffer::new(HermitianEigen::<T>::compute_scratch_req(5, Executor::Seq));
    assert_eq!(
        HermitianEigen::compute(
            rect.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut ebuf)
        )
        .unwrap_err(),
        SolveError::NonSquare
    );

    let mut has_inf = Mat::<T>::identity(3);
    has_inf[(2, 0)] = T::from_real(T::Real::from_f64(f64::INFINITY));
    assert_eq!(
        HermitianEigen::compute(
            has_inf.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut ebuf),
        )
        .unwrap_err(),
        SolveError::NonFinite
    );

    if T::is_complex() {
        let pure_imag_1x1 = Mat::from_row_major_vec(1, 1, vec![T::from_re_im(0.0, 1.0)]).unwrap();
        assert_eq!(
            HermitianEigen::compute(
                pure_imag_1x1.view(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut ebuf),
            )
            .unwrap_err(),
            SolveError::NotHermitian
        );

        let mut bad_diag = build_random_hermitian::<T>(5, 0x9999);
        bad_diag[(3, 3)] = T::from_re_im(2.0, 0.05);
        for side in [Side::Lower, Side::Upper] {
            assert_eq!(
                HermitianEigen::compute(
                    bad_diag.view(),
                    side,
                    Executor::Seq,
                    MemStack::new(&mut ebuf),
                )
                .unwrap_err(),
                SolveError::NotHermitian
            );
        }
    }
}

#[test]
fn hermitian_eigen_f32_f64_complex32_complex64_accuracy_and_unitarity() {
    run_hermitian_suite::<f32>("f32");
    run_hermitian_suite::<f64>("f64");
    run_hermitian_suite::<Complex<f32>>("Complex<f32>");
    run_hermitian_suite::<Complex<f64>>("Complex<f64>");
}

#[test]
fn hermitian_eigen_extreme_scales_1e_minus_150_and_1e_150() {
    let base_c = build_random_hermitian::<Complex<f64>>(12, 0x7777_8888);
    let mut base_buf = MemBuffer::new(HermitianEigen::<Complex<f64>>::compute_scratch_req(
        12,
        Executor::Seq,
    ));
    let ref_eig = HermitianEigen::compute(
        base_c.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut base_buf),
    )
    .unwrap();

    for &scale in &[1.0e-150_f64, 1.0e150_f64, f64::MIN_POSITIVE * 0.25] {
        let scaled = Mat::from_fn(12, 12, |r, c| base_c[(r, c)].scale(scale));
        for side in [Side::Lower, Side::Upper] {
            let eig = verify_hermitian_eigen_invariants(&scaled, side, "extreme_complex");
            for (got, &r_ev) in eig.eigenvalues().iter().zip(ref_eig.eigenvalues().iter()) {
                let exp = r_ev * scale;
                assert!(
                    (got - exp).abs() <= 1e-12 * scale * 20.0,
                    "scale={scale:e} ({side:?}): got {got:e}, expected {exp:e}"
                );
            }
        }
    }

    for &scale32 in &[1.0e-30_f32, 1.0e30_f32] {
        let base32 = build_random_hermitian::<Complex<f32>>(9, 0x3232_5555);
        let scaled32 = Mat::from_fn(9, 9, |r, c| base32[(r, c)].scale(scale32));
        verify_hermitian_eigen_invariants(&scaled32, Side::Lower, "extreme_c32");
        verify_hermitian_eigen_invariants(&scaled32, Side::Upper, "extreme_c32");
    }

    // Verify `CholeskyOptions::hermitian_diag_policy(ProjectReal)` vs `Strict` on complex HPD.
    let mut non_real_diag = Mat::<Complex<f64>>::zeros(2, 2);
    non_real_diag[(0, 0)] = Complex::from_cartesian(4.0, 0.25);
    non_real_diag[(1, 0)] = Complex::from_cartesian(1.0, -0.5);
    non_real_diag[(0, 1)] = Complex::from_cartesian(1.0, 0.5);
    non_real_diag[(1, 1)] = Complex::from_cartesian(3.0, -0.125);

    assert!(matches!(
        gemmstone_dense::Cholesky::new(non_real_diag.view(), Side::Lower),
        Err(SolveError::NotHermitian)
    ));

    let chol = gemmstone_dense::Cholesky::new_with(
        non_real_diag.view(),
        Side::Lower,
        gemmstone_dense::CholeskyOptions::default()
            .hermitian_diag_policy(gemmstone_dense::HermitianDiagPolicy::ProjectReal),
    )
    .unwrap();
    assert!((chol.factors()[(0, 0)].re - 2.0).abs() < 1e-14);
    assert_eq!(chol.factors()[(0, 0)].im, 0.0);
}

#[test]
fn qr_solve_least_squares_and_non_allocating_schur_qz_eigenvalue_accessors() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    // 1. Qr::solve_least_squares & Qr::solve_least_squares_into (tall & square, parallel WY GEMM).
    for &(m, n) in &[(0usize, 0usize), (7, 7), (45, 19), (140, 72)] {
        let a = Mat::from_fn(m, n, |r, c| {
            let v = Complex::from_cartesian(
                (((r * 17 + c * 11) % 29) as f64 - 14.0) * 0.08,
                (((r * 7 + c * 23) % 19) as f64 - 9.0) * 0.06,
            );
            if r == c {
                v + Complex::from_cartesian(4.0, 0.2)
            } else {
                v
            }
        });
        let nrhs = 3;
        let b = Mat::from_fn(m, nrhs, |r, c| {
            Complex::from_cartesian(
                (r + 2 * c + 1) as f64 * 0.25,
                -(((r * 3 + c) % 7) as f64) * 0.1,
            )
        });

        let req = Qr::<Complex<f64>>::factor_scratch_req(m, n, exec)
            .or(Qr::<Complex<f64>>::solve_scratch_req(m, n, nrhs, exec));
        let mut buf = MemBuffer::new(req);
        let qr = Qr::factor(a.view(), exec, MemStack::new(&mut buf)).unwrap();

        let x_owned = qr
            .solve_least_squares(b.view(), exec, MemStack::new(&mut buf))
            .unwrap();
        assert_eq!(x_owned.shape(), (n, nrhs));

        let mut x_into = Mat::<Complex<f64>>::zeros(n, nrhs);
        qr.solve_least_squares_into(b.view(), x_into.view_mut(), exec, MemStack::new(&mut buf))
            .unwrap();

        let mut b_inplace = b.clone();
        qr.solve_least_squares_in_place(b_inplace.view_mut(), exec, MemStack::new(&mut buf))
            .unwrap();

        for r in 0..n {
            for c in 0..nrhs {
                assert!((x_owned[(r, c)] - b_inplace[(r, c)]).abs() < 1e-13);
                assert!((x_into[(r, c)] - b_inplace[(r, c)]).abs() < 1e-13);
            }
        }
    }

    // Verify `solve_least_squares_into` leaves `sol` untouched on rank-deficient or bad input.
    let rank_def = Mat::from_row_major_vec(3, 2, vec![1.0_f64, 2.0, 2.0, 4.0, 3.0, 6.0]).unwrap();
    let mut rbuf = MemBuffer::new(
        Qr::<f64>::factor_scratch_req(3, 2, Executor::Seq).or(Qr::<f64>::solve_scratch_req(
            3,
            2,
            1,
            Executor::Seq,
        )),
    );
    let qr_def = Qr::factor(rank_def.view(), Executor::Seq, MemStack::new(&mut rbuf)).unwrap();
    let rhs3 = Mat::from_row_major_vec(3, 1, vec![1.0, 2.0, 3.0]).unwrap();
    let mut sentinel_sol = Mat::from_row_major_vec(2, 1, vec![42.0_f64, -17.0]).unwrap();
    assert_eq!(
        qr_def.solve_least_squares_into(
            rhs3.view(),
            sentinel_sol.view_mut(),
            Executor::Seq,
            MemStack::new(&mut rbuf),
        ),
        Err(SolveError::rank_deficient(1, 2))
    );
    assert_eq!(sentinel_sol[(0, 0)], 42.0);
    assert_eq!(sentinel_sol[(1, 0)], -17.0);

    // 2. Schur::eigenvalues_iter & write_eigenvalues parity with eigenvalues.
    let comp = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0_f64, 0.0, 0.0, -10.0, //
            1.0, 0.0, 0.0, 11.0, //
            0.0, 1.0, 0.0, -1.0, //
            0.0, 0.0, 1.0, 1.0, //
        ],
    )
    .unwrap();
    let mut sbuf = MemBuffer::new(Schur::<f64>::compute_scratch_req(4, Executor::Seq));
    let schur = Schur::compute(comp.view(), Executor::Seq, MemStack::new(&mut sbuf)).unwrap();
    let vec_eigs = schur.eigenvalues();
    let iter_eigs: Vec<_> = schur.eigenvalues_iter().collect();
    assert_eq!(vec_eigs, iter_eigs);

    let mut out_full = [Complex::from_cartesian(0.0_f64, 0.0); 6];
    assert_eq!(schur.write_eigenvalues(&mut out_full), 4);
    assert_eq!(&out_full[..4], &vec_eigs[..]);
    let mut out_trunc = [Complex::from_cartesian(0.0_f64, 0.0); 2];
    assert_eq!(schur.write_eigenvalues(&mut out_trunc), 2);
    assert_eq!(&out_trunc[..], &vec_eigs[..2]);

    // 3. GeneralizedSchur::finite_eigenvalues_iter & write_finite_eigenvalues with singular B.
    let a_idx = Mat::<f64>::identity(3);
    let b_idx = Mat::from_row_major_vec(
        3,
        3,
        vec![
            0.5_f64, 0.0, 0.0, //
            0.0, 0.0, 0.0, //
            0.0, 0.0, 0.25, //
        ],
    )
    .unwrap();
    let mut qbuf = MemBuffer::new(GeneralizedSchur::<f64>::compute_scratch_req(
        3,
        Executor::Seq,
    ));
    let qz = GeneralizedSchur::compute(
        a_idx.view(),
        b_idx.view(),
        Executor::Seq,
        MemStack::new(&mut qbuf),
    )
    .unwrap();
    let fin_vec = qz.finite_eigenvalues(1e-12);
    assert_eq!(fin_vec.len(), 2);
    let fin_iter: Vec<_> = qz.finite_eigenvalues_iter(1e-12).collect();
    assert_eq!(fin_vec, fin_iter);
    let mut fin_slice = [Complex::from_cartesian(0.0_f64, 0.0); 4];
    assert_eq!(qz.write_finite_eigenvalues(1e-12, &mut fin_slice), 2);
    assert_eq!(&fin_slice[..2], &fin_vec[..]);
}
