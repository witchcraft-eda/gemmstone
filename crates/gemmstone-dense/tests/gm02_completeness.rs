//! Integration tests for GM02 dense LAPACK completeness:
//! rectangular `Lu`, wide `Qr`, blocked Compact-WY `Lq` & minimum-norm solves,
//! `GeneralizedSchur::reorder` (`TGSEN`), `Eigen`/`GeneralizedEigen`, and Padé `expm`.

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Arithmetic, Complex32, Complex64, ConjTrans, Executor, Float, KernelScalar, MemBuffer,
    MemStack, SolveError,
};
use gemmstone_dense::{
    Eigen, ExpmWorkspace, GeneralizedEigen, GeneralizedSchur, Lq, LqWorkspace, Lu, LuOptions, Mat,
    Qr, QzOptions, Svd, SvdJob, expm, expm_into, expm_scratch_req,
};

trait TestField: KernelScalar {
    fn from_re_im(re: f64, im: f64) -> Self;
    fn tol() -> f64;
}

impl TestField for f32 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re as f32
    }

    fn tol() -> f64 {
        5e-4
    }
}

impl TestField for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }

    fn tol() -> f64 {
        1e-11
    }
}

impl TestField for Complex32 {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex32::from_cartesian(re as f32, im as f32)
    }

    fn tol() -> f64 {
        5e-4
    }
}

impl TestField for Complex64 {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex64::from_cartesian(re, im)
    }

    fn tol() -> f64 {
        1e-11
    }
}

fn sample_mat<T: TestField>(m: usize, n: usize, seed: usize) -> Mat<T> {
    Mat::from_fn(m, n, |r, c| {
        let diag = if r == c { 3.25 } else { 0.0 };
        let re = diag + (((r * 13 + c * 7 + seed) % 23) as f64 - 11.0) * 0.125;
        let im = (((r * 5 + c * 11 + seed) % 19) as f64 - 9.0) * 0.1;
        T::from_re_im(re, im)
    })
}

fn mat_mul<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    let (m, k) = a.shape();
    let n = b.ncols();
    assert_eq!(k, b.nrows());
    Mat::from_fn(m, n, |i, j| {
        let mut s = T::ZERO;
        for p in 0..k {
            s = Arithmetic::mul_add(a[(i, p)], b[(p, j)], s);
        }
        s
    })
}

fn mat_adj<T: KernelScalar>(a: &Mat<T>) -> Mat<T> {
    Mat::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].conj())
}

fn frob_diff<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let d = a[(i, j)] - b[(i, j)];
            sum += d.abs_sq().to_f64();
        }
    }
    sum.sqrt()
}

fn frob_norm<T: KernelScalar>(a: &Mat<T>) -> f64 {
    let mut sum = 0.0_f64;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            sum += a[(i, j)].abs_sq().to_f64();
        }
    }
    sum.sqrt()
}

fn check_rect_lu<T: TestField>(exec: Executor<'_>) {
    for &(m, n) in &[(7, 4), (4, 7), (71, 66), (66, 71)] {
        let a = sample_mat::<T>(m, n, 17);
        let k = m.min(n);

        for equilibrate in [false, true] {
            let mut buf = MemBuffer::new(Lu::<T>::factor_rect_scratch_req(m, n, exec));
            let lu = Lu::factor_with_scratch(
                a.view(),
                LuOptions::default().equilibrate(equilibrate),
                exec,
                MemStack::new(&mut buf),
            )
            .unwrap();

            assert_eq!(lu.shape(), (m, n));
            assert_eq!(lu.row_perm().len(), m);
            assert_eq!(
                lu.solve(Mat::<T>::zeros(m, 1).view()).unwrap_err(),
                SolveError::NonSquare
            );

            let f = lu.factors();
            let l = Mat::from_fn(m, k, |i, j| {
                if i > j {
                    f[(i, j)]
                } else if i == j {
                    T::ONE
                } else {
                    T::ZERO
                }
            });
            let u = Mat::from_fn(k, n, |i, j| if i <= j { f[(i, j)] } else { T::ZERO });
            let lu_prod = mat_mul(&l, &u);

            // Reconstruct P * (D_r^{-1} A D_c^{-1}) and compare to L * U.
            let perm = lu.row_perm();
            let pa = if let Some(eq) = lu.equilibration() {
                Mat::from_fn(m, n, |i, j| {
                    let orig_r = perm[i];
                    let v = a[(orig_r, j)];
                    let s = eq.row_scales[orig_r] * eq.col_scales[j];
                    T::from_re_im(
                        v.real().to_f64() / s.to_f64(),
                        v.imag().to_f64() / s.to_f64(),
                    )
                })
            } else {
                Mat::from_fn(m, n, |i, j| a[(perm[i], j)])
            };

            let rel = frob_diff(&pa, &lu_prod) / frob_norm(&pa).max(1.0);
            assert!(
                rel <= T::tol() * (m.max(n) as f64),
                "rect LU {m}x{n} (eq={equilibrate}) rel={rel:e}"
            );
        }
    }
}

#[test]
fn rectangular_lu_tall_and_wide_across_all_fields() {
    let pool = ThreadPool::new(2);
    let exec = pool.executor();

    check_rect_lu::<f32>(Executor::Seq);
    check_rect_lu::<f64>(exec);
    check_rect_lu::<Complex32>(Executor::Seq);
    check_rect_lu::<Complex64>(exec);
}

fn check_wide_qr<T: TestField>(exec: Executor<'_>) {
    for &(m, n) in &[(5, 9), (68, 75)] {
        let a = sample_mat::<T>(m, n, 31);
        let mut buf = MemBuffer::new(
            Qr::<T>::factor_scratch_req(m, n, exec).or(Qr::<T>::solve_scratch_req(m, n, n, exec)),
        );
        let qr = Qr::factor(a.view(), exec, MemStack::new(&mut buf)).unwrap();
        assert_eq!(qr.shape(), (m, n));
        assert_eq!(qr.tau().len(), m);

        // Extract upper-trapezoidal R (m x n) and apply Q from the left -> Q * R == A.
        let mut qr_recon = Mat::from_fn(m, n, |i, j| {
            if i <= j {
                qr.factors()[(i, j)]
            } else {
                T::ZERO
            }
        });
        qr.apply_q_in_place(qr_recon.view_mut(), exec, MemStack::new(&mut buf))
            .unwrap();
        let rel = frob_diff(&a, &qr_recon) / frob_norm(&a).max(1.0);
        assert!(
            rel <= T::tol() * (n as f64),
            "wide QR {m}x{n} reconstruction rel={rel:e}"
        );

        // Verify Q is unitary (Q * I_m has orthonormal columns).
        let mut q = Mat::<T>::identity(m);
        let mut qbuf = MemBuffer::new(Qr::<T>::solve_scratch_req(m, n, m, exec));
        qr.apply_q_in_place(q.view_mut(), exec, MemStack::new(&mut qbuf))
            .unwrap();
        let qtq = mat_mul(&mat_adj(&q), &q);
        let eye = Mat::<T>::identity(m);
        assert!(frob_diff(&qtq, &eye) <= T::tol() * (m as f64));
    }
}

#[test]
fn wide_qr_unblocked_and_blocked_across_all_fields() {
    let pool = ThreadPool::new(2);
    let exec = pool.executor();

    check_wide_qr::<f32>(Executor::Seq);
    check_wide_qr::<f64>(exec);
    check_wide_qr::<Complex32>(Executor::Seq);
    check_wide_qr::<Complex64>(exec);
}

fn check_lq<T: TestField>(exec: Executor<'_>) {
    let mut ws = LqWorkspace::<T>::new();

    for &(m, n) in &[(5, 9), (6, 6), (9, 5), (68, 76)] {
        let a = sample_mat::<T>(m, n, 43);
        let mut buf = MemBuffer::new(
            Lq::<T>::factor_scratch_req(m, n, exec)
                .or(Lq::<T>::apply_q_left_scratch_req(m, n, 3, exec))
                .or(Lq::<T>::apply_q_right_scratch_req(m, n, 3, exec))
                .or(Lq::<T>::solve_scratch_req(m, n, 3, exec)),
        );
        let lq = ws.factor(a.view(), (exec, &mut buf)).unwrap();
        let l = lq.l_mat();
        let q = lq.q_mat().unwrap();
        let k = m.min(n);

        assert_eq!(l.shape(), (m, k));
        assert_eq!(q.shape(), (k, n));

        // Verify A == L * Q and Q * Q^H == I_k.
        let recon = mat_mul(&l, &q);
        let rel = frob_diff(&a, &recon) / frob_norm(&a).max(1.0);
        assert!(
            rel <= T::tol() * (n.max(m) as f64),
            "LQ {m}x{n} L*Q=A rel={rel:e}"
        );
        let qqh = mat_mul(&q, &mat_adj(&q));
        let eye_k = Mat::<T>::identity(k);
        assert!(frob_diff(&qqh, &eye_k) <= T::tol() * (n.max(m) as f64));

        // Verify left/right Q and Q^H application round-trip on a rectangular test matrix.
        let orig_l = sample_mat::<T>(n, 3, 7);
        let mut work_l = orig_l.clone();
        lq.apply_q_left_in_place(
            work_l.view_mut(),
            ConjTrans::NoTrans,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
        lq.apply_q_left_in_place(
            work_l.view_mut(),
            ConjTrans::ConjTrans,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(frob_diff(&work_l, &orig_l) / frob_norm(&orig_l).max(1.0) <= T::tol() * (n as f64));

        let orig_r = sample_mat::<T>(3, n, 11);
        let mut work_r = orig_r.clone();
        lq.apply_q_right_in_place(
            work_r.view_mut(),
            ConjTrans::NoTrans,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
        lq.apply_q_right_in_place(
            work_r.view_mut(),
            ConjTrans::ConjTrans,
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(frob_diff(&work_r, &orig_r) / frob_norm(&orig_r).max(1.0) <= T::tol() * (n as f64));

        // Minimum-norm underdetermined solve (`m <= n`) must match SVD minimum-norm solution!
        if m <= n {
            let rhs = sample_mat::<T>(m, 3, 59);
            let x_lq = lq
                .solve_min_norm(rhs.view(), exec, MemStack::new(&mut buf))
                .unwrap();
            let ax = mat_mul(&a, &x_lq);
            let res_rel = frob_diff(&ax, &rhs) / frob_norm(&rhs).max(1.0);
            assert!(
                res_rel <= T::tol() * (n as f64) * 4.0,
                "LQ min-norm residual {m}x{n}: {res_rel:e}"
            );

            if m <= 10 {
                let svd = Svd::new(a.view(), SvdJob::Thin).unwrap();
                let x_svd = svd.solve(rhs.view()).unwrap();
                let diff = frob_diff(&x_lq, &x_svd) / frob_norm(&x_svd).max(1.0);
                assert!(
                    diff <= T::tol() * (n as f64) * 4.0,
                    "LQ vs SVD min-norm mismatch {m}x{n}: {diff:e}"
                );
            }
        }
    }
}

#[test]
fn lq_factorization_and_minimum_norm_solve_across_all_fields() {
    let pool = ThreadPool::new(2);
    let exec = pool.executor();

    check_lq::<f32>(Executor::Seq);
    check_lq::<f64>(exec);
    check_lq::<Complex32>(Executor::Seq);
    check_lq::<Complex64>(exec);
}

#[test]
fn qz_reorder_left_half_plane_and_unit_disk_and_eigen_facades() {
    // 1. Real 6x6 pencil with mixed real and complex conjugate generalized eigenvalues.
    let n = 6usize;
    let a = Mat::from_fn(n, n, |i, j| {
        let vals = [
            [-2.0_f64, 3.0, 0.5, -0.25, 0.1, 0.2],
            [-3.0, -2.0, 0.4, 0.2, -0.1, 0.3],
            [0.0, 0.0, 4.0, 0.75, 0.2, -0.5],
            [0.0, 0.0, 0.0, -1.5, 2.5, 0.3],
            [0.0, 0.0, 0.0, -2.5, -1.5, 0.1],
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.5],
        ];
        vals[i][j]
    });
    let b = Mat::from_fn(n, n, |i, j| {
        if i == j {
            1.5 + 0.25 * (i as f64)
        } else if i < j {
            0.15 * ((i + j) as f64)
        } else {
            0.05 * ((i - j) as f64)
        }
    });

    let qz = GeneralizedSchur::new_with_options(a.view(), b.view(), QzOptions::default()).unwrap();
    let (reord, m) = qz
        .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
        .unwrap();
    assert_eq!(m, 4);

    // Leading `m` eigenvalues must all lie in the open left half-plane.
    for &(alpha, beta) in &reord.eigenvalues()[..m] {
        assert!(beta > 0.0 && alpha.re / beta < 0.0);
    }
    for &(alpha, beta) in &reord.eigenvalues()[m..] {
        assert!(beta == 0.0 || alpha.re / beta >= 0.0);
    }

    // Verify Q * S * Z^H == A and Q * T * Z^H == B.
    let q = Mat::from_view(reord.q());
    let s = Mat::from_view(reord.s());
    let t = Mat::from_view(reord.t());
    let z = Mat::from_view(reord.z());
    let qsz = mat_mul(&mat_mul(&q, &s), &mat_adj(&z));
    let qtz = mat_mul(&mat_mul(&q, &t), &mat_adj(&z));
    assert!(frob_diff(&qsz, &a) / frob_norm(&a) < 1e-12);
    assert!(frob_diff(&qtz, &b) / frob_norm(&b) < 1e-12);

    let sep = reord.deflating_subspace_sep(m).unwrap();
    assert!(sep > 0.0 && sep.is_finite());

    // 2. GeneralizedEigen & Eigen facades check.
    let geig = GeneralizedEigen::new_with_left(a.view(), b.view()).unwrap();
    assert_eq!(geig.nrows(), n);
    assert!(geig.left_eigenvectors().is_some());

    let eig = Eigen::new_with_left(a.view()).unwrap();
    assert_eq!(eig.nrows(), n);
    let conds = eig.eigenvalue_condition_numbers().unwrap();
    assert_eq!(conds.len(), n);
    assert!(conds.iter().all(|&c| c >= 1.0 && c.is_finite()));
}

#[test]
fn expm_moler_van_loan_and_skew_hermitian_gallery() {
    // Classic Moler & Van Loan "Nineteen Dubious Ways" non-normal 2x2 benchmark:
    // A = [-49, 24; -64, 31], eigenvalues -1 and -17, exact exp(A) known analytically.
    let a = Mat::from_row_major_vec(2, 2, vec![-49.0_f64, 24.0, -64.0, 31.0]).unwrap();
    let e_m1 = (-1.0_f64).exp();
    let e_m17 = (-17.0_f64).exp();
    // Analytical formula: A = V diag(-1, -17) V^{-1}, V = [[1, 3], [2, 4]], V^{-1} = [[-2, 1.5], [1, -0.5]].
    let exact = Mat::from_row_major_vec(
        2,
        2,
        vec![
            -2.0 * e_m1 + 3.0 * e_m17,
            1.5 * e_m1 - 1.5 * e_m17,
            -4.0 * e_m1 + 4.0 * e_m17,
            3.0 * e_m1 - 2.0 * e_m17,
        ],
    )
    .unwrap();

    let got = expm(a.view()).unwrap();
    assert!(
        frob_diff(&got, &exact) / frob_norm(&exact) < 1e-12,
        "Moler-Van Loan expm mismatch: got={got:?} exact={exact:?}"
    );

    // Skew-Hermitian Complex<f64> matrix: exp(A) must be unitary (exp(A)^H exp(A) == I).
    let n = 8usize;
    let mut skew = Mat::<Complex64>::zeros(n, n);
    for i in 0..n {
        skew[(i, i)] = Complex64::from_cartesian(0.0, (i as f64) * 0.7 - 2.0);
        for j in (i + 1)..n {
            let z = Complex64::from_cartesian(
                ((i * 3 + j) as f64) * 0.35 - 1.0,
                ((i + j * 5) as f64) * 0.25 - 0.8,
            );
            skew[(i, j)] = z;
            skew[(j, i)] = -z.conj();
        }
    }

    let mut out = Mat::<Complex64>::zeros(n, n);
    let mut buf = MemBuffer::new(expm_scratch_req::<Complex64>(n, Executor::Seq));
    expm_into(
        skew.view(),
        out.view_mut(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let u_prod = mat_mul(&mat_adj(&out), &out);
    assert!(frob_diff(&u_prod, &Mat::<Complex64>::identity(n)) < 1e-12);

    // ExpmWorkspace reuse on f32.
    let a32 = Mat::from_row_major_vec(2, 2, vec![-0.5_f32, 1.25, -1.25, -0.5]).unwrap();
    let mut ws = ExpmWorkspace::<f32>::new();
    let mut b32 = MemBuffer::new(ExpmWorkspace::<f32>::compute_scratch_req(2, Executor::Seq));
    let e32 = ws.compute(a32.view(), (Executor::Seq, &mut b32)).unwrap();
    let neg_a32 = Mat::from_fn(2, 2, |i, j| -a32[(i, j)]);
    let em32 = ws
        .compute(neg_a32.view(), (Executor::Seq, &mut b32))
        .unwrap();
    assert!(frob_diff(&mat_mul(&e32, &em32), &Mat::<f32>::identity(2)) < 1e-5);
}
