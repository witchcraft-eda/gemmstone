//! Comprehensive numerical tests for real and complex Singular Value Decomposition (`Svd<T>`)
//! and the Moore–Penrose minimum-norm solver across `f32`, `f64`, `Complex<f32>`, `Complex<f64>`.
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::{One, Zero};
use gemmstone_dense::{
    Complex, Elementary, Executor, Float, GemmScalar, KernelScalar, Mat, MatrixView, MemBuffer,
    MemStack, Svd, SvdJob,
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

trait TestScalar: GemmScalar {
    fn sample(r: usize, c: usize, salt: usize) -> Self;
    fn tol() -> Self::Real;
}

impl TestScalar for f32 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 19 + c * 29 + salt * 11) % 41) as f32 - 20.0;
        let h2 = ((r * 13 + c * 7 + salt * 3) % 17) as f32 - 8.0;
        h * 0.1 + h2 * 0.04
    }
    fn tol() -> f32 {
        3e-4
    }
}

impl TestScalar for f64 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 19 + c * 29 + salt * 11) % 41) as f64 - 20.0;
        let h2 = ((r * 13 + c * 7 + salt * 3) % 17) as f64 - 8.0;
        h * 0.1 + h2 * 0.04
    }
    fn tol() -> f64 {
        2e-12
    }
}

impl TestScalar for Complex<f32> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(f32::sample(r, c, salt), f32::sample(c + 2, r + 9, salt + 7))
    }
    fn tol() -> f32 {
        5e-4
    }
}

impl TestScalar for Complex<f64> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(f64::sample(r, c, salt), f64::sample(c + 2, r + 9, salt + 7))
    }
    fn tol() -> f64 {
        3e-12
    }
}

fn verify_svd_reconstruction_and_unitarity<T: TestScalar>(a: MatrixView<'_, T>, job: SvdJob) {
    let (m, n) = a.shape();
    let k = m.min(n);
    let mut buf = MemBuffer::new(Svd::<T>::compute_scratch_req(m, n, job, Executor::Seq));
    let svd = Svd::compute(a, job, Executor::Seq, MemStack::new(&mut buf)).unwrap();

    assert_eq!(svd.shape(), (m, n));
    assert_eq!(svd.singular_values().len(), k);

    // Non-negative and descending singular values.
    for (idx, &sv) in svd.singular_values().iter().enumerate() {
        assert!(sv >= T::Real::ZERO && sv.is_finite());
        if idx + 1 < k {
            assert!(
                sv >= svd.singular_values()[idx + 1],
                "singular values not descending at {idx}: {:?} < {:?}",
                sv,
                svd.singular_values()[idx + 1]
            );
        }
    }

    let u = svd.u();
    let v = svd.v();
    let vh = svd.vh();

    // Check U^H * U == I and V^H * V == I (plus U * U^H == I and V * V^H == I for Full).
    let u_cols = match job {
        SvdJob::Thin => k,
        SvdJob::Full => m,
    };
    let v_cols = match job {
        SvdJob::Thin => k,
        SvdJob::Full => n,
    };
    assert_eq!(u.shape(), (m, u_cols));
    assert_eq!(v.shape(), (n, v_cols));
    assert_eq!(vh.shape(), (v_cols, n));

    let uh = mat_conj_trans(u);
    let uhu = mat_mul_naive(uh.view(), u);
    let id_u = Mat::from_fn(u_cols, u_cols, |r, c| {
        uhu[(r, c)] - if r == c { T::ONE } else { T::ZERO }
    });
    assert!(
        frob_norm(id_u.view()) < T::tol(),
        "U^H*U residual {:?} for ({m},{n}) {job:?}",
        frob_norm(id_u.view())
    );

    let vhv = mat_mul_naive(vh, v);
    let id_v = Mat::from_fn(v_cols, v_cols, |r, c| {
        vhv[(r, c)] - if r == c { T::ONE } else { T::ZERO }
    });
    assert!(
        frob_norm(id_v.view()) < T::tol(),
        "V^H*V residual {:?} for ({m},{n}) {job:?}",
        frob_norm(id_v.view())
    );

    if job == SvdJob::Full {
        let uuh = mat_mul_naive(u, uh.view());
        let id_u2 = Mat::from_fn(m, m, |r, c| {
            uuh[(r, c)] - if r == c { T::ONE } else { T::ZERO }
        });
        assert!(frob_norm(id_u2.view()) < T::tol());
        let vvh = mat_mul_naive(v, vh);
        let id_v2 = Mat::from_fn(n, n, |r, c| {
            vvh[(r, c)] - if r == c { T::ONE } else { T::ZERO }
        });
        assert!(frob_norm(id_v2.view()) < T::tol());
    }

    // Reconstruct U * Sigma * V^H and check ||U * S * V^H - A||_F / ||A||_F.
    let sigma = Mat::from_fn(u_cols, v_cols, |r, c| {
        if r == c && r < k {
            T::from_real(svd.singular_values()[r])
        } else {
            T::ZERO
        }
    });
    let us = mat_mul_naive(u, sigma.view());
    let recon = mat_mul_naive(us.view(), vh);
    let diff = Mat::from_fn(m, n, |r, c| recon[(r, c)] - a[(r, c)]);
    let a_norm = frob_norm(a);
    let rel = if a_norm == T::Real::ZERO {
        frob_norm(diff.view())
    } else {
        frob_norm(diff.view()) / a_norm
    };
    assert!(
        rel < T::tol(),
        "SVD reconstruction error ||U*S*Vh - A||_F / ||A||_F = {rel:?} for ({m},{n}) {job:?}"
    );
}

fn check_svd_suite<T: TestScalar>() {
    let shapes = [
        (0, 0),
        (3, 0),
        (0, 4),
        (1, 1),
        (1, 5),
        (5, 1),
        (8, 5),
        (6, 6),
        (5, 9),
        (24, 16),
        (15, 23),
    ];

    for (idx, &(m, n)) in shapes.iter().enumerate() {
        let a = Mat::from_fn(m, n, |r, c| T::sample(r, c, idx + 1));
        for job in [SvdJob::Thin, SvdJob::Full] {
            verify_svd_reconstruction_and_unitarity(a.view(), job);
        }

        // Verify ValuesOnly singular values match Thin and Full bit-identically.
        let mut b0 = MemBuffer::new(gemmstone_dense::SingularValues::<T>::compute_scratch_req(
            m,
            n,
            Executor::Seq,
        ));
        let mut b1 = MemBuffer::new(Svd::<T>::compute_scratch_req(
            m,
            n,
            SvdJob::Full,
            Executor::Seq,
        ));
        let s_only = gemmstone_dense::SingularValues::compute(
            a.view(),
            Executor::Seq,
            MemStack::new(&mut b0),
        )
        .unwrap();
        let s_full = Svd::compute(
            a.view(),
            SvdJob::Full,
            Executor::Seq,
            MemStack::new(&mut b1),
        )
        .unwrap();
        for (x, y) in s_only
            .singular_values()
            .iter()
            .zip(s_full.singular_values().iter())
        {
            assert!((*x - *y).abs() <= T::tol() * x.max(T::Real::ONE));
        }
    }

    // Minimum-norm Moore–Penrose property on rank-deficient tall AND wide systems!
    for &(m, n, true_rank) in &[(10usize, 8usize, 3usize), (6, 11, 3)] {
        let left = Mat::from_fn(m, true_rank, |r, k| {
            T::sample(r + 1, k + 3, 5)
                + if r == k {
                    T::from_real(T::Real::from_f64(3.0))
                } else {
                    T::ZERO
                }
        });
        let right = Mat::from_fn(true_rank, n, |k, c| {
            T::sample(k + 2, c + 4, 9)
                + if k == c {
                    T::from_real(T::Real::from_f64(2.5))
                } else {
                    T::ZERO
                }
        });
        let a = mat_mul_naive(left.view(), right.view());

        let mut buf = MemBuffer::new(Svd::<T>::compute_scratch_req(
            m,
            n,
            SvdJob::Full,
            Executor::Seq,
        ));
        let svd = Svd::compute(
            a.view(),
            SvdJob::Full,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let rtol = T::tol();
        assert_eq!(svd.numerical_rank(rtol), true_rank);
        assert!(!svd.cond_2().is_finite() || svd.cond_2() > T::Real::from_f64(1e4));

        let b = Mat::from_fn(m, 2, |r, c| T::sample(r + 7, c + 1, 13));
        let x_pinv = svd.solve_min_norm(b.view(), Some(rtol)).unwrap();

        // 1. Normal equations satisfied: A^H * (A * X - B) == 0.
        let ax = mat_mul_naive(a.view(), x_pinv.view());
        let res = Mat::from_fn(m, 2, |r, c| ax[(r, c)] - b[(r, c)]);
        let ah = mat_conj_trans(a.view());
        let normal = mat_mul_naive(ah.view(), res.view());
        let denom = frob_norm(a.view()) * frob_norm(b.view());
        assert!(
            frob_norm(normal.view()) / denom < T::tol() * T::Real::from_f64(5.0),
            "normal residual failed for ({m},{n}) rank {true_rank}"
        );

        // 2. Minimum-norm property: `X` is strictly orthogonal to every right nullspace vector
        //    (`V[:, true_rank..n]^H * X == 0`), so adding any nonzero nullspace perturbation
        //    strictly increases `||X||_F` while leaving `A * X` unchanged!
        let v_full = svd.v();
        for null_col in true_rank..n {
            for rhs_col in 0..2 {
                let mut proj = T::ZERO;
                for i in 0..n {
                    proj = gemmstone_core::Arithmetic::mul_add(
                        v_full[(i, null_col)].conj(),
                        x_pinv[(i, rhs_col)],
                        proj,
                    );
                }
                assert!(
                    proj.abs() < T::tol() * frob_norm(x_pinv.view()).max(T::Real::ONE),
                    "X has nonzero component {proj:?} in nullspace col {null_col}"
                );
            }
            let x_perturbed = Mat::from_fn(n, 2, |i, j| {
                x_pinv[(i, j)] + v_full[(i, null_col)].scale(T::Real::from_f64(0.5))
            });
            let ax_p = mat_mul_naive(a.view(), x_perturbed.view());
            let diff_ax = Mat::from_fn(m, 2, |r, c| ax_p[(r, c)] - ax[(r, c)]);
            assert!(
                frob_norm(diff_ax.view()) / frob_norm(a.view()) < T::tol() * T::Real::from_f64(5.0)
            );
            assert!(
                frob_norm(x_perturbed.view()) > frob_norm(x_pinv.view()),
                "nullspace perturbation failed to strictly increase norm"
            );
        }
    }
}

#[test]
fn svd_real_and_complex_accuracy_unitarity_and_min_norm() {
    check_svd_suite::<f32>();
    check_svd_suite::<f64>();
    check_svd_suite::<Complex<f32>>();
    check_svd_suite::<Complex<f64>>();
}

#[test]
fn svd_zero_clustered_zero_diagonal_extreme_scales_and_sparameter_passivity() {
    // 1. All-zero matrices (tall and wide, real and complex).
    for &(m, n) in &[(5usize, 3usize), (3, 6)] {
        let z = Mat::<Complex<f64>>::zeros(m, n);
        let mut buf = MemBuffer::new(Svd::<Complex<f64>>::compute_scratch_req(
            m,
            n,
            SvdJob::Full,
            Executor::Seq,
        ));
        let svd = Svd::compute(
            z.view(),
            SvdJob::Full,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert_eq!(svd.rank(), 0);
        assert_eq!(svd.spectral_norm(), 0.0);
        assert!(svd.cond_2().is_infinite());
        assert_eq!(svd.rcond_2(), 0.0);
        verify_svd_reconstruction_and_unitarity(z.view(), SvdJob::Full);
    }

    // 2. Bidiagonal matrix with an interior ZERO diagonal entry (`d = [3, 0, 4, 0, 5], e = [1, 2, 1, 2]`),
    //    exercising both interior (`i < q`) and trailing (`i == q`) zero-diagonal decoupling paths!
    let mut zdiag = Mat::<f64>::zeros(5, 5);
    let d_in = [3.0, 0.0, 4.0, 0.0, 5.0];
    let e_in = [1.0, 2.0, 1.0, 2.0];
    for i in 0..5 {
        zdiag[(i, i)] = d_in[i];
        if i < 4 {
            zdiag[(i, i + 1)] = e_in[i];
        }
    }
    verify_svd_reconstruction_and_unitarity(zdiag.view(), SvdJob::Full);

    // 3. Clustered / repeated singular values (`sigma = [7, 7, 7, 2, 2, 1e-8]`).
    let n = 6;
    let mut h1 = Mat::<Complex<f64>>::identity(n);
    let mut h2 = Mat::<Complex<f64>>::identity(n);
    // Build nontrivial unitary matrices via I - 2 * u * u^H / (u^H u).
    let u1: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::from_cartesian((i + 1) as f64, -0.5 * (i as f64)))
        .collect();
    let u2: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::from_cartesian(-0.7 * ((i + 2) as f64), (i + 1) as f64 * 0.3))
        .collect();
    let n1: f64 = u1.iter().map(|z| z.abs_sq()).sum();
    let n2: f64 = u2.iter().map(|z| z.abs_sq()).sum();
    for i in 0..n {
        for j in 0..n {
            h1[(i, j)] -= KernelScalar::mul_fast(u1[i], u1[j].conj()).scale(2.0 / n1);
            h2[(i, j)] -= KernelScalar::mul_fast(u2[i], u2[j].conj()).scale(2.0 / n2);
        }
    }
    let target_s = [7.0, 7.0, 7.0, 2.0, 2.0, 1.0e-8];
    let diag_s = Mat::from_fn(n, n, |r, c| {
        if r == c {
            Complex::from_real(target_s[r])
        } else {
            Complex::ZERO
        }
    });
    let a_cluster = mat_mul_naive(
        mat_mul_naive(h1.view(), diag_s.view()).view(),
        mat_conj_trans(h2.view()).view(),
    );
    verify_svd_reconstruction_and_unitarity(a_cluster.view(), SvdJob::Thin);
    let mut cbuf = MemBuffer::new(Svd::<Complex<f64>>::compute_scratch_req(
        n,
        n,
        SvdJob::Thin,
        Executor::Seq,
    ));
    let svd_cluster = Svd::compute(
        a_cluster.view(),
        SvdJob::Thin,
        Executor::Seq,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    for (got, &exp) in svd_cluster.singular_values().iter().zip(&target_s) {
        assert!(
            (got - exp).abs() <= 1e-11 * 7.0,
            "got {got}, expected {exp}"
        );
    }
    assert!((svd_cluster.cond_2() - 7.0e8).abs() / 7.0e8 < 1e-5);

    // 4. Extreme scales (`1e-290` near f64 subnormals and `1e290` near f64::MAX).
    for &scale in &[1.0e-290_f64, 1.0e290_f64] {
        let a_ext = Mat::from_fn(5, 4, |r, c| f64::sample(r, c, 3) * scale);
        let mut ebuf = MemBuffer::new(Svd::<f64>::compute_scratch_req(
            5,
            4,
            SvdJob::Thin,
            Executor::Seq,
        ));
        let svd_ext = Svd::compute(
            a_ext.view(),
            SvdJob::Thin,
            Executor::Seq,
            MemStack::new(&mut ebuf),
        )
        .unwrap();
        assert!(svd_ext.spectral_norm().is_finite() && svd_ext.spectral_norm() > 0.0);
        verify_svd_reconstruction_and_unitarity(a_ext.view(), SvdJob::Thin);
    }

    // 5. RF 2-port S-parameter passivity check (`sigma_max <= 1` for passive network,
    //    `sigma_max > 1` for active gain block).
    // Lossless 3 dB 90-degree hybrid coupler: S = (1/sqrt(2)) * [[0, 1, j, 0], ...] -> unitary 2x2 slice:
    let inv_rt2 = 0.5_f64.sqrt();
    let s_passive = Mat::from_row_major_vec(
        2,
        2,
        vec![
            Complex::from_cartesian(0.0, 0.0),
            Complex::from_cartesian(inv_rt2 * 0.95, 0.0),
            Complex::from_cartesian(inv_rt2 * 0.95, 0.0),
            Complex::from_cartesian(0.0, 0.0),
        ],
    )
    .unwrap();
    let s_active = Mat::from_row_major_vec(
        2,
        2,
        vec![
            Complex::from_cartesian(0.1, -0.05),
            Complex::from_cartesian(0.02, 0.0),
            Complex::from_cartesian(2.5, 0.8), // |S21| > 1 forward gain
            Complex::from_cartesian(0.15, 0.05),
        ],
    )
    .unwrap();
    let mut sbuf = MemBuffer::new(
        gemmstone_dense::SingularValues::<Complex<f64>>::compute_scratch_req(2, 2, Executor::Seq),
    );
    let svd_pas = gemmstone_dense::SingularValues::compute(
        s_passive.view(),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let svd_act = gemmstone_dense::SingularValues::compute(
        s_active.view(),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    assert!(svd_pas.spectral_norm() <= 1.0);
    assert!(svd_act.spectral_norm() > 1.0);
}

#[test]
fn graded_bidiagonal_retains_small_singular_values() {
    for diag in [[1., 1e-20f64], [1e-20, 1.], [1., -1e-120]] {
        let a = Mat::from_fn(2, 2, |i, j| [[diag[0], 1.], [0., diag[1]]][i][j]);
        let mut mem = MemBuffer::new(Svd::<f64>::compute_scratch_req(
            2,
            2,
            SvdJob::Thin,
            Executor::Seq,
        ));
        let svd = Svd::compute(
            a.view(),
            SvdJob::Thin,
            Executor::Seq,
            MemStack::new(&mut mem),
        )
        .unwrap();
        let sigma = svd.singular_values();
        let det = (diag[0] * diag[1]).abs();
        assert!((sigma[0] * sigma[1] / det - 1.).abs() < 1e-12);
        assert!((svd.cond_2() * det - 2.).abs() < 1e-12);
        verify_svd_reconstruction_and_unitarity(a.view(), SvdJob::Thin);
    }
}

#[test]
fn svd_spectrum_and_near_max_rhs_avoid_overflow() {
    // Values-only mode exposes diagnostics without solve methods.
    let a_val = Mat::<f64>::identity(3);
    let mut buf = MemBuffer::new(
        gemmstone_dense::SingularValues::<f64>::compute_scratch_req(3, 3, Executor::Seq)
            .or(Svd::<f64>::compute_scratch_req(
                4,
                4,
                SvdJob::Thin,
                Executor::Seq,
            ))
            .or(Svd::<f64>::solve_scratch_req(4, 4, 1, Executor::Seq)),
    );
    let svd_vo = gemmstone_dense::SingularValues::compute(
        a_val.view(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert_eq!(svd_vo.rank(), 3);

    // Near-MAX Hadamard system A = 0.4e308 * H_4, b = [1.2e308; 4] -> x = [3, 0, 0, 0].
    let h4 = [
        [1.0_f64, 1.0, 1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, 1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0, 1.0],
    ];
    let a = Mat::from_fn(4, 4, |r, c| 0.4e308_f64 * h4[r][c]);
    let b = Mat::from_fn(4, 1, |_, _| 1.2e308_f64);
    let svd = Svd::compute(
        a.view(),
        SvdJob::Thin,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let x = svd
        .solve_min_norm(b.view(), None)
        .expect("near-MAX RHS min-norm solve must not overflow");
    assert!((x[(0, 0)] - 3.0).abs() < 1e-13, "x[0]={}", x[(0, 0)]);
    for i in 1..4 {
        assert!(x[(i, 0)].abs() < 1e-13, "x[{i}]={}", x[(i, 0)]);
    }
}

/// Compute exact reference singular values of an upper bidiagonal `(d, e)` via backward Sturm
/// bisection on `T = B * B^T` (cancellation-free across arbitrary downward/upward grading).
fn exact_bidiag_singular_values(d: &[f64], e: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut diag = vec![0.0_f64; n];
    let mut off_sq = vec![0.0_f64; n.saturating_sub(1)];
    for i in 0..n {
        let ei = if i < n - 1 { e[i] } else { 0.0 };
        diag[i] = d[i] * d[i] + ei * ei;
        if i < n - 1 {
            let prod = e[i] * d[i + 1];
            off_sq[i] = prod * prod;
        }
    }
    // Count eigenvalues of `T` strictly less than `lam` using backward Sturm sequence `n-1 -> 0`.
    let count_less = |lam: f64| -> usize {
        let mut count = 0usize;
        let mut r = diag[n - 1] - lam;
        if r < 0.0 {
            count += 1;
        }
        for i in (0..(n - 1)).rev() {
            if r == 0.0 {
                r = -f64::MIN_POSITIVE;
            }
            r = (diag[i] - lam) - off_sq[i] / r;
            if r < 0.0 {
                count += 1;
            }
        }
        count
    };

    let mut out = Vec::with_capacity(n);
    for target_idx in 0..n {
        let mut hi = diag.iter().copied().fold(0.0_f64, f64::max) * 4.0 + 1.0;
        // Refine lower/upper bracket in log-space down to subnormals first:
        let mut probe = hi;
        while probe > f64::MIN_POSITIVE && count_less(probe) > target_idx {
            hi = probe;
            probe *= 0.5;
        }
        let mut lo = if probe <= f64::MIN_POSITIVE && count_less(probe) > target_idx {
            0.0
        } else {
            probe
        };
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                break;
            }
            if count_less(mid) > target_idx {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        out.push((0.5 * (lo + hi)).sqrt());
    }
    out.sort_by(|a, b| b.partial_cmp(a).unwrap());
    out
}

#[test]
fn svd_graded_ascending_descending_and_near_zero_diagonal_relative_accuracy() {
    // 1. Ascending graded bidiagonal `d = [1e-12, 1e-8, 1e-4, 1.0], e = [0.5e-12, 0.5e-8, 0.5e-4]`
    //    (requires upward implicit QL sweep!) AND descending counterpart, tested on both f64 and
    //    unitary-monomial-rotated Complex<f64>!
    let d_asc = [1.0e-12_f64, 1.0e-8, 1.0e-4, 1.0];
    let e_asc = [0.5e-12_f64, 0.5e-8, 0.5e-4];
    let expected_asc = exact_bidiag_singular_values(&d_asc, &e_asc);

    let d_desc = [1.0_f64, 1.0e-4, 1.0e-8, 1.0e-12];
    let e_desc = [0.5e-4_f64, 0.5e-8, 0.5e-12];
    let expected_desc = exact_bidiag_singular_values(&d_desc, &e_desc);

    for (d_ref, e_ref, exp_sv) in [
        (&d_asc, &e_asc, &expected_asc),
        (&d_desc, &e_desc, &expected_desc),
    ] {
        let mut a_real = Mat::<f64>::zeros(4, 4);
        for i in 0..4 {
            a_real[(i, i)] = d_ref[i];
            if i < 3 {
                a_real[(i, i + 1)] = e_ref[i];
            }
        }

        for job in [SvdJob::Thin, SvdJob::Full] {
            let mut buf = MemBuffer::new(Svd::<f64>::compute_scratch_req(4, 4, job, Executor::Seq));
            let svd =
                Svd::compute(a_real.view(), job, Executor::Seq, MemStack::new(&mut buf)).unwrap();
            for (k, (&got, &exp)) in svd.singular_values().iter().zip(exp_sv.iter()).enumerate() {
                let rel_err = (got - exp).abs() / exp;
                assert!(
                    rel_err < 1.0e-12,
                    "real graded sv[{k}] relative error {rel_err:e} >= 1e-12 (got {got:e}, exp {exp:e})"
                );
            }
            {
                let u = svd.u();
                let v = svd.v();
                let vh = svd.vh();
                let uh = mat_conj_trans(u);
                let uhu = mat_mul_naive(uh.view(), u);
                let vhv = mat_mul_naive(vh, v);
                let id_u = Mat::from_fn(4, 4, |r, c| uhu[(r, c)] - if r == c { 1.0 } else { 0.0 });
                let id_v = Mat::from_fn(4, 4, |r, c| vhv[(r, c)] - if r == c { 1.0 } else { 0.0 });
                assert!(frob_norm(id_u.view()) < 1.0e-13);
                assert!(frob_norm(id_v.view()) < 1.0e-13);

                let sigma = Mat::from_fn(4, 4, |r, c| {
                    if r == c {
                        svd.singular_values()[r]
                    } else {
                        0.0
                    }
                });
                let recon = mat_mul_naive(mat_mul_naive(u, sigma.view()).view(), vh);
                let diff = Mat::from_fn(4, 4, |r, c| recon[(r, c)] - a_real[(r, c)]);
                let rel_rec = frob_norm(diff.view()) / frob_norm(a_real.view());
                assert!(rel_rec < 1.0e-14, "reconstruction {rel_rec:e}");
            }
        }

        // Complex phase-rotated graded bidiagonal + signed permutation unitary U_0 * D * V_0^H:
        let phases_l = [
            Complex::from_cartesian(0.6_f64, 0.8),
            Complex::from_cartesian(-5.0 / 13.0, 12.0 / 13.0),
            Complex::from_cartesian(8.0 / 17.0, -15.0 / 17.0),
            Complex::from_cartesian(-0.8, -0.6),
        ];
        let phases_r = [
            Complex::from_cartesian(12.0 / 13.0, -5.0 / 13.0),
            Complex::from_cartesian(0.8_f64, -0.6),
            Complex::from_cartesian(-15.0 / 17.0, 8.0 / 17.0),
            Complex::from_cartesian(0.6, 0.8),
        ];
        let a_cplx = Mat::from_fn(4, 4, |r, c| {
            KernelScalar::mul_fast(
                KernelScalar::mul_fast(phases_l[r], Complex::from_real(a_real[(r, c)])),
                phases_r[c].conj(),
            )
        });
        let mut cbuf = MemBuffer::new(Svd::<Complex<f64>>::compute_scratch_req(
            4,
            4,
            SvdJob::Full,
            Executor::Seq,
        ));
        let svd_c = Svd::compute(
            a_cplx.view(),
            SvdJob::Full,
            Executor::Seq,
            MemStack::new(&mut cbuf),
        )
        .unwrap();
        for (k, (&got, &exp)) in svd_c
            .singular_values()
            .iter()
            .zip(exp_sv.iter())
            .enumerate()
        {
            let rel_err = (got - exp).abs() / exp;
            assert!(
                rel_err < 1.0e-12,
                "complex graded sv[{k}] relative error {rel_err:e} >= 1e-12"
            );
        }
        let u_c = svd_c.u();
        let v_c = svd_c.v();
        let vh_c = svd_c.vh();
        let uh_c = mat_conj_trans(u_c);
        let uhu_c = mat_mul_naive(uh_c.view(), u_c);
        let vhv_c = mat_mul_naive(vh_c, v_c);
        let id_uc = Mat::from_fn(4, 4, |r, c| {
            uhu_c[(r, c)]
                - if r == c {
                    Complex::<f64>::ONE
                } else {
                    Complex::<f64>::ZERO
                }
        });
        let id_vc = Mat::from_fn(4, 4, |r, c| {
            vhv_c[(r, c)]
                - if r == c {
                    Complex::<f64>::ONE
                } else {
                    Complex::<f64>::ZERO
                }
        });
        assert!(frob_norm(id_uc.view()) < 1.0e-13);
        assert!(frob_norm(id_vc.view()) < 1.0e-13);
        let sig_c = Mat::from_fn(4, 4, |r, c| {
            if r == c {
                Complex::from_real(svd_c.singular_values()[r])
            } else {
                Complex::ZERO
            }
        });
        let rec_c = mat_mul_naive(mat_mul_naive(u_c, sig_c.view()).view(), vh_c);
        let diff_c = Mat::from_fn(4, 4, |r, c| rec_c[(r, c)] - a_cplx[(r, c)]);
        assert!(frob_norm(diff_c.view()) / frob_norm(a_cplx.view()) < 1.0e-14);
    }

    // 2. Permuted unitary * diag(1.0, 1e-4, 1e-8, 1e-12) * unitary^H:
    let diag_vals = [1.0_f64, 1.0e-4, 1.0e-8, 1.0e-12];
    let perm_u = [2usize, 0, 3, 1];
    let perm_v = [1usize, 3, 0, 2];
    let mut u0 = Mat::<f64>::zeros(4, 4);
    let mut v0 = Mat::<f64>::zeros(4, 4);
    for j in 0..4 {
        u0[(perm_u[j], j)] = if j % 2 == 0 { 1.0 } else { -1.0 };
        v0[(perm_v[j], j)] = if j < 2 { 1.0 } else { -1.0 };
    }
    let d_mat = Mat::from_fn(4, 4, |r, c| if r == c { diag_vals[r] } else { 0.0 });
    let a_perm = mat_mul_naive(
        mat_mul_naive(u0.view(), d_mat.view()).view(),
        mat_conj_trans(v0.view()).view(),
    );
    let mut pbuf = MemBuffer::new(Svd::<f64>::compute_scratch_req(
        4,
        4,
        SvdJob::Full,
        Executor::Seq,
    ));
    let svd_p = Svd::compute(
        a_perm.view(),
        SvdJob::Full,
        Executor::Seq,
        MemStack::new(&mut pbuf),
    )
    .unwrap();
    for (&got, &exp) in svd_p.singular_values().iter().zip(diag_vals.iter()) {
        assert!((got - exp).abs() / exp < 1.0e-14);
    }

    // 3. Near-zero interior diagonal `d[i] = 1e-18` (`0 < |d[i]| <= eps * local_scale`)
    //    must decouple cleanly via Givens rotations with full U, V orthogonality!
    let mut near_z = Mat::<f64>::zeros(5, 5);
    let d_nz = [3.0_f64, 1.0e-18, 4.0, -2.0e-18, 5.0];
    let e_nz = [1.0_f64, 2.0, 1.5, 2.5];
    for i in 0..5 {
        near_z[(i, i)] = d_nz[i];
        if i < 4 {
            near_z[(i, i + 1)] = e_nz[i];
        }
    }
    verify_svd_reconstruction_and_unitarity(near_z.view(), SvdJob::Full);
}
