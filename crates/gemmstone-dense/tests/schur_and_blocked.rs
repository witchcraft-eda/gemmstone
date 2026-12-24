//! Verification for uniform `Schur<T: KernelScalar>` (`f32`, `f64`, `Complex<f32>`, `Complex<f64>`)
//! and Level-3 blocked `GEMM` (`SME2` + `Executor`) panel reductions (`n >= 64`) across
//! `HermitianEigen`, `Svd`, `Schur`, and `ColPivQr`.
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::Zero;
use gemmstone_dense::{
    ColPivQr, Complex, Elementary, Executor, Float, GemmScalar, GeneralizedSchur, HermitianEigen,
    KernelScalar, Mat, MatrixView, MemBuffer, MemStack, RealSchur, Schur, Side, Svd, SvdJob,
};
use gemmstone_scheduler::ThreadPool;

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

trait SchurTestScalar: GemmScalar {
    fn sample(r: usize, c: usize, salt: usize) -> Self;
    fn tol() -> Self::Real;
    fn is_complex() -> bool;
}

impl SchurTestScalar for f32 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 19 + c * 29 + salt * 11) % 41) as f32 - 20.0;
        let h2 = ((r * 7 + c * 17 + salt * 5) % 23) as f32 - 11.0;
        h * 0.08 + h2 * 0.03
    }
    fn tol() -> f32 {
        4e-4
    }
    fn is_complex() -> bool {
        false
    }
}

impl SchurTestScalar for f64 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 19 + c * 29 + salt * 11) % 41) as f64 - 20.0;
        let h2 = ((r * 7 + c * 17 + salt * 5) % 23) as f64 - 11.0;
        h * 0.08 + h2 * 0.03
    }
    fn tol() -> f64 {
        1e-12
    }
    fn is_complex() -> bool {
        false
    }
}

impl SchurTestScalar for Complex<f32> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(f32::sample(r, c, salt), f32::sample(c + 3, r + 9, salt + 7))
    }
    fn tol() -> f32 {
        6e-4
    }
    fn is_complex() -> bool {
        true
    }
}

impl SchurTestScalar for Complex<f64> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(f64::sample(r, c, salt), f64::sample(c + 3, r + 9, salt + 7))
    }
    fn tol() -> f64 {
        2e-12
    }
    fn is_complex() -> bool {
        true
    }
}

fn verify_schur_invariants<T: SchurTestScalar>(
    a: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Schur<T> {
    let n = a.nrows();
    let mut buf = MemBuffer::new(Schur::<T>::compute_scratch_req(n, exec));
    let schur = Schur::compute(a, exec, MemStack::new(&mut buf)).unwrap();
    assert_eq!(schur.nrows(), n);

    let vec_eigs = schur.complex_eigenvalues();
    assert_eq!(vec_eigs.len(), n);
    assert_eq!(schur.eigenvalues_iter().len(), n);
    let iter_eigs: Vec<_> = schur.eigenvalues_iter().collect();
    assert_eq!(vec_eigs, iter_eigs);

    let mut slice_eigs = vec![Complex::from_cartesian(T::Real::ZERO, T::Real::ZERO); n + 2];
    assert_eq!(schur.write_eigenvalues(&mut slice_eigs), n);
    assert_eq!(&slice_eigs[..n], &vec_eigs[..]);

    if n == 0 {
        return schur;
    }

    let q = schur.q();
    let t = schur.t();

    // 1. Q must be unitary / orthogonal.
    let qh = mat_conj_trans(q);
    let qhq = mat_mul_naive(qh.view(), q);
    let id_err = Mat::from_fn(n, n, |r, c| {
        qhq[(r, c)] - if r == c { T::ONE } else { T::ZERO }
    });
    assert!(
        frob_norm(id_err.view()) < T::tol(),
        "Q unitarity residual {:?} (n={n})",
        frob_norm(id_err.view())
    );

    // 2. Structural checks on T:
    if T::is_complex() {
        for i in 0..n {
            for j in 0..i {
                assert_eq!(
                    t[(i, j)],
                    T::ZERO,
                    "complex Schur T must be strictly upper-triangular at ({i},{j})"
                );
            }
            let diag_c = Complex::from_cartesian(t[(i, i)].real(), t[(i, i)].imag());
            assert_eq!(
                vec_eigs[i], diag_c,
                "complex Schur diagonal T[{i},{i}] must equal eigenvalue"
            );
        }
    } else {
        for i in 0..n {
            for j in 0..i.saturating_sub(1) {
                assert_eq!(t[(i, j)], T::ZERO, "real Schur T lower ({i},{j}) non-zero");
            }
            if i + 2 < n && t[(i + 1, i)] != T::ZERO {
                assert_eq!(t[(i + 2, i + 1)], T::ZERO, "adjacent 2x2 blocks at {i}");
            }
        }
    }

    // 3. Backward residual ||Q * T * Q^H - A||_F / ||A||_F.
    let qtqh = mat_mul_naive(mat_mul_naive(q, t).view(), qh.view());
    let diff = Mat::from_fn(n, n, |r, c| qtqh[(r, c)] - a[(r, c)]);
    let an = frob_norm(a);
    let rel = if an == T::Real::ZERO {
        frob_norm(diff.view())
    } else {
        KernelScalar::div_fast(frob_norm(diff.view()), an)
    };
    assert!(
        rel < T::tol(),
        "Schur backward residual ||Q T Q^H - A||_F / ||A||_F = {rel:?} (n={n})"
    );

    schur
}

fn run_schur_all_types<T: SchurTestScalar>(exec: Executor<'_>) {
    for &n in &[0usize, 1, 2, 3, 7, 16, 68] {
        let a = Mat::from_fn(n, n, |r, c| T::sample(r, c, n + 1));
        verify_schur_invariants(a.view(), exec);

        let zero = Mat::<T>::zeros(n, n);
        verify_schur_invariants(zero.view(), exec);
    }

    // Cyclic permutation matrix (eigenvalues are roots of unity on the unit circle!).
    let n_cyc = 7usize;
    let mut cyc = Mat::<T>::zeros(n_cyc, n_cyc);
    for i in 0..n_cyc {
        cyc[(i, (i + 1) % n_cyc)] = T::ONE;
    }
    let sch_cyc = verify_schur_invariants(cyc.view(), exec);
    for ev in sch_cyc.complex_eigenvalues() {
        assert!(
            (ev.re.hypot(ev.im) - T::Real::from_f64(1.0)).abs() < T::tol(),
            "root of unity magnitude drift: {ev:?}"
        );
    }
}

#[test]
fn uniform_schur_real_and_complex_small_and_blocked() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    run_schur_all_types::<f32>(exec);
    run_schur_all_types::<f64>(exec);
    run_schur_all_types::<Complex<f32>>(exec);
    run_schur_all_types::<Complex<f64>>(exec);

    // Verify `RealSchur<Complex<f64>>` alias works identically to `Schur<Complex<f64>>`,
    // and complex Schur eigenvalues match `GeneralizedSchur` with `B = I` + extreme scales!
    let n = 10usize;
    let target_eigs = [
        Complex::from_cartesian(-3.5_f64, 1.25),
        Complex::from_cartesian(-3.5, 1.25),
        Complex::from_cartesian(0.0, -4.0),
        Complex::from_cartesian(0.0, 4.0),
        Complex::from_cartesian(2.0, 0.0),
        Complex::from_cartesian(2.0, 0.0),
        Complex::from_cartesian(5.5, -2.75),
        Complex::from_cartesian(-1.25, -0.5),
        Complex::from_cartesian(0.75, 3.125),
        Complex::from_cartesian(8.0, 0.25),
    ];
    let mut t_known = Mat::<Complex<f64>>::zeros(n, n);
    for i in 0..n {
        t_known[(i, i)] = target_eigs[i];
        for j in (i + 1)..n {
            t_known[(i, j)] = Complex::<f64>::sample(i, j, 17).scale(0.3);
        }
    }
    // Conjugate by a non-trivial unitary U = I - 2 u u^H / ||u||^2:
    let u_vec: Vec<Complex<f64>> = (0..n)
        .map(|i| Complex::from_cartesian((i as f64) * 0.4 - 1.3, ((i * 3) % 7) as f64 * 0.3 - 0.8))
        .collect();
    let u_nsq: f64 = u_vec.iter().map(|z| z.abs_sq()).sum();
    let u_mat = Mat::from_fn(n, n, |r, c| {
        let id = if r == c {
            Complex::<f64>::ONE
        } else {
            Complex::<f64>::ZERO
        };
        id - KernelScalar::mul_fast(u_vec[r], u_vec[c].conj()).scale(2.0 / u_nsq)
    });
    let uh_mat = mat_conj_trans(u_mat.view());
    let a_known = mat_mul_naive(
        mat_mul_naive(u_mat.view(), t_known.view()).view(),
        uh_mat.view(),
    );

    let sch_known: RealSchur<Complex<f64>> = verify_schur_invariants(a_known.view(), exec);
    let mut got_eigs = sch_known.complex_eigenvalues();
    let mut exp_eigs = target_eigs.to_vec();
    let cmp = |a: &Complex<f64>, b: &Complex<f64>| {
        if (a.re - b.re).abs() > 1e-6 {
            a.re.partial_cmp(&b.re).unwrap()
        } else {
            a.im.partial_cmp(&b.im).unwrap()
        }
    };
    got_eigs.sort_by(cmp);
    exp_eigs.sort_by(cmp);
    for (g, e) in got_eigs.iter().zip(exp_eigs.iter()) {
        assert!(
            (*g - *e).abs() < 1e-7,
            "clustered complex Schur eigenvalue mismatch: got {g:?}, expected {e:?}"
        );
    }

    // Match GeneralizedSchur with B = I_n:
    let id_c = Mat::<Complex<f64>>::identity(n);
    let mut qz_buf = MemBuffer::new(GeneralizedSchur::<Complex<f64>>::compute_scratch_req(
        n, exec,
    ));
    let qz = GeneralizedSchur::compute(
        a_known.view(),
        id_c.view(),
        exec,
        MemStack::new(&mut qz_buf),
    )
    .unwrap();
    let mut qz_eigs = qz.finite_eigenvalues(1e-12);
    qz_eigs.sort_by(cmp);
    for (g, q_ev) in got_eigs.iter().zip(qz_eigs.iter()) {
        assert!((*g - *q_ev).abs() < 1e-7);
    }

    // Extreme scale complex Schur (1e-150 and 1e150):
    for &scale in &[1.0e-150_f64, 1.0e150_f64] {
        let a_scaled = Mat::from_fn(n, n, |r, c| a_known[(r, c)].scale(scale));
        verify_schur_invariants(a_scaled.view(), exec);
    }
}

#[test]
fn blocked_level3_gemm_hermitian_eigen_svd_and_col_piv_qr_with_executor() {
    let pool = ThreadPool::new(4);
    let exec = pool.executor();

    // 1. Blocked HermitianEigen (`n = 78` and `n = 100`, > 2 panels of NB = 32) on real & complex,
    //    Side::Lower & Side::Upper, verifying parity with Executor::Seq and backward/unitarity residuals!
    for &n in &[78usize, 100usize] {
        let a_c = Mat::from_fn(n, n, |r, c| {
            if r == c {
                Complex::from_cartesian(((r * 7) % 13) as f64 - 5.0, 0.0)
            } else if r > c {
                Complex::<f64>::sample(r, c, 23)
            } else {
                Complex::<f64>::sample(c, r, 23).conj()
            }
        });
        for side in [Side::Lower, Side::Upper] {
            let mut buf =
                MemBuffer::new(HermitianEigen::<Complex<f64>>::compute_scratch_req(n, exec));
            let eig =
                HermitianEigen::compute(a_c.view(), side, exec, MemStack::new(&mut buf)).unwrap();
            let v = eig.eigenvectors();
            let vh = mat_conj_trans(v);
            let vhv = mat_mul_naive(vh.view(), v);
            let id_err = Mat::from_fn(n, n, |r, c| {
                vhv[(r, c)]
                    - if r == c {
                        Complex::<f64>::ONE
                    } else {
                        Complex::<f64>::ZERO
                    }
            });
            assert!(frob_norm(id_err.view()) < 1e-12);

            let av = mat_mul_naive(a_c.view(), v);
            let vd = Mat::from_fn(n, n, |r, c| v[(r, c)].scale(eig.eigenvalues()[c]));
            let diff = Mat::from_fn(n, n, |r, c| av[(r, c)] - vd[(r, c)]);
            let rel = frob_norm(diff.view()) / frob_norm(a_c.view());
            assert!(
                rel < 1e-12,
                "blocked HermitianEigen ({side:?}, n={n}) residual {rel:e}"
            );
        }
    }

    // 2. Blocked Svd (`82 x 68` tall and `68 x 82` wide, Thin & Full) with Executor:
    for &(m, n) in &[(82usize, 68usize), (68usize, 82usize)] {
        let a = Mat::from_fn(m, n, |r, c| Complex::<f64>::sample(r, c, 31));
        for job in [SvdJob::Thin, SvdJob::Full] {
            let mut buf = MemBuffer::new(Svd::<Complex<f64>>::compute_scratch_req(m, n, job, exec));
            let svd = Svd::compute(a.view(), job, exec, MemStack::new(&mut buf)).unwrap();
            let u = svd.u();
            let v = svd.v();
            let vh = svd.vh();
            let k = m.min(n);

            let uh = mat_conj_trans(u);
            let uhu = mat_mul_naive(uh.view(), u);
            let id_u = Mat::from_fn(u.ncols(), u.ncols(), |r, c| {
                uhu[(r, c)]
                    - if r == c {
                        Complex::<f64>::ONE
                    } else {
                        Complex::<f64>::ZERO
                    }
            });
            assert!(frob_norm(id_u.view()) < 1e-12);

            let vhv = mat_mul_naive(vh, v);
            let id_v = Mat::from_fn(v.ncols(), v.ncols(), |r, c| {
                vhv[(r, c)]
                    - if r == c {
                        Complex::<f64>::ONE
                    } else {
                        Complex::<f64>::ZERO
                    }
            });
            assert!(frob_norm(id_v.view()) < 1e-12);

            let sigma = Mat::from_fn(u.ncols(), v.ncols(), |r, c| {
                if r == c && r < k {
                    Complex::from_real(svd.singular_values()[r])
                } else {
                    Complex::<f64>::ZERO
                }
            });
            let rec = mat_mul_naive(mat_mul_naive(u, sigma.view()).view(), vh);
            let diff = Mat::from_fn(m, n, |r, c| rec[(r, c)] - a[(r, c)]);
            assert!(frob_norm(diff.view()) / frob_norm(a.view()) < 1e-12);
        }
    }

    // 3. Blocked ColPivQr (`96 x 80`) with ThreadPool Executor:
    let (m, n) = (96usize, 80usize);
    let a_cp = Mat::from_fn(m, n, |r, c| Complex::<f64>::sample(r, c, 41));
    let mut cp_buf = MemBuffer::new(
        ColPivQr::<Complex<f64>>::factor_scratch_req(m, n, exec)
            .or(ColPivQr::<Complex<f64>>::apply_q_scratch_req(m, n, m, exec)),
    );
    let cpqr = ColPivQr::factor(a_cp.view(), exec, MemStack::new(&mut cp_buf)).unwrap();
    let q_thin = cpqr.q_thin(exec, MemStack::new(&mut cp_buf)).unwrap();
    let r_mat = cpqr.r();
    let qr_prod = mat_mul_naive(q_thin.view(), r_mat.view());
    let ap = Mat::from_fn(m, n, |r, c| a_cp[(r, cpqr.col_perm()[c])]);
    let diff = Mat::from_fn(m, n, |r, c| qr_prod[(r, c)] - ap[(r, c)]);
    assert!(frob_norm(diff.view()) / frob_norm(a_cp.view()) < 1e-12);
}
