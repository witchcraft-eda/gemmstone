//! Comprehensive numerical tests for Generalized Schur (`GeneralizedSchur<T>` / `Qz<T>`)
//! across `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`, including backward residuals,
//! `B = I` parity with `Schur`, and singular-`C` descriptor MNA circuit pencils.
use gemmstone_core::Arithmetic;
use gemmstone_core::Magnitude;
use gemmstone_core::Zero;
use gemmstone_dense::{
    Complex, Elementary, Executor, Float, GemmScalar, GeneralizedSchur, KernelScalar, Mat,
    MatrixView, MemBuffer, MemStack, Qz, Schur,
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
    fn is_real() -> bool;
}

impl TestScalar for f32 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 17 + c * 29 + salt * 13) % 41) as f32 - 20.0;
        let h2 = ((r * 7 + c * 19 + salt * 5) % 23) as f32 - 11.0;
        h * 0.1 + h2 * 0.03
    }
    fn tol() -> f32 {
        5e-4
    }
    fn is_real() -> bool {
        true
    }
}

impl TestScalar for f64 {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        let h = ((r * 17 + c * 29 + salt * 13) % 41) as f64 - 20.0;
        let h2 = ((r * 7 + c * 19 + salt * 5) % 23) as f64 - 11.0;
        h * 0.1 + h2 * 0.03
    }
    fn tol() -> f64 {
        2e-11
    }
    fn is_real() -> bool {
        true
    }
}

impl TestScalar for Complex<f32> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(f32::sample(r, c, salt), f32::sample(c + 4, r + 7, salt + 9))
    }
    fn tol() -> f32 {
        7e-4
    }
    fn is_real() -> bool {
        false
    }
}

impl TestScalar for Complex<f64> {
    fn sample(r: usize, c: usize, salt: usize) -> Self {
        Complex::from_cartesian(f64::sample(r, c, salt), f64::sample(c + 4, r + 7, salt + 9))
    }
    fn tol() -> f64 {
        4e-11
    }
    fn is_real() -> bool {
        false
    }
}

fn verify_qz_invariants<T: TestScalar>(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> Qz<T> {
    let n = a.nrows();
    let mut buf = MemBuffer::new(GeneralizedSchur::<T>::compute_scratch_req(n, Executor::Seq));
    let qz = GeneralizedSchur::compute(a, b, Executor::Seq, MemStack::new(&mut buf)).unwrap();

    assert_eq!(qz.eigenvalues().len(), n);
    if n == 0 {
        return qz;
    }

    let q = qz.q();
    let z = qz.z();
    let s = qz.s();
    let t = qz.t();

    // 1. Q and Z must be unitary / orthogonal.
    let qh = mat_conj_trans(q);
    let qhq = mat_mul_naive(qh.view(), q);
    let id_q = Mat::from_fn(n, n, |r, c| {
        qhq[(r, c)] - if r == c { T::ONE } else { T::ZERO }
    });
    assert!(
        frob_norm(id_q.view()) < T::tol(),
        "Q unitarity residual {:?} (n={n})",
        frob_norm(id_q.view())
    );

    let zh = mat_conj_trans(z);
    let zhz = mat_mul_naive(zh.view(), z);
    let id_z = Mat::from_fn(n, n, |r, c| {
        zhz[(r, c)] - if r == c { T::ONE } else { T::ZERO }
    });
    assert!(
        frob_norm(id_z.view()) < T::tol(),
        "Z unitarity residual {:?} (n={n})",
        frob_norm(id_z.view())
    );

    // 2. Structural checks on S and T:
    //    - T is upper triangular with real non-negative diagonal entries.
    //    - S is upper triangular (complex) or quasi-upper-triangular with disjoint 2x2 blocks (real).
    for i in 0..n {
        assert!(t[(i, i)].real() >= T::Real::ZERO && t[(i, i)].imag() == T::Real::ZERO);
        for j in 0..i {
            assert_eq!(t[(i, j)], T::ZERO, "T lower entry ({i},{j}) non-zero");
            if !T::is_real() || i > j + 1 {
                assert_eq!(s[(i, j)], T::ZERO, "S lower entry ({i},{j}) non-zero");
            }
        }
        if T::is_real() && i + 2 < n && s[(i + 1, i)] != T::ZERO {
            assert_eq!(
                s[(i + 2, i + 1)],
                T::ZERO,
                "adjacent unreduced 2x2 blocks at {i}"
            );
        }
    }

    // 3. Backward residuals ||Q * S * Z^H - A||_F / ||A||_F and ||Q * T * Z^H - B||_F / ||B||_F.
    let qszh = mat_mul_naive(mat_mul_naive(q, s).view(), zh.view());
    let qtzh = mat_mul_naive(mat_mul_naive(q, t).view(), zh.view());
    let diff_a = Mat::from_fn(n, n, |r, c| qszh[(r, c)] - a[(r, c)]);
    let diff_b = Mat::from_fn(n, n, |r, c| qtzh[(r, c)] - b[(r, c)]);

    let an = frob_norm(a);
    let bn = frob_norm(b);
    let err_a = if an == T::Real::ZERO {
        frob_norm(diff_a.view())
    } else {
        frob_norm(diff_a.view()) / an
    };
    let err_b = if bn == T::Real::ZERO {
        frob_norm(diff_b.view())
    } else {
        frob_norm(diff_b.view()) / bn
    };
    assert!(
        err_a < T::tol(),
        "QZ backward residual on A: {err_a:?} (n={n})"
    );
    assert!(
        err_b < T::tol(),
        "QZ backward residual on B: {err_b:?} (n={n})"
    );

    qz
}

fn check_qz_all_types<T: TestScalar>() {
    for &n in &[0usize, 1, 2, 3, 5, 8, 13] {
        let a = Mat::from_fn(n, n, |r, c| T::sample(r, c, n + 1));
        let b = Mat::from_fn(n, n, |r, c| {
            let v = T::sample(r + 3, c + 5, n + 7);
            if r == c {
                v + T::from_real(T::Real::from_f64(1.5))
            } else {
                v
            }
        });
        verify_qz_invariants(a.view(), b.view());

        // Singular B (zero row & linearly dependent columns) + zero B + zero A.
        if n >= 3 {
            let mut b_sing = b.clone();
            for c in 0..n {
                b_sing[(n / 2, c)] = T::ZERO;
                b_sing[(n - 1, c)] = b_sing[(0, c)];
            }
            let qz_sing = verify_qz_invariants(a.view(), b_sing.view());
            let inf_count = qz_sing
                .eigenvalues()
                .iter()
                .filter(|(_, beta)| *beta <= T::tol())
                .count();
            assert!(
                inf_count >= 2,
                "expected >= 2 infinite eigenvalues for rank <= n-2 B, got {inf_count}"
            );
        }

        let zero = Mat::<T>::zeros(n, n);
        verify_qz_invariants(a.view(), zero.view());
        verify_qz_invariants(zero.view(), b.view());
    }
}

#[test]
fn qz_real_and_complex_backward_residuals_and_singular_b() {
    check_qz_all_types::<f32>();
    check_qz_all_types::<f64>();
    check_qz_all_types::<Complex<f32>>();
    check_qz_all_types::<Complex<f64>>();
}

#[test]
fn qz_matches_real_schur_when_b_is_identity() {
    for &n in &[1usize, 2, 4, 9, 14] {
        let a = Mat::from_fn(n, n, |r, c| {
            if r + 1 == c {
                2.5_f64
            } else if r == c + 1 {
                -2.0
            } else {
                f64::sample(r, c, n + 3) * 0.4
            }
        });
        let id = Mat::<f64>::identity(n);
        let qz = verify_qz_invariants(a.view(), id.view());

        let mut sbuf = MemBuffer::new(Schur::<f64>::compute_scratch_req(n, Executor::Seq));
        let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut sbuf)).unwrap();

        let mut qz_eigs = qz.finite_eigenvalues(1e-12);
        let mut rs_eigs = schur.eigenvalues();
        assert_eq!(qz_eigs.len(), n);
        assert_eq!(rs_eigs.len(), n);

        let cmp = |x: &Complex<f64>, y: &Complex<f64>| {
            if (x.re - y.re).abs() > 1e-8 {
                x.re.partial_cmp(&y.re).unwrap()
            } else {
                x.im.partial_cmp(&y.im).unwrap()
            }
        };
        qz_eigs.sort_by(cmp);
        rs_eigs.sort_by(cmp);

        for (e_qz, e_rs) in qz_eigs.iter().zip(rs_eigs.iter()) {
            let err = (*e_qz - *e_rs).abs();
            assert!(
                err < 1e-10,
                "B=I QZ eigenvalue {e_qz:?} drifted from Schur {e_rs:?} (err={err})"
            );
        }
    }
}

#[test]
fn qz_descriptor_mna_singular_c_finite_and_infinite_circuit_poles() {
    // 1. Descriptor MNA RC low-pass filter driven by ideal voltage source (`G * x + s * C * x = 0`,
    //    pencil `(A = -G, B = C)` so `A - s * B = -(G + s * C)`):
    //    Unknowns: [v1 (source node), v2 (capacitor node), i_vs (voltage source current)].
    //    R = 2 kOhm (g = 5e-4 S) between v1 and v2, R_load = 2 kOhm (g = 5e-4 S) from v2 to GND,
    //    C_2 = 10 pF (1e-11 F) from v2 to GND, ideal Vsrc tying v1 to GND in small-signal AC!
    //    Equivalent resistance seen by C_2 is R || R_load = 1 kOhm (g_eq = 1e-3 S),
    //    so exact single finite pole is `s = -g_eq / C_2 = -1e-3 / 1e-11 = -1.0e8 rad/s`,
    //    plus TWO infinite algebraic poles (`beta == 0`) from `[v1, i_vs]`!
    let g = 5.0e-4_f64;
    let cap = 1.0e-11_f64;
    let g_mna = Mat::from_row_major_vec(
        3,
        3,
        vec![
            g,
            -g,
            1.0, // KCL node 1: g*(v1 - v2) + i_vs = 0
            -g,
            2.0 * g,
            0.0, // KCL node 2: g*(v2 - v1) + g*v2 + s*C*v2 = 0
            1.0,
            0.0,
            0.0, // Vsrc constraint: v1 = 0
        ],
    )
    .unwrap();
    let neg_g = Mat::from_fn(3, 3, |r, c| -g_mna[(r, c)]);
    let c_mna = Mat::from_row_major_vec(
        3,
        3,
        vec![
            0.0, 0.0, 0.0, //
            0.0, cap, 0.0, //
            0.0, 0.0, 0.0, //
        ],
    )
    .unwrap();

    let qz_rc = verify_qz_invariants(neg_g.view(), c_mna.view());
    let finite_rc = qz_rc.finite_eigenvalues(1e-12);
    assert_eq!(
        finite_rc.len(),
        1,
        "expected exactly 1 finite pole and 2 infinite poles, got {:?}",
        qz_rc.eigenvalues()
    );
    let pole = finite_rc[0];
    assert!(
        (pole.re - (-1.0e8)).abs() / 1.0e8 < 1e-12 && pole.im.abs() < 1e-4,
        "RC pole mismatch: got {pole:?}, expected -1.0e8"
    );

    // 2. Descriptor MNA RLC resonant circuit with singular C (4 MNA unknowns: v_in, v_out, i_vs, i_L):
    //    - Vsrc ties v_in = 0 (unknown 0, branch current i_vs = unknown 2)
    //    - Parallel RLC tank at v_out (unknown 1):
    //      R = 500 Ohm (g = 2e-3 S), C = 1 pF (1e-12 F), L = 1 nH (1e-9 H, branch current i_L = unknown 3):
    //      KCL v_in:  i_vs = 0 (or series R_s = 1e6 -> decoupled when v_in = 0)
    //      KCL v_out: g * v_out + i_L + s * C * v_out = 0
    //      Vsrc:      v_in = 0
    //      Inductor:  -v_out + s * L * i_L = 0  (i.e. G has -1 at (3, 1), C has +L at (3, 3)!)
    //    Exact characteristic polynomial of tank: s^2 + (g/C)*s + 1/(L*C) = 0
    //    - alpha_damp = g / (2*C) = 2e-3 / (2e-12) = 1.0e9 rad/s
    //    - omega_0^2 = 1 / (L*C) = 1e21 => omega_d = sqrt(1e21 - 1e18) = 3.1606961258558215e10 rad/s
    //    Plus 2 infinite poles from [v_in, i_vs]!
    let g_t = 2.0e-3_f64;
    let c_t = 1.0e-12_f64;
    let l_t = 1.0e-9_f64;
    let g_rlc = Mat::from_row_major_vec(
        4,
        4,
        vec![
            1.0e-3,
            -1.0e-3,
            1.0,
            0.0, // KCL v_in (with 1 kOhm feed from v_in=0 -> total g at v_out = 3e-3 S)
            -1.0e-3,
            g_t + 1.0e-3,
            0.0,
            1.0, // KCL v_out: 3e-3 * v_out + i_L + s * C * v_out = 0
            1.0,
            0.0,
            0.0,
            0.0, // Vsrc: v_in = 0
            0.0,
            -1.0,
            0.0,
            0.0, // Inductor: -v_out + s * L * i_L = 0
        ],
    )
    .unwrap();
    let neg_g_rlc = Mat::from_fn(4, 4, |r, c| -g_rlc[(r, c)]);
    let c_rlc = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0, 0.0, 0.0, 0.0, //
            0.0, c_t, 0.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 0.0, l_t, //
        ],
    )
    .unwrap();

    let qz_rlc = verify_qz_invariants(neg_g_rlc.view(), c_rlc.view());
    let mut poles_rlc = qz_rlc.finite_eigenvalues(1e-12);
    assert_eq!(poles_rlc.len(), 2, "got {:?}", qz_rlc.eigenvalues());
    poles_rlc.sort_by(|a, b| a.im.partial_cmp(&b.im).unwrap());

    let expected_re = -(3.0e-3) / (2.0 * c_t); // -1.5e9
    let expected_im = (1.0 / (l_t * c_t) - expected_re * expected_re).sqrt();
    assert!((poles_rlc[0].re - expected_re).abs() / expected_re.abs() < 1e-11);
    assert!((poles_rlc[1].re - expected_re).abs() / expected_re.abs() < 1e-11);
    assert!((poles_rlc[0].im + expected_im).abs() / expected_im < 1e-11);
    assert!((poles_rlc[1].im - expected_im).abs() / expected_im < 1e-11);

    // 3. Index-2 DAE nilpotent pencil (`A = I_3, B = [[0, 1, 0], [0, 0, 0], [0, 0, 0.5]]`):
    //    `det(A - lambda * B) = 1 * 1 * (1 - 0.5 * lambda)` -> ONE finite pole `lambda = 2.0`
    //    and TWO infinite poles (`beta == 0`) even though `B` has a non-zero superdiagonal Jordan block!
    let a_idx2 = Mat::<f64>::identity(3);
    let b_idx2 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, //
            0.0, 0.0, 0.5, //
        ],
    )
    .unwrap();
    let qz_idx2 = verify_qz_invariants(a_idx2.view(), b_idx2.view());
    let finite_idx2 = qz_idx2.finite_eigenvalues(1e-12);
    assert_eq!(finite_idx2.len(), 1, "got {:?}", qz_idx2.eigenvalues());
    assert!((finite_idx2[0].re - 2.0).abs() < 1e-12 && finite_idx2[0].im.abs() < 1e-12);
}

#[test]
fn qz_extreme_diagonal_b_avoids_catastrophic_cancellation_f64_and_f32() {
    // f64 regression: |t_2| << |t_1| (`B = diag(1.0, 3e-16)`).
    let a64 = Mat::from_row_major_vec(2, 2, vec![10.1_f64, 3.0, 3.0, 1.0]).unwrap();
    let b64 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 3.0e-16]).unwrap();
    let mut buf64 = MemBuffer::new(GeneralizedSchur::<f64>::compute_scratch_req(
        2,
        Executor::Seq,
    ));
    let qz64 = GeneralizedSchur::compute(
        a64.view(),
        b64.view(),
        Executor::Seq,
        MemStack::new(&mut buf64),
    )
    .unwrap();

    let zh64 = mat_conj_trans(qz64.z());
    let qszh64 = mat_mul_naive(mat_mul_naive(qz64.q(), qz64.s()).view(), zh64.view());
    let qtzh64 = mat_mul_naive(mat_mul_naive(qz64.q(), qz64.t()).view(), zh64.view());
    let diff_a64 = Mat::from_fn(2, 2, |r, c| qszh64[(r, c)] - a64[(r, c)]);
    let diff_b64 = Mat::from_fn(2, 2, |r, c| qtzh64[(r, c)] - b64[(r, c)]);
    let err_a64 = frob_norm(diff_a64.view()) / frob_norm(a64.view());
    let err_b64 = frob_norm(diff_b64.view()) / frob_norm(b64.view());
    assert!(
        err_a64 < 1e-14,
        "f64 ||Q S Z^H - A||_F / ||A||_F = {err_a64:e}"
    );
    assert!(
        err_b64 < 1e-14,
        "f64 ||Q T Z^H - B||_F / ||B||_F = {err_b64:e}"
    );
    assert_eq!(qz64.s()[(1, 0)], 0.0);
    assert_eq!(qz64.t()[(1, 0)], 0.0);

    let mut evs64: Vec<f64> = qz64
        .eigenvalues()
        .iter()
        .map(|(alpha, beta)| alpha.re / *beta)
        .collect();
    evs64.sort_by(|x, y| x.partial_cmp(y).unwrap());
    assert!(
        (1.1000000000000003_f64 - evs64[0]).abs() < 1e-13,
        "f64 small eigenvalue mismatch: got {:.17e} (all: {evs64:?})",
        evs64[0]
    );

    // f32 counterpart: `B = diag(1.0_f32, 3.0e-7)`.
    let a32 = Mat::from_row_major_vec(2, 2, vec![10.1_f32, 3.0, 3.0, 1.0]).unwrap();
    let b32 = Mat::from_row_major_vec(2, 2, vec![1.0_f32, 0.0, 0.0, 3.0e-7]).unwrap();
    let mut buf32 = MemBuffer::new(GeneralizedSchur::<f32>::compute_scratch_req(
        2,
        Executor::Seq,
    ));
    let qz32 = GeneralizedSchur::compute(
        a32.view(),
        b32.view(),
        Executor::Seq,
        MemStack::new(&mut buf32),
    )
    .unwrap();

    let zh32 = mat_conj_trans(qz32.z());
    let qszh32 = mat_mul_naive(mat_mul_naive(qz32.q(), qz32.s()).view(), zh32.view());
    let qtzh32 = mat_mul_naive(mat_mul_naive(qz32.q(), qz32.t()).view(), zh32.view());
    let diff_a32 = Mat::from_fn(2, 2, |r, c| qszh32[(r, c)] - a32[(r, c)]);
    let diff_b32 = Mat::from_fn(2, 2, |r, c| qtzh32[(r, c)] - b32[(r, c)]);
    let err_a32 = frob_norm(diff_a32.view()) / frob_norm(a32.view());
    let err_b32 = frob_norm(diff_b32.view()) / frob_norm(b32.view());
    assert!(
        err_a32 < 5e-6,
        "f32 ||Q S Z^H - A||_F / ||A||_F = {err_a32:e}"
    );
    assert!(
        err_b32 < 5e-6,
        "f32 ||Q T Z^H - B||_F / ||B||_F = {err_b32:e}"
    );
    assert_eq!(qz32.s()[(1, 0)], 0.0);
    assert_eq!(qz32.t()[(1, 0)], 0.0);

    let mut evs32: Vec<f32> = qz32
        .eigenvalues()
        .iter()
        .map(|(alpha, beta)| alpha.re / *beta)
        .collect();
    evs32.sort_by(|x, y| x.partial_cmp(y).unwrap());
    assert!(
        (1.1_f32 - evs32[0]).abs() < 1e-4,
        "f32 small eigenvalue mismatch: got {:e} (all: {evs32:?})",
        evs32[0]
    );
    // Also verify the large eigenvalue (~ 1.0 / 3e-16 = 3.3333333333333335e15) was NOT corrupted!
    let expected_big64 = 1.0_f64 / 3.0e-16_f64;
    assert!(
        (evs64[1] - expected_big64).abs() / expected_big64 < 1e-13,
        "f64 large eigenvalue mismatch: got {:.17e}, expected {:.17e}",
        evs64[1],
        expected_big64
    );
}

#[test]
fn qz_multiscale_t_preserves_1e17_finite_poles_and_deflates_rotated_singular_b() {
    // 1. Multi-scale 2x2 diagonal & coupled MNA pencils (10 mF + 0.1 fF -> 1.0 vs 1e-17):
    //    A = [[1.0, 0.0], [0.0, 2.0]], B = [[1.0, 0.0], [0.0, 1e-17]] -> finite poles 1.0 and 2e17!
    let a_diag = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 2.0]).unwrap();
    let b_diag = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1.0e-17]).unwrap();
    let qz_diag = verify_qz_invariants(a_diag.view(), b_diag.view());
    assert!(
        qz_diag.eigenvalues().iter().all(|&(_, beta)| beta > 0.0),
        "expected beta > 0 for both multi-scale poles, got {:?}",
        qz_diag.eigenvalues()
    );
    let mut fin_diag = qz_diag.finite_eigenvalues(0.0);
    assert_eq!(fin_diag.len(), 2);
    fin_diag.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    assert!((fin_diag[0].re - 1.0).abs() < 1e-14 && fin_diag[0].im.abs() == 0.0);
    assert!((fin_diag[1].re - 2.0e17).abs() / 2.0e17 < 1e-14 && fin_diag[1].im.abs() == 0.0);

    // Coupled 2x2 MNA pencil: A = [[1.0, 0.4], [-0.5, 2.0]], B = [[1.0, 0.0], [0.0, 1e-17]]
    // det(A - lambda * B) = (1 - lambda)(2 - 1e-17 * lambda) + 0.2 = 2.2 - (2 + 1e-17)*lambda + 1e-17*lambda^2
    // Roots: lambda_0 ≈ 1.1, lambda_1 ≈ 2.0e17!
    let a_coup2 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.4, -0.5, 2.0]).unwrap();
    let qz_coup2 = verify_qz_invariants(a_coup2.view(), b_diag.view());
    let mut fin_coup2 = qz_coup2.finite_eigenvalues(0.0);
    assert_eq!(fin_coup2.len(), 2, "got {:?}", qz_coup2.eigenvalues());
    fin_coup2.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    assert!((fin_coup2[0].re - 1.1).abs() < 1e-13);
    assert!((fin_coup2[1].re - 2.0e17).abs() / 2.0e17 < 1e-13);

    // 2. 3x3 coupled Hessenberg-triangular pencil AND orthogonal-rotated 3x3 multi-scale pencil:
    //     First: coupled 3x3 Hessenberg A with B = diag(1.0, 1.0, 1e-17):
    let a_hess3 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0_f64, 0.2, 0.1, //
            0.3, 2.0, 0.4, //
            0.0, 0.5, 2.0, //
        ],
    )
    .unwrap();
    let b_tri3 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0_f64, 0.0, 0.0, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0e-17, //
        ],
    )
    .unwrap();
    let qz_hess3 = verify_qz_invariants(a_hess3.view(), b_tri3.view());
    let mut fin_hess3 = qz_hess3.finite_eigenvalues(0.0);
    assert_eq!(
        fin_hess3.len(),
        3,
        "expected 3 finite poles on 3x3 stiff Hessenberg-triangular pencil, got {:?}",
        qz_hess3.eigenvalues()
    );
    fin_hess3.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    assert!(
        (fin_hess3[2].re - 2.0e17).abs() / 2.0e17 < 1e-12,
        "expected stiff pole ~2e17, got {:?}",
        fin_hess3
    );

    //    Second: 3x3 irreducible coupled pencil rotated by orthogonal Q_0, Z_0 into a full
    //    non-Hessenberg 3x3 pencil (`A[(2, 0)] != 0`, `B[(2, 1)] != 0`) with 1.0 and 1e-17 scales:
    let a0 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0_f64, 0.25, -0.15, //
            0.35, 1.5, 0.35, //
            0.0, 0.2, 2.0, //
        ],
    )
    .unwrap();
    let b0 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0_f64, 0.0, 0.0, //
            0.0, 1.0e-17, 0.0, //
            0.0, 0.0, 1.0e-17, //
        ],
    )
    .unwrap();
    // Reference eigenvalues on (a0, b0):
    let qz_ref3 = verify_qz_invariants(a0.view(), b0.view());
    let mut ref_fin3 = qz_ref3.finite_eigenvalues(0.0);
    assert_eq!(ref_fin3.len(), 3, "got {:?}", qz_ref3.eigenvalues());
    ref_fin3.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    assert!(ref_fin3[0].re > 0.5 && ref_fin3[0].re < 2.0);
    assert!(ref_fin3[1].re > 1.0e17 && ref_fin3[2].re > 2.0e17);

    let (c1, s1) = (0.6_f64, 0.8_f64);
    let (c2, s2) = (12.0_f64 / 13.0, 5.0_f64 / 13.0);
    let q0 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0, 0.0, 0.0, //
            0.0, c1, -s1, //
            0.0, s1, c1, //
        ],
    )
    .unwrap();
    let z0 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0, 0.0, 0.0, //
            0.0, c2, -s2, //
            0.0, s2, c2, //
        ],
    )
    .unwrap();
    let z0_t = mat_conj_trans(z0.view());
    let a_rot3 = mat_mul_naive(mat_mul_naive(q0.view(), a0.view()).view(), z0_t.view());
    let b_rot3 = mat_mul_naive(mat_mul_naive(q0.view(), b0.view()).view(), z0_t.view());
    assert!(a_rot3[(2, 0)].abs() > 0.1 && b_rot3[(2, 1)].abs() > 1e-18);
    let qz_rot3 = verify_qz_invariants(a_rot3.view(), b_rot3.view());
    let mut fin_rot3 = qz_rot3.finite_eigenvalues(0.0);
    assert_eq!(fin_rot3.len(), 3, "got {:?}", qz_rot3.eigenvalues());
    fin_rot3.sort_by(|x, y| x.re.partial_cmp(&y.re).unwrap());
    for (got, exp) in fin_rot3.iter().zip(ref_fin3.iter()) {
        assert!(
            (*got - *exp).abs() / exp.abs() < 1e-12,
            "rotated 3x3 pole mismatch: got {got:?}, expected {exp:?}"
        );
    }

    // 3. Singular-B descriptor pencils (`B = diag(1.0, 0.0)` and `Q_0 * diag(1.0, 0.0) * Z_0^T`
    //    with O(eps) orthogonal rounding fill-in in T!) MUST still deflate beta == 0 cleanly!
    let a_sing0 = Mat::from_row_major_vec(2, 2, vec![3.0_f64, 0.7, -0.4, 2.5]).unwrap();
    let b_sing0 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 0.0]).unwrap();
    let qz_s0 = verify_qz_invariants(a_sing0.view(), b_sing0.view());
    assert_eq!(
        qz_s0
            .eigenvalues()
            .iter()
            .filter(|&&(_, b)| b == 0.0)
            .count(),
        1,
        "exact singular B must deflate beta == 0: {:?}",
        qz_s0.eigenvalues()
    );

    let th1 = 0.713_492_f64;
    let th2 = -1.124_819_f64;
    let q_irr =
        Mat::from_row_major_vec(2, 2, vec![th1.cos(), -th1.sin(), th1.sin(), th1.cos()]).unwrap();
    let z_irr =
        Mat::from_row_major_vec(2, 2, vec![th2.cos(), -th2.sin(), th2.sin(), th2.cos()]).unwrap();
    let z_irr_t = mat_conj_trans(z_irr.view());
    // Pencil with exact finite pole 3.5 and one genuine infinite pole rotated by irrational Q_0, Z_0:
    let a_base_inf = Mat::from_row_major_vec(2, 2, vec![3.5_f64, 0.9, 0.0, -2.0]).unwrap();
    let a_rot_inf = mat_mul_naive(
        mat_mul_naive(q_irr.view(), a_base_inf.view()).view(),
        z_irr_t.view(),
    );
    let b_rot_inf = mat_mul_naive(
        mat_mul_naive(q_irr.view(), b_sing0.view()).view(),
        z_irr_t.view(),
    );
    let qz_rot_inf = verify_qz_invariants(a_rot_inf.view(), b_rot_inf.view());
    let zero_betas = qz_rot_inf
        .eigenvalues()
        .iter()
        .filter(|&&(_, b)| b == 0.0)
        .count();
    assert_eq!(
        zero_betas,
        1,
        "rotated singular B with O(eps) fill-in must deflate exact beta == 0, got {:?}",
        qz_rot_inf.eigenvalues()
    );
    let fin_inf = qz_rot_inf.finite_eigenvalues(0.0);
    assert_eq!(fin_inf.len(), 1);
    assert!((fin_inf[0].re - 3.5).abs() < 1e-13);
}

#[test]
fn qz_stiff_complex_unitary_rotated_pencil_avoids_shift_cancellation() {
    // Complex stiff pencil: B_0 = diag(1.0, 3e-16), A_0 = [[10.1 + 1.5i, 3.0 - 0.5i], [2.0 + 1.0i, 1.0 - 0.25i]]
    // rotated by dense unitary U and V (`A = U * A_0 * V^H`, `B = U * B_0 * V^H`).
    let a0 = Mat::from_row_major_vec(
        2,
        2,
        vec![
            Complex::from_cartesian(10.1_f64, 1.5),
            Complex::from_cartesian(3.0, -0.5),
            Complex::from_cartesian(2.0, 1.0),
            Complex::from_cartesian(1.0, -0.25),
        ],
    )
    .unwrap();
    let b0 = Mat::from_row_major_vec(
        2,
        2,
        vec![
            Complex::from_cartesian(1.0_f64, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::from_cartesian(3.0e-16, 0.0),
        ],
    )
    .unwrap();

    // Build non-trivial 2x2 unitary matrices U and V via Householder reflectors I - 2 u u^H / ||u||^2.
    let build_unitary_2 = |u0: Complex<f64>, u1: Complex<f64>| -> Mat<Complex<f64>> {
        let nsq = u0.abs_sq() + u1.abs_sq();
        let u = [u0, u1];
        Mat::from_fn(2, 2, |r, c| {
            let id = if r == c {
                Complex::<f64>::ONE
            } else {
                Complex::<f64>::ZERO
            };
            id - KernelScalar::mul_fast(u[r], u[c].conj()).scale(2.0 / nsq)
        })
    };
    let u = build_unitary_2(
        Complex::from_cartesian(0.7, -0.4),
        Complex::from_cartesian(-0.3, 0.85),
    );
    let v = build_unitary_2(
        Complex::from_cartesian(-0.55, 0.65),
        Complex::from_cartesian(0.45, 0.25),
    );
    let vh = mat_conj_trans(v.view());

    let a = mat_mul_naive(mat_mul_naive(u.view(), a0.view()).view(), vh.view());
    let b = mat_mul_naive(mat_mul_naive(u.view(), b0.view()).view(), vh.view());

    let qz = verify_qz_invariants(a.view(), b.view());
    let mut fin = qz.finite_eigenvalues(0.0);
    assert_eq!(
        fin.len(),
        2,
        "stiff complex QZ must preserve both finite poles: {:?}",
        qz.eigenvalues()
    );
    fin.sort_by(|x, y| x.abs().partial_cmp(&y.abs()).unwrap());

    // Exact small eigenvalue of A_0 - lambda * B_0:
    // As beta_2 = 3e-16 -> 0, lambda_small = det(A_0) / (A_0[1,1] * 1.0 + ...)
    // More precisely, solve (10.1+1.5i - lam)(1 - 0.25i - 3e-16*lam) - (3 - 0.5i)(2 + i) = 0:
    let a11 = a0[(0, 0)];
    let a12 = a0[(0, 1)];
    let a21 = a0[(1, 0)];
    let a22 = a0[(1, 1)];
    let det_a0 = a11 * a22 - a12 * a21;
    let expected_small = det_a0 / a22;
    assert!(
        (fin[0] - expected_small).abs() / expected_small.abs() < 1e-12,
        "small complex eigenvalue mismatch: got {:?}, expected {:?}",
        fin[0],
        expected_small
    );
    // On dense unitary-rotated `U * diag(1.0, 3e-16) * V^H`, the stiff ~3e15 pole has forward
    // sensitivity O(eps / 3e-16) = O(1), so verify it stays finite at scale ~3e15 with beta > 0:
    assert!(
        fin[1].is_finite() && fin[1].abs() > 1.0e15 && fin[1].abs() < 1.0e16,
        "stiff pole out of expected ~3e15 scale: {:?}",
        fin[1]
    );

    // Also test BOTH diagonal orders `diag(1.0, 1e-17)` and `diag(1e-17, 1.0)` on coupled complex A_0
    // for full 14-digit accuracy on BOTH the O(1) and O(1e17) poles!
    for swap_b in [false, true] {
        let b_1e17 = if !swap_b {
            Mat::from_row_major_vec(
                2,
                2,
                vec![
                    Complex::from_cartesian(1.0_f64, 0.0),
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::from_cartesian(1.0e-17, 0.0),
                ],
            )
            .unwrap()
        } else {
            Mat::from_row_major_vec(
                2,
                2,
                vec![
                    Complex::from_cartesian(1.0e-17_f64, 0.0),
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::from_cartesian(1.0, 0.0),
                ],
            )
            .unwrap()
        };
        let qz_exact = verify_qz_invariants(a0.view(), b_1e17.view());
        let mut fin_exact = qz_exact.finite_eigenvalues(0.0);
        assert_eq!(fin_exact.len(), 2);
        fin_exact.sort_by(|x, y| x.abs().partial_cmp(&y.abs()).unwrap());
        let (exp_s, exp_l) = if !swap_b {
            (expected_small, a22 / Complex::from_real(1.0e-17))
        } else {
            (det_a0 / a11, a11 / Complex::from_real(1.0e-17))
        };
        assert!((fin_exact[0] - exp_s).abs() / exp_s.abs() < 1e-13);
        assert!((fin_exact[1] - exp_l).abs() / exp_l.abs() < 1e-13);
    }
}

#[test]
fn qz_medium_pencils_and_embedded_multiscale_poles() {
    // Larger real and complex pencils exercising the O(1) T-deflation fast-path bypass
    // and vigilant mid-block start across dozens of implicit QZ sweeps.
    for &n in &[32usize, 48] {
        let a_real = Mat::from_fn(n, n, |r, c| f64::sample(r, c, n + 11));
        let b_real = Mat::from_fn(n, n, |r, c| {
            let v = f64::sample(r + 5, c + 3, n + 19);
            if r == c { v + 2.5 } else { v }
        });
        verify_qz_invariants(a_real.view(), b_real.view());

        let a_cplx = Mat::from_fn(n, n, |r, c| Complex::<f64>::sample(r, c, n + 23));
        let b_cplx = Mat::from_fn(n, n, |r, c| {
            let v = Complex::<f64>::sample(r + 3, c + 7, n + 29);
            if r == c {
                v + Complex::from_cartesian(2.5, 0.0)
            } else {
                v
            }
        });
        verify_qz_invariants(a_cplx.view(), b_cplx.view());
    }

    // 24x24 real pencil with an isolated 1e-17 multi-scale finite pole embedded alongside
    // O(1) coupled modes and one exact singular B row: the O(1) Frobenius fast-path bypass
    // must still invoke the exact row/col scan on the tiny T entry and preserve the 2e17 pole.
    let n = 24usize;
    let mut a = Mat::<f64>::zeros(n, n);
    let mut b = Mat::<f64>::zeros(n, n);

    for i in 0..(n - 2) {
        for j in 0..(n - 2) {
            a[(i, j)] = f64::sample(i, j, 7);
            b[(i, j)] = f64::sample(i + 2, j + 5, 13) + if i == j { 2.0 } else { 0.0 };
        }
    }

    // Isolated multi-scale finite pole: 2.0 / 1e-17 = 2e17.
    a[(n - 2, n - 2)] = 2.0;
    b[(n - 2, n - 2)] = 1.0e-17;

    // Exact infinite pole: 3.0 / 0.0.
    a[(n - 1, n - 1)] = 3.0;
    b[(n - 1, n - 1)] = 0.0;

    let qz = verify_qz_invariants(a.view(), b.view());
    let zero_betas = qz
        .eigenvalues()
        .iter()
        .filter(|&&(_, beta)| beta == 0.0)
        .count();
    assert_eq!(zero_betas, 1, "expected 1 exact infinite eigenvalue");

    let fin = qz.finite_eigenvalues(0.0);
    assert_eq!(fin.len(), n - 1);
    assert!(
        fin.iter()
            .any(|lam| (lam.re - 2.0e17).abs() / 2.0e17 < 1e-12 && lam.im.abs() < 1e5),
        "embedded 2e17 multi-scale pole was lost: {fin:?}"
    );
}

#[test]
fn qz_blocked_dgghd3_and_aed_large_pencils_real_and_complex() {
    for &n in &[64usize, 72] {
        let a_real = Mat::from_fn(n, n, |r, c| f64::sample(r, c, n + 17));
        let b_real = Mat::from_fn(n, n, |r, c| {
            let v = f64::sample(r + 5, c + 3, n + 23);
            if r == c { v + 2.5 } else { v }
        });
        verify_qz_invariants(a_real.view(), b_real.view());

        let a_cplx = Mat::from_fn(n, n, |r, c| Complex::<f64>::sample(r, c, n + 29));
        let b_cplx = Mat::from_fn(n, n, |r, c| {
            let v = Complex::<f64>::sample(r + 3, c + 7, n + 31);
            if r == c {
                v + Complex::from_cartesian(2.5, 0.0)
            } else {
                v
            }
        });
        verify_qz_invariants(a_cplx.view(), b_cplx.view());
    }

    // Verify B=I parity with Schur on a blocked (n = 68) real pencil.
    let n = 68usize;
    let a = Mat::from_fn(n, n, |r, c| {
        if r + 1 == c {
            2.2_f64
        } else if r == c + 1 {
            -1.7
        } else {
            f64::sample(r, c, n + 7) * 0.35
        }
    });
    let id = Mat::<f64>::identity(n);
    let qz = verify_qz_invariants(a.view(), id.view());

    let mut sbuf = MemBuffer::new(Schur::<f64>::compute_scratch_req(n, Executor::Seq));
    let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut sbuf)).unwrap();

    let mut qz_eigs = qz.finite_eigenvalues(1e-12);
    let mut rs_eigs = schur.eigenvalues();
    assert_eq!(qz_eigs.len(), n);
    assert_eq!(rs_eigs.len(), n);

    let cmp = |x: &Complex<f64>, y: &Complex<f64>| {
        if (x.re - y.re).abs() > 1e-8 {
            x.re.total_cmp(&y.re)
        } else {
            x.im.total_cmp(&y.im)
        }
    };
    qz_eigs.sort_by(cmp);
    rs_eigs.sort_by(cmp);

    for (e_qz, e_rs) in qz_eigs.iter().zip(rs_eigs.iter()) {
        let err = (*e_qz - *e_rs).abs();
        assert!(
            err < 1e-10,
            "blocked B=I QZ eigenvalue {e_qz:?} drifted from Schur {e_rs:?} (err={err})"
        );
    }
}
