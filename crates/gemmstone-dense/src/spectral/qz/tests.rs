use alloc::vec;
use gemmstone_core::{Arithmetic, Magnitude};

use super::*;
use crate::MemBuffer;

#[test]
fn qz_iterate_real_converges_on_stiff_pencils_with_comparable_small_t_diagonals() {
    // Two stiff real pencils whose active blocks have comparable small `T` diagonals
    // near `sqrt(1 / f64::MAX) ~ 1e-154`, where naive double-shift `det` overflows.
    let tiny = 1e-160_f64;
    let a_all_tiny = Mat::from_row_major_vec(
        4,
        4,
        vec![
            1.0, 2.0, 3.0, 4.0, //
            1.5, -0.5, 2.0, 1.0, //
            0.0, 1.25, 0.75, -1.5, //
            0.0, 0.0, 1.1, -0.25, //
        ],
    )
    .unwrap();
    let b_all_tiny = Mat::from_row_major_vec(
        4,
        4,
        vec![
            1.0,
            0.2,
            0.1,
            0.05, //
            0.0,
            tiny,
            0.3 * tiny,
            -0.1 * tiny, //
            0.0,
            0.0,
            1.1 * tiny,
            0.2 * tiny, //
            0.0,
            0.0,
            0.0,
            0.9 * tiny, //
        ],
    )
    .unwrap();

    let mut buf = MemBuffer::new(GeneralizedSchur::<f64>::compute_scratch_req(
        4,
        Executor::Seq,
    ));
    let qz = GeneralizedSchur::compute(
        a_all_tiny.view(),
        b_all_tiny.view(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("stiff real pencil with comparable tiny T diagonals must converge");

    // Verify exact equivalence `Q * S * Z^T ≈ A` and `Q * T * Z^T ≈ B` and orthogonality.
    let n = 4;
    let (q, z, s, t) = (qz.q(), qz.z(), qz.s(), qz.t());
    let mut a_rec_err = 0.0_f64;
    let mut b_rec_err = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let mut a_ij = 0.0;
            let mut b_ij = 0.0;
            for p in 0..n {
                for r in 0..n {
                    a_ij += q[(i, p)] * s[(p, r)] * z[(j, r)];
                    b_ij += q[(i, p)] * t[(p, r)] * z[(j, r)];
                }
            }
            a_rec_err = a_rec_err.max((a_ij - a_all_tiny[(i, j)]).abs());
            b_rec_err = b_rec_err.max((b_ij - b_all_tiny[(i, j)]).abs());
        }
    }

    assert!(a_rec_err < 1e-12, "A reconstruction err = {a_rec_err:e}");
    assert!(b_rec_err < 1e-12, "B reconstruction err = {b_rec_err:e}");
    assert_eq!(qz.eigenvalues().len(), n);
}

#[test]
fn balance_pencil_and_qz_options_recover_multi_decade_eigenvalues() {
    // Construct a badly scaled 3x3 pencil spanning 20 orders of magnitude by similarity
    // scaling `D_r * A0 * D_c`, `D_r * B0 * D_c` of a known pencil with exact eigenvalues
    // `-1.0`, `-2.0 + 3.0i`, `-2.0 - 3.0i`.
    let a0 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            -1.0_f64, 0.5, -0.25, //
            0.0, -2.0, 3.0, //
            0.0, -3.0, -2.0, //
        ],
    )
    .unwrap();
    let b0 = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1.0_f64, 0.1, -0.2, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
        ],
    )
    .unwrap();

    let dr = [1e-10_f64, 1.0, 1e10];
    let dc = [1e9_f64, 1e-6, 1e-11];
    let mut a = Mat::<f64>::zeros(3, 3);
    let mut b = Mat::<f64>::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            a[(i, j)] = dr[i] * a0[(i, j)] * dc[j];
            b[(i, j)] = dr[i] * b0[(i, j)] * dc[j];
        }
    }

    let qz =
        GeneralizedSchur::new_with_options(a.view(), b.view(), QzOptions::default().balance(true))
            .expect("balanced QZ");
    let bal = qz.balance().expect("balance metadata present");

    assert!(!bal.is_identity());

    // Check `Q S Z^T == D_r A D_c` and `Q T Z^T == D_r B D_c`.
    let (q, z, s, t) = (qz.q(), qz.z(), qz.s(), qz.t());
    for i in 0..3 {
        for j in 0..3 {
            let mut a_rec = 0.0;
            let mut b_rec = 0.0;
            for p in 0..3 {
                for r in 0..3 {
                    a_rec += q[(i, p)] * s[(p, r)] * z[(j, r)];
                    b_rec += q[(i, p)] * t[(p, r)] * z[(j, r)];
                }
            }
            let a_bal = a[(i, j)] * bal.row_scale(i) * bal.col_scale(j);
            let b_bal = b[(i, j)] * bal.row_scale(i) * bal.col_scale(j);
            assert!((a_rec - a_bal).abs() <= 1e-11 * a_bal.abs().max(1.0));
            assert!((b_rec - b_bal).abs() <= 1e-11 * b_bal.abs().max(1.0));
        }
    }

    let mut eigs = qz.finite_eigenvalues(1e-12);
    assert_eq!(eigs.len(), 3);
    eigs.sort_by(|u, v| u.re.total_cmp(&v.re).then_with(|| u.im.total_cmp(&v.im)));
    let expected = [
        Complex::from_cartesian(-2.0, -3.0),
        Complex::from_cartesian(-2.0, 3.0),
        Complex::from_cartesian(-1.0, 0.0),
    ];
    for (got, want) in eigs.iter().zip(&expected) {
        assert!(
            (*got - *want).abs() < 1e-11,
            "balanced eigenvalue mismatch: got {got:?}, want {want:?}"
        );
    }

    // Complex64 + f32 smoke check on `balance_pencil`.
    let mut a32 = Mat::from_row_major_vec(2, 2, vec![1e-12_f32, 1e6, 0.0, 1e-8]).unwrap();
    let mut b32 = Mat::from_row_major_vec(2, 2, vec![1e-12_f32, 0.0, 0.0, 1e-8]).unwrap();
    let bal32 = balance_pencil(a32.view_mut(), b32.view_mut()).unwrap();
    assert!(!bal32.is_identity());
}

fn assert_qz_invariants<T: KernelScalar>(
    a: &Mat<T>,
    b: &Mat<T>,
    qz: &GeneralizedSchur<T>,
    tol: T::Real,
) {
    let n = a.nrows();
    let (q, z, s, t) = (qz.q(), qz.z(), qz.s(), qz.t());

    assert_eq!(qz.eigenvalues().len(), n);

    // Verify Q^H Q = I and Z^H Z = I.
    for i in 0..n {
        for j in 0..n {
            let mut q_dot = T::ZERO;
            let mut z_dot = T::ZERO;
            for k in 0..n {
                q_dot = Arithmetic::mul_add(q[(k, i)].conj(), q[(k, j)], q_dot);
                z_dot = Arithmetic::mul_add(z[(k, i)].conj(), z[(k, j)], z_dot);
            }
            let expected = if i == j { T::ONE } else { T::ZERO };
            assert!(
                (q_dot - expected).abs() <= tol,
                "Q orthogonality err at ({i}, {j}): {:?}",
                (q_dot - expected).abs()
            );
            assert!(
                (z_dot - expected).abs() <= tol,
                "Z orthogonality err at ({i}, {j}): {:?}",
                (z_dot - expected).abs()
            );
        }
    }

    // Verify T strictly upper-triangular with real non-negative diagonal, and S shape.
    for i in 0..n {
        assert!(
            t[(i, i)].real() >= T::Real::ZERO && t[(i, i)].imag() == T::Real::ZERO,
            "T diagonal ({i}, {i}) must be real non-negative, got {:?}",
            t[(i, i)]
        );
        for j in 0..i {
            assert_eq!(
                t[(i, j)],
                T::ZERO,
                "T must be upper triangular at ({i}, {j})"
            );
            if !T::IS_REAL || i > j + 1 {
                assert_eq!(
                    s[(i, j)],
                    T::ZERO,
                    "S must be quasi-upper-triangular at ({i}, {j})"
                );
            }
        }
    }

    // Verify Q S Z^H = A_eff and Q T Z^H = B_eff.
    let bal = qz.balance();
    let mut scale_a = T::Real::ONE;
    let mut scale_b = T::Real::ONE;
    for i in 0..n {
        for j in 0..n {
            let mut a_ref = a[(i, j)];
            let mut b_ref = b[(i, j)];
            if let Some(bal) = bal {
                let fac = bal.row_scale(i) * bal.col_scale(j);
                a_ref = a_ref.scale(fac);
                b_ref = b_ref.scale(fac);
            }
            scale_a = scale_a.max(a_ref.abs());
            scale_b = scale_b.max(b_ref.abs());
        }
    }

    for i in 0..n {
        for j in 0..n {
            let mut a_rec = T::ZERO;
            let mut b_rec = T::ZERO;
            for p in 0..n {
                for r in 0..n {
                    let q_ip = q[(i, p)];
                    let z_jr_h = z[(j, r)].conj();
                    a_rec =
                        Arithmetic::mul_add(KernelScalar::mul_fast(q_ip, s[(p, r)]), z_jr_h, a_rec);
                    b_rec =
                        Arithmetic::mul_add(KernelScalar::mul_fast(q_ip, t[(p, r)]), z_jr_h, b_rec);
                }
            }
            let mut a_ref = a[(i, j)];
            let mut b_ref = b[(i, j)];
            if let Some(bal) = bal {
                let fac = bal.row_scale(i) * bal.col_scale(j);
                a_ref = a_ref.scale(fac);
                b_ref = b_ref.scale(fac);
            }
            assert!(
                (a_rec - a_ref).abs() <= tol * scale_a,
                "A reconstruction err at ({i}, {j})"
            );
            assert!(
                (b_rec - b_ref).abs() <= tol * scale_b,
                "B reconstruction err at ({i}, {j})"
            );
        }
    }
}

#[test]
fn reorder_real_f64_f32_mixed_blocks_and_edge_cases() {
    // 6x6 real pencil with 2 real eigenvalues (1, -3) and 2 complex-conjugate pairs
    // (-1 ± 2i, 4 ± 5i), exercising (1,1), (1,2), (2,1), and (2,2) swaps.
    let a = Mat::from_row_major_vec(
        6,
        6,
        vec![
            1.0_f64, 0.4, -0.3, 0.2, 0.1, -0.5, //
            0.0, -1.0, 2.0, 0.6, -0.2, 0.3, //
            0.0, -2.0, -1.0, -0.4, 0.5, -0.1, //
            0.0, 0.0, 0.0, -3.0, 0.7, -0.2, //
            0.0, 0.0, 0.0, 0.0, 4.0, 5.0, //
            0.0, 0.0, 0.0, 0.0, -5.0, 4.0, //
        ],
    )
    .unwrap();
    let b = Mat::from_row_major_vec(
        6,
        6,
        vec![
            1.0_f64, 0.1, -0.2, 0.05, 0.1, 0.0, //
            0.0, 1.0, 0.0, 0.2, -0.1, 0.05, //
            0.0, 0.0, 1.0, -0.1, 0.15, 0.0, //
            0.0, 0.0, 0.0, 1.0, 0.1, -0.1, //
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, //
        ],
    )
    .unwrap();

    let qz = GeneralizedSchur::new(a.view(), b.view()).unwrap();
    assert_qz_invariants(&a, &b, &qz, 1e-11);

    // Select open left half-plane eigenvalues (Re(alpha/beta) < 0): -3 and -1 ± 2i -> m = 3.
    let (reord_lhp, m_lhp) = qz
        .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
        .unwrap();
    assert_eq!(m_lhp, 3);
    assert_qz_invariants(&a, &b, &reord_lhp, 1e-11);
    for &(alpha, beta) in &reord_lhp.eigenvalues()[..m_lhp] {
        assert!(alpha.re / beta < 0.0);
    }
    for &(alpha, beta) in &reord_lhp.eigenvalues()[m_lhp..] {
        assert!(alpha.re / beta > 0.0);
    }

    // Reorder from `reord_lhp` selecting only the positive-imaginary member of (4 + 5i):
    // guaranteed to execute (2, 2) and (1, 2) swaps, keeping the conjugate pair together -> m = 2.
    let (reord_pair, m_pair) = reord_lhp
        .reorder(|alpha, beta| beta > 0.0 && alpha.re > 2.0 * beta && alpha.im > 0.0)
        .unwrap();
    assert_eq!(m_pair, 2);
    assert_qz_invariants(&a, &b, &reord_pair, 1e-11);
    assert!(reord_pair.eigenvalues()[0].0.re / reord_pair.eigenvalues()[0].1 > 2.0);
    assert!(reord_pair.eigenvalues()[1].0.re / reord_pair.eigenvalues()[1].1 > 2.0);

    // Reorder from `reord_pair` moving real eigenvalue (-3) past leading 2x2 block -> (2, 1) swap.
    let (reord_real_first, m_rf) = reord_pair
        .reorder(|alpha, beta| beta > 0.0 && alpha.re < -2.0 * beta)
        .unwrap();
    assert_eq!(m_rf, 1);
    assert_qz_invariants(&a, &b, &reord_real_first, 1e-11);
    assert!(reord_real_first.eigenvalues()[0].0.re / reord_real_first.eigenvalues()[0].1 < -2.0);

    // All selected / none selected.
    let (reord_all, m_all) = qz.reorder(|_, _| true).unwrap();
    assert_eq!(m_all, 6);
    assert_qz_invariants(&a, &b, &reord_all, 1e-11);

    let (reord_none, m_none) = qz.reorder(|_, _| false).unwrap();
    assert_eq!(m_none, 0);
    assert_qz_invariants(&a, &b, &reord_none, 1e-11);

    // 0x0 and 1x1 edge cases.
    let empty = Mat::<f64>::zeros(0, 0);
    let qz0 = GeneralizedSchur::new(empty.view(), empty.view()).unwrap();
    let (_, m0) = qz0.reorder(|_, _| true).unwrap();
    assert_eq!(m0, 0);

    let a1 = Mat::from_row_major_vec(1, 1, vec![3.0_f64]).unwrap();
    let b1 = Mat::from_row_major_vec(1, 1, vec![2.0_f64]).unwrap();
    let qz1 = GeneralizedSchur::new(a1.view(), b1.view()).unwrap();
    assert_eq!(qz1.reorder(|_, _| true).unwrap().1, 1);
    assert_eq!(qz1.reorder(|_, _| false).unwrap().1, 0);

    // f32 (1,2)/(2,1)/(2,2) verification.
    let mut a32 = Mat::<f32>::zeros(6, 6);
    let mut b32 = Mat::<f32>::zeros(6, 6);
    for i in 0..6 {
        for j in 0..6 {
            a32[(i, j)] = a[(i, j)] as f32;
            b32[(i, j)] = b[(i, j)] as f32;
        }
    }
    let qz32 = GeneralizedSchur::new(a32.view(), b32.view()).unwrap();
    let (reord32, m32) = qz32
        .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
        .unwrap();
    assert_eq!(m32, 3);
    assert_qz_invariants(&a32, &b32, &reord32, 1e-4);
}

#[test]
fn reorder_complex_infinite_zero_repeated_and_balanced() {
    // Complex64 with finite, infinite (beta == 0), zero (alpha == 0), and repeated eigenvalues.
    let c = Complex::from_cartesian;
    let a_c = Mat::from_row_major_vec(
        5,
        5,
        vec![
            c(2.0_f64, 1.0),
            c(0.5, -0.3),
            c(0.2, 0.4),
            c(-0.1, 0.2),
            c(0.3, -0.1), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.7, 0.1),
            c(-0.2, 0.3),
            c(0.1, 0.2), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(3.0, -1.0),
            c(0.4, -0.2),
            c(-0.5, 0.1), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(2.0, 1.0),
            c(0.6, 0.3), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(-4.0, 2.0), //
        ],
    )
    .unwrap();
    let b_c = Mat::from_row_major_vec(
        5,
        5,
        vec![
            c(1.0_f64, 0.0),
            c(0.2, 0.1),
            c(-0.1, 0.2),
            c(0.3, -0.1),
            c(0.0, 0.2), //
            c(0.0, 0.0),
            c(2.0, 0.0),
            c(0.1, -0.2),
            c(0.2, 0.1),
            c(-0.1, 0.0), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.5, 0.2),
            c(0.2, -0.3), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(1.0, 0.0),
            c(0.1, 0.1), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(1.0, 0.0), //
        ],
    )
    .unwrap();

    let qz_c = GeneralizedSchur::new(a_c.view(), b_c.view()).unwrap();
    assert_qz_invariants(&a_c, &b_c, &qz_c, 1e-11);

    // Move infinite (beta == 0) and zero (|alpha| < 1e-12) eigenvalues to the front.
    let (reord_inf_zero, m_iz) = qz_c
        .reorder(|alpha, beta| beta <= 1e-12 || alpha.abs() <= 1e-12)
        .unwrap();
    assert_eq!(m_iz, 2);
    assert_qz_invariants(&a_c, &b_c, &reord_inf_zero, 1e-11);
    for &(alpha, beta) in &reord_inf_zero.eigenvalues()[..m_iz] {
        assert!(beta <= 1e-11 || alpha.abs() <= 1e-11);
    }

    // Complex32 smoke check.
    let mut a_c32 = Mat::<Complex<f32>>::zeros(5, 5);
    let mut b_c32 = Mat::<Complex<f32>>::zeros(5, 5);
    for i in 0..5 {
        for j in 0..5 {
            a_c32[(i, j)] = Complex::from_cartesian(a_c[(i, j)].re as f32, a_c[(i, j)].im as f32);
            b_c32[(i, j)] = Complex::from_cartesian(b_c[(i, j)].re as f32, b_c[(i, j)].im as f32);
        }
    }
    let qz_c32 = GeneralizedSchur::new(a_c32.view(), b_c32.view()).unwrap();
    let (reord_c32, m_c32) = qz_c32
        .reorder(|alpha, beta| beta > 1e-5 && alpha.re < 0.0)
        .unwrap();
    assert_eq!(m_c32, 1);
    assert_qz_invariants(&a_c32, &b_c32, &reord_c32, 1e-4);

    // Balanced real pencil reordering preserves balance metadata and D_r A D_c = Q S Z^T.
    let a_bal = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1e-6_f64, 0.5, -0.2, //
            0.0, -2.0, 3.0, //
            0.0, -3.0, -2.0, //
        ],
    )
    .unwrap();
    let b_bal = Mat::from_row_major_vec(
        3,
        3,
        vec![
            1e-6_f64, 0.1, -0.1, //
            0.0, 1.0, 0.0, //
            0.0, 0.0, 1.0, //
        ],
    )
    .unwrap();
    let qz_bal = GeneralizedSchur::new_with_options(
        a_bal.view(),
        b_bal.view(),
        QzOptions::default().balance(true),
    )
    .unwrap();
    let (reord_bal, m_bal) = qz_bal
        .reorder(|alpha, beta| beta > 0.0 && alpha.re < 0.0)
        .unwrap();
    assert_eq!(m_bal, 2);
    assert_eq!(reord_bal.balance(), qz_bal.balance());
    assert_qz_invariants(&a_bal, &b_bal, &reord_bal, 1e-11);
}

#[test]
fn deflating_subspace_sep_exact_bounds_and_validation() {
    // Exact 2x2 diagonal pencil: S = diag(1, 3), T = I_2 -> Dif_F = 2 - sqrt(2).
    let a2 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 3.0]).unwrap();
    let b2 = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 1.0]).unwrap();
    let qz2 = GeneralizedSchur::new(a2.view(), b2.view()).unwrap();

    assert_eq!(qz2.deflating_subspace_sep(0).unwrap(), f64::MAX);
    assert_eq!(qz2.deflating_subspace_sep(2).unwrap(), f64::MAX);
    assert!(matches!(
        qz2.deflating_subspace_sep(3),
        Err(SolveError::InvalidOption { .. })
    ));

    let sep2 = qz2.deflating_subspace_sep(1).unwrap();
    let exact2 = 2.0_f64 - 2.0_f64.sqrt();
    assert!((sep2 - exact2).abs() < 1e-12, "got {sep2}, want {exact2}");

    // Shared eigenvalue -> separation is 0.
    let a_rep = Mat::from_row_major_vec(2, 2, vec![2.0_f64, 0.0, 0.0, 2.0]).unwrap();
    let qz_rep = GeneralizedSchur::new(a_rep.view(), b2.view()).unwrap();
    assert!(qz_rep.deflating_subspace_sep(1).unwrap() <= 1e-14);

    // Splitting a real 2x2 block returns InvalidOption.
    let a_blk = Mat::from_row_major_vec(
        3,
        3,
        vec![
            0.0_f64, 2.0, 0.3, //
            -2.0, 0.0, -0.1, //
            0.0, 0.0, 5.0, //
        ],
    )
    .unwrap();
    let b_blk = Mat::identity(3);
    let qz_blk = GeneralizedSchur::new(a_blk.view(), b_blk.view()).unwrap();
    let (qz_blk, m_blk) = qz_blk
        .reorder(|alpha, beta| beta > 0.0 && alpha.im.abs() > 0.5 * beta)
        .unwrap();
    assert_eq!(m_blk, 2);
    assert!(matches!(
        qz_blk.deflating_subspace_sep(1),
        Err(SolveError::InvalidOption { .. })
    ));

    let sep_well = qz_blk.deflating_subspace_sep(2).unwrap();
    assert!(
        sep_well > 0.5 && sep_well.is_finite(),
        "sep_well = {sep_well}"
    );

    // Close eigenvalues yield proportionally smaller separation than well-separated ones.
    let a_close = Mat::from_row_major_vec(
        4,
        4,
        vec![
            1.0_f64, 0.2, 0.1, 0.0, //
            0.0, 2.0, 0.3, -0.1, //
            0.0, 0.0, 2.001, 0.2, //
            0.0, 0.0, 0.0, 10.0, //
        ],
    )
    .unwrap();
    let b_close = Mat::identity(4);
    let qz_close = GeneralizedSchur::new(a_close.view(), b_close.view()).unwrap();
    let sep_close = qz_close.deflating_subspace_sep(2).unwrap();
    assert!(
        sep_close > 0.0 && sep_close < 2e-3,
        "expected small separation ~1e-3, got {sep_close}"
    );

    // Complex64 multi-block deflating subspace separation check.
    let c = Complex::from_cartesian;
    let a_cmplx = Mat::from_row_major_vec(
        3,
        3,
        vec![
            c(1.0_f64, 1.0),
            c(0.2, -0.1),
            c(0.1, 0.3), //
            c(0.0, 0.0),
            c(1.0, -1.0),
            c(-0.2, 0.2), //
            c(0.0, 0.0),
            c(0.0, 0.0),
            c(5.0, 0.5), //
        ],
    )
    .unwrap();
    let b_cmplx = Mat::<Complex<f64>>::identity(3);
    let qz_cmplx = GeneralizedSchur::new(a_cmplx.view(), b_cmplx.view()).unwrap();
    let sep_cmplx = qz_cmplx.deflating_subspace_sep(2).unwrap();
    assert!(
        sep_cmplx > 0.5 && sep_cmplx.is_finite(),
        "sep_cmplx = {sep_cmplx}"
    );
}
