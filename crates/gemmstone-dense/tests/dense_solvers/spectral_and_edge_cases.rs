use gemmstone_core::{Arithmetic as _, Magnitude as _};
use gemmstone_dense::{
    Cholesky, Complex, ConjTrans, Diag, Executor, HermitianEigen, Lu, Mat, MemBuffer, MemStack,
    OpSide, Qr, Schur, Side, SolveError, VectorView, VectorViewMut, componentwise_backward_error,
    trsm, trsm_scratch_req,
};

#[test]
fn sym_eigen_f64_f32_sides_repeated_and_extreme_scales() {
    let mut seed = 0x51A1_E16E_0001_u64;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };

    for n in [0usize, 1, 2, 3, 7, 16, 40] {
        let mut a = Mat::<f64>::zeros(n, n);

        for i in 0..n {
            for j in 0..=i {
                let v = next_f64();
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }

        let mut lower_only = a.clone();
        let mut upper_only = a.clone();

        for i in 0..n {
            for j in (i + 1)..n {
                lower_only[(i, j)] = f64::NAN;
                upper_only[(j, i)] = f64::NAN;
            }
        }

        let mut buf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(n, Executor::Seq));

        for (src, side) in [
            (lower_only.view(), Side::Lower),
            (upper_only.view(), Side::Upper),
        ] {
            let eig =
                HermitianEigen::compute(src, side, Executor::Seq, MemStack::new(&mut buf)).unwrap();
            let vals = eig.eigenvalues();
            let q = eig.eigenvectors();

            assert_eq!(vals.len(), n);

            for w in vals.windows(2) {
                assert!(w[0] <= w[1] + 1e-12, "unsorted eigenvalues: {w:?}");
            }

            let mut max_orth = 0.0_f64;
            let mut max_rec = 0.0_f64;
            let mut a_norm = 0.0_f64;

            for i in 0..n {
                for j in 0..n {
                    a_norm = a_norm.max(a[(i, j)].abs());
                    let mut qtq = 0.0;
                    let mut rec = 0.0;

                    for k in 0..n {
                        qtq += q[(k, i)] * q[(k, j)];
                        rec += q[(i, k)] * vals[k] * q[(j, k)];
                    }

                    let id = if i == j { 1.0 } else { 0.0 };
                    max_orth = max_orth.max((qtq - id).abs());
                    max_rec = max_rec.max((rec - a[(i, j)]).abs());
                }
            }

            assert!(max_orth < 1e-12, "n={n} side={side:?} orth={max_orth}");
            assert!(
                max_rec <= 1e-11 * a_norm.max(1.0),
                "n={n} side={side:?} rec={max_rec}"
            );
        }
    }

    for scale in [f64::MIN_POSITIVE * 0.25, 1e-200, 1e200] {
        let a = Mat::from_row_major_vec(
            3,
            3,
            vec![
                2.0 * scale,
                -scale,
                0.0,
                -scale,
                2.0 * scale,
                -scale,
                0.0,
                -scale,
                2.0 * scale,
            ],
        )
        .unwrap();
        let mut buf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(3, Executor::Seq));

        let eig = HermitianEigen::compute(
            a.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        let expected = [
            (2.0 - std::f64::consts::SQRT_2) * scale,
            2.0 * scale,
            (2.0 + std::f64::consts::SQRT_2) * scale,
        ];

        for (got, exp) in eig.eigenvalues().iter().zip(expected) {
            assert!((got - exp).abs() <= 1e-11 * scale.abs());
        }
    }

    let a32 = Mat::from_row_major_vec(
        3,
        3,
        vec![4.0_f32, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0],
    )
    .unwrap();
    let mut buf32 = MemBuffer::new(HermitianEigen::<f32>::compute_scratch_req(3, Executor::Seq));

    let eig32 = HermitianEigen::compute(
        a32.view(),
        Side::Upper,
        Executor::Seq,
        MemStack::new(&mut buf32),
    )
    .unwrap();
    let q32 = eig32.eigenvectors();

    for i in 0..3 {
        for j in 0..3 {
            let mut rec = 0.0_f32;

            for k in 0..3 {
                rec += q32[(i, k)] * eig32.eigenvalues()[k] * q32[(j, k)];
            }

            assert!((rec - a32[(i, j)]).abs() < 1e-5);
        }
    }
}

#[test]
fn real_schur_handles_cyclic_skew_companion_random_and_extreme_scales() {
    let verify_schur = |a: &Mat<f64>, label: &str| -> Vec<Complex<f64>> {
        let n = a.nrows();
        let mut buf = MemBuffer::new(Schur::<f64>::compute_scratch_req(n, Executor::Seq));
        let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut buf))
            .unwrap_or_else(|e| panic!("{label}: Schur failed: {e:?}"));
        let q = schur.q();
        let t = schur.t();

        for i in 0..n {
            for j in 0..n {
                if i > j + 1 {
                    assert_eq!(
                        t[(i, j)],
                        0.0,
                        "{label}: non-zero below subdiagonal at ({i},{j})"
                    );
                }
            }
        }

        for i in 1..n.saturating_sub(1) {
            assert!(
                !(t[(i, i - 1)] != 0.0 && t[(i + 1, i)] != 0.0),
                "{label}: adjacent nonzero subdiagonals at {i}"
            );
        }

        let mut a_norm = 0.0_f64;
        let mut max_orth = 0.0_f64;
        let mut max_rec = 0.0_f64;
        let mut qt = Mat::<f64>::zeros(n, n);

        for i in 0..n {
            for j in 0..n {
                a_norm = a_norm.max(a[(i, j)].abs());
                let mut sum_qt = 0.0;
                let mut sum_orth = 0.0;

                for k in 0..n {
                    sum_qt += q[(i, k)] * t[(k, j)];
                    sum_orth += q[(k, i)] * q[(k, j)];
                }

                qt[(i, j)] = sum_qt;
                max_orth = max_orth.max((sum_orth - if i == j { 1.0 } else { 0.0 }).abs());
            }
        }

        for i in 0..n {
            for j in 0..n {
                let mut rec = 0.0;

                for k in 0..n {
                    rec += qt[(i, k)] * q[(j, k)];
                }

                max_rec = max_rec.max((rec - a[(i, j)]).abs());
            }
        }

        assert!(max_orth < 1e-11, "{label}: orth={max_orth}");
        assert!(
            max_rec <= 1e-10 * a_norm.max(1.0),
            "{label}: rec={max_rec} (norm={a_norm})"
        );

        schur.eigenvalues()
    };

    // 1. 5x5 cyclic permutation matrix (exceptional shifts; 5th roots of unity).
    let mut cyc = Mat::<f64>::zeros(5, 5);

    for i in 0..5 {
        cyc[((i + 1) % 5, i)] = 1.0;
    }

    let eigs_cyc = verify_schur(&cyc, "cyclic_5x5");
    assert_eq!(eigs_cyc.len(), 5);

    for z in &eigs_cyc {
        let z2 = *z * *z;
        let z5 = z2 * z2 * *z;
        assert!((z5 - Complex::from_cartesian(1.0, 0.0)).abs() < 1e-11);
    }

    // 2. Skew-symmetric 4x4 (purely imaginary complex conjugate pairs).
    let skew = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0, 2.0, -1.0, 0.5, -2.0, 0.0, 3.0, -0.25, 1.0, -3.0, 0.0, 1.5, -0.5, 0.25, -1.5, 0.0,
        ],
    )
    .unwrap();
    let eigs_skew = verify_schur(&skew, "skew_4x4");

    for z in &eigs_skew {
        assert!(
            z.real().abs() < 1e-12,
            "skew eig has nonzero real part: {z:?}"
        );
    }

    // 3. Companion matrix with exact known roots: 1, 2, -1±2i.
    let comp = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0, 0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 11.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0,
        ],
    )
    .unwrap();
    let mut eigs_comp = verify_schur(&comp, "companion_4x4");
    eigs_comp.sort_by(|a, b| {
        a.real()
            .total_cmp(&b.real())
            .then(a.imag().total_cmp(&b.imag()))
    });
    let expected = [
        Complex::from_cartesian(-1.0, -2.0),
        Complex::from_cartesian(-1.0, 2.0),
        Complex::from_cartesian(1.0, 0.0),
        Complex::from_cartesian(2.0, 0.0),
    ];

    for (got, exp) in eigs_comp.iter().zip(expected) {
        assert!((*got - exp).abs() < 1e-11, "got {got:?} vs {exp:?}");
    }

    // 4. Defective Jordan block (repeated eigenvalue 3).
    let jordan = Mat::from_row_major_vec(
        4,
        4,
        vec![
            3.0, 1.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 3.0,
        ],
    )
    .unwrap();
    let eigs_j = verify_schur(&jordan, "jordan_4x4");

    for z in &eigs_j {
        assert!((*z - Complex::from_cartesian(3.0, 0.0)).abs() < 1e-12);
    }

    // 5. Random general unsymmetric matrices up to n=32 and extreme scales 1e-180 / 1e180.
    let mut seed = 0x5C40_0007_u64;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };

    for n in [0usize, 1, 2, 3, 8, 20, 32] {
        let mut a = Mat::<f64>::zeros(n, n);

        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = next_f64();
            }
        }

        verify_schur(&a, &format!("random_{n}"));
    }

    for scale in [1e-180_f64, 1e180_f64] {
        let mut scaled = comp.clone();

        for i in 0..4 {
            for j in 0..4 {
                scaled[(i, j)] *= scale;
            }
        }

        verify_schur(&scaled, &format!("scaled_{scale:e}"));
    }

    // 6. f32 Schur decomposition.
    let comp32 = Mat::from_row_major_vec(
        4,
        4,
        vec![
            0.0_f32, 0.0, 0.0, -10.0, 1.0, 0.0, 0.0, 11.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 1.0,
        ],
    )
    .unwrap();
    let mut buf32 = MemBuffer::new(Schur::<f32>::compute_scratch_req(4, Executor::Seq));

    let schur32 = Schur::compute(comp32.view(), Executor::Seq, MemStack::new(&mut buf32)).unwrap();
    let mut e32 = schur32.eigenvalues();
    e32.sort_by(|a, b| {
        a.real()
            .total_cmp(&b.real())
            .then(a.imag().total_cmp(&b.imag()))
    });

    assert!((e32[0].real() + 1.0).abs() < 1e-4 && (e32[0].imag() + 2.0).abs() < 1e-4);
    assert!((e32[3].real() - 2.0).abs() < 1e-4);
}

#[test]
fn blocked_complex_hpd_ill_conditioned_cholesky_and_non_hermitian_rejection() {
    let n = 80;
    // Build complex HPD A = B^H * B + diag(d) with condition number ~ 1e10.
    let mut seed = 0xC010_5EED_u64;
    let mut next_f64 = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut b = Mat::<Complex<f64>>::zeros(n, n);

    for i in 0..n {
        let scale = if i < 16 { 1.0 } else { 1e-5 };

        for j in 0..n {
            b[(i, j)] = Complex::from_cartesian(next_f64() * scale, next_f64() * scale);
        }
    }

    let mut a = Mat::<Complex<f64>>::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let mut sum = Complex::ZERO;

            for k in 0..n {
                sum = gemmstone_core::Arithmetic::mul_add(b[(k, i)].conj(), b[(k, j)], sum);
            }

            if i == j {
                a[(i, i)] = Complex::from_cartesian(sum.real() + 1e-10, 0.0);
            } else {
                a[(i, j)] = sum;
                a[(j, i)] = sum.conj();
            }
        }
    }

    let req = Cholesky::<Complex<f64>>::factor_scratch_req(n, Executor::Seq).or(
        Cholesky::<Complex<f64>>::solve_scratch_req_for(n, 2, Executor::Seq),
    );
    let mut buf = MemBuffer::new(req);

    for side in [Side::Lower, Side::Upper] {
        let chol =
            Cholesky::factor(a.view(), side, Executor::Seq, MemStack::new(&mut buf)).unwrap();
        let x_true: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::from_cartesian(((i % 7) as f64) - 3.0, ((i % 5) as f64) * 0.5))
            .collect();
        let mut rhs = vec![Complex::ZERO; n];

        for i in 0..n {
            for j in 0..n {
                rhs[i] = gemmstone_core::Arithmetic::mul_add(a[(i, j)], x_true[j], rhs[i]);
            }
        }

        let orig_rhs = rhs.clone();
        chol.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        let berr = componentwise_backward_error(
            a.view(),
            VectorView::from_slice(&orig_rhs),
            VectorView::from_slice(&rhs),
        )
        .unwrap();
        assert!(berr < 1e-12, "side {side:?} backward error {berr:e}");
    }

    // Non-Hermitian diagonal must still be rejected upfront.
    let mut bad = a;
    bad[(n - 1, n - 1)] = Complex::from_cartesian(bad[(n - 1, n - 1)].real(), 0.25);

    assert_eq!(
        Cholesky::factor(
            bad.view(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );
}

#[test]
fn odd_k_trsm_scratch_and_blocked_overflow_detection() {
    for &n in &[65usize, 129] {
        let mut u = Mat::<Complex<f64>>::zeros(n, n);

        for i in 0..n {
            u[(i, i)] = Complex::from_cartesian(2.5, -0.3);

            for j in (i + 1)..n {
                u[(i, j)] = Complex::from_cartesian(
                    0.01 / ((j - i + 1) as f64),
                    -0.005 / ((j - i + 1) as f64),
                );
            }
        }

        let nrhs = 3;
        let x_true = Mat::from_fn(n, nrhs, |r, c| {
            Complex::from_cartesian((r as f64) * 0.1 + (c as f64), -((r % 4) as f64) * 0.2)
        });
        let mut b = Mat::<Complex<f64>>::zeros(n, nrhs);

        for i in 0..n {
            for j in 0..nrhs {
                let mut sum = Complex::ZERO;

                for k in i..n {
                    sum = gemmstone_core::Arithmetic::mul_add(u[(i, k)], x_true[(k, j)], sum);
                }

                b[(i, j)] = sum;
            }
        }

        // Backward Left Upper NoTrans exercises the (half, rest, nrhs) odd-k split.
        let req = trsm_scratch_req::<Complex<f64>>(OpSide::Left, n, nrhs, Executor::Seq);
        let mut buf = MemBuffer::new(req);

        trsm(
            OpSide::Left,
            Side::Upper,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            u.view(),
            b.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        let mut max_err = 0.0_f64;

        for i in 0..n {
            for j in 0..nrhs {
                max_err = max_err.max((b[(i, j)] - x_true[(i, j)]).abs());
            }
        }

        assert!(max_err < 1e-11, "odd-k={n} backward trsm err={max_err:e}");
    }

    // Blocked Diag::Unit TRSM overflow must report OutOfRange instead of Ok with Inf/NaN.
    let n = 66;
    let mut l = Mat::<f64>::identity(n);
    l[(40, 0)] = 1e200;
    let mut b = Mat::<f64>::zeros(n, 2);
    b[(0, 0)] = 1e200;
    let req = trsm_scratch_req::<f64>(OpSide::Left, n, 2, Executor::Seq);
    let mut buf = MemBuffer::new(req);

    assert_eq!(
        trsm(
            OpSide::Left,
            Side::Lower,
            Diag::Unit,
            ConjTrans::NoTrans,
            l.view(),
            b.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap_err(),
        SolveError::OutOfRange
    );
}

#[test]
fn householder_qr_near_max_avoids_reflector_overflow() {
    let big = f64::MAX * 0.75;
    let a = Mat::from_row_major_vec(2, 2, vec![big, 0.0, big * 0.1, big * 0.5]).unwrap();
    let mut buf = MemBuffer::new(Qr::<f64>::factor_scratch_req(2, 2, Executor::Seq));

    let qr = Qr::factor(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();
    let r00 = qr.factors()[(0, 0)].abs();
    let expected = (1.0_f64).hypot(0.1) * big;

    assert!((r00 - expected).abs() / expected < 1e-14);
}

#[test]
fn sym_eigen_graded_tridiagonal_preserves_small_eigenvalue() {
    // Graded matrix with 20 orders of magnitude between eigenvalues:
    // global `tst1` deflation prematurely drops e[0]=1e-6; local geometric-mean deflation preserves it.
    let a = Mat::from_row_major_vec(
        3,
        3,
        vec![1e10_f64, 1e-6, 0.0, 1e-6, 1e-10, 1e-12, 0.0, 1e-12, 2e-10],
    )
    .unwrap();
    let mut buf = MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req(3, Executor::Seq));

    let eig = HermitianEigen::compute(
        a.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let vals = eig.eigenvalues();

    assert!((vals[2] - 1e10).abs() / 1e10 < 1e-14);
    assert!((vals[0] - 1e-10).abs() / 1e-10 < 1e-3, "got {vals:?}");
    assert!((vals[1] - 2e-10).abs() / 2e-10 < 1e-3, "got {vals:?}");
}

#[test]
fn real_schur_standardizes_near_coincident_real_2x2_and_trans_refinement() {
    // 2x2 block with same-sign b, c and tiny discriminant b*c << 4*eps*scale^2 MUST triangularize.
    let a = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 1e-10, 1e-10, 1.0]).unwrap();
    let mut buf = MemBuffer::new(Schur::<f64>::compute_scratch_req(2, Executor::Seq));

    let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut buf)).unwrap();

    assert_eq!(
        schur.t()[(1, 0)],
        0.0,
        "expected canonical triangular 2x2: {:?}",
        schur.t()
    );

    // Complex transpose & conjugate-transpose iterative refinement.
    let n = 4;
    let cmat = Mat::from_fn(n, n, |r, c| {
        let base = 1.0_f32 / ((r + c + 1) as f32);
        Complex::from_cartesian(
            base,
            if r == c {
                0.05
            } else {
                0.01 * ((r as f32) - (c as f32))
            },
        )
    });
    let x_true: Vec<Complex<f32>> = (0..n)
        .map(|i| Complex::from_cartesian((i + 1) as f32, -0.5 * (i as f32)))
        .collect();
    let req = Lu::<Complex<f32>>::factor_scratch_req(n, Executor::Seq)
        .or(Lu::<Complex<f32>>::solve_scratch_req_for(
            n,
            1,
            Executor::Seq,
        ))
        .or(Lu::<Complex<f32>>::refine_scratch_req(n, Executor::Seq));
    let mut rbuf = MemBuffer::new(req);

    let lu = Lu::factor_with_scratch(
        cmat.view(),
        gemmstone_dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut rbuf),
    )
    .unwrap();

    for trans in [ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut b = vec![Complex::ZERO; n];

        for i in 0..n {
            for j in 0..n {
                let aij = match trans {
                    ConjTrans::Trans => cmat[(j, i)],
                    ConjTrans::ConjTrans => cmat[(j, i)].conj(),
                    ConjTrans::NoTrans => unreachable!(),
                };
                b[i] = gemmstone_core::Arithmetic::mul_add(aij, x_true[j], b[i]);
            }
        }

        let mut x = b.clone();
        lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut x),
            trans,
            Executor::Seq,
            MemStack::new(&mut rbuf),
        )
        .unwrap();

        let rep = lu
            .refine_with_trans_in_place(
                cmat.view(),
                trans,
                VectorView::from_slice(&b),
                VectorViewMut::from_slice(&mut x),
                5,
                Executor::Seq,
                MemStack::new(&mut rbuf),
            )
            .unwrap();

        assert!(
            rep.final_backward_error <= rep.initial_backward_error
                && rep.final_backward_error < 1e-6,
            "trans {trans:?} refine report: {rep:?}"
        );
    }
}
