//! Sprint GM14 tests for incremental dense Cholesky (`append_rows`, `rank1_update`,
//! `rank1_downdate`) and dense complex-symmetric (`A = Aᵀ`) Bunch–Kaufman / Rook `LDLᵀ`.

use gemmstone_dense::cholesky::CholeskyDowndateOptions;
use gemmstone_dense::complex_symmetric::{ComplexSymmetricLdlt, ComplexSymmetricLdltWorkspace};
use gemmstone_dense::{
    Arithmetic, Cholesky, Col, Complex, ConjTrans, DirectWorkspace, Executor, Factorization, Float,
    KernelReal, KernelScalar, Lu, Magnitude, Mat, MatrixView, MemBuffer, NumericError, Side,
    SolveError, SolveWorkspace, Zero,
};

// ============================================================================
// Deterministic test helpers
// ============================================================================

fn build_hpd_matrix<T: KernelScalar>(n: usize, seed: usize) -> Mat<T> {
    let mut g = Mat::<T>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let x = ((i * 31 + j * 17 + seed * 13 + 1) as f64).sin() * 0.35;
            let y = if T::IS_REAL {
                0.0
            } else {
                ((i * 23 + j * 29 + seed * 7 + 3) as f64).cos() * 0.25
            };
            g[(i, j)] = T::from_real_imag(T::Real::from_f64(x), T::Real::from_f64(y));
        }
    }

    let mut a = Mat::<T>::zeros(n, n);
    let shift = T::Real::from_f64(2.5 + 0.1 * n as f64);
    for j in 0..n {
        for i in 0..n {
            let mut sum = T::ZERO;
            for k in 0..n {
                sum = Arithmetic::mul_add(g[(i, k)], g[(j, k)].conj(), sum);
            }
            if i == j {
                a[(i, j)] = T::from_real(sum.real() + shift);
            } else {
                a[(i, j)] = sum;
            }
        }
    }

    a
}

fn build_vector<T: KernelScalar>(n: usize, seed: usize, scale: f64) -> Col<T> {
    let mut v = Col::<T>::zeros(n);
    for i in 0..n {
        let re = ((i * 19 + seed * 11 + 5) as f64).sin() * scale;
        let im = if T::IS_REAL {
            0.0
        } else {
            ((i * 13 + seed * 23 + 2) as f64).cos() * scale
        };
        v[i] = T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im));
    }

    v
}

fn max_triangle_diff<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    side: Side,
) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let n = a.nrows();
    let mut worst = 0.0_f64;

    for j in 0..n {
        for i in 0..n {
            let in_tri = match side {
                Side::Lower => i >= j,
                Side::Upper => i <= j,
            };
            if in_tri {
                let d = (a[(i, j)] - b[(i, j)]).abs().to_f64();
                if d > worst {
                    worst = d;
                }
            }
        }
    }

    worst
}

fn max_mat_diff<T: KernelScalar>(a: MatrixView<'_, T>, b: MatrixView<'_, T>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut worst = 0.0_f64;

    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let d = (a[(i, j)] - b[(i, j)]).abs().to_f64();
            if d > worst {
                worst = d;
            }
        }
    }

    worst
}

fn assert_triangle_bit_identical<T: KernelScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    side: Side,
) {
    assert_eq!(a.shape(), b.shape());
    let n = a.nrows();

    for j in 0..n {
        for i in 0..n {
            let in_tri = match side {
                Side::Lower => i >= j,
                Side::Upper => i <= j,
            };
            if in_tri {
                assert_eq!(
                    a[(i, j)].real().to_f64().to_bits(),
                    b[(i, j)].real().to_f64().to_bits(),
                    "real bits differed at ({i}, {j})"
                );
                assert_eq!(
                    a[(i, j)].imag().to_f64().to_bits(),
                    b[(i, j)].imag().to_f64().to_bits(),
                    "imag bits differed at ({i}, {j})"
                );
            }
        }
    }
}

fn assert_strictly_real_positive_diagonals<T: KernelScalar>(f: MatrixView<'_, T>) {
    for i in 0..f.nrows() {
        let d = f[(i, i)];
        assert!(d.real() > T::Real::ZERO, "diagonal {i} not positive: {d:?}");
        assert_eq!(
            d.imag(),
            T::Real::ZERO,
            "diagonal {i} has nonzero imaginary part: {d:?}"
        );
    }
}

fn poison_unread_triangle<T: KernelScalar>(mat: &mut Mat<T>, side: Side) {
    let n = mat.nrows();
    let nan = T::from_real_imag(T::Real::from_f64(f64::NAN), T::Real::from_f64(f64::NAN));

    for j in 0..n {
        for i in 0..n {
            let unread = match side {
                Side::Lower => i < j,
                Side::Upper => i > j,
            };
            if unread {
                mat[(i, j)] = nan;
            }
        }
    }
}

fn apply_op_mat<T: KernelScalar>(
    a: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
    mode: ConjTrans,
) -> Mat<T> {
    let n = a.nrows();
    let nrhs = x.ncols();
    let mut out = Mat::<T>::zeros(n, nrhs);

    for col in 0..nrhs {
        for i in 0..n {
            let mut sum = T::ZERO;
            for k in 0..n {
                let a_ik = match mode {
                    ConjTrans::NoTrans => a[(i, k)],
                    ConjTrans::Trans => a[(k, i)],
                    ConjTrans::ConjTrans => a[(k, i)].conj(),
                };
                sum = Arithmetic::mul_add(a_ik, x[(k, col)], sum);
            }
            out[(i, col)] = sum;
        }
    }

    out
}

fn relative_backward_error<T: KernelScalar>(
    a: MatrixView<'_, T>,
    x: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    mode: ConjTrans,
) -> f64 {
    let ax = apply_op_mat(a, x, mode);
    let mut res_norm = 0.0_f64;
    let mut b_norm = 0.0_f64;
    let mut x_norm = 0.0_f64;
    let mut a_norm = 0.0_f64;

    for j in 0..b.ncols() {
        for i in 0..b.nrows() {
            let r = (ax[(i, j)] - b[(i, j)]).abs().to_f64();
            res_norm += r * r;
            let bv = b[(i, j)].abs().to_f64();
            b_norm += bv * bv;
            let xv = x[(i, j)].abs().to_f64();
            x_norm += xv * xv;
        }
    }

    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let av = a[(i, j)].abs().to_f64();
            a_norm += av * av;
        }
    }

    res_norm.sqrt() / (a_norm.sqrt() * x_norm.sqrt() + b_norm.sqrt()).max(1e-300)
}

// ============================================================================
// Deliverable 1: Incremental Dense Cholesky Tests
// ============================================================================

fn verify_cholesky_append_all_paths<T: KernelScalar>(tol: f64) {
    for side in [Side::Lower, Side::Upper] {
        // 1. Sequential k = 1 GP point additions starting from 0 -> 24 (crossing growth threshold).
        let n_seq = 24;
        let full = build_hpd_matrix::<T>(n_seq, 7);
        let reference = Cholesky::new(full.view(), side).unwrap();

        let mut chol = Cholesky::new(Mat::<T>::zeros(0, 0).view(), side).unwrap();
        for k in 0..n_seq {
            let mut cross_row = Col::<T>::zeros(k);
            for j in 0..k {
                cross_row[j] = full[(k, j)];
            }
            chol.append_row_in_place(cross_row.view(), full[(k, k)], Executor::Seq)
                .unwrap();
        }

        assert_eq!(chol.nrows(), n_seq);
        assert_strictly_real_positive_diagonals(chol.factors());
        let diff_seq = max_triangle_diff(chol.factors(), reference.factors(), side);
        assert!(
            diff_seq < tol,
            "sequential append_row_in_place diff={diff_seq:.3e} >= {tol:.3e} (side={side:?})"
        );

        let logdet_diff = (chol.log_determinant() - reference.log_determinant())
            .abs()
            .to_f64();
        assert!(
            logdet_diff < tol * 10.0,
            "log_determinant diff={logdet_diff:.3e}"
        );

        let rhs = build_vector::<T>(n_seq, 19, 1.0);
        let x_inc = chol.solve_vec(rhs.view()).unwrap();
        let x_ref = reference.solve_vec(rhs.view()).unwrap();
        let sol_diff = max_mat_diff(x_inc.as_mat_view(), x_ref.as_mat_view());
        assert!(
            sol_diff < tol,
            "sequential append solve diff={sol_diff:.3e} >= {tol:.3e}"
        );

        // 2. Batch append_rows_in_place & append_rows (n = 16, k = 16 -> 32) with NaN in unread diag_block triangle.
        let n_base = 16;
        let k_batch = 16;
        let n_tot = n_base + k_batch;
        let full_batch = build_hpd_matrix::<T>(n_tot, 11);
        let ref_batch = Cholesky::new(full_batch.view(), side).unwrap();

        let a11 = Mat::from_view(full_batch.view().slice(0..n_base, 0..n_base).unwrap());
        let cross = Mat::from_view(full_batch.view().slice(n_base..n_tot, 0..n_base).unwrap());
        let mut diag_block = Mat::from_view(
            full_batch
                .view()
                .slice(n_base..n_tot, n_base..n_tot)
                .unwrap(),
        );
        poison_unread_triangle(&mut diag_block, side);

        let mut chol_base = Cholesky::new(a11.view(), side).unwrap();
        let chol_out = chol_base
            .append_rows(cross.view(), diag_block.view(), Executor::Seq)
            .unwrap();
        assert_eq!(chol_base.nrows(), n_base);
        assert_eq!(chol_out.nrows(), n_tot);

        // Zero-row append is a no-op.
        let empty_cross = Mat::<T>::zeros(0, n_base);
        let empty_diag = Mat::<T>::zeros(0, 0);
        chol_base
            .append_rows_in_place(empty_cross.view(), empty_diag.view(), Executor::Seq)
            .unwrap();
        assert_eq!(chol_base.nrows(), n_base);

        chol_base
            .append_rows_in_place(cross.view(), diag_block.view(), Executor::Seq)
            .unwrap();
        assert_eq!(chol_base.nrows(), n_tot);
        assert_strictly_real_positive_diagonals(chol_base.factors());

        let diff_in_place = max_triangle_diff(chol_base.factors(), ref_batch.factors(), side);
        let diff_owned = max_triangle_diff(chol_out.factors(), ref_batch.factors(), side);
        assert!(
            diff_in_place < tol,
            "batch append_rows_in_place diff={diff_in_place:.3e} >= {tol:.3e} (side={side:?})"
        );
        assert!(
            diff_owned < tol,
            "batch append_rows diff={diff_owned:.3e} >= {tol:.3e} (side={side:?})"
        );

        // 3. Batch append starting from n = 0.
        let mut chol_zero = Cholesky::new(Mat::<T>::zeros(0, 0).view(), side).unwrap();
        let empty_cross_0 = Mat::<T>::zeros(k_batch, 0);
        chol_zero
            .append_rows_in_place(empty_cross_0.view(), diag_block.view(), Executor::Seq)
            .unwrap();
        let ref_diag = Cholesky::new(diag_block.view(), side).unwrap();
        let diff_zero = max_triangle_diff(chol_zero.factors(), ref_diag.factors(), side);
        assert!(diff_zero < tol, "n=0 append diff={diff_zero:.3e}");
    }
}

#[test]
fn cholesky_append_matches_fresh_all_scalars_and_sides() {
    verify_cholesky_append_all_paths::<f64>(1e-13);
    verify_cholesky_append_all_paths::<Complex<f64>>(1e-13);
    verify_cholesky_append_all_paths::<f32>(1e-5);
    verify_cholesky_append_all_paths::<Complex<f32>>(1e-5);
}

fn verify_cholesky_rank1_update_and_downdate<T: KernelScalar>(tol: f64) {
    let n = 20;

    for side in [Side::Lower, Side::Upper] {
        let a = build_hpd_matrix::<T>(n, 3);
        let v1 = build_vector::<T>(n, 5, 0.7);
        let v2 = build_vector::<T>(n, 9, 0.5);
        let alpha1 = T::Real::from_f64(1.75);
        let alpha2 = T::Real::from_f64(0.6);

        // Build explicit A_plus = A + alpha1 * v1 * v1^H + alpha2 * v2 * v2^H.
        let mut a_plus = a.clone();
        for j in 0..n {
            for i in 0..n {
                let d1 = v1[i] * v1[j].conj();
                let d2 = v2[i] * v2[j].conj();
                let val = a_plus[(i, j)] + d1.scale(alpha1) + d2.scale(alpha2);
                a_plus[(i, j)] = if i == j {
                    T::from_real(val.real())
                } else {
                    val
                };
            }
        }

        let mut chol = Cholesky::new(a.view(), side).unwrap();
        let chol_orig_copy = Mat::from_view(chol.factors());

        // alpha == 0 is a no-op.
        chol.rank1_update(v1.view(), T::Real::ZERO).unwrap();
        assert_triangle_bit_identical(chol.factors(), chol_orig_copy.view(), side);

        // Apply two rank-1 updates.
        chol.rank1_update(v1.view(), alpha1).unwrap();
        chol.rank1_update(v2.view(), alpha2).unwrap();
        assert_strictly_real_positive_diagonals(chol.factors());

        let ref_plus = Cholesky::new(a_plus.view(), side).unwrap();
        let diff_up = max_triangle_diff(chol.factors(), ref_plus.factors(), side);
        assert!(
            diff_up < tol,
            "rank1_update diff={diff_up:.3e} >= {tol:.3e} (side={side:?})"
        );

        // Downdate v1 and verify against A + alpha2 * v2 * v2^H.
        let mut a_mid = a.clone();
        for j in 0..n {
            for i in 0..n {
                let d2 = v2[i] * v2[j].conj();
                let val = a_mid[(i, j)] + d2.scale(alpha2);
                a_mid[(i, j)] = if i == j {
                    T::from_real(val.real())
                } else {
                    val
                };
            }
        }
        let ref_mid = Cholesky::new(a_mid.view(), side).unwrap();

        chol.rank1_downdate(v1.view(), alpha1).unwrap();
        assert_strictly_real_positive_diagonals(chol.factors());
        let diff_mid = max_triangle_diff(chol.factors(), ref_mid.factors(), side);
        assert!(
            diff_mid < tol,
            "rank1_downdate mid diff={diff_mid:.3e} >= {tol:.3e} (side={side:?})"
        );

        // Downdate v2 to round-trip back to original A.
        chol.rank1_downdate(v2.view(), alpha2).unwrap();
        assert_strictly_real_positive_diagonals(chol.factors());
        let diff_rt = max_triangle_diff(chol.factors(), chol_orig_copy.view(), side);
        assert!(
            diff_rt < tol,
            "rank1_downdate round-trip diff={diff_rt:.3e} >= {tol:.3e} (side={side:?})"
        );

        // Verify solves agree after round-trip.
        let b = build_vector::<T>(n, 31, 1.0);
        let x_rt = chol.solve_vec(b.view()).unwrap();
        let err = relative_backward_error(
            a.view(),
            x_rt.as_mat_view(),
            b.as_mat_view(),
            ConjTrans::NoTrans,
        );
        assert!(err < tol, "round-trip solve backward error={err:.3e}");
    }
}

#[test]
fn cholesky_rank1_update_and_downdate_all_scalars_and_sides() {
    verify_cholesky_rank1_update_and_downdate::<f64>(1e-13);
    verify_cholesky_rank1_update_and_downdate::<Complex<f64>>(1e-13);
    verify_cholesky_rank1_update_and_downdate::<f32>(1e-5);
    verify_cholesky_rank1_update_and_downdate::<Complex<f32>>(1e-5);
}

#[test]
fn cholesky_incremental_atomic_rollback_on_failure() {
    for side in [Side::Lower, Side::Upper] {
        // Real f64 atomic rollback on rank1_downdate & append_rows_in_place.
        let n = 8;
        let a = build_hpd_matrix::<f64>(n, 42);
        let mut chol = Cholesky::new(a.view(), side).unwrap();
        let snapshot = Mat::from_view(chol.factors());
        let rhs = build_vector::<f64>(n, 17, 1.0);
        let sol_before = chol.solve_vec(rhs.view()).unwrap();

        // 1. Violating PD via rank1_downdate must return NotPositiveDefinite and leave chol bit-identical.
        let big_v = build_vector::<f64>(n, 3, 5.0);
        let err = chol.rank1_downdate(big_v.view(), 10.0).unwrap_err();
        assert!(
            matches!(
                err,
                SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
            ),
            "expected NotPositiveDefinite, got {err:?}"
        );
        assert_eq!(chol.nrows(), n);
        assert_triangle_bit_identical(chol.factors(), snapshot.view(), side);

        // 2. Invalid alpha must fail atomically.
        assert!(matches!(
            chol.rank1_update(big_v.view(), -1.0),
            Err(SolveError::InvalidOption { name: "alpha", .. })
        ));
        assert!(matches!(
            chol.rank1_downdate(big_v.view(), f64::NAN),
            Err(SolveError::InvalidOption { name: "alpha", .. })
        ));
        assert_triangle_bit_identical(chol.factors(), snapshot.view(), side);

        // 3. Single-row append violating PD must fail atomically with pivot == n.
        let bad_row = build_vector::<f64>(n, 5, 2.0);
        let err_row = chol
            .append_row_in_place(bad_row.view(), 0.01, Executor::Seq)
            .unwrap_err();
        assert_eq!(err_row, SolveError::not_positive_definite(n));
        assert_eq!(chol.nrows(), n);
        assert_triangle_bit_identical(chol.factors(), snapshot.view(), side);

        // 4. Block append (k = 3) whose second Schur pivot fails must report pivot = n + 1 atomically.
        let mut cross = Mat::<f64>::zeros(3, n);
        for j in 0..n {
            cross[(1, j)] = 5.0;
        }
        let mut diag_bad = Mat::<f64>::identity(3);
        diag_bad[(0, 0)] = 10.0;
        diag_bad[(1, 1)] = 0.05;
        diag_bad[(2, 2)] = 10.0;
        let err_blk = chol
            .append_rows_in_place(cross.view(), diag_bad.view(), Executor::Seq)
            .unwrap_err();
        assert_eq!(err_blk, SolveError::not_positive_definite(n + 1));
        assert_eq!(chol.nrows(), n);
        assert_triangle_bit_identical(chol.factors(), snapshot.view(), side);

        // 5. Factor remains 100% usable with bit-identical solve output.
        let sol_after = chol.solve_vec(rhs.view()).unwrap();
        assert_eq!(sol_before, sol_after);

        // 6. Complex non-Hermitian diagonal in append_row_in_place fails atomically.
        let ac = build_hpd_matrix::<Complex<f64>>(4, 2);
        let mut chol_c = Cholesky::new(ac.view(), side).unwrap();
        let snap_c = Mat::from_view(chol_c.factors());
        let row_c = build_vector::<Complex<f64>>(4, 1, 0.1);
        let err_nh = chol_c
            .append_row_in_place(row_c.view(), Complex::new(5.0, 0.5), Executor::Seq)
            .unwrap_err();
        assert_eq!(err_nh, SolveError::NotHermitian);
        assert_eq!(chol_c.nrows(), 4);
        assert_triangle_bit_identical(chol_c.factors(), snap_c.view(), side);
    }
}

#[test]
fn cholesky_downdate_jitter_and_min_diag_options() {
    for side in [Side::Lower, Side::Upper] {
        // Construct A = u u^T + eps_base * I, then try to downdate (1 + 1e-14) * u u^T
        // so that 1 - ||p||_2^2 barely dips below 0 due to roundoff!
        let n = 6;
        let v = build_vector::<f64>(n, 13, 1.0);
        let mut a = Mat::<f64>::zeros(n, n);
        for j in 0..n {
            for i in 0..n {
                a[(i, j)] = v[i] * v[j];
            }
            a[(j, j)] += 1e-15;
        }

        // Actually construct exact borderline case: A = v v^T + I_perp where one eigenvalue is
        // strictly 0 after downdating alpha = 1.0 + 1e-14 along v!
        let mut a_border = Mat::<f64>::identity(n);
        let v_norm_sq: f64 = (0..n).map(|i| v[i] * v[i]).sum();
        let mut u = Col::<f64>::zeros(n);
        for i in 0..n {
            u[i] = v[i] / v_norm_sq.sqrt();
        }
        // A = I + 0.5 * u u^T -> eigenvalues are {1.5, 1, 1, 1, 1, 1}.
        // Downdating alpha = 1.5 + 1e-14 along u gives exact 1 - ||p||^2 = -1e-14 / 1.5 < 0!
        for j in 0..n {
            for i in 0..n {
                a_border[(i, j)] += 0.5 * u[i] * u[j];
            }
        }

        let mut chol_strict = Cholesky::new(a_border.view(), side).unwrap();
        let snap = Mat::from_view(chol_strict.factors());
        let borderline_alpha = 1.5 + 1e-14;

        // Strict downdate (jitter = None) MUST fail and preserve bit-identical factors.
        let err = chol_strict
            .rank1_downdate(u.view(), borderline_alpha)
            .unwrap_err();
        assert!(matches!(
            err,
            SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
        ));
        assert_triangle_bit_identical(chol_strict.factors(), snap.view(), side);

        // Jitter = 1e-11 rescues the borderline roundoff dip cleanly!
        let opts = CholeskyDowndateOptions::default().jitter(1e-11);
        chol_strict
            .rank1_downdate_with_options(u.view(), borderline_alpha, opts)
            .unwrap();
        assert_strictly_real_positive_diagonals(chol_strict.factors());

        // Reconstruct L L^H or U^H U and verify it matches (I - u u^T) to O(jitter)!
        let f = chol_strict.factors();
        let mut max_err = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                let mut recon = 0.0_f64;
                for k in 0..n {
                    let (a_ik, b_kj) = match side {
                        Side::Lower => (
                            if i >= k { f[(i, k)] } else { 0.0 },
                            if j >= k { f[(j, k)] } else { 0.0 },
                        ),
                        Side::Upper => (
                            if k <= i { f[(k, i)] } else { 0.0 },
                            if k <= j { f[(k, j)] } else { 0.0 },
                        ),
                    };
                    recon += a_ik * b_kj;
                }
                let expected = if i == j { 1.0 } else { 0.0 } - u[i] * u[j];
                max_err = max_err.max((recon - expected).abs());
            }
        }
        assert!(
            max_err < 1e-10,
            "jitter-rescued reconstruction err={max_err:.3e}"
        );

        // Violently non-PD downdate must STILL fail even with small jitter!
        let mut chol_viol = Cholesky::new(a_border.view(), side).unwrap();
        let snap_viol = Mat::from_view(chol_viol.factors());
        let err_viol = chol_viol
            .rank1_downdate_with_options(u.view(), 2.5, opts)
            .unwrap_err();
        assert!(matches!(
            err_viol,
            SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
        ));
        assert_triangle_bit_identical(chol_viol.factors(), snap_viol.view(), side);

        // Explicit min_diag_abs rejects a downdate whose diagonal falls below the threshold.
        let mut chol_min = Cholesky::new(a_border.view(), side).unwrap();
        let snap_min = Mat::from_view(chol_min.factors());
        let err_min = chol_min
            .rank1_downdate_with_options(
                u.view(),
                1.499,
                CholeskyDowndateOptions::default().min_diag_abs(0.25),
            )
            .unwrap_err();
        assert!(matches!(
            err_min,
            SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
        ));
        assert_triangle_bit_identical(chol_min.factors(), snap_min.view(), side);
        let _ = a;
    }
}

fn build_gp_rbf_kernel(n: usize) -> Mat<f64> {
    // 1D/2D RBF GP covariance matrix: K[i, j] = exp(-||x_i - x_j||^2 / (2 * l^2)) + sigma^2 * delta_ij
    let inv_two_l2 = 0.5 / (0.35_f64 * 0.35_f64);
    let noise = 1e-2_f64;
    let pts: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let t = i as f64 / n.max(1) as f64;
            (t, ((i * 7 + 3) as f64 * 0.137).sin())
        })
        .collect();

    Mat::from_fn(n, n, |i, j| {
        let dx = pts[i].0 - pts[j].0;
        let dy = pts[i].1 - pts[j].1;
        let k = (-(dx * dx + dy * dy) * inv_two_l2).exp();
        if i == j { k + noise } else { k }
    })
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

#[test]
fn cholesky_incremental_n1000_speedup_gate() {
    #[cfg(debug_assertions)]
    let n = 64usize;
    #[cfg(not(debug_assertions))]
    let n = 1000usize;

    let extra_points = 10usize;
    let full = build_gp_rbf_kernel(n + extra_points);
    let base = Mat::from_view(full.view().slice(0..n, 0..n).unwrap());
    let full_1 = Mat::from_view(full.view().slice(0..(n + 1), 0..(n + 1)).unwrap());
    let upd_vec = build_vector::<f64>(n + extra_points, 77, 0.05);

    for side in [Side::Lower, Side::Upper] {
        // Warmup once.
        let _ = Cholesky::new(full_1.view(), side).unwrap();

        let fresh_iters = if cfg!(debug_assertions) { 1 } else { 5 };
        let mut fresh_samples = Vec::with_capacity(fresh_iters);
        for _ in 0..fresh_iters {
            let t0 = std::time::Instant::now();
            let f = Cholesky::new(full_1.view(), side).unwrap();
            std::hint::black_box(f.log_determinant());
            fresh_samples.push(t0.elapsed().as_secs_f64());
        }
        let fresh_sec = median(&mut fresh_samples);

        let mut chol = Cholesky::new(base.view(), side).unwrap();

        // Time sequential GP point appends (first grows capacity, remaining reuse capacity).
        let mut append_samples = Vec::with_capacity(extra_points);
        for p in 0..extra_points {
            let cur = n + p;
            let mut row = Col::<f64>::zeros(cur);
            for j in 0..cur {
                row[j] = full[(cur, j)];
            }
            let ta = std::time::Instant::now();
            chol.append_row_in_place(row.view(), full[(cur, cur)], Executor::Seq)
                .unwrap();
            append_samples.push(ta.elapsed().as_secs_f64());
        }
        let append_sec = median(&mut append_samples);

        // Time rank1_update and rank1_downdate over the same number of iterations.
        let mut update_samples = Vec::with_capacity(extra_points);
        let mut downdate_samples = Vec::with_capacity(extra_points);
        for _ in 0..extra_points {
            let tu = std::time::Instant::now();
            chol.rank1_update(upd_vec.view(), 1.0).unwrap();
            update_samples.push(tu.elapsed().as_secs_f64());

            let td = std::time::Instant::now();
            chol.rank1_downdate(upd_vec.view(), 1.0).unwrap();
            downdate_samples.push(td.elapsed().as_secs_f64());
        }
        let update_sec = median(&mut update_samples);
        let downdate_sec = median(&mut downdate_samples);

        // Verify mathematical accuracy of the final factor vs fresh Cholesky::new.
        let fresh_ref = Cholesky::new(full.view(), side).unwrap();
        let diff = max_triangle_diff(chol.factors(), fresh_ref.factors(), side);
        assert!(
            diff < 1e-12,
            "N={n} side={side:?} incremental diff={diff:.3e}"
        );

        let speedup_append = fresh_sec / append_sec;
        let speedup_update = fresh_sec / update_sec;
        let speedup_downdate = fresh_sec / downdate_sec;
        // 3 incremental operations vs 3 equivalent fresh factorizations:
        let speedup_workflow = (3.0 * fresh_sec) / (append_sec + update_sec + downdate_sec);

        println!(
            "GM14 N={n} ({side:?}) Cholesky benchmark (median): fresh={:.3}ms | append={:.3}ms ({:.1}x) | update={:.3}ms ({:.1}x) | downdate={:.3}ms ({:.1}x) | 3-op workflow={:.1}x",
            fresh_sec * 1e3,
            append_sec * 1e3,
            speedup_append,
            update_sec * 1e3,
            speedup_update,
            downdate_sec * 1e3,
            speedup_downdate,
            speedup_workflow,
        );

        #[cfg(not(debug_assertions))]
        {
            assert!(
                speedup_append >= 20.0,
                "expected >= 20x append speedup at N=1000 ({side:?}), got {speedup_append:.1}x"
            );
            assert!(
                speedup_update >= 20.0,
                "expected >= 20x update speedup at N=1000 ({side:?}), got {speedup_update:.1}x"
            );
            assert!(
                speedup_downdate >= 20.0,
                "expected >= 20x downdate speedup at N=1000 ({side:?}), got {speedup_downdate:.1}x"
            );
            assert!(
                speedup_workflow >= 20.0,
                "expected >= 20x 3-op workflow speedup at N=1000 ({side:?}), got {speedup_workflow:.1}x"
            );
        }
    }
}

// ============================================================================
// Deliverable 2: Dense Complex-Symmetric LDL^T Tests
// ============================================================================

fn build_rf_impedance_matrix<R: KernelReal>(n: usize, seed: usize) -> Mat<Complex<R>> {
    // Reciprocal RF impedance matrix Z = R_mat + i X_mat with Z = Z^T != Z^H.
    let mut z = Mat::<Complex<R>>::zeros(n, n);

    for j in 0..n {
        for i in j..n {
            let re = if i == j {
                0.75 + 0.4 * ((i * 11 + seed * 3 + 1) as f64).cos()
            } else {
                0.35 * ((i * 17 + j * 23 + seed * 5 + 2) as f64).sin()
            };
            let im = if i == j {
                1.25 + 0.8 * ((i * 13 + seed * 7 + 4) as f64).sin()
            } else {
                0.45 * ((i * 19 + j * 29 + seed * 11 + 1) as f64).cos()
            };
            let entry = Complex::new(R::from_f64(re), R::from_f64(im));
            z[(i, j)] = entry;
            z[(j, i)] = entry; // Unconjugated symmetric: Z = Z^T != Z^H!
        }
    }

    z
}

fn verify_rf_impedance<R: KernelReal>(tol: f64, det_tol: f64) {
    for n in [1, 2, 5, 16, 40] {
        let a = build_rf_impedance_matrix::<R>(n, n + 3);
        let lu_ref = Lu::new(a.view()).unwrap();
        let det_ref = lu_ref.determinant();

        // Build multi-column RHS B (n x 3) and single-vector RHS b.
        let mut b = Mat::<Complex<R>>::zeros(n, 3);
        for col in 0..3 {
            for i in 0..n {
                let re = ((i * 7 + col * 13 + 1) as f64).sin();
                let im = ((i * 11 + col * 17 + 2) as f64).cos();
                b[(i, col)] = Complex::new(R::from_f64(re), R::from_f64(im));
            }
        }
        let b_vec = build_vector::<Complex<R>>(n, 29, 1.0);

        for side in [Side::Lower, Side::Upper] {
            let mut a_tri = a.clone();
            poison_unread_triangle(&mut a_tri, side);

            let factor = ComplexSymmetricLdlt::new(a_tri.view(), side).unwrap();
            assert_eq!(factor.nrows(), n);

            // Determinant agrees with LU reference.
            let det = factor.determinant();
            let det_err = (det - det_ref).abs().to_f64() / det_ref.abs().to_f64().max(1.0);
            assert!(
                det_err < det_tol,
                "n={n} side={side:?} det rel err={det_err:.3e} >= {det_tol:.3e}"
            );

            // Allocating solve + solve_vec.
            let x_mat = factor.solve(b.view()).unwrap();
            let err_mat =
                relative_backward_error(a.view(), x_mat.view(), b.view(), ConjTrans::NoTrans);
            assert!(err_mat < tol, "n={n} solve err={err_mat:.3e}");

            let x_vec = factor.solve_vec(b_vec.view()).unwrap();
            let err_vec = relative_backward_error(
                a.view(),
                x_vec.as_mat_view(),
                b_vec.as_mat_view(),
                ConjTrans::NoTrans,
            );
            assert!(err_vec < tol, "n={n} solve_vec err={err_vec:.3e}");

            // In-place solves for NoTrans, Trans, and ConjTrans (A^H = conj(A) != A).
            let mut scratch = MemBuffer::new(factor.solve_scratch_req(3, Executor::Seq));

            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let mut rhs = b.clone();
                factor
                    .solve_in_place(rhs.view_mut(), mode, Executor::Seq, &mut scratch)
                    .unwrap();
                let err = relative_backward_error(a.view(), rhs.view(), b.view(), mode);
                assert!(
                    err < tol,
                    "n={n} side={side:?} mode={mode:?} backward err={err:.3e} >= {tol:.3e}"
                );

                let mut rhs_v = b_vec.clone();
                factor
                    .solve_vec_in_place(rhs_v.view_mut(), mode, Executor::Seq, &mut scratch)
                    .unwrap();
                let err_v = relative_backward_error(
                    a.view(),
                    rhs_v.as_mat_view(),
                    b_vec.as_mat_view(),
                    mode,
                );
                assert!(
                    err_v < tol,
                    "n={n} side={side:?} mode={mode:?} vec backward err={err_v:.3e}"
                );
            }

            // Confirm ConjTrans actually solved A^H != A (not accidentally A!).
            if n >= 2 {
                let mut rhs_nt = b_vec.clone();
                let mut rhs_ct = b_vec.clone();
                factor
                    .solve_vec_in_place(
                        rhs_nt.view_mut(),
                        ConjTrans::NoTrans,
                        Executor::Seq,
                        &mut scratch,
                    )
                    .unwrap();
                factor
                    .solve_vec_in_place(
                        rhs_ct.view_mut(),
                        ConjTrans::ConjTrans,
                        Executor::Seq,
                        &mut scratch,
                    )
                    .unwrap();
                let diff_nt_ct = max_mat_diff(rhs_nt.as_mat_view(), rhs_ct.as_mat_view());
                assert!(
                    diff_nt_ct > 1e-2,
                    "expected A^-1 b != (A^H)^-1 b for non-Hermitian complex-symmetric matrix"
                );
            }
        }
    }
}

#[test]
fn complex_symmetric_rf_impedance_c32_and_c64() {
    verify_rf_impedance::<f64>(1e-13, 1e-12);
    verify_rf_impedance::<f32>(1e-5, 1e-4);
}

#[test]
fn complex_symmetric_zero_diagonal_triggers_2x2_pivots() {
    // 1. Minimal 2x2 zero-diagonal complex-symmetric matrix [[0, 1+2i], [1+2i, 0]].
    let e = Complex::new(1.0_f64, 2.0);
    let a2 = Mat::from_rows([[Complex::ZERO, e], [e, Complex::ZERO]]);
    let b2 = Col::from_slice(&[Complex::new(3.0, -1.0), Complex::new(-2.0, 4.0)]);

    for side in [Side::Lower, Side::Upper] {
        let f2 = ComplexSymmetricLdlt::new(a2.view(), side).unwrap();
        assert_eq!(f2.num_2x2_pivots(), 1);
        assert_eq!(f2.blocks(), &[(0, 2)]);

        // det = -(1 + 2i)^2 = -(-3 + 4i) = 3 - 4i.
        let det = f2.determinant();
        assert!((det - Complex::new(3.0, -4.0)).abs() < 1e-14);

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut x = b2.clone();
            let mut scratch = MemBuffer::new(f2.solve_scratch_req(1, Executor::Seq));
            f2.solve_vec_in_place(x.view_mut(), mode, Executor::Seq, &mut scratch)
                .unwrap();
            let err = relative_backward_error(a2.view(), x.as_mat_view(), b2.as_mat_view(), mode);
            assert!(err < 1e-14, "2x2 zero-diag mode={mode:?} err={err:.3e}");
        }
    }

    // 2. 16x16 zero-diagonal complex-symmetric saddle-point matrix [[0, B^T], [B, 0]].
    let half = 8usize;
    let n = 2 * half;
    let mut a16 = Mat::<Complex<f64>>::zeros(n, n);
    for j in 0..half {
        for i in 0..half {
            let re = ((i * 13 + j * 7 + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 };
            let im = ((i * 19 + j * 11 + 3) as f64).cos() + if i == j { -1.5 } else { 0.0 };
            let v = Complex::new(re, im);
            a16[(half + i, j)] = v;
            a16[(j, half + i)] = v;
        }
    }

    let b16 = build_vector::<Complex<f64>>(n, 41, 1.0);
    for side in [Side::Lower, Side::Upper] {
        let mut a_tri = a16.clone();
        poison_unread_triangle(&mut a_tri, side);

        let f16 = ComplexSymmetricLdlt::new(a_tri.view(), side).unwrap();
        assert!(
            f16.num_2x2_pivots() > 0,
            "expected 2x2 pivots on zero-diagonal 16x16 matrix (side={side:?})"
        );

        let mut scratch = MemBuffer::new(f16.solve_scratch_req(1, Executor::Seq));
        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut x = b16.clone();
            f16.solve_vec_in_place(x.view_mut(), mode, Executor::Seq, &mut scratch)
                .unwrap();
            let err = relative_backward_error(a16.view(), x.as_mat_view(), b16.as_mat_view(), mode);
            assert!(err < 1e-13, "16x16 zero-diag mode={mode:?} err={err:.3e}");
        }
    }
}

#[test]
fn complex_symmetric_breakdown_trap_guarded() {
    // Classic complex-symmetric 2x2 breakdown trap:
    // Leading 2x2 block [[1, i], [i, -1]] has d1*d2 - e^2 = (-1) - (-1) = 0,
    // embedded in a non-singular 4x4 complex-symmetric matrix!
    let c = Complex::new;
    let traps = [
        // Trap 1: non-zero trailing diagonals
        Mat::from_rows([
            [c(1.0_f64, 0.0), c(0.0, 1.0), c(0.5, 0.2), c(-0.3, 0.7)],
            [c(0.0, 1.0), c(-1.0, 0.0), c(0.4, -0.6), c(0.8, 0.1)],
            [c(0.5, 0.2), c(0.4, -0.6), c(2.0, -1.0), c(0.3, 0.4)],
            [c(-0.3, 0.7), c(0.8, 0.1), c(0.3, 0.4), c(-1.5, 2.5)],
        ]),
        // Trap 2: zero trailing diagonals (forces 1x1 breakdown avoidance followed by 2x2 pivot!)
        Mat::from_rows([
            [c(1.0_f64, 0.0), c(0.0, 1.0), c(0.2, 0.1), c(0.0, 0.5)],
            [c(0.0, 1.0), c(-1.0, 0.0), c(0.0, 0.9), c(0.7, -0.2)],
            [c(0.2, 0.1), c(0.0, 0.9), c(0.0, 0.0), c(1.2, -0.8)],
            [c(0.0, 0.5), c(0.7, -0.2), c(1.2, -0.8), c(0.0, 0.0)],
        ]),
        // Trap 3: scaled near-breakdown block where |e| = 1, |d1| = 0.5, |d2| = 2, d1*d2 - e^2 = 0
        Mat::from_rows([
            [c(0.5_f64, 0.0), c(0.0, 1.0), c(0.0, 0.0), c(1.5, 0.5)],
            [c(0.0, 1.0), c(-2.0, 0.0), c(1.0, -0.5), c(0.0, 0.0)],
            [c(0.0, 0.0), c(1.0, -0.5), c(0.0, 0.0), c(0.4, 0.3)],
            [c(1.5, 0.5), c(0.0, 0.0), c(0.4, 0.3), c(0.0, 0.0)],
        ]),
    ];

    let b = build_vector::<Complex<f64>>(4, 73, 1.0);

    for (idx, a) in traps.iter().enumerate() {
        let lu_ref = Lu::new(a.view()).unwrap();
        let det_ref = lu_ref.determinant();

        for side in [Side::Lower, Side::Upper] {
            let f = ComplexSymmetricLdlt::new(a.view(), side).unwrap();
            let det = f.determinant();
            let det_err = (det - det_ref).abs() / det_ref.abs().max(1.0);
            assert!(
                det_err < 1e-13,
                "trap {idx} side={side:?} det err={det_err:.3e}"
            );

            let mut scratch = MemBuffer::new(f.solve_scratch_req(1, Executor::Seq));
            for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let mut x = b.clone();
                f.solve_vec_in_place(x.view_mut(), mode, Executor::Seq, &mut scratch)
                    .unwrap();
                let err = relative_backward_error(a.view(), x.as_mat_view(), b.as_mat_view(), mode);
                assert!(
                    err < 1e-13,
                    "trap {idx} side={side:?} mode={mode:?} err={err:.3e}"
                );
            }
        }
    }
}

#[test]
fn complex_symmetric_singular_rejection_and_workspace_reuse() {
    let c = Complex::new;
    let mut ws = ComplexSymmetricLdltWorkspace::<f64>::new();
    let mut ctx = SolveWorkspace::seq();

    // 1. All-zero matrix is singular at pivot 0.
    let zero = Mat::<Complex<f64>>::zeros(3, 3);
    assert_eq!(
        ws.factor(zero.view(), Side::Lower, &mut ctx).unwrap_err(),
        SolveError::singular(0)
    );
    assert!(ws.current().is_none());

    // 2. Isotropic singular 2x2 matrix [[1, i], [i, -1]] (d1*d2 - e^2 = 0) must be rejected.
    let iso = Mat::from_rows([[c(1.0, 0.0), c(0.0, 1.0)], [c(0.0, 1.0), c(-1.0, 0.0)]]);
    let err_iso = ws.factor(iso.view(), Side::Upper, &mut ctx).unwrap_err();
    assert!(
        matches!(err_iso, SolveError::Numeric(NumericError::Singular { .. })),
        "expected Singular for [[1, i], [i, -1]], got {err_iso:?}"
    );
    assert!(ws.current().is_none());

    // 3. Rank-1 complex-symmetric matrix u * u^T (size 4) must be rejected as singular.
    let u = build_vector::<Complex<f64>>(4, 5, 1.0);
    let rank1 = Mat::from_fn(4, 4, |i, j| u[i] * u[j]);
    let err_r1 = ws.factor(rank1.view(), Side::Lower, &mut ctx).unwrap_err();
    assert!(
        matches!(err_r1, SolveError::Numeric(NumericError::Singular { .. })),
        "expected Singular for rank-1 u*u^T, got {err_r1:?}"
    );
    assert!(ws.current().is_none());

    // 4. Workspace recovers cleanly after failure and works through DirectWorkspace + Factorization.
    let a = build_rf_impedance_matrix::<f64>(8, 99);
    let b = build_vector::<Complex<f64>>(8, 12, 1.0);
    let f = ws
        .factor_with_context((a.view(), Side::Lower), (&mut ctx).into())
        .unwrap();
    assert_eq!(f.dim(), 8);

    let mut x = b.clone();
    ctx.solve_vec_in_place(f, x.view_mut(), ConjTrans::NoTrans)
        .unwrap();
    assert!(ws.current_factor().is_some());
    let err = relative_backward_error(
        a.view(),
        x.as_mat_view(),
        b.as_mat_view(),
        ConjTrans::NoTrans,
    );
    assert!(err < 1e-13, "workspace reuse solve err={err:.3e}");

    // 5. Empty 0x0 and input validation checks.
    let empty = Mat::<Complex<f64>>::zeros(0, 0);
    let f0 = ComplexSymmetricLdlt::new(empty.view(), Side::Lower).unwrap();
    assert_eq!(f0.nrows(), 0);
    assert_eq!(f0.num_2x2_pivots(), 0);
    assert_eq!(f0.determinant(), Complex::ONE);

    let rect = Mat::<Complex<f64>>::zeros(2, 3);
    assert_eq!(
        ComplexSymmetricLdlt::new(rect.view(), Side::Lower).unwrap_err(),
        SolveError::NonSquare
    );

    let mut nan_mat = build_rf_impedance_matrix::<f64>(3, 1);
    nan_mat[(2, 1)] = Complex::new(f64::NAN, 0.0);
    assert_eq!(
        ComplexSymmetricLdlt::new(nan_mat.view(), Side::Lower).unwrap_err(),
        SolveError::NonFinite
    );
}

#[test]
fn complex_symmetric_exact_papt_equals_ldlt_reconstruction() {
    // Verify the exact algebraic identity P A P^T = L D L^T (unconjugated!) on a mixed 1x1 + 2x2
    // zero-diagonal + breakdown-trap complex-symmetric matrix.
    let c = Complex::new;
    let a = Mat::from_rows([
        [
            c(1.0_f64, 0.0),
            c(0.0, 1.0),
            c(0.2, 0.1),
            c(0.0, 0.5),
            c(-0.3, 0.4),
        ],
        [
            c(0.0, 1.0),
            c(-1.0, 0.0),
            c(0.0, 0.9),
            c(0.7, -0.2),
            c(0.5, -0.1),
        ],
        [
            c(0.2, 0.1),
            c(0.0, 0.9),
            c(0.0, 0.0),
            c(1.2, -0.8),
            c(0.4, 0.6),
        ],
        [
            c(0.0, 0.5),
            c(0.7, -0.2),
            c(1.2, -0.8),
            c(0.0, 0.0),
            c(-0.6, 0.2),
        ],
        [
            c(-0.3, 0.4),
            c(0.5, -0.1),
            c(0.4, 0.6),
            c(-0.6, 0.2),
            c(0.0, 0.0),
        ],
    ]);
    let n = a.nrows();

    let f = ComplexSymmetricLdlt::new(a.view(), Side::Lower).unwrap();
    let ld = f.factors();

    // Assemble explicit unit lower-triangular L and block-diagonal complex-symmetric D.
    let mut l = Mat::<Complex<f64>>::identity(n);
    let mut d = Mat::<Complex<f64>>::zeros(n, n);
    for &(k, w) in f.blocks() {
        let next = k + w;
        for col in k..next {
            for row in next..n {
                l[(row, col)] = ld[(row, col)];
            }
        }
        if w == 1 {
            d[(k, k)] = ld[(k, k)];
        } else {
            d[(k, k)] = ld[(k, k)];
            d[(k + 1, k)] = ld[(k + 1, k)];
            d[(k, k + 1)] = ld[(k + 1, k)];
            d[(k + 1, k + 1)] = ld[(k + 1, k + 1)];
        }
    }

    // Compute L * D * L^T (NO conjugation!).
    let mut l_d = Mat::<Complex<f64>>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let mut sum = Complex::ZERO;
            for k in 0..n {
                sum = Arithmetic::mul_add(l[(i, k)], d[(k, j)], sum);
            }
            l_d[(i, j)] = sum;
        }
    }

    let mut ldlt = Mat::<Complex<f64>>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            let mut sum = Complex::ZERO;
            for k in 0..n {
                sum = Arithmetic::mul_add(l_d[(i, k)], l[(j, k)], sum);
            }
            ldlt[(i, j)] = sum;
        }
    }

    // Compute P * A * P^T using f.pivots().
    let mut papt = a.clone();
    for (i, &p) in f.pivots().iter().enumerate() {
        if p != i {
            for col in 0..n {
                let tmp = papt[(i, col)];
                papt[(i, col)] = papt[(p, col)];
                papt[(p, col)] = tmp;
            }
            for row in 0..n {
                let tmp = papt[(row, i)];
                papt[(row, i)] = papt[(row, p)];
                papt[(row, p)] = tmp;
            }
        }
    }

    let recon_err = max_mat_diff(papt.view(), ldlt.view());
    assert!(
        recon_err < 1e-13,
        "P A P^T vs L D L^T reconstruction error={recon_err:.3e}"
    );
}
