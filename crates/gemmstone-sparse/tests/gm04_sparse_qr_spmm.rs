//! Integration tests for Sprint GM04 Items 2 & 3:
//! - Blocked / elimination-tree column-frontal Householder `SparseQr` (real & complex,
//!   overdetermined 2D/3D grids, `R`-factor extraction, multi-RHS, rank deficiency, workspace reuse)
//! - Parallel `spmm_with_executor` and `spmm_scaled_with_executor` across CSR & CSC
//! - DAG level-set parallel `sptrsv_levels`, `sptrsv_parallel`, and `sptrsv_parallel_multi`

use cauldrun_scheduler::ThreadPool;
use gemmstone_sparse::qr::{SparseQr, SparseQrOptions, SparseQrWorkspace, SymbolicSparseQr};
use gemmstone_sparse::spmv::{spmm_scaled_with_executor, spmm_with_executor, spmv};
use gemmstone_sparse::triangular::{
    sptrsv, sptrsv_levels, sptrsv_parallel, sptrsv_parallel_multi, sptrsv_parallel_scratch_req,
    sptrsv_parallel_with_scratch,
};
use gemmstone_sparse::{
    Accum, Arithmetic, Complex, CompressedMat, ConjTrans, Coo, Diag, Executor, Float, KernelScalar,
    Major, Mat, MemBuffer, MemStack, NumericError, Side, SolveError, VectorView, VectorViewMut,
};

/// Build a tall overdetermined 2D grid least-squares matrix (`rows >= nx * ny`) with
/// per-node diagonal anchors, horizontal/vertical/diagonal stencil rows, and extra local
/// measurements to produce multi-column supernodal fronts and tall frontal blocks.
fn build_2d_grid_overdetermined<T: KernelScalar>(
    nx: usize,
    ny: usize,
    target_rows: usize,
    seed: u64,
    major: Major,
) -> CompressedMat<T> {
    let n = nx * ny;
    assert!(target_rows >= n);

    let mut coo = Coo::<T>::new(target_rows, n);
    let mut row = 0usize;

    let make_val = |idx: usize, salt: u64| -> T {
        let h = (idx as u64)
            .wrapping_mul(6364136223846793005)
            .wrapping_add(salt ^ seed);
        let re = (((h >> 16) & 0xffff) as f64 / 32768.0) - 1.0;
        let im = if T::IS_REAL {
            0.0
        } else {
            (((h >> 32) & 0xffff) as f64 / 32768.0) - 1.0
        };
        T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
    };

    // Anchor rows (one per grid unknown, with diagonal dominance + immediate neighbors).
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let diag = T::from_real_imag(
                T::Real::from_f64(4.5 + (u % 7) as f64 * 0.2),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.35 }),
            );
            coo.push(row, u, diag);

            if x + 1 < nx {
                coo.push(row, u + 1, make_val(u + 1, 11));
            }

            if y + 1 < ny {
                coo.push(row, u + nx, make_val(u + nx, 23));
            }

            row += 1;
        }
    }

    // Horizontal and vertical difference rows.
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;

            if x + 1 < nx && row < target_rows {
                coo.push(row, u, make_val(row, 37) + T::ONE);
                coo.push(row, u + 1, make_val(row, 41) - T::ONE);

                if y + 1 < ny {
                    coo.push(row, u + nx, make_val(row, 43));
                }

                row += 1;
            }

            if y + 1 < ny && row < target_rows {
                coo.push(row, u, make_val(row, 53) + T::ONE);
                coo.push(row, u + nx, make_val(row, 59) - T::ONE);

                if x + 1 < nx {
                    coo.push(row, u + nx + 1, make_val(row, 61));
                }

                row += 1;
            }
        }
    }

    // Fill remaining overdetermined measurement rows with 2x2 cell stencils.
    let mut cell = 0usize;

    while row < target_rows {
        let cx = cell % (nx - 1);
        let cy = (cell / (nx - 1)) % (ny - 1);
        let u00 = cy * nx + cx;
        let u10 = u00 + 1;
        let u01 = u00 + nx;
        let u11 = u01 + 1;

        coo.push(row, u00, make_val(row, 71));
        coo.push(row, u10, make_val(row, 73));
        coo.push(row, u01, make_val(row, 79));
        coo.push(row, u11, make_val(row, 83));

        row += 1;
        cell += 1;
    }

    match major {
        Major::Row => coo.compile_csr().unwrap().0,
        Major::Col => coo.compile_csc().unwrap().0,
    }
}

/// Build a tall overdetermined 3D grid least-squares matrix (`rows >= nx * ny * nz`).
fn build_3d_grid_overdetermined<T: KernelScalar>(
    nx: usize,
    ny: usize,
    nz: usize,
    target_rows: usize,
) -> CompressedMat<T> {
    let n = nx * ny * nz;
    assert!(target_rows >= n);

    let mut coo = Coo::<T>::new(target_rows, n);
    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut row = 0usize;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);
                let d = T::from_real_imag(
                    T::Real::from_f64(5.0 + (u % 5) as f64 * 0.25),
                    T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.4 }),
                );
                coo.push(row, u, d);

                if x + 1 < nx {
                    coo.push(
                        row,
                        idx(x + 1, y, z),
                        T::from_real_imag(
                            T::Real::from_f64(-0.6),
                            T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.2 }),
                        ),
                    );
                }

                if y + 1 < ny {
                    coo.push(
                        row,
                        idx(x, y + 1, z),
                        T::from_real_imag(
                            T::Real::from_f64(0.45),
                            T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.15 }),
                        ),
                    );
                }

                if z + 1 < nz {
                    coo.push(
                        row,
                        idx(x, y, z + 1),
                        T::from_real_imag(
                            T::Real::from_f64(-0.35),
                            T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.3 }),
                        ),
                    );
                }

                row += 1;
            }
        }
    }

    let mut step = 0usize;

    while row < target_rows {
        let x = step % (nx - 1);
        let y = (step / (nx - 1)) % (ny - 1);
        let z = (step / ((nx - 1) * (ny - 1))) % (nz - 1);
        let s = ((step % 11) as f64 + 1.0) * 0.2;

        coo.push(
            row,
            idx(x, y, z),
            T::from_real_imag(
                T::Real::from_f64(1.0 + s),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.25 }),
            ),
        );
        coo.push(
            row,
            idx(x + 1, y, z),
            T::from_real_imag(
                T::Real::from_f64(-0.5 - 0.3 * s),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.2 }),
            ),
        );
        coo.push(
            row,
            idx(x, y + 1, z),
            T::from_real_imag(
                T::Real::from_f64(0.4),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.15 * s }),
            ),
        );
        coo.push(
            row,
            idx(x, y, z + 1),
            T::from_real_imag(
                T::Real::from_f64(-0.7 + 0.1 * s),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.1 }),
            ),
        );

        row += 1;
        step += 1;
    }

    coo.compile_csc().unwrap().0
}

/// Compute `||A^H (A x - b)||_2 / (||A||_F * ||b||_2)`.
fn normal_equation_rel_residual<T: KernelScalar>(a: &CompressedMat<T>, x: &[T], b: &[T]) -> f64 {
    let (m, n) = a.shape();
    let mut r = b.to_vec();

    spmv(
        a.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -T::ONE,
    )
    .unwrap();

    // r now holds `b - A x`; multiply by `A^H`.
    let mut g = vec![T::ZERO; n];

    spmv(
        a.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&r),
        VectorViewMut::from_slice(&mut g),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let norm_g = g
        .iter()
        .map(|v| {
            let a = v.abs().to_f64();
            a * a
        })
        .sum::<f64>()
        .sqrt();
    let norm_a = a
        .values()
        .iter()
        .map(|v| {
            let a = v.abs().to_f64();
            a * a
        })
        .sum::<f64>()
        .sqrt();
    let norm_b = b
        .iter()
        .map(|v| {
            let a = v.abs().to_f64();
            a * a
        })
        .sum::<f64>()
        .sqrt();

    assert_eq!(r.len(), m);
    norm_g / (norm_a * norm_b).max(1e-30)
}

/// Verify `R^H R ≈ P^T A^H A P` in Frobenius norm and check `R` is strictly upper triangular.
fn assert_r_factor_matches_gram<T: KernelScalar>(a: &CompressedMat<T>, qr: &SparseQr<T>, tol: f64) {
    let n = a.ncols();
    let r_mat = qr.r_factor();
    assert_eq!(r_mat.shape(), (n, n));

    for (row, col, _) in r_mat.iter() {
        assert!(
            row <= col,
            "R must be upper triangular, found ({row}, {col})"
        );
    }

    let a_dense = a.to_dense();
    let r_dense = r_mat.to_dense();
    let perm = qr.col_perm();

    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for i in 0..n {
        let orig_i = perm[i];

        for j in 0..n {
            let orig_j = perm[j];
            let mut rhr = T::ZERO;
            let k_end = i.min(j) + 1;

            for k in 0..k_end {
                rhr += r_dense[(k, i)].conj() * r_dense[(k, j)];
            }

            let mut aha = T::ZERO;

            for row in 0..a.nrows() {
                aha += a_dense[(row, orig_i)].conj() * a_dense[(row, orig_j)];
            }

            let d = (rhr - aha).abs().to_f64();
            let rf = aha.abs().to_f64();
            diff_sq += d * d;
            ref_sq += rf * rf;
        }
    }

    let rel_err = diff_sq.sqrt() / ref_sq.sqrt().max(1e-30);
    assert!(
        rel_err < tol,
        "R^H R != P^T A^H A P: rel_err={rel_err:e}, tol={tol:e}"
    );
}

fn check_sparse_qr_grid<T: KernelScalar>(
    a: &CompressedMat<T>,
    tol_normal: f64,
    tol_gram: f64,
    nrhs: usize,
) {
    let (m, n) = a.shape();
    let sym = SymbolicSparseQr::from_matrix(a.as_view()).unwrap();
    assert!(sym.num_fronts() >= 1);

    let qr = SparseQr::factor_with_symbolic(a.as_view(), &sym).unwrap();
    assert_eq!(qr.nrows(), m);
    assert_eq!(qr.ncols(), n);
    assert_eq!(qr.rank(), n);
    assert!(qr.is_full_rank());
    assert!(qr.num_reflectors() >= n);

    assert_r_factor_matches_gram(a, &qr, tol_gram);

    // Non-consistent RHS (does not lie in range(A)) to test true least-squares optimality.
    let b: Vec<T> = (0..m)
        .map(|i| {
            let re = ((i * 17 + 3) % 29) as f64 * 0.1 - 1.3;
            let im = if T::IS_REAL {
                0.0
            } else {
                ((i * 13 + 5) % 23) as f64 * 0.1 - 1.1
            };
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        })
        .collect();

    let mut x = vec![T::ZERO; n];
    let res_norm = qr.solve_into(&b, &mut x).unwrap();
    assert!(res_norm.is_finite());

    let rel_normal = normal_equation_rel_residual(a, &x, &b);
    assert!(
        rel_normal < tol_normal,
        "normal equation residual too large: {rel_normal:e} (tol={tol_normal:e})"
    );

    // Check `||A x - b||_2` matches the reported residual norm.
    let mut diff = b.clone();
    spmv(
        a.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut diff),
        Accum::Add,
        -T::ONE,
    )
    .unwrap();
    let direct_norm = diff
        .iter()
        .map(|v| {
            let mag = v.abs().to_f64();
            mag * mag
        })
        .sum::<f64>()
        .sqrt();
    let res_rel_err = (res_norm.to_f64() - direct_norm).abs() / direct_norm.max(1.0);
    assert!(
        res_rel_err < tol_gram,
        "reported residual norm {} vs direct {}",
        res_norm.to_f64(),
        direct_norm
    );

    // Multi-RHS solve (both `solve_multi_rhs` and `solve_multi_rhs_into`).
    let rhs_mat = Mat::from_fn(m, nrhs, |r, c| {
        let re = (((r * 19 + c * 7 + 1) % 31) as f64) * 0.08 - 1.2;
        let im = if T::IS_REAL {
            0.0
        } else {
            (((r * 11 + c * 5 + 3) % 29) as f64) * 0.08 - 1.1
        };
        T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
    });

    let x_multi = qr.solve_multi_rhs(rhs_mat.view()).unwrap();
    let mut x_into = Mat::<T>::zeros(n, nrhs);
    qr.solve_multi_rhs_into(rhs_mat.view(), x_into.view_mut())
        .unwrap();

    for c in 0..nrhs {
        let col_b: Vec<T> = (0..m).map(|r| rhs_mat[(r, c)]).collect();
        let col_x_ref = qr.solve(&col_b).unwrap();
        let col_x_multi: Vec<T> = (0..n).map(|r| x_multi[(r, c)]).collect();

        let rel_c = normal_equation_rel_residual(a, &col_x_multi, &col_b);
        assert!(
            rel_c < tol_normal,
            "multi-RHS col {c} normal residual={rel_c:e}"
        );

        for r in 0..n {
            let d1 = (x_multi[(r, c)] - col_x_ref[r]).abs().to_f64();
            let d2 = (x_into[(r, c)] - col_x_ref[r]).abs().to_f64();
            assert!(
                d1 < tol_gram,
                "multi vs single mismatch at ({r},{c}): {d1:e}"
            );
            assert!(
                d2 < tol_gram,
                "into vs single mismatch at ({r},{c}): {d2:e}"
            );
        }
    }
}

#[test]
fn sparse_qr_blocked_householder_2d_and_3d_grids_all_scalars() {
    let a_2d_f64 = build_2d_grid_overdetermined::<f64>(8, 8, 200, 1, Major::Col);
    check_sparse_qr_grid(&a_2d_f64, 1e-12, 1e-12, 8);

    let a_2d_big_f64 = build_2d_grid_overdetermined::<f64>(10, 10, 400, 2, Major::Row);
    check_sparse_qr_grid(&a_2d_big_f64, 1e-12, 1e-12, 6);

    let a_2d_f32 = build_2d_grid_overdetermined::<f32>(8, 8, 200, 3, Major::Col);
    check_sparse_qr_grid(&a_2d_f32, 1e-4, 5e-4, 6);

    let a_2d_c64 = build_2d_grid_overdetermined::<Complex<f64>>(8, 8, 200, 4, Major::Row);
    check_sparse_qr_grid(&a_2d_c64, 1e-12, 1e-12, 8);

    let a_2d_c32 = build_2d_grid_overdetermined::<Complex<f32>>(8, 8, 200, 5, Major::Col);
    check_sparse_qr_grid(&a_2d_c32, 1e-4, 5e-4, 6);

    let a_3d_f64 = build_3d_grid_overdetermined::<f64>(4, 4, 4, 256);
    check_sparse_qr_grid(&a_3d_f64, 1e-12, 1e-12, 6);

    let a_3d_c64 = build_3d_grid_overdetermined::<Complex<f64>>(4, 4, 4, 256);
    check_sparse_qr_grid(&a_3d_c64, 1e-12, 1e-12, 6);
}

#[test]
fn sparse_qr_rank_deficiency_detection_and_r_extraction() {
    let m = 120usize;
    let n = 40usize;
    let base = build_2d_grid_overdetermined::<f64>(8, 5, m, 99, Major::Col);
    let base_dense = base.to_dense();

    // Make 3 columns linearly dependent on earlier columns (`col 10 = col 0`,
    // `col 25 = 2 * col 3 - 0.5 * col 4`, `col 39 = 0`), yielding exact rank `n - 3 = 37`.
    let mut coo = Coo::<f64>::new(m, n);

    for r in 0..m {
        for c in 0..n {
            let val = if c == 10 {
                base_dense[(r, 0)]
            } else if c == 25 {
                2.0 * base_dense[(r, 3)] - 0.5 * base_dense[(r, 4)]
            } else if c == 39 {
                0.0
            } else {
                base_dense[(r, c)]
            };

            if val != 0.0 {
                coo.push(r, c, val);
            }
        }
    }

    let mat = coo.compile_csc().unwrap().0;

    // Default `factor` / `new` rejects rank-deficient input with exact rank count.
    let err = SparseQr::factor(mat.as_view()).unwrap_err();
    assert_eq!(
        err,
        SolveError::Numeric(NumericError::RankDeficient {
            rank: 37,
            expected: 40,
        })
    );

    // Rank-revealing factorization succeeds and reports exact rank + consistent `R` factor.
    let qr_rr = SparseQr::factor_rank_revealing(mat.as_view()).unwrap();
    assert_eq!(qr_rr.rank(), 37);
    assert!(!qr_rr.is_full_rank());
    assert!(qr_rr.rank_tolerance() > 0.0);
    assert_r_factor_matches_gram(&mat, &qr_rr, 1e-12);

    // Solving a rank-deficient factor returns `RankDeficient`.
    let rhs = vec![1.0_f64; m];
    assert_eq!(
        qr_rr.solve(&rhs),
        Err(SolveError::Numeric(NumericError::RankDeficient {
            rank: 37,
            expected: 40,
        }))
    );

    let rhs_mat = Mat::<f64>::ones(m, 3);
    assert_eq!(
        qr_rr.solve_multi_rhs(rhs_mat.view()),
        Err(SolveError::Numeric(NumericError::RankDeficient {
            rank: 37,
            expected: 40,
        }))
    );

    // Explicit `rank_tolerance` option detects a tiny diagonal entry.
    let mut diag_coo = Coo::<f64>::new(6, 4);
    diag_coo.push(0, 0, 10.0);
    diag_coo.push(1, 1, 5.0);
    diag_coo.push(2, 2, 1e-6);
    diag_coo.push(3, 3, 2.0);
    diag_coo.push(4, 0, 1.0);
    diag_coo.push(5, 3, -1.0);
    let diag_mat = diag_coo.compile_csr().unwrap().0;

    let opts = SparseQrOptions::default()
        .with_rank_tolerance(1e-3)
        .with_allow_rank_deficient(true);
    let qr_tol = SparseQr::factor_with_options(diag_mat.as_view(), opts).unwrap();
    assert_eq!(qr_tol.rank(), 3);
    assert!(!qr_tol.is_full_rank());
    assert!((qr_tol.rank_tolerance() - 1e-3).abs() <= f64::EPSILON);
}

#[test]
fn sparse_qr_workspace_reuses_symbolic_and_numeric_buffers() {
    let base = build_2d_grid_overdetermined::<f64>(8, 8, 200, 17, Major::Row);
    let pattern = base.pattern().clone();
    let sym = SymbolicSparseQr::analyze(&pattern).unwrap();
    let mut ws = SparseQrWorkspace::<f64>::new();
    assert!(ws.current().is_none());

    let b: Vec<f64> = (0..200)
        .map(|i| ((i * 7 + 1) % 19) as f64 * 0.2 - 1.5)
        .collect();

    for round in 0..4usize {
        let mut mat = base.clone();
        let shift = 1.0 + 0.35 * (round as f64);

        for (idx, val) in mat.values_mut().iter_mut().enumerate() {
            *val = *val * shift
                + if idx.is_multiple_of(13) {
                    0.1 * (round as f64)
                } else {
                    0.0
                };
        }

        let qr = ws.factor_with_symbolic(mat.as_view(), &sym).unwrap();
        assert_eq!(qr.rank(), 64);
        assert!(qr.is_full_rank());

        let x = qr.solve(&b).unwrap();
        let rel = normal_equation_rel_residual(&mat, &x, &b);
        assert!(rel < 1e-12, "round {round}: normal residual={rel:e}");
        assert!(ws.current().is_some());
    }

    // Zeroing all numeric entries makes factorization fail and invalidates `ws.current()`.
    let mut zero_mat = base.clone();
    zero_mat.fill_zero();
    assert!(matches!(
        ws.factor_with_symbolic(zero_mat.as_view(), &sym),
        Err(SolveError::Numeric(NumericError::RankDeficient {
            rank: 0,
            expected: 64
        }))
    ));
    assert!(ws.current().is_none());

    // Subsequent valid update recovers cleanly.
    let qr = ws.factor_with_symbolic(base.as_view(), &sym).unwrap();
    assert_eq!(qr.rank(), 64);
    assert!(ws.current().is_some());
}

/// Build a rectangular sparse matrix with enough nonzeros (`~16 * rows`) so `nnz * nrhs`
/// exceeds `PARALLEL_SPMM_MIN_WORK` (`32_768`) even at `nrhs = 4` and genuinely exercises
/// multi-lane parallel SpMM.
fn build_parallel_spmm_matrix<T: KernelScalar>(
    nrows: usize,
    ncols: usize,
    major: Major,
) -> CompressedMat<T> {
    let mut coo = Coo::<T>::new(nrows, ncols);

    for r in 0..nrows {
        for step in 0..16usize {
            let c = (r * 7 + step * 37 + step * step) % ncols;
            let re = (((r + step * 3) % 17) as f64 - 8.0) * 0.125;
            let im = if T::IS_REAL {
                0.0
            } else {
                (((r * 3 + step * 5) % 19) as f64 - 9.0) * 0.125
            };
            let v = T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im));

            if v != T::ZERO {
                coo.push(r, c, v);
            }
        }
    }

    match major {
        Major::Row => coo.compile_csr().unwrap().0,
        Major::Col => coo.compile_csc().unwrap().0,
    }
}

fn check_parallel_spmm_suite<T: KernelScalar>(tol: f64) {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();
    let nrows = 600usize;
    let ncols = 520usize;

    let alpha = T::from_real_imag(
        T::Real::from_f64(1.35),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.65 }),
    );
    let beta = T::from_real_imag(
        T::Real::from_f64(-0.45),
        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.85 }),
    );

    for major in [Major::Row, Major::Col] {
        let a = build_parallel_spmm_matrix::<T>(nrows, ncols, major);

        for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let (op_rows, op_cols) = match trans {
                ConjTrans::NoTrans => (nrows, ncols),
                ConjTrans::Trans | ConjTrans::ConjTrans => (ncols, nrows),
            };

            // Exercise narrow (`nrhs = 4`), wide (`nrhs = 10`), and row-major (`nrhs = 8`) panels.
            for &(nrhs, row_major) in &[(4usize, false), (10usize, false), (8usize, true)] {
                let x = if row_major {
                    Mat::from_fn_row_major(op_cols, nrhs, |r, c| {
                        let re = (((r * 5 + c * 11) % 23) as f64 - 11.0) * 0.1;
                        let im = if T::IS_REAL {
                            0.0
                        } else {
                            (((r * 3 + c * 7) % 19) as f64 - 9.0) * 0.1
                        };
                        T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
                    })
                } else {
                    Mat::from_fn(op_cols, nrhs, |r, c| {
                        let re = (((r * 5 + c * 11) % 23) as f64 - 11.0) * 0.1;
                        let im = if T::IS_REAL {
                            0.0
                        } else {
                            (((r * 3 + c * 7) % 19) as f64 - 9.0) * 0.1
                        };
                        T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
                    })
                };

                let y_init = if row_major {
                    Mat::from_fn_row_major(op_rows, nrhs, |r, c| {
                        let re = (((r * 13 + c * 3) % 17) as f64 - 8.0) * 0.15;
                        let im = if T::IS_REAL {
                            0.0
                        } else {
                            (((r * 7 + c * 5) % 13) as f64 - 6.0) * 0.15
                        };
                        T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
                    })
                } else {
                    Mat::from_fn(op_rows, nrhs, |r, c| {
                        let re = (((r * 13 + c * 3) % 17) as f64 - 8.0) * 0.15;
                        let im = if T::IS_REAL {
                            0.0
                        } else {
                            (((r * 7 + c * 5) % 13) as f64 - 6.0) * 0.15
                        };
                        T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
                    })
                };

                for accum in [Accum::Replace, Accum::Add] {
                    let mut y_seq = y_init.clone();
                    let mut y_par = y_init.clone();

                    spmm_with_executor(
                        a.as_view(),
                        trans,
                        x.view(),
                        y_seq.view_mut(),
                        accum,
                        alpha,
                        Executor::Seq,
                    )
                    .unwrap();
                    spmm_with_executor(
                        a.as_view(),
                        trans,
                        x.view(),
                        y_par.view_mut(),
                        accum,
                        alpha,
                        par_exec,
                    )
                    .unwrap();

                    for r in 0..op_rows {
                        for c in 0..nrhs {
                            let err = (y_par[(r, c)] - y_seq[(r, c)]).abs().to_f64();
                            assert!(
                                err <= tol,
                                "spmm mismatch major={major:?} trans={trans:?} accum={accum:?} \
                                 nrhs={nrhs} rm={row_major} at ({r},{c}): err={err:e}"
                            );
                        }
                    }
                }

                // Test `spmm_scaled_with_executor` for `beta = 0`, `beta = 1`, and general `beta`.
                for test_beta in [T::ZERO, T::ONE, beta] {
                    let mut y_seq = y_init.clone();
                    let mut y_par = y_init.clone();

                    spmm_scaled_with_executor(
                        a.as_view(),
                        trans,
                        x.view(),
                        y_seq.view_mut(),
                        alpha,
                        test_beta,
                        Executor::Seq,
                    )
                    .unwrap();
                    spmm_scaled_with_executor(
                        a.as_view(),
                        trans,
                        x.view(),
                        y_par.view_mut(),
                        alpha,
                        test_beta,
                        par_exec,
                    )
                    .unwrap();

                    for r in 0..op_rows {
                        for c in 0..nrhs {
                            let err = (y_par[(r, c)] - y_seq[(r, c)]).abs().to_f64();
                            assert!(
                                err <= tol,
                                "spmm_scaled mismatch major={major:?} trans={trans:?} \
                                 beta={test_beta:?} at ({r},{c}): err={err:e}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn parallel_spmm_matches_seq_across_csr_csc_real_complex() {
    check_parallel_spmm_suite::<f64>(1e-13);
    check_parallel_spmm_suite::<f32>(1e-5);
    check_parallel_spmm_suite::<Complex<f64>>(1e-13);
    check_parallel_spmm_suite::<Complex<f32>>(1e-5);
}

/// Build a `nx × ny` 2D grid matrix storing both lower and upper triangles (with diagonally
/// dominant pivots) so `sptrsv` tests verify opposite-triangle ignoring AND wide DAG level sets.
fn build_grid_triangular_matrix<T: KernelScalar>(
    nx: usize,
    ny: usize,
    major: Major,
) -> CompressedMat<T> {
    let n = nx * ny;
    let mut coo = Coo::<T>::new(n, n);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let diag = T::from_real_imag(
                T::Real::from_f64(6.0 + (u % 5) as f64 * 0.4),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.75 }),
            );
            coo.push(u, u, diag);

            // Strict lower neighbors (c < u) and strict upper neighbors (c > u).
            if x > 0 {
                coo.push(
                    u,
                    u - 1,
                    T::from_real_imag(
                        T::Real::from_f64(-0.4),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.2 }),
                    ),
                );
            }

            if y > 0 {
                coo.push(
                    u,
                    u - nx,
                    T::from_real_imag(
                        T::Real::from_f64(-0.35),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.15 }),
                    ),
                );
            }

            if x + 1 < nx {
                coo.push(
                    u,
                    u + 1,
                    T::from_real_imag(
                        T::Real::from_f64(0.3),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.25 }),
                    ),
                );
            }

            if y + 1 < ny {
                coo.push(
                    u,
                    u + nx,
                    T::from_real_imag(
                        T::Real::from_f64(0.25),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.1 }),
                    ),
                );
            }
        }
    }

    match major {
        Major::Row => coo.compile_csr().unwrap().0,
        Major::Col => coo.compile_csc().unwrap().0,
    }
}

fn check_parallel_sptrsv_suite<T: KernelScalar>(tol: f64) {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();
    let (nx, ny) = (16usize, 16usize);
    let n = nx * ny;

    let rhs_base: Vec<T> = (0..n)
        .map(|i| {
            let re = ((i * 13 + 7) % 29) as f64 * 0.1 - 1.4;
            let im = if T::IS_REAL {
                0.0
            } else {
                ((i * 11 + 3) % 23) as f64 * 0.1 - 1.1
            };
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        })
        .collect();

    for major in [Major::Row, Major::Col] {
        let a = build_grid_triangular_matrix::<T>(nx, ny, major);

        for side in [Side::Lower, Side::Upper] {
            for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let sched = sptrsv_levels(a.pattern(), side, trans).unwrap();
                assert_eq!(sched.nrows(), n);
                assert_eq!(sched.side(), side);
                assert_eq!(sched.trans(), trans);
                assert!(
                    sched.max_level_width() >= 16,
                    "2D 16x16 grid should expose wide wavefront levels, got {}",
                    sched.max_level_width()
                );
                assert_eq!(sched.level_nodes().len(), n);

                let req = sptrsv_parallel_scratch_req::<T>(&sched);
                let mut scratch_buf = MemBuffer::new(req);

                for diag in [Diag::NonUnit, Diag::Unit] {
                    let mut x_seq = rhs_base.clone();
                    let mut x_par = rhs_base.clone();
                    let mut x_scratch = rhs_base.clone();

                    sptrsv(
                        a.as_view(),
                        side,
                        diag,
                        trans,
                        VectorViewMut::from_slice(&mut x_seq),
                    )
                    .unwrap();
                    sptrsv_parallel(
                        a.as_view(),
                        &sched,
                        diag,
                        trans,
                        VectorViewMut::from_slice(&mut x_par),
                        par_exec,
                    )
                    .unwrap();
                    sptrsv_parallel_with_scratch(
                        a.as_view(),
                        &sched,
                        diag,
                        trans,
                        VectorViewMut::from_slice(&mut x_scratch),
                        par_exec,
                        MemStack::new(&mut scratch_buf),
                    )
                    .unwrap();

                    for i in 0..n {
                        let e1 = (x_par[i] - x_seq[i]).abs().to_f64();
                        let e2 = (x_scratch[i] - x_seq[i]).abs().to_f64();
                        assert!(
                            e1 <= tol && e2 <= tol,
                            "sptrsv_parallel mismatch major={major:?} side={side:?} \
                             trans={trans:?} diag={diag:?} i={i}: e1={e1:e}, e2={e2:e}"
                        );
                    }

                    // Multi-RHS parallel solve across column-major (`nrhs = 2, 6`) and
                    // row-major (`nrhs = 5`) layouts.
                    for &(nrhs, row_major) in &[(2usize, false), (6usize, false), (5usize, true)] {
                        let b_multi = if row_major {
                            Mat::from_fn_row_major(n, nrhs, |r, c| {
                                let scale = T::Real::from_f64(1.0 + 0.25 * (c as f64));
                                rhs_base[(r + c * 7) % n].scale(scale)
                            })
                        } else {
                            Mat::from_fn(n, nrhs, |r, c| {
                                let scale = T::Real::from_f64(1.0 + 0.25 * (c as f64));
                                rhs_base[(r + c * 7) % n].scale(scale)
                            })
                        };

                        let mut x_multi = b_multi.clone();
                        sptrsv_parallel_multi(
                            a.as_view(),
                            &sched,
                            diag,
                            trans,
                            x_multi.view_mut(),
                            par_exec,
                        )
                        .unwrap();

                        for c in 0..nrhs {
                            let mut ref_col: Vec<T> = (0..n).map(|r| b_multi[(r, c)]).collect();
                            sptrsv(
                                a.as_view(),
                                side,
                                diag,
                                trans,
                                VectorViewMut::from_slice(&mut ref_col),
                            )
                            .unwrap();

                            for r in 0..n {
                                let err = (x_multi[(r, c)] - ref_col[r]).abs().to_f64();
                                assert!(
                                    err <= tol,
                                    "sptrsv_parallel_multi mismatch major={major:?} side={side:?} \
                                     trans={trans:?} diag={diag:?} nrhs={nrhs} rm={row_major} \
                                     at ({r},{c}): err={err:e}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn parallel_sptrsv_level_sets_match_seq_all_variants() {
    check_parallel_sptrsv_suite::<f64>(1e-13);
    check_parallel_sptrsv_suite::<f32>(1e-5);
    check_parallel_sptrsv_suite::<Complex<f64>>(1e-13);
    check_parallel_sptrsv_suite::<Complex<f32>>(1e-5);
}

#[test]
fn sptrsv_levels_guards_and_edge_cases() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    // Diagonal matrix: single DAG level of full width `n`.
    let n = 32usize;
    let mut diag_coo = Coo::<f64>::new(n, n);

    for i in 0..n {
        diag_coo.push(i, i, 2.0 + i as f64);
    }

    let diag_csr = diag_coo.compile_csr().unwrap().0;
    let diag_csc = diag_csr.to_csc().unwrap();
    let sched = sptrsv_levels(diag_csr.pattern(), Side::Lower, ConjTrans::NoTrans).unwrap();
    assert_eq!(sched.num_levels(), 1);
    assert_eq!(sched.max_level_width(), n);

    // Mismatched `trans` returns `SymbolicMismatch`.
    let mut rhs = vec![1.0_f64; n];
    assert_eq!(
        sptrsv_parallel(
            diag_csr.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::Trans,
            VectorViewMut::from_slice(&mut rhs),
            par_exec,
        ),
        Err(SolveError::SymbolicMismatch)
    );

    // Mismatched storage orientation (`CSC` vs `CSR` schedule) returns `SymbolicMismatch`.
    assert_eq!(
        sptrsv_parallel(
            diag_csc.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            VectorViewMut::from_slice(&mut rhs),
            par_exec,
        ),
        Err(SolveError::SymbolicMismatch)
    );

    // Mismatched dimension returns `DimensionMismatch`.
    let mut small_rhs = vec![1.0_f64; n - 1];
    assert_eq!(
        sptrsv_parallel(
            diag_csr.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            VectorViewMut::from_slice(&mut small_rhs),
            par_exec,
        ),
        Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (n - 1, 1),
        })
    );

    // Zero diagonal returns `NumericError::Singular`.
    let mut singular_mat = diag_csr.clone();
    singular_mat.values_mut()[7] = 0.0;
    assert_eq!(
        sptrsv_parallel(
            singular_mat.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            VectorViewMut::from_slice(&mut rhs),
            par_exec,
        ),
        Err(SolveError::singular(7))
    );

    // Multi-RHS guard checks for mismatched `trans` and mismatched row count.
    let mut rhs_multi = Mat::<f64>::ones(n, 3);
    assert_eq!(
        sptrsv_parallel_multi(
            diag_csr.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::ConjTrans,
            rhs_multi.view_mut(),
            par_exec,
        ),
        Err(SolveError::SymbolicMismatch)
    );

    let mut bad_multi = Mat::<f64>::ones(n - 2, 3);
    assert_eq!(
        sptrsv_parallel_multi(
            diag_csr.as_view(),
            &sched,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            bad_multi.view_mut(),
            par_exec,
        ),
        Err(SolveError::DimensionMismatch {
            expected: (n, 3),
            actual: (n - 2, 3),
        })
    );
}
