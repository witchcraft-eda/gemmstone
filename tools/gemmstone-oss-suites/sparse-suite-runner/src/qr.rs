//! Rectangular sparse QR test suite (consistent, least-squares, multi-RHS, and refactor).

use gemmstone::sparse::{
    CompressedMat, ConjTrans, SolveError, SparseQr, SparseQrOptions, SparseQrWorkspace,
    SymbolicSparseQr, compressed_norm_1, spmv,
};
use gemmstone::{Accum, Complex, KernelScalar, Mat, VectorView, VectorViewMut};

use crate::Stats;

pub(crate) trait TestScalar: KernelScalar<Real = f64> {
    fn from_re_im(re: f64, im: f64) -> Self;
}

impl TestScalar for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
}

impl TestScalar for Complex<f64> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::new(re, im)
    }
}

fn vec_norm_2<T: KernelScalar<Real = f64>>(v: &[T]) -> f64 {
    let mut acc = 0.0_f64;
    for &x in v {
        acc = acc.hypot(x.abs());
    }
    acc
}

pub(crate) fn test_sparse_qr<T: TestScalar>(
    name: &str,
    mat: &CompressedMat<T, u32>,
    is_complex: bool,
    stats: &mut Stats,
) {
    let m = mat.nrows();
    let n = mat.ncols();

    if m == 0 || n == 0 {
        // Degenerate zero-dimension SuiteSparse matrices (a01, a04, a10): ensure analyze/factor
        // handles or cleanly rejects without panicking.
        match SymbolicSparseQr::analyze(mat.pattern()) {
            Ok(sym) => {
                let mut ws = SparseQrWorkspace::<T>::new();
                match ws.factor_with_symbolic_options(
                    mat.as_view(),
                    &sym,
                    SparseQrOptions::rank_revealing(),
                ) {
                    Ok(qr) => {
                        if qr.rank() <= n {
                            stats.qr_pass += 1;
                        } else {
                            stats.qr_fail += 1;
                            stats
                                .failures
                                .push(format!("[QR] {name}: invalid rank {}", qr.rank()));
                        }
                    }
                    Err(SolveError::DimensionMismatch { .. }) => stats.qr_pass += 1,
                    Err(e) => {
                        stats.qr_fail += 1;
                        stats
                            .failures
                            .push(format!("[QR empty] {name} ({m}x{n}): {e:?}"));
                    }
                }
            }
            Err(SolveError::DimensionMismatch { .. }) => stats.qr_pass += 1,
            Err(e) => {
                stats.qr_fail += 1;
                stats
                    .failures
                    .push(format!("[QR analyze empty] {name} ({m}x{n}): {e:?}"));
            }
        }
        return;
    }

    let sym = match SymbolicSparseQr::analyze(mat.pattern()) {
        Ok(s) => s,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR analyze] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let mut ws = SparseQrWorkspace::<T>::new();
    let qr = match ws.factor_with_symbolic_options(
        mat.as_view(),
        &sym,
        SparseQrOptions::rank_revealing(),
    ) {
        Ok(q) => q,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR factor] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let r_mat = qr.r_factor();
    if r_mat.nrows() != n || r_mat.ncols() != n || qr.rank() > n {
        stats.qr_fail += 1;
        stats.failures.push(format!(
            "[QR metadata] {name} ({m}x{n}): rank={}, r={}x{}",
            qr.rank(),
            r_mat.nrows(),
            r_mat.ncols()
        ));
        return;
    }

    if !qr.is_full_rank() {
        // Verify default strict factorization reports RankDeficient.
        match SparseQr::factor(mat.as_view()) {
            Err(SolveError::Numeric(gemmstone::NumericError::RankDeficient { .. })) => {
                stats.qr_rank_def += 1;
            }
            other => {
                stats.qr_fail += 1;
                stats.failures.push(format!(
                    "[QR rank-def] {name} ({m}x{n}, rank={}): strict factor returned {:?}",
                    qr.rank(),
                    other.map(|q| q.rank())
                ));
            }
        }
        return;
    }

    let a_norm = compressed_norm_1(mat.as_view()).unwrap_or(1.0).max(1e-30);
    let x_true: Vec<T> = (0..n)
        .map(|i| {
            let re = 1.0 + ((i % 11) as f64 - 5.0) * 0.13;
            let im = if is_complex {
                ((i % 7) as f64 - 3.0) * 0.09
            } else {
                0.0
            };
            T::from_re_im(re, im)
        })
        .collect();

    // 1. Consistent RHS: b = A * x_true.
    let mut b = vec![T::ZERO; m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let mut x = vec![T::ZERO; n];
    let res_norm = match qr.solve_into(&b, &mut x) {
        Ok(rn) => rn,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR solve] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let mut ax = vec![T::ZERO; m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let r_vec: Vec<T> = (0..m).map(|i| ax[i] - b[i]).collect();
    let r_norm_direct = vec_norm_2(&r_vec);
    let x_norm = vec_norm_2(&x);
    let b_norm = vec_norm_2(&b);
    let rel_exact = r_norm_direct / (a_norm * x_norm + b_norm).max(f64::MIN_POSITIVE);

    if !rel_exact.is_finite() || rel_exact > 1e-8 || !res_norm.is_finite() {
        stats.qr_fail += 1;
        stats.failures.push(format!(
            "[QR consistent] {name} ({m}x{n}): rel_exact={rel_exact:.2e}, res_norm={res_norm:.2e}"
        ));
        return;
    }

    // 2. Overdetermined least-squares RHS: b_ls = A * x_true + noise; check A^H (A x - b) = 0.
    let b_ls: Vec<T> = (0..m)
        .map(|i| {
            let re = (((i * 17 + 3) % 23) as f64 - 11.0) * 0.05;
            let im = if is_complex {
                (((i * 13 + 5) % 19) as f64 - 9.0) * 0.04
            } else {
                0.0
            };
            b[i] + T::from_re_im(re, im)
        })
        .collect();

    let mut x_ls = vec![T::ZERO; n];
    let ls_res_norm = match qr.solve_into(&b_ls, &mut x_ls) {
        Ok(rn) => rn,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR LS solve] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let mut ax_ls = vec![T::ZERO; m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_ls),
        VectorViewMut::from_slice(&mut ax_ls),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let r_ls: Vec<T> = (0..m).map(|i| ax_ls[i] - b_ls[i]).collect();
    let r_ls_norm = vec_norm_2(&r_ls);

    let mut ahr = vec![T::ZERO; n];
    spmv(
        mat.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&r_ls),
        VectorViewMut::from_slice(&mut ahr),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let ahr_norm = vec_norm_2(&ahr);
    let ls_scale = (a_norm * (r_ls_norm + a_norm * vec_norm_2(&x_ls) + vec_norm_2(&b_ls)))
        .max(f64::MIN_POSITIVE);
    let normal_rel = ahr_norm / ls_scale;
    let res_norm_err = (ls_res_norm - r_ls_norm).abs() / (r_ls_norm + vec_norm_2(&b_ls) + 1.0);

    if !normal_rel.is_finite() || normal_rel > 1e-8 || res_norm_err > 1e-7 {
        stats.qr_fail += 1;
        stats.failures.push(format!(
            "[QR LS normal] {name} ({m}x{n}): normal_rel={normal_rel:.2e}, res_norm_err={res_norm_err:.2e}"
        ));
        return;
    }

    stats.qr_pass += 1;

    // 3. Multi-RHS Compact-WY solve (`nrhs = 4`).
    let nrhs = 4usize;
    let mut rhs_mat = Mat::<T>::zeros(m, nrhs);

    for col in 0..nrhs {
        for row in 0..m {
            let scale = 1.0 + 0.25 * (col as f64);
            rhs_mat[(row, col)] = if col.is_multiple_of(2) {
                b[row].scale(scale)
            } else {
                b_ls[row].scale(scale)
            };
        }
    }

    match qr.solve_multi_rhs(rhs_mat.view()) {
        Ok(x_multi) => {
            let mut max_diff = 0.0_f64;

            for col in 0..nrhs {
                let scale = 1.0 + 0.25 * (col as f64);
                let expected = if col.is_multiple_of(2) { &x } else { &x_ls };
                let mut diff = 0.0_f64;
                let mut ref_n = 0.0_f64;

                for row in 0..n {
                    let exp = expected[row].scale(scale);
                    diff = diff.hypot((x_multi[(row, col)] - exp).abs());
                    ref_n = ref_n.hypot(exp.abs());
                }

                max_diff = max_diff.max(diff / ref_n.max(1.0));
            }

            if max_diff < 1e-9 {
                stats.qr_multi_rhs_pass += 1;
            } else {
                stats.qr_fail += 1;
                stats.failures.push(format!(
                    "[QR multi-RHS] {name} ({m}x{n}): max_diff={max_diff:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR multi-RHS] {name} ({m}x{n}): {e:?}"));
        }
    }

    // 4. Warm workspace refactor on scaled matrix `1.07 * A`.
    let mut mat2 = mat.clone();
    for val in mat2.values_mut() {
        *val = val.scale(1.07);
    }

    let mut b2 = vec![T::ZERO; m];
    spmv(
        mat2.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b2),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    match ws.factor_with_symbolic_options(mat2.as_view(), &sym, SparseQrOptions::rank_revealing()) {
        Ok(qr2) => {
            let mut x2 = vec![T::ZERO; n];
            match qr2.solve_into(&b2, &mut x2) {
                Ok(_) => {
                    let mut ax2 = vec![T::ZERO; m];
                    spmv(
                        mat2.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(&x2),
                        VectorViewMut::from_slice(&mut ax2),
                        Accum::Replace,
                        T::ONE,
                    )
                    .unwrap();

                    let r2: Vec<T> = (0..m).map(|i| ax2[i] - b2[i]).collect();
                    let rel2 = vec_norm_2(&r2)
                        / (1.07 * a_norm * vec_norm_2(&x2) + vec_norm_2(&b2))
                            .max(f64::MIN_POSITIVE);

                    if rel2.is_finite() && rel2 < 1e-8 {
                        stats.qr_refactor_pass += 1;
                    } else {
                        stats.qr_fail += 1;
                        stats
                            .failures
                            .push(format!("[QR refactor] {name} ({m}x{n}): rel2={rel2:.2e}"));
                    }
                }
                Err(e) => {
                    stats.qr_fail += 1;
                    stats
                        .failures
                        .push(format!("[QR refactor solve] {name} ({m}x{n}): {e:?}"));
                }
            }
        }
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR refactor] {name} ({m}x{n}): {e:?}"));
        }
    }
}
