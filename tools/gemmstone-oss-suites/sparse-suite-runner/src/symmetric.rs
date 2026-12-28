//! Symmetric/Hermitian direct solver suites (`SparseCholesky`, `SparseLdlt`)
//! plus synthetic 3D PDE supernodal SPD, KKT saddle-point, and Helmholtz checks.

use std::time::Instant;

use gemmstone::sparse::{
    CholeskyOptions, CompressedMat, ConjTrans, Coo, Ordering, SolveError, SparseCholesky,
    SparseLdlt, SymbolicCholesky, spmv,
};
use gemmstone::{
    Accum, Complex, Executor, KernelScalar, Mat, MemBuffer, MemStack, VectorView, VectorViewMut,
};

use crate::{Stats, make_truth, make_truth_complex, rel_residual};

/// Runs `SparseCholesky` (with refactor) and `SparseLdlt` on a symmetric/Hermitian matrix.
///
/// Returns `Some((b, is_spd))` on completed symbolic analysis so callers can continue with
/// symmetric Krylov solvers using the same RHS vector `b`.
pub(crate) fn test_symmetric_direct<T: KernelScalar<Real = f64>>(
    name: &str,
    mat: &CompressedMat<T, u32>,
    x_true: &[T],
    exec: Executor<'_>,
    stats: &mut Stats,
) -> Option<(Vec<T>, bool)> {
    let n = mat.nrows();
    if n == 0 {
        return None;
    }

    let mut b = vec![T::ZERO; n];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    // 1. SparseCholesky (AMD)
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let sym = match SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    ) {
        Ok(s) => s,
        Err(e) => {
            stats.chol_fail += 1;
            stats.failures.push(format!("[CHOL-SYM] {name}: {e:?}"));
            return None;
        }
    };

    let req = sym
        .factor_scratch_req::<T>(exec)
        .or(sym.solve_scratch_req::<T>(1, exec))
        .or(sym.refactor_scratch_req::<T>(exec));
    let mut sbuf = MemBuffer::new(req);

    let mut is_spd = false;
    let chol_t0 = Instant::now();

    match SparseCholesky::factor(mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)) {
        Ok(chol) => {
            let chol_ms = chol_t0.elapsed().as_secs_f64() * 1e3;
            is_spd = true;

            if chol.uses_supernodal() {
                stats.chol_supernodal += 1;
                println!(
                    "  [CHOL-SUPERNODAL] {name} (n={n}, nnz_l={}, snodes={}, avg_w={:.2}, max_w={}): {:.2} ms",
                    chol.nnz_l(),
                    sym.num_supernodes(),
                    sym.avg_supernode_width(),
                    sym.max_supernode_width(),
                    chol_ms
                );
            }

            let mut x = b.clone();
            match chol.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf),
            ) {
                Ok(()) => {
                    let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                    if rr.is_finite() && rr < 1e-10 {
                        stats.chol_pass += 1;
                    } else {
                        stats.chol_fail += 1;
                        stats.failures.push(format!("[CHOL] {name}: rr={rr:.2e}"));
                    }
                }
                Err(e) => {
                    stats.chol_fail += 1;
                    stats.failures.push(format!("[CHOL solve] {name}: {e:?}"));
                }
            }

            // Verify SparseCholesky::refactor on uniformly scaled SPD values (1.05 * A).
            let mut mat2 = mat.clone();
            for val in mat2.values_mut() {
                *val = val.scale(1.05);
            }

            let mut b2 = vec![T::ZERO; n];
            spmv(
                mat2.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x_true),
                VectorViewMut::from_slice(&mut b2),
                Accum::Replace,
                T::ONE,
            )
            .unwrap();

            match chol.refactor(mat2.as_view(), exec, MemStack::new(&mut sbuf)) {
                Ok(chol2) => {
                    let mut x2 = b2.clone();
                    match chol2.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut x2),
                        exec,
                        MemStack::new(&mut sbuf),
                    ) {
                        Ok(()) => {
                            let rr2 = rel_residual(&mat2, &x2, &b2, ConjTrans::NoTrans);
                            if rr2.is_finite() && rr2 < 1e-10 {
                                stats.chol_refactor_pass += 1;
                            } else {
                                stats.chol_fail += 1;
                                stats
                                    .failures
                                    .push(format!("[CHOL refactor] {name}: rr2={rr2:.2e}"));
                            }
                        }
                        Err(e) => {
                            stats.chol_fail += 1;
                            stats
                                .failures
                                .push(format!("[CHOL refactor solve] {name}: {e:?}"));
                        }
                    }
                }
                Err(e) => {
                    stats.chol_fail += 1;
                    stats
                        .failures
                        .push(format!("[CHOL refactor] {name}: {e:?}"));
                }
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })) => {
            stats.chol_nonspd += 1;
        }
        Err(e) => {
            stats.chol_fail += 1;
            stats.failures.push(format!("[CHOL factor] {name}: {e:?}"));
        }
    }

    // 2. SparseLdlt
    match SparseLdlt::factor(mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)) {
        Ok(ldlt) => {
            let mut x = b.clone();
            match ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf),
            ) {
                Ok(()) => {
                    let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                    let (pos, neg, zero) = ldlt.inertia();
                    let inertia_ok =
                        pos + neg + zero == n && (!is_spd || (pos == n && neg == 0 && zero == 0));

                    if rr.is_finite() && rr < 1e-9 && inertia_ok {
                        stats.ldlt_pass += 1;
                    } else {
                        stats.ldlt_fail += 1;
                        stats.failures.push(format!(
                            "[LDLT] {name}: rr={rr:.2e}, inertia=({pos},{neg},{zero}), is_spd={is_spd}"
                        ));
                    }
                }
                Err(e) => {
                    stats.ldlt_fail += 1;
                    stats.failures.push(format!("[LDLT solve] {name}: {e:?}"));
                }
            }
        }
        Err(
            SolveError::Numeric(gemmstone::NumericError::Singular { .. })
            | SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. }),
        ) => {
            stats.ldlt_sing += 1;
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats.failures.push(format!("[LDLT factor] {name}: {e:?}"));
        }
    }

    Some((b, is_spd))
}

pub(crate) fn test_3d_laplacian_supernodal_cholesky(exec: Executor<'_>, stats: &mut Stats) {
    let nx = 12usize;
    let ny = 12usize;
    let nz = 12usize;
    let n = nx * ny * nz;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 7);

    let idx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = idx(x, y, z);
                coo.push(r, r, 6.01);

                if x > 0 {
                    coo.push(r, idx(x - 1, y, z), -1.0);
                }
                if x + 1 < nx {
                    coo.push(r, idx(x + 1, y, z), -1.0);
                }
                if y > 0 {
                    coo.push(r, idx(x, y - 1, z), -1.0);
                }
                if y + 1 < ny {
                    coo.push(r, idx(x, y + 1, z), -1.0);
                }
                if z > 0 {
                    coo.push(r, idx(x, y, z - 1), -1.0);
                }
                if z + 1 < nz {
                    coo.push(r, idx(x, y, z + 1), -1.0);
                }
            }
        }
    }

    let (mat, _) = coo.compile_csc().expect("compile 3D Laplacian");
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let sym = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    )
    .expect("symbolic 3D Laplacian");

    if !sym.uses_supernodal() || sym.avg_supernode_width() < 3.0 {
        stats.chol_fail += 1;
        stats.failures.push(format!(
            "[CHOL-3D-PDE] expected supernodal dispatch (avg_w={:.2})",
            sym.avg_supernode_width()
        ));
        return;
    }

    let req = sym
        .factor_scratch_req::<f64>(exec)
        .or(sym.solve_scratch_req::<f64>(4, exec))
        .or(sym.refactor_scratch_req::<f64>(exec));
    let mut sbuf = MemBuffer::new(req);

    let t0 = Instant::now();
    let chol = match SparseCholesky::factor(mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)) {
        Ok(c) => c,
        Err(e) => {
            stats.chol_fail += 1;
            stats
                .failures
                .push(format!("[CHOL-3D-PDE] factor failed: {e:?}"));
            return;
        }
    };
    let factor_ms = t0.elapsed().as_secs_f64() * 1e3;

    let x_true = make_truth::<f64>(n);
    let mut b = vec![0.0_f64; n];

    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let mut x = b.clone();
    chol.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        exec,
        MemStack::new(&mut sbuf),
    )
    .expect("solve 3D Laplacian");
    let rr = rel_residual(&mat, &x, &b, ConjTrans::NoTrans);

    // Multi-RHS solve (`nrhs = 4`).
    let mut rhs_multi = Mat::<f64>::zeros(n, 4);
    for col in 0..4 {
        let s = 1.0 + 0.5 * (col as f64);
        for row in 0..n {
            rhs_multi[(row, col)] = b[row] * s;
        }
    }

    chol.solve_in_place(rhs_multi.view_mut(), exec, MemStack::new(&mut sbuf))
        .expect("multi-RHS solve 3D Laplacian");

    let mut multi_err = 0.0_f64;
    for col in 0..4 {
        let s = 1.0 + 0.5 * (col as f64);
        for row in 0..n {
            multi_err = multi_err.max((rhs_multi[(row, col)] - x[row] * s).abs());
        }
    }

    // Refactor on shifted SPD matrix (`+0.25 I`).
    let mut mat2 = mat.clone();
    let pat = mat2.pattern().clone();
    for c in 0..n {
        if let Some(off) = pat.find_offset(c, c) {
            mat2.values_mut()[off] += 0.25;
        }
    }

    let mut b2 = vec![0.0_f64; n];
    spmv(
        mat2.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b2),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let chol2 = chol
        .refactor(mat2.as_view(), exec, MemStack::new(&mut sbuf))
        .expect("refactor 3D Laplacian");
    let mut x2 = b2.clone();
    chol2
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x2),
            exec,
            MemStack::new(&mut sbuf),
        )
        .expect("refactor solve 3D Laplacian");
    let rr2 = rel_residual(&mat2, &x2, &b2, ConjTrans::NoTrans);

    println!(
        "  [CHOL-3D-PDE] 12x12x12 Laplacian (n={n}, nnz_l={}, snodes={}, avg_w={:.2}, max_w={}): {:.2} ms, rr={rr:.2e}, rr_ref={rr2:.2e}",
        chol2.nnz_l(),
        sym.num_supernodes(),
        sym.avg_supernode_width(),
        sym.max_supernode_width(),
        factor_ms
    );

    if rr < 1e-12 && rr2 < 1e-12 && multi_err < 1e-11 {
        stats.chol_pass += 1;
        stats.chol_supernodal += 1;
        stats.chol_refactor_pass += 1;
    } else {
        stats.chol_fail += 1;
        stats.failures.push(format!(
            "[CHOL-3D-PDE] rr={rr:.2e}, rr2={rr2:.2e}, multi_err={multi_err:.2e}"
        ));
    }
}

fn test_kkt_saddle_point_ldlt(exec: Executor<'_>, stats: &mut Stats) {
    // 1. Real KKT / saddle-point system [[H, J^T], [J, 0]] with exact zero (2,2) block.
    let n_primal = 200usize;
    let n_dual = 100usize;
    let n_kkt = n_primal + n_dual;
    let mut coo_kkt = Coo::<f64, u32>::with_capacity(n_kkt, n_kkt, n_primal * 4 + n_dual * 6);

    for i in 0..n_primal {
        coo_kkt.push(i, i, 4.0 + 0.01 * (i as f64));
        if i + 1 < n_primal {
            coo_kkt.push(i, i + 1, -0.5);
            coo_kkt.push(i + 1, i, -0.5);
        }
    }

    for c in 0..n_dual {
        let row = n_primal + c;
        let p0 = (2 * c) % n_primal;
        let p1 = (2 * c + 1) % n_primal;
        let p2 = (2 * c + 7) % n_primal;

        for (p, w) in [(p0, 1.0), (p1, -0.7), (p2, 0.35)] {
            coo_kkt.push(row, p, w);
            coo_kkt.push(p, row, w);
        }
    }

    let (kkt_mat, _) = coo_kkt.compile_csc().expect("compile KKT");
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n_kkt, exec));
    let sym_kkt = SymbolicCholesky::analyze(
        kkt_mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    )
    .expect("symbolic KKT");
    let req_kkt = sym_kkt
        .factor_scratch_req::<f64>(exec)
        .or(sym_kkt.solve_scratch_req::<f64>(1, exec))
        .or(sym_kkt.refactor_scratch_req::<f64>(exec));
    let mut sbuf_kkt = MemBuffer::new(req_kkt);

    match SparseLdlt::factor(
        kkt_mat.as_view(),
        &sym_kkt,
        exec,
        MemStack::new(&mut sbuf_kkt),
    ) {
        Ok(ldlt) => {
            let x_true = make_truth::<f64>(n_kkt);
            let mut b = vec![0.0_f64; n_kkt];
            spmv(
                kkt_mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b),
                Accum::Replace,
                1.0,
            )
            .unwrap();

            let mut x = b.clone();
            ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf_kkt),
            )
            .expect("solve KKT");
            let rr = rel_residual(&kkt_mat, &x, &b, ConjTrans::NoTrans);
            let (pos, neg, zero) = ldlt.inertia();
            let n2x2 = ldlt.num_2x2_pivots();

            // Refactor with scaled H block.
            let mut kkt2 = kkt_mat.clone();
            for val in kkt2.values_mut() {
                *val *= 1.1;
            }

            let mut b2 = vec![0.0_f64; n_kkt];
            spmv(
                kkt2.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b2),
                Accum::Replace,
                1.0,
            )
            .unwrap();

            let ldlt2 = ldlt
                .refactor(kkt2.as_view(), exec, MemStack::new(&mut sbuf_kkt))
                .expect("refactor KKT");
            let mut x2 = b2.clone();
            ldlt2
                .solve_vec_in_place(
                    VectorViewMut::from_slice(&mut x2),
                    exec,
                    MemStack::new(&mut sbuf_kkt),
                )
                .expect("refactor solve KKT");
            let rr2 = rel_residual(&kkt2, &x2, &b2, ConjTrans::NoTrans);

            println!(
                "  [LDLT-KKT] real saddle-point (n={n_kkt}, inertia=({pos},{neg},{zero}), 2x2_pivots={n2x2}): rr={rr:.2e}, rr_ref={rr2:.2e}"
            );

            if pos == n_primal && neg == n_dual && zero == 0 && rr < 1e-11 && rr2 < 1e-11 {
                stats.ldlt_pass += 1;
                stats.ldlt_indef_pass += 1;
            } else {
                stats.ldlt_fail += 1;
                stats.failures.push(format!(
                    "[LDLT-KKT] inertia=({pos},{neg},{zero}) 2x2={n2x2} rr={rr:.2e} rr2={rr2:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats
                .failures
                .push(format!("[LDLT-KKT] factor failed: {e:?}"));
        }
    }
}

fn test_zero_diag_bk_ldlt(exec: Executor<'_>, stats: &mut Stats) {
    // 1b. Pure zero-diagonal indefinite coupled system (forces Bunch-Kaufman 2x2 pivots!).
    let n_bk = 64usize;
    let mut coo_bk = Coo::<f64, u32>::with_capacity(n_bk, n_bk, n_bk * 4);

    for pair in 0..(n_bk / 2) {
        let a = 2 * pair;
        let b_idx = 2 * pair + 1;
        let w = 2.0 + 0.05 * (pair as f64);

        coo_bk.push(a, b_idx, w);
        coo_bk.push(b_idx, a, w);

        if pair + 1 < n_bk / 2 {
            let c = 2 * (pair + 1);
            coo_bk.push(b_idx, c, 0.3);
            coo_bk.push(c, b_idx, 0.3);
        }
    }

    let (bk_mat, _) = coo_bk.compile_csc().expect("compile zero-diag BK");
    let mut abuf_bk = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n_bk, exec));
    let sym_bk = SymbolicCholesky::analyze(
        bk_mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        exec,
        MemStack::new(&mut abuf_bk),
    )
    .expect("symbolic zero-diag BK");
    let req_bk = sym_bk
        .factor_scratch_req::<f64>(exec)
        .or(sym_bk.solve_scratch_req::<f64>(1, exec));
    let mut sbuf_bk = MemBuffer::new(req_bk);

    match SparseLdlt::factor(bk_mat.as_view(), &sym_bk, exec, MemStack::new(&mut sbuf_bk)) {
        Ok(ldlt) => {
            let x_true = make_truth::<f64>(n_bk);
            let mut b = vec![0.0_f64; n_bk];
            spmv(
                bk_mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b),
                Accum::Replace,
                1.0,
            )
            .unwrap();

            let mut x = b.clone();
            ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf_bk),
            )
            .expect("solve zero-diag BK");
            let rr = rel_residual(&bk_mat, &x, &b, ConjTrans::NoTrans);
            let (pos, neg, zero) = ldlt.inertia();
            let n2x2 = ldlt.num_2x2_pivots();

            println!(
                "  [LDLT-BK2X2] zero-diag indefinite (n={n_bk}, inertia=({pos},{neg},{zero}), 2x2_pivots={n2x2}): rr={rr:.2e}"
            );

            if pos == n_bk / 2 && neg == n_bk / 2 && zero == 0 && n2x2 > 0 && rr < 1e-11 {
                stats.ldlt_pass += 1;
                stats.ldlt_indef_pass += 1;
            } else {
                stats.ldlt_fail += 1;
                stats.failures.push(format!(
                    "[LDLT-BK2X2] inertia=({pos},{neg},{zero}) 2x2={n2x2} rr={rr:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats
                .failures
                .push(format!("[LDLT-BK2X2] factor failed: {e:?}"));
        }
    }
}

fn test_complex_helmholtz_ldlt(exec: Executor<'_>, stats: &mut Stats) {
    // 2. Complex indefinite Hermitian shifted 2D Helmholtz matrix (`16x16`, `n = 256`).
    let nx = 16usize;
    let ny = 16usize;
    let n_helm = nx * ny;
    let k2 = 2.35_f64; // Indefinite wave-number shift well inside [0, 8].
    let mut coo_helm = Coo::<Complex<f64>, u32>::with_capacity(n_helm, n_helm, n_helm * 5);
    let phase = Complex::new(0.96, 0.28); // unit-modulus magnetic/Bloch Hermitian twist

    for y in 0..ny {
        for x in 0..nx {
            let r = y * nx + x;
            coo_helm.push(r, r, Complex::new(4.0 - k2, 0.0));

            if x + 1 < nx {
                let c = y * nx + (x + 1);
                coo_helm.push(r, c, -phase);
                coo_helm.push(c, r, -phase.conj());
            }
            if y + 1 < ny {
                let c = (y + 1) * nx + x;
                coo_helm.push(r, c, Complex::new(-1.0, 0.0));
                coo_helm.push(c, r, Complex::new(-1.0, 0.0));
            }
        }
    }

    let (helm_mat, _) = coo_helm.compile_csc().expect("compile Helmholtz");
    let mut abuf_h = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n_helm, exec));
    let sym_h = SymbolicCholesky::analyze(
        helm_mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf_h),
    )
    .expect("symbolic Helmholtz");
    let req_h = sym_h
        .factor_scratch_req::<Complex<f64>>(exec)
        .or(sym_h.solve_scratch_req::<Complex<f64>>(1, exec));
    let mut sbuf_h = MemBuffer::new(req_h);

    match SparseLdlt::factor(helm_mat.as_view(), &sym_h, exec, MemStack::new(&mut sbuf_h)) {
        Ok(ldlt) => {
            let x_true = make_truth_complex(n_helm);
            let mut b = vec![Complex::new(0.0, 0.0); n_helm];
            spmv(
                helm_mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b),
                Accum::Replace,
                Complex::new(1.0, 0.0),
            )
            .unwrap();

            let mut x = b.clone();
            ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf_h),
            )
            .expect("solve Helmholtz");
            let rr = rel_residual(&helm_mat, &x, &b, ConjTrans::NoTrans);
            let (pos, neg, zero) = ldlt.inertia();

            println!(
                "  [LDLT-HELMHOLTZ] complex indefinite Hermitian (n={n_helm}, inertia=({pos},{neg},{zero}), 2x2_pivots={}): rr={rr:.2e}",
                ldlt.num_2x2_pivots()
            );

            if pos > 0 && neg > 0 && zero == 0 && pos + neg == n_helm && rr < 1e-11 {
                stats.ldlt_pass += 1;
                stats.ldlt_indef_pass += 1;
            } else {
                stats.ldlt_fail += 1;
                stats.failures.push(format!(
                    "[LDLT-HELMHOLTZ] inertia=({pos},{neg},{zero}) rr={rr:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats
                .failures
                .push(format!("[LDLT-HELMHOLTZ] factor failed: {e:?}"));
        }
    }
}

pub(crate) fn test_indefinite_kkt_and_helmholtz_ldlt(exec: Executor<'_>, stats: &mut Stats) {
    test_kkt_saddle_point_ldlt(exec, stats);
    test_zero_diag_bk_ldlt(exec, stats);
    test_complex_helmholtz_ldlt(exec, stats);
}
