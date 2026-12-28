//! Sparse LU test suite (BTF+AMD + transpose + refactor, MC64 value-aware, and COLAMD).

use gemmstone::sparse::{
    CompressedMat, ConjTrans, LuOptions, Ordering, SolveError, SparseLu, SymbolicLu,
    sparse_componentwise_backward_error, sparse_componentwise_backward_error_trans, spmv,
};
use gemmstone::{Accum, Executor, KernelScalar, MemBuffer, MemStack, VectorView, VectorViewMut};

use crate::{Stats, rel_residual};

#[derive(Clone, Copy)]
struct LuTestCase<'a, T: KernelScalar<Real = f64>> {
    name: &'a str,
    mat: &'a CompressedMat<T, u32>,
    x_true: &'a [T],
    b: &'a [T],
    exec: Executor<'a>,
}

fn test_lu_amd_and_refactor<T: KernelScalar<Real = f64>>(
    case: LuTestCase<'_, T>,
    abuf: &mut MemBuffer,
    stats: &mut Stats,
) {
    let LuTestCase {
        name,
        mat,
        x_true,
        b,
        exec,
    } = case;
    let n = mat.nrows();
    let opts_amd = LuOptions::new(Ordering::Amd, true);

    let sym = match SymbolicLu::analyze(mat.pattern(), opts_amd.symbolic, exec, MemStack::new(abuf))
    {
        Ok(sym) => sym,
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            stats.lu_amd_sing += 1;
            return;
        }
        Err(e) => {
            stats.lu_amd_fail += 1;
            stats
                .failures
                .push(format!("[LU-AMD analyze] {name}: {e:?}"));
            return;
        }
    };

    let req = sym
        .factor_scratch_req::<T>(exec)
        .or(sym.solve_scratch_req::<T>(1, exec))
        .or(sym.refactor_scratch_req::<T>(exec));
    let mut sbuf = MemBuffer::new(req);

    let lu = match SparseLu::factor(
        mat.as_view(),
        &sym,
        opts_amd.numeric,
        exec,
        MemStack::new(&mut sbuf),
    ) {
        Ok(lu) => lu,
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            stats.lu_amd_sing += 1;
            return;
        }
        Err(e) => {
            stats.lu_amd_fail += 1;
            stats
                .failures
                .push(format!("[LU-AMD] {name}: unexpected err {e:?}"));
            return;
        }
    };

    let mut x = b.to_vec();
    if let Err(e) = lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        exec,
        MemStack::new(&mut sbuf),
    ) {
        stats.lu_amd_fail += 1;
        stats
            .failures
            .push(format!("[LU-AMD] {name}: solve error {e:?}"));
        return;
    }

    let rr = rel_residual(mat, &x, b, ConjTrans::NoTrans);
    let berr = if n > 0 {
        sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(b),
            VectorView::from_slice(&x),
        )
        .unwrap_or(f64::NAN)
    } else {
        0.0
    };

    // Also test transpose/conj-transpose solve
    let mut bt = vec![T::ZERO; n];
    if n > 0 {
        spmv(
            mat.as_view(),
            ConjTrans::ConjTrans,
            VectorView::from_slice(x_true),
            VectorViewMut::from_slice(&mut bt),
            Accum::Replace,
            T::ONE,
        )
        .unwrap();
    }

    let mut xt = bt.clone();
    let t_ok = lu
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut xt),
            ConjTrans::ConjTrans,
            exec,
            MemStack::new(&mut sbuf),
        )
        .is_ok();
    let rrt = if t_ok {
        rel_residual(mat, &xt, &bt, ConjTrans::ConjTrans)
    } else {
        f64::INFINITY
    };
    let berr_t = if n > 0 && t_ok {
        sparse_componentwise_backward_error_trans(
            mat.as_view(),
            ConjTrans::ConjTrans,
            VectorView::from_slice(&bt),
            VectorView::from_slice(&xt),
        )
        .unwrap_or(f64::NAN)
    } else {
        0.0
    };

    if rr.is_finite() && rr < 1e-10 && rrt.is_finite() && rrt < 1e-10 {
        stats.lu_amd_pass += 1;
    } else {
        stats.lu_amd_fail += 1;
        stats.failures.push(format!(
            "[LU-AMD] {name} (n={n}, nnz={}): rr={rr:.2e} berr={berr:.2e} rrt={rrt:.2e} berr_t={berr_t:.2e}",
            mat.nnz()
        ));
    }

    // Test SparseLu::refactor on 1% perturbed values
    if n == 0 {
        return;
    }

    let mut mat2 = mat.clone();
    for (idx, val) in mat2.values_mut().iter_mut().enumerate() {
        let factor = 1.0 + 0.01 * (((idx % 7) as f64) - 3.0) / 3.0;
        *val = val.scale(factor);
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

    match lu.refactor(mat2.as_view(), exec, MemStack::new(&mut sbuf)) {
        Ok(lu) => {
            let mut x2 = b2.clone();
            if lu
                .solve_vec_in_place(
                    VectorViewMut::from_slice(&mut x2),
                    ConjTrans::NoTrans,
                    exec,
                    MemStack::new(&mut sbuf),
                )
                .is_ok()
            {
                let rr2 = rel_residual(&mat2, &x2, &b2, ConjTrans::NoTrans);
                if rr2.is_finite() && rr2 < 1e-10 {
                    stats.lu_refactor_pass += 1;
                } else {
                    stats.lu_refactor_fail += 1;
                    stats
                        .failures
                        .push(format!("[LU-REFACTOR] {name}: rr2={rr2:.2e}"));
                }
            } else {
                stats.lu_refactor_fail += 1;
                stats
                    .failures
                    .push(format!("[LU-REFACTOR] {name}: solve failed"));
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {}
        Err(e) => {
            stats.lu_refactor_fail += 1;
            stats.failures.push(format!("[LU-REFACTOR] {name}: {e:?}"));
        }
    }
}

fn test_lu_mc64<T: KernelScalar<Real = f64>>(
    case: LuTestCase<'_, T>,
    abuf: &mut MemBuffer,
    stats: &mut Stats,
) {
    let LuTestCase {
        name, mat, b, exec, ..
    } = case;
    let opts_amd = LuOptions::new(Ordering::Amd, true);

    let sym = match SymbolicLu::analyze_matrix(mat.as_view(), opts_amd.symbolic, exec, abuf) {
        Ok(sym) => sym,
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            stats.lu_mc64_sing += 1;
            return;
        }
        Err(e) => {
            stats.lu_mc64_fail += 1;
            stats
                .failures
                .push(format!("[LU-MC64 analyze_matrix] {name}: {e:?}"));
            return;
        }
    };

    let req = sym
        .factor_scratch_req::<T>(exec)
        .or(sym.solve_scratch_req::<T>(1, exec));
    let mut sbuf = MemBuffer::new(req);

    let lu = match SparseLu::factor(
        mat.as_view(),
        &sym,
        opts_amd.numeric,
        exec,
        MemStack::new(&mut sbuf),
    ) {
        Ok(lu) => lu,
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            stats.lu_mc64_sing += 1;
            return;
        }
        Err(e) => {
            stats.lu_mc64_fail += 1;
            stats
                .failures
                .push(format!("[LU-MC64] {name}: factor {e:?}"));
            return;
        }
    };

    let mut x = b.to_vec();
    match lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        exec,
        MemStack::new(&mut sbuf),
    ) {
        Ok(()) => {
            let rr = rel_residual(mat, &x, b, ConjTrans::NoTrans);
            if rr.is_finite() && rr < 1e-10 {
                stats.lu_mc64_pass += 1;
            } else {
                stats.lu_mc64_fail += 1;
                stats
                    .failures
                    .push(format!("[LU-MC64] {name}: rr={rr:.2e}"));
            }
        }
        Err(e) => {
            stats.lu_mc64_fail += 1;
            stats
                .failures
                .push(format!("[LU-MC64] {name}: solve {e:?}"));
        }
    }
}

fn test_lu_colamd<T: KernelScalar<Real = f64>>(
    case: LuTestCase<'_, T>,
    abuf: &mut MemBuffer,
    stats: &mut Stats,
) {
    let LuTestCase {
        name, mat, b, exec, ..
    } = case;
    let opts_col = LuOptions::new(Ordering::Colamd, true);

    let sym = match SymbolicLu::analyze(mat.pattern(), opts_col.symbolic, exec, MemStack::new(abuf))
    {
        Ok(sym) => sym,
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => return,
        Err(e) => {
            stats.lu_colamd_fail += 1;
            stats
                .failures
                .push(format!("[LU-COLAMD] {name}: analyze error {e:?}"));
            return;
        }
    };

    let req = sym
        .factor_scratch_req::<T>(exec)
        .or(sym.solve_scratch_req::<T>(1, exec));
    let mut sbuf = MemBuffer::new(req);

    let lu = match SparseLu::factor(
        mat.as_view(),
        &sym,
        opts_col.numeric,
        exec,
        MemStack::new(&mut sbuf),
    ) {
        Ok(lu) => lu,
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => return,
        Err(e) => {
            stats.lu_colamd_fail += 1;
            stats
                .failures
                .push(format!("[LU-COLAMD] {name}: factor error {e:?}"));
            return;
        }
    };

    let mut x = b.to_vec();
    match lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        exec,
        MemStack::new(&mut sbuf),
    ) {
        Ok(()) => {
            let rr = rel_residual(mat, &x, b, ConjTrans::NoTrans);
            if rr.is_finite() && rr < 1e-10 {
                stats.lu_colamd_pass += 1;
            } else {
                stats.lu_colamd_fail += 1;
                stats
                    .failures
                    .push(format!("[LU-COLAMD] {name}: rr={rr:.2e}"));
            }
        }
        Err(e) => {
            stats.lu_colamd_fail += 1;
            stats
                .failures
                .push(format!("[LU-COLAMD] {name}: solve error {e:?}"));
        }
    }
}

pub(crate) fn test_sparse_lu<T: KernelScalar<Real = f64>>(
    name: &str,
    mat: &CompressedMat<T, u32>,
    x_true: &[T],
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = mat.nrows();
    let mut b = vec![T::ZERO; n];

    if n > 0 {
        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(x_true),
            VectorViewMut::from_slice(&mut b),
            Accum::Replace,
            T::ONE,
        )
        .unwrap();
    }

    let case = LuTestCase {
        name,
        mat,
        x_true,
        b: &b,
        exec,
    };
    let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n, exec));

    // 1. Standard KLU path: SymbolicLu::analyze (BTF + AMD) + transpose + refactor
    test_lu_amd_and_refactor(case, &mut abuf, stats);

    // 2. Value-aware MC64 path: SymbolicLu::analyze_matrix
    test_lu_mc64(case, &mut abuf, stats);

    // 3. COLAMD ordering (skip huge matrices to keep test fast)
    if n <= 2000 {
        test_lu_colamd(case, &mut abuf, stats);
    }
}
