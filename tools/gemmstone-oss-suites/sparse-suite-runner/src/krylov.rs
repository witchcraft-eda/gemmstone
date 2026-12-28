//! Iterative Krylov solver suites (CG, MINRES, MixedPcg, GMRES, BiCgStab, FGMRES).

use gemmstone::iterative::{BiCgStab, Cg, Fgmres, Gmres, IterativeOptions, Minres};
use gemmstone::sparse::{
    CholeskyOptions, CompressedMat, ConjTrans, IdentityPreconditioner, Ilu0Preconditioner,
    IlutOptions, IlutPreconditioner, JacobiPreconditioner, MixedPcg, MixedPcgPreconditioner,
    Ordering, SolveError, SparseCholesky, SymbolicCholesky, spmv,
};
use gemmstone::{Accum, Executor, KernelScalar, MemBuffer, MemStack, VectorView, VectorViewMut};

use crate::{Stats, rel_residual};

pub(crate) fn test_symmetric_krylov<T: KernelScalar<Real = f64>>(
    name: &str,
    csr: &CompressedMat<T, u32>,
    b: &[T],
    is_spd: bool,
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = csr.nrows();

    // Krylov CG on SPD matrices
    if is_spd
        && n <= 5000
        && let Ok(jac) = JacobiPreconditioner::from_compressed(csr.as_view())
    {
        let mut x = vec![T::ZERO; n];
        let opts = IterativeOptions {
            max_iterations: (n * 4).clamp(200, 4000),
            rtol: 1e-10,
            atol: 0.0,
            restart: 30,
            ..IterativeOptions::default()
        };
        let mut kbuf = MemBuffer::new(Cg::scratch_req(&csr.as_view(), &jac, exec));

        match Cg::solve_in_place(
            &csr.as_view(),
            &jac,
            VectorView::from_slice(b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut kbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.cg_pass += 1;
                } else {
                    stats.cg_fail += 1;
                    stats
                        .failures
                        .push(format!("[CG] {name}: converged but rr={rr:.2e}"));
                }
            }
            Ok(_) => stats.cg_nonconv += 1,
            Err(e) => {
                stats.cg_fail += 1;
                stats.failures.push(format!("[CG] {name}: {e:?}"));
            }
        }
    }

    // Minres on symmetric/Hermitian (both SPD and indefinite!)
    if n <= 1500 {
        let mut x = vec![T::ZERO; n];
        let opts = IterativeOptions {
            max_iterations: (n * 4).clamp(200, 3000),
            rtol: 1e-9,
            atol: 0.0,
            restart: 30,
            ..IterativeOptions::default()
        };
        let id = IdentityPreconditioner::new(n);
        let mut kbuf = MemBuffer::new(Minres::scratch_req(&csr.as_view(), &id, exec));

        match Minres::solve_in_place(
            &csr.as_view(),
            &id,
            VectorView::from_slice(b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut kbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, b, ConjTrans::NoTrans);
                if rr < 1e-7 {
                    stats.minres_pass += 1;
                } else {
                    stats.minres_fail += 1;
                    stats
                        .failures
                        .push(format!("[MINRES] {name}: converged but rr={rr:.2e}"));
                }
            }
            Ok(_) => stats.minres_nonconv += 1,
            Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {}
            Err(e) => {
                stats.minres_fail += 1;
                stats.failures.push(format!("[MINRES] {name}: {e:?}"));
            }
        }
    }
}

pub(crate) fn test_mixed_pcg_real(
    name: &str,
    csr: &CompressedMat<f64, u32>,
    x_true: &[f64],
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = csr.nrows();
    if !(2..=5000).contains(&n) {
        return;
    }

    // Check SPD quickly with SparseCholesky
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let Ok(sym) = SymbolicCholesky::analyze(
        csr.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    ) else {
        return;
    };

    let mut sbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(exec));
    if SparseCholesky::factor(csr.as_view(), &sym, exec, MemStack::new(&mut sbuf)).is_err() {
        return;
    }

    let mut b = vec![0.0; n];
    spmv(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let opts = IterativeOptions {
        max_iterations: (n * 2).clamp(200, 1500),
        rtol: 1e-10,
        atol: 0.0,
        restart: 30,
        ..IterativeOptions::default()
    };

    for (tag, prec) in [
        ("IC0", MixedPcgPreconditioner::Ic0),
        ("AMG", MixedPcgPreconditioner::Amg),
        ("Jacobi", MixedPcgPreconditioner::Jacobi),
    ] {
        let mut x = vec![0.0; n];
        let mut prep = match MixedPcg::prepare(csr.as_view(), prec) {
            Ok(p) => p,
            Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })) => {
                continue;
            }
            Err(e) => {
                stats
                    .failures
                    .push(format!("[MixedPcg-{tag}] {name}: prepare err {e:?}"));
                continue;
            }
        };

        match prep.solve_with_executor(
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    match tag {
                        "IC0" => stats.mixed_pcg_ic0_pass += 1,
                        "AMG" => stats.mixed_pcg_amg_pass += 1,
                        "Jacobi" => stats.mixed_pcg_jacobi_pass += 1,
                        _ => {}
                    }
                    println!(
                        "  [MixedPcg-{tag}] {name} (n={n}): converged in {} iters, rr={rr:.2e}",
                        out.iterations()
                    );
                } else {
                    stats.failures.push(format!(
                        "[MixedPcg-{tag}] {name}: converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(out) => {
                println!("  [MixedPcg-{tag}] {name} (n={n}): non-converged ({out:?})");
            }
            Err(e) => {
                stats
                    .failures
                    .push(format!("[MixedPcg-{tag}] {name}: solve err {e:?}"));
            }
        }
    }
}

pub(crate) fn test_unsymmetric_krylov<T: KernelScalar<Real = f64>>(
    name: &str,
    csr: &CompressedMat<T, u32>,
    x_true: &[T],
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = csr.nrows();
    if !(2..=1500).contains(&n) {
        return;
    }

    let mut b = vec![T::ZERO; n];
    spmv(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let opts = IterativeOptions {
        max_iterations: 400,
        rtol: 1e-10,
        atol: 0.0,
        restart: 40.min(n),
        ..IterativeOptions::default()
    };

    if let Ok(ilu0) = Ilu0Preconditioner::factor(csr.as_view()) {
        let mut x = vec![T::ZERO; n];
        let mut buf = MemBuffer::new(Gmres::scratch_req(
            &csr.as_view(),
            &ilu0,
            opts.restart,
            exec,
        ));

        match Gmres::solve_in_place(
            &csr.as_view(),
            &ilu0,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut buf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.gmres_ilu0_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[GMRES+ILU0] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[GMRES+ILU0] {name}: unexpected error {e:?}"));
            }
        }
    }

    let ilut_opts = IlutOptions {
        drop_tol: 1e-3,
        max_fill_per_row: 30,
        ..IlutOptions::default()
    };

    if let Ok(ilut) = IlutPreconditioner::factor(csr.as_view(), ilut_opts) {
        let mut x = vec![T::ZERO; n];
        let mut buf = MemBuffer::new(Gmres::scratch_req(
            &csr.as_view(),
            &ilut,
            opts.restart,
            exec,
        ));

        match Gmres::solve_in_place(
            &csr.as_view(),
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut buf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.gmres_ilut_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[GMRES+ILUT] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[GMRES+ILUT] {name}: unexpected error {e:?}"));
            }
        }

        // BiCgStab + ILUT
        x.fill(T::ZERO);
        let mut bbuf = MemBuffer::new(BiCgStab::scratch_req(&csr.as_view(), &ilut, exec));

        match BiCgStab::solve_in_place(
            &csr.as_view(),
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut bbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.bicgstab_ilut_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[BiCgStab+ILUT] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[BiCgStab+ILUT] {name}: unexpected error {e:?}"));
            }
        }

        // FGMRES + ILUT
        x.fill(T::ZERO);
        let a_view = csr.as_view();
        let mut fbuf = MemBuffer::new(Fgmres::scratch_req(&a_view, &ilut, opts.restart, exec));

        match Fgmres::solve_in_place(
            &a_view,
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut fbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.fgmres_ilut_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[FGMRES+ILUT] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[FGMRES+ILUT] {name}: unexpected error {e:?}"));
            }
        }
    }
}
