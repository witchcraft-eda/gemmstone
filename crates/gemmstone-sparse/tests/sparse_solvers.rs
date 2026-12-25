//! Comprehensive verification of `gemmstone-sparse`:
//! - COO assembly, duplicate merging, StampMap/StampSlot, CSC/CSR validation & O(1) transpose
//! - SpMV & SpMM (CSC/CSR, NoTrans/Trans/ConjTrans, Accum::Replace/Add, alpha)
//! - 4-stage KLU-style SparseLu across `f32`, `f64`, `Complex<f32>`, `Complex<f64>`, `u32` & `usize`
//! - Unsymmetric, indefinite, and MNA saddle-point circuit matrices matched against `gemmstone_dense::Lu`
//! - `RefactorStatus::Reused` and `RefactorStatus::Repivoted` fallback
//! - Sparse backward error & iterative refinement
//! - Krylov solvers (`Cg`, `Gmres`, `BiCgStab`) convergence & observable `NotConverged` diagnostics
use gemmstone_core::Arithmetic as _;
use gemmstone_core::Conjugate;
use gemmstone_core::Magnitude;
use gemmstone_core::StructureError;
use gemmstone_dense::{Lu as DenseLu, Mat};
use gemmstone_krylov::{
    BiCgStab, Cg, Gmres, IterativeOptions, IterativeOutcome, TerminationReason,
};
use gemmstone_sparse::{
    Accum, Complex, CompressedPattern, ConjTrans, Coo, Executor, Float, IdentityPreconditioner,
    JacobiPreconditioner, KernelScalar, LuOptions, Major, MemBuffer, MemStack, One, RefactorStatus,
    RefinementStatus, SolveError, SparseIndex, SparseLu, SymbolicLu, VectorView, VectorViewMut,
    Zero, sparse_componentwise_backward_error, spmm, spmv,
};

trait TestField: KernelScalar + gemmstone_dense::GemmScalar {
    fn from_re_im(re: f64, im: f64) -> Self;
}
impl TestField for f32 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re as f32
    }
}
impl TestField for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
}
impl TestField for Complex<f32> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re as f32, im as f32)
    }
}
impl TestField for Complex<f64> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::from_cartesian(re, im)
    }
}

fn det_val<T: TestField>(seed: usize) -> T {
    let re = (((seed.wrapping_mul(37) + 13) % 97) as f64 / 48.0) - 1.0;
    let im = (((seed.wrapping_mul(53) + 7) % 89) as f64 / 44.0) - 1.0;
    T::from_re_im(re, im)
}

#[test]
fn compressed_pattern_validation_and_zero_copy_transpose() {
    // Reject unsorted indices
    assert_eq!(
        CompressedPattern::<u32>::new(Major::Col, 3, 2, vec![0, 2, 2], vec![2, 0]).unwrap_err(),
        StructureError::UnsortedIndices { lane: 0 }
    );
    // Reject duplicate indices
    assert_eq!(
        CompressedPattern::<u32>::new(Major::Col, 3, 2, vec![0, 2, 2], vec![1, 1]).unwrap_err(),
        StructureError::DuplicateIndex { lane: 0, index: 1 }
    );
    // Reject out-of-bounds index
    assert_eq!(
        CompressedPattern::<u32>::new(Major::Row, 2, 3, vec![0, 1, 1], vec![3]).unwrap_err(),
        StructureError::IndexOutOfBounds { index: 3, bound: 3 }
    );

    // COO duplicate merging + StampMap + O(1) zero-copy transpose
    let mut coo = Coo::<f64, u32>::new(3, 2);
    let t0 = coo.push(2, 0, 1.5);
    let t1 = coo.push(0, 1, 4.0);
    let t2 = coo.push(2, 0, 2.5); // duplicate of t0 -> sums to 4.0
    let (mut mat, map) = coo.compile_csc().unwrap();
    assert_eq!(map.slot(t0), map.slot(t2));
    assert_ne!(map.slot(t0), map.slot(t1));
    assert_eq!(mat.nnz(), 2);
    assert_eq!(mat.values()[map.slot(t0).offset()], 4.0);
    assert_eq!(mat.values()[map.slot(t1).offset()], 4.0);

    // Zero-copy transpose shares exact pointer and swaps Major::Col <-> Major::Row
    let v = mat.as_view();
    let vt = v.transpose();
    assert_eq!(vt.major(), Major::Row);
    assert_eq!(vt.shape(), (2, 3));
    assert_eq!(vt.values().as_ptr(), v.values().as_ptr());
    assert_eq!(vt.to_dense()[(1, 0)], 4.0);
    assert_eq!(vt.to_dense()[(0, 2)], 4.0);

    // Hot-loop stamp mutation
    mat.fill_zero();
    mat.stamp(map.slot(t0), 10.0);
    mat.stamp(map.slot(t2), 5.0);
    assert_eq!(mat.values()[map.slot(t0).offset()], 15.0);
}

/// Build an MNA-like sparse circuit matrix (conductance/admittance mesh + ideal voltage sources
/// creating zero-diagonal saddle-point rows that require off-diagonal pivoting).
fn build_mna_matrix<T: TestField, I: SparseIndex>(
    nodes: usize,
    vsources: usize,
) -> (
    gemmstone_sparse::CompressedMat<T, I>,
    gemmstone_sparse::StampMap,
) {
    let n = nodes + vsources;
    let mut coo = Coo::<T, I>::new(n, n);
    // Shunt conductance/admittance to ground on each node + resistor/capacitor chain & cross-links.
    for i in 0..nodes {
        let g_shunt = T::from_re_im(0.1 + (i % 5) as f64 * 0.05, 0.02 * ((i % 3) as f64 + 1.0));
        coo.push(i, i, g_shunt);
        if i + 1 < nodes {
            let y = T::from_re_im(1.0 + (i % 4) as f64 * 0.25, 0.3 * ((i % 2) as f64 + 0.5));
            coo.push(i, i, y);
            coo.push(i + 1, i + 1, y);
            coo.push(i, i + 1, -y);
            coo.push(i + 1, i, -y);
        }
        // Unsymmetric transconductance (VCCS / MOSFET gm stamp)
        if i + 2 < nodes {
            let gm = T::from_re_im(0.45, -0.15);
            coo.push(i + 1, i + 2, gm);
            coo.push(i + 2, i, -gm);
        }
    }
    // Ideal voltage source stamps: zero on diagonal (nodes + s, nodes + s), +1/-1 incidence.
    for s in 0..vsources {
        let row = nodes + s;
        let pos_node = (s * 3) % nodes;
        coo.push(pos_node, row, T::ONE);
        coo.push(row, pos_node, T::ONE);
        if s % 2 == 1 && pos_node + 1 < nodes {
            coo.push(pos_node + 1, row, -T::ONE);
            coo.push(row, pos_node + 1, -T::ONE);
        }
    }
    coo.compile_csc().unwrap()
}

macro_rules! sparse_field_suite {
    ($mod_name:ident, $ty:ty, $idx:ty, $tol:expr) => {
        mod $mod_name {
            use super::*;

            #[test]
            fn spmv_and_spmm_match_dense_across_csc_csr_trans_and_alpha() {
                let mut coo = Coo::<$ty, $idx>::new(7, 5);
                for r in 0..7 {
                    for c in 0..5 {
                        if (r * 3 + c * 5) % 2 == 0 {
                            coo.push(r, c, det_val::<$ty>(r * 31 + c * 17 + 1));
                        }
                    }
                }
                let (csc, _) = coo.clone().compile_csc().unwrap();
                let (csr, _) = coo.compile_csr().unwrap();
                let dense = csc.to_dense();
                let alpha = <$ty as TestField>::from_re_im(-1.5, 0.75);

                for view in [csc.as_view(), csr.as_view()] {
                    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                        let (op_m, op_n) = match trans {
                            ConjTrans::NoTrans => (7, 5),
                            ConjTrans::Trans | ConjTrans::ConjTrans => (5, 7),
                        };
                        let x: Vec<$ty> = (0..op_n).map(|i| det_val::<$ty>(i * 19 + 3)).collect();
                        for accum in [Accum::Replace, Accum::Add] {
                            let init: Vec<$ty> =
                                (0..op_m).map(|i| det_val::<$ty>(i * 11 + 5)).collect();
                            let mut y = init.clone();
                            spmv(
                                view,
                                trans,
                                VectorView::from_slice(&x),
                                VectorViewMut::from_slice(&mut y),
                                accum,
                                alpha,
                            )
                            .unwrap();

                            for r in 0..op_m {
                                let mut s = <$ty>::ZERO;
                                for c in 0..op_n {
                                    let a_rc = match trans {
                                        ConjTrans::NoTrans => dense[(r, c)],
                                        ConjTrans::Trans => dense[(c, r)],
                                        ConjTrans::ConjTrans => dense[(c, r)].conj(),
                                    };
                                    s = gemmstone_core::Arithmetic::mul_add(a_rc, x[c], s);
                                }
                                let expected = match accum {
                                    Accum::Replace => KernelScalar::mul_fast(alpha, s),
                                    Accum::Add => init[r] + KernelScalar::mul_fast(alpha, s),
                                };
                                assert!((y[r] - expected).abs().to_f64() <= $tol);
                            }

                            // Multi-RHS SpMM check
                            let xm = Mat::from_fn(op_n, 3, |r, c| det_val::<$ty>(r * 23 + c * 7));
                            let mut ym =
                                Mat::from_fn(op_m, 3, |r, c| det_val::<$ty>(r * 5 + c * 13));
                            let ym_init = ym.clone();
                            spmm(view, trans, xm.view(), ym.view_mut(), accum, alpha).unwrap();
                            for r in 0..op_m {
                                for j in 0..3 {
                                    let mut s = <$ty>::ZERO;
                                    for c in 0..op_n {
                                        let a_rc = match trans {
                                            ConjTrans::NoTrans => dense[(r, c)],
                                            ConjTrans::Trans => dense[(c, r)],
                                            ConjTrans::ConjTrans => dense[(c, r)].conj(),
                                        };
                                        s = gemmstone_core::Arithmetic::mul_add(
                                            a_rc,
                                            xm[(c, j)],
                                            s,
                                        );
                                    }
                                    let expected = match accum {
                                        Accum::Replace => KernelScalar::mul_fast(alpha, s),
                                        Accum::Add => {
                                            ym_init[(r, j)] + KernelScalar::mul_fast(alpha, s)
                                        }
                                    };
                                    assert!((ym[(r, j)] - expected).abs().to_f64() <= $tol);
                                }
                            }
                        }
                    }
                }
            }

            #[test]
            fn sparse_lu_matches_dense_lu_on_mna_and_indefinite_systems() {
                let (mat, _) = build_mna_matrix::<$ty, $idx>(24, 5);
                let n = mat.nrows();
                let dense = mat.to_dense();

                let opts = LuOptions::default();
                let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();

                let nrhs = 3;
                let req = sym
                    .factor_scratch_req::<$ty>(Executor::Seq)
                    .or(sym.solve_scratch_req::<$ty>(nrhs, Executor::Seq))
                    .or(DenseLu::<$ty>::factor_scratch_req(n, Executor::Seq))
                    .or(DenseLu::<$ty>::solve_scratch_req_for(
                        n,
                        nrhs,
                        Executor::Seq,
                    ));
                let mut buf = MemBuffer::new(req);

                let num = SparseLu::factor(
                    mat.as_view(),
                    &sym,
                    opts.numeric,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                let dense_lu = DenseLu::factor_with_scratch(
                    dense.view(),
                    gemmstone_dense::LuOptions::default(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();

                for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                    let rhs_orig =
                        Mat::from_fn(n, nrhs, |r, c| det_val::<$ty>(r * 41 + c * 13 + 2));
                    let mut x_sparse = rhs_orig.clone();
                    let mut x_dense = rhs_orig.clone();

                    num.solve_in_place(
                        x_sparse.view_mut(),
                        trans,
                        Executor::Seq,
                        MemStack::new(&mut buf),
                    )
                    .unwrap();
                    dense_lu
                        .solve_in_place(
                            x_dense.view_mut(),
                            trans,
                            Executor::Seq,
                            MemStack::new(&mut buf),
                        )
                        .unwrap();

                    for r in 0..n {
                        for c in 0..nrhs {
                            let diff = (x_sparse[(r, c)] - x_dense[(r, c)]).abs().to_f64();
                            let scale = x_dense[(r, c)].abs().to_f64().max(1.0);
                            assert!(
                                diff <= $tol * (n as f64) * scale,
                                "SparseLu vs DenseLu {trans:?} ({r},{c}): diff={diff}"
                            );
                        }
                    }

                    if trans == ConjTrans::NoTrans {
                        let berr = sparse_componentwise_backward_error(
                            mat.as_view(),
                            rhs_orig.view().column(0).unwrap(),
                            x_sparse.view().column(0).unwrap(),
                        )
                        .unwrap();
                        assert!(berr.to_f64() <= $tol * (n as f64), "berr={berr:?}");
                    }
                }
            }

            #[test]
            fn krylov_cg_gmres_and_bicgstab_converge() {
                // Build a sparse HPD / diagonally dominant matrix for CG, and unsymmetric for GMRES/BiCGSTAB.
                let n = 20;
                let mut coo_hpd = Coo::<$ty, $idx>::new(n, n);
                let mut coo_unsym = Coo::<$ty, $idx>::new(n, n);
                for i in 0..n {
                    let d = <$ty as gemmstone_core::Arithmetic>::from_real(
                        <$ty as gemmstone_core::Magnitude>::Real::from_f64(
                            4.0 + (i % 4) as f64 * 0.5,
                        ),
                    );
                    coo_hpd.push(i, i, d);
                    coo_unsym.push(i, i, <$ty as TestField>::from_re_im(4.5, 0.8));
                    if i + 1 < n {
                        let off = <$ty as TestField>::from_re_im(-0.75, 0.25);
                        coo_hpd.push(i, i + 1, off);
                        coo_hpd.push(i + 1, i, off.conj());

                        coo_unsym.push(i, i + 1, <$ty as TestField>::from_re_im(-0.9, 0.3));
                        coo_unsym.push(i + 1, i, <$ty as TestField>::from_re_im(-0.3, -0.4));
                    }
                }
                let (a_hpd, _) = coo_hpd.compile_csc().unwrap();
                let (a_unsym, _) = coo_unsym.compile_csr().unwrap();

                let x_true: Vec<$ty> = (0..n).map(|i| det_val::<$ty>(i * 17 + 9)).collect();
                let mut b_hpd = vec![<$ty>::ZERO; n];
                let mut b_unsym = vec![<$ty>::ZERO; n];
                spmv(
                    a_hpd.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b_hpd),
                    Accum::Replace,
                    <$ty>::ONE,
                )
                .unwrap();
                spmv(
                    a_unsym.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b_unsym),
                    Accum::Replace,
                    <$ty>::ONE,
                )
                .unwrap();

                let opts = IterativeOptions {
                    max_iterations: 200,
                    rtol: <$ty as gemmstone_core::Magnitude>::Real::from_f64($tol * 0.1),
                    atol: <$ty as gemmstone_core::Magnitude>::Real::ZERO,
                    restart: 15,
                    ..IterativeOptions::default()
                };

                let jac_hpd = JacobiPreconditioner::from_compressed(a_hpd.as_view()).unwrap();
                let jac_unsym = JacobiPreconditioner::from_compressed(a_unsym.as_view()).unwrap();
                let id = IdentityPreconditioner::new(n);

                let req = Cg::scratch_req(&a_hpd, &jac_hpd, Executor::Seq)
                    .or(Gmres::scratch_req(
                        &a_unsym,
                        &jac_unsym,
                        opts.restart,
                        Executor::Seq,
                    ))
                    .or(BiCgStab::scratch_req(&a_unsym, &id, Executor::Seq));
                let mut buf = MemBuffer::new(req);

                // CG with Jacobi preconditioner
                let mut x_cg = vec![<$ty>::ZERO; n];
                let out_cg = Cg::solve_in_place(
                    &a_hpd,
                    &jac_hpd,
                    VectorView::from_slice(&b_hpd),
                    VectorViewMut::from_slice(&mut x_cg),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                assert!(out_cg.is_converged(), "CG failed: {out_cg:?}");
                for i in 0..n {
                    assert!((x_cg[i] - x_true[i]).abs().to_f64() <= $tol * 10.0);
                }

                // Restarted GMRES with Jacobi preconditioner
                let mut x_gm = vec![<$ty>::ZERO; n];
                let out_gm = Gmres::solve_in_place(
                    &a_unsym,
                    &jac_unsym,
                    VectorView::from_slice(&b_unsym),
                    VectorViewMut::from_slice(&mut x_gm),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                assert!(out_gm.is_converged(), "GMRES failed: {out_gm:?}");
                for i in 0..n {
                    assert!((x_gm[i] - x_true[i]).abs().to_f64() <= $tol * 10.0);
                }

                // BiCGSTAB with Identity preconditioner (on dense Mat view too!)
                let dense_unsym = a_unsym.to_dense();
                let mut x_bc = vec![<$ty>::ZERO; n];
                let out_bc = BiCgStab::solve_in_place(
                    &dense_unsym,
                    &id,
                    VectorView::from_slice(&b_unsym),
                    VectorViewMut::from_slice(&mut x_bc),
                    opts,
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .unwrap();
                assert!(out_bc.is_converged(), "BiCGSTAB failed: {out_bc:?}");
                for i in 0..n {
                    assert!((x_bc[i] - x_true[i]).abs().to_f64() <= $tol * 10.0);
                }
            }
        }
    };
}

sparse_field_suite!(sparse_f32_u32, f32, u32, 1e-4);
sparse_field_suite!(sparse_f64_usize, f64, usize, 1e-11);
sparse_field_suite!(sparse_c32_u32, Complex<f32>, u32, 1e-4);
sparse_field_suite!(sparse_c64_usize, Complex<f64>, usize, 1e-11);

#[test]
fn sparse_lu_refactor_reuses_and_repivots_when_pivot_drops_or_flips() {
    // 4x4 matrix where diagonal (0, 0) initially dominates, then drops to 1e-16 (and 0.0!)
    // while off-diagonal (1, 0) stays 1.0 -> must trigger RefactorStatus::Repivoted!
    let mut coo = Coo::<f64, u32>::new(4, 4);
    let s00 = coo.push(0, 0, 10.0);
    let _ = coo.push(0, 1, 1.0);
    let _ = coo.push(1, 0, 1.0);
    let s11 = coo.push(1, 1, 5.0);
    let _ = coo.push(1, 2, 1.0);
    let _ = coo.push(2, 1, 1.0);
    let _ = coo.push(2, 2, 6.0);
    let _ = coo.push(2, 3, 1.0);
    let _ = coo.push(3, 2, 1.0);
    let _ = coo.push(3, 3, 7.0);
    let (mut mat, map) = coo.compile_csc().unwrap();

    let opts = LuOptions::default();
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let mut buf = MemBuffer::new(
        sym.refactor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut num = SparseLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    // Small smooth perturbation -> RefactorStatus::Reused!
    mat.values_mut()[map.slot(s00).offset()] = 9.5;
    mat.values_mut()[map.slot(s11).offset()] = 5.2;
    num = num
        .refactor(mat.as_view(), Executor::Seq, MemStack::new(&mut buf))
        .unwrap();
    let status = num.status().unwrap();
    assert_eq!(status, RefactorStatus::Reused);

    // Drop diagonal (0, 0) to 0.0 -> forces pivoting with row 1 -> RefactorStatus::Repivoted!
    mat.values_mut()[map.slot(s00).offset()] = 0.0;
    num = num
        .refactor(mat.as_view(), Executor::Seq, MemStack::new(&mut buf))
        .unwrap();
    let status = num.status().unwrap();
    assert_eq!(status, RefactorStatus::Repivoted);

    let rhs = [1.0_f64, 2.0, 3.0, 4.0];
    let mut sol = rhs;
    num.solve_vec_in_place(
        VectorViewMut::from_slice(&mut sol),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let berr = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&rhs),
        VectorView::from_slice(&sol),
    )
    .unwrap();
    assert!(berr < 1e-14, "repivoted backward error too large: {berr}");

    // Now re-factor with s00 = 10.0 (so row 0 is the active pivot for col 0), then drop s00 to
    // -1e-16 (sign flip + near-zero active diagonal) -> triggers Repivoted cleanly.
    mat.values_mut()[map.slot(s00).offset()] = 10.0;
    num = SparseLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    mat.values_mut()[map.slot(s00).offset()] = -1e-16;
    num = num
        .refactor(mat.as_view(), Executor::Seq, MemStack::new(&mut buf))
        .unwrap();
    let status = num.status().unwrap();
    assert_eq!(status, RefactorStatus::Repivoted);

    // Verify sparse iterative refinement works and improves a perturbed solution.
    let mut ref_buf = MemBuffer::new(num.refine_scratch_req(Executor::Seq));
    let mut sol2 = rhs;
    num.solve_vec_in_place(
        VectorViewMut::from_slice(&mut sol2),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    for v in &mut sol2 {
        *v *= 1.0 + 1e-6;
    }
    let report = num
        .refine_in_place(
            mat.as_view(),
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut sol2),
            5,
            Executor::Seq,
            MemStack::new(&mut ref_buf),
        )
        .unwrap();
    assert!(report.final_backward_error < report.initial_backward_error);
    assert!(report.final_backward_error < 1e-14);
    assert_eq!(report.status, RefinementStatus::Converged);

    // The second elimination step fails in the original column given by the ordering.
    let mut coo_sing = Coo::<f64, u32>::new(2, 2);
    coo_sing.push(0, 0, 1.0);
    coo_sing.push(0, 1, 2.0);
    coo_sing.push(1, 0, 2.0);
    coo_sing.push(1, 1, 4.0);
    let (sing, _) = coo_sing.compile_csc().unwrap();
    let sym_s = SymbolicLu::with_options(sing.pattern(), opts.symbolic).unwrap();
    let mut buf_s = MemBuffer::new(sym_s.factor_scratch_req::<f64>(Executor::Seq));
    assert_eq!(
        SparseLu::factor(
            sing.as_view(),
            &sym_s,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf_s),
        )
        .unwrap_err(),
        SolveError::singular(sym_s.col_perm()[1] as usize)
    );
}

#[test]
fn krylov_observable_not_converged_diagnostics() {
    let id3 = IdentityPreconditioner::new(3);

    // 1. CG on indefinite matrix reports NotPositiveDefinite.
    let indef =
        Mat::from_row_major_vec(3, 3, vec![1.0_f64, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 3.0])
            .unwrap();
    let rhs = [1.0_f64, 1.0, 1.0];
    let mut x = [0.0_f64; 3];
    let mut buf = MemBuffer::new(
        Cg::scratch_req(&indef, &id3, Executor::Seq)
            .or(Gmres::scratch_req(&indef, &id3, 3, Executor::Seq))
            .or(BiCgStab::scratch_req(&indef, &id3, Executor::Seq)),
    );
    let out = Cg::solve_in_place(
        &indef,
        &id3,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(matches!(
        out,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            ..
        }
    ));

    // 2. MaxIterations reported explicitly when budget is too small.
    let spd = Mat::from_row_major_vec(3, 3, vec![4.0_f64, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0])
        .unwrap();
    x.fill(0.0);
    let tight_opts = IterativeOptions {
        max_iterations: 1,
        rtol: 1e-14,
        atol: 0.0,
        restart: 1,
        ..IterativeOptions::default()
    };
    let out_max = Cg::solve_in_place(
        &spd,
        &id3,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        tight_opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(matches!(
        out_max,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: 1,
            ..
        }
    ));

    // 3. BiCGSTAB breakdown on skew/nilpotent matrix (`r_hat^T A r == 0`).
    let skew =
        Mat::from_row_major_vec(3, 3, vec![0.0_f64, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            .unwrap();
    let rhs_skew = [1.0_f64, 0.0, 0.0];
    x.fill(0.0);
    let out_bd = BiCgStab::solve_in_place(
        &skew,
        &id3,
        VectorView::from_slice(&rhs_skew),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(matches!(
        out_bd,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::Breakdown,
            ..
        }
    ));

    // 4. GMRES stagnation / breakdown on singular inconsistent system (`A = 0, b != 0`).
    let zero = Mat::<f64>::zeros(3, 3);
    x.fill(0.0);
    let out_gm_bad = Gmres::solve_in_place(
        &zero,
        &id3,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions {
            max_iterations: 10,
            rtol: 1e-12,
            atol: 0.0,
            restart: 3,
            ..IterativeOptions::default()
        },
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(matches!(
        out_gm_bad,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::Breakdown | TerminationReason::Stagnated,
            ..
        }
    ));

    // 5. NonFinite RHS reported cleanly as NotConverged(NonFinite).
    let nan_rhs = [f64::NAN, 1.0, 2.0];
    x.fill(0.0);
    let out_nan = Gmres::solve_in_place(
        &spd,
        &id3,
        VectorView::from_slice(&nan_rhs),
        VectorViewMut::from_slice(&mut x),
        IterativeOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(matches!(
        out_nan,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            ..
        }
    ));

    // 6. Scale-invariance check: tiny 1e-9 conductance matrix in f32 with O(1) RHS
    // must NOT false-trigger GMRES happy breakdown!
    let tiny = Mat::from_row_major_vec(
        3,
        3,
        vec![4e-9_f32, 1e-9, 0.0, 1e-9, 4e-9, 1e-9, 0.0, 1e-9, 4e-9],
    )
    .unwrap();
    let rhs_f32 = [5e-9_f32, 6e-9, 5e-9]; // exact solution [1, 1, 1]
    let mut x_f32 = [0.0_f32; 3];
    let mut buf32 = MemBuffer::new(Gmres::scratch_req(&tiny, &id3, 3, Executor::Seq));
    let out_tiny = Gmres::solve_in_place(
        &tiny,
        &id3,
        VectorView::from_slice(&rhs_f32),
        VectorViewMut::from_slice(&mut x_f32),
        IterativeOptions {
            max_iterations: 20,
            rtol: 1e-5_f32,
            atol: 0.0,
            restart: 3,
            ..IterativeOptions::default()
        },
        Executor::Seq,
        MemStack::new(&mut buf32),
    )
    .unwrap();
    assert!(
        out_tiny.is_converged(),
        "tiny-scale GMRES failed: {out_tiny:?}"
    );
    for &v in &x_f32 {
        assert!((v - 1.0_f32).abs() < 1e-4);
    }

    // 7. CG rejects complex non-Hermitian matrix cleanly.
    let non_herm = Mat::from_row_major_vec(
        2,
        2,
        vec![
            Complex::from_cartesian(4.0_f64, 0.0),
            Complex::from_cartesian(1.0, 2.0),
            Complex::from_cartesian(1.0, 2.0), // symmetric, NOT Hermitian
            Complex::from_cartesian(4.0, 0.0),
        ],
    )
    .unwrap();
    let id2 = IdentityPreconditioner::new(2);
    let rhs_c = [
        Complex::from_cartesian(1.0_f64, 0.0),
        Complex::from_cartesian(0.0, 1.0),
    ];
    let mut x_c = [Complex::from_cartesian(0.0_f64, 0.0); 2];
    let mut cbuf = MemBuffer::new(Cg::scratch_req(&non_herm, &id2, Executor::Seq));
    let out_nh = Cg::solve_in_place(
        &non_herm,
        &id2,
        VectorView::from_slice(&rhs_c),
        VectorViewMut::from_slice(&mut x_c),
        IterativeOptions::default(),
        Executor::Seq,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    assert!(matches!(
        out_nh,
        IterativeOutcome::NotConverged {
            reason: TerminationReason::NotPositiveDefinite,
            ..
        }
    ));

    // 8. Subnormal RHS + matrix scale in GMRES (verifies no `1.0 / beta` or `1.0 / scale` overflow!).
    let sub = f64::MIN_POSITIVE * 0.25;
    assert!((1.0_f64 / sub).is_infinite());
    let a_sub = Mat::from_row_major_vec(2, 2, vec![2.0_f64, 0.5, 0.5, 2.0]).unwrap();
    let rhs_sub = [2.5 * sub, 2.5 * sub]; // exact solution [sub, sub]
    let mut x_sub = [0.0_f64; 2];
    let mut sub_buf = MemBuffer::new(Gmres::scratch_req(&a_sub, &id2, 2, Executor::Seq));
    let out_sub = Gmres::solve_in_place(
        &a_sub,
        &id2,
        VectorView::from_slice(&rhs_sub),
        VectorViewMut::from_slice(&mut x_sub),
        IterativeOptions {
            max_iterations: 10,
            rtol: 1e-12,
            atol: 0.0,
            restart: 2,
            ..IterativeOptions::default()
        },
        Executor::Seq,
        MemStack::new(&mut sub_buf),
    )
    .unwrap();
    assert!(
        out_sub.is_converged(),
        "subnormal GMRES failed: {out_sub:?}"
    );
    assert!((x_sub[0] - sub).abs() <= sub * 1e-10);
    assert!((x_sub[1] - sub).abs() <= sub * 1e-10);
}

#[test]
fn sparse_lu_edge_cases_empty_singleton_antidiag_and_heavy_fill_arrow() {
    let opts = LuOptions::default();

    // 1. Empty 0x0 and singleton 1x1 systems.
    for n in [0usize, 1] {
        let mut coo = Coo::<f64, u32>::new(n, n);
        if n == 1 {
            coo.push(0, 0, 5.0);
        }
        let (mat, _) = coo.compile_csc().unwrap();
        let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
        let mut buf = MemBuffer::new(
            sym.refactor_scratch_req::<f64>(Executor::Seq)
                .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
        );
        let mut num = SparseLu::factor(
            mat.as_view(),
            &sym,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        num = num
            .refactor(mat.as_view(), Executor::Seq, MemStack::new(&mut buf))
            .unwrap();
        assert_eq!(num.status(), Some(RefactorStatus::Reused));
        let mut rhs = vec![10.0_f64; n];
        num.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        if n == 1 {
            assert_eq!(rhs[0], 2.0);
        }
    }

    // 2. Anti-diagonal permutation matrix: zero on every diagonal entry -> full off-diagonal pivoting.
    let n_anti = 16;
    let mut coo_anti = Coo::<f64, u32>::new(n_anti, n_anti);
    for i in 0..n_anti {
        coo_anti.push(i, n_anti - 1 - i, (i + 1) as f64);
    }
    let (anti, _) = coo_anti.compile_csc().unwrap();
    let sym_a = SymbolicLu::with_options(anti.pattern(), opts.symbolic).unwrap();
    let mut buf_a = MemBuffer::new(
        sym_a
            .refactor_scratch_req::<f64>(Executor::Seq)
            .or(sym_a.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut num_a = SparseLu::factor(
        anti.as_view(),
        &sym_a,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf_a),
    )
    .unwrap();
    num_a = num_a
        .refactor(anti.as_view(), Executor::Seq, MemStack::new(&mut buf_a))
        .unwrap();
    assert_eq!(num_a.status(), Some(RefactorStatus::Reused));
    let rhs_a: Vec<f64> = (1..=n_anti).map(|k| (k * k) as f64).collect();
    let mut sol_a = rhs_a.clone();
    num_a
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut sol_a),
            ConjTrans::NoTrans,
            Executor::Seq,
            MemStack::new(&mut buf_a),
        )
        .unwrap();
    for i in 0..n_anti {
        // anti[i, n-1-i] = i+1, so sol_a[n-1-i] = rhs_a[i] / (i+1) = i+1
        assert!((sol_a[n_anti - 1 - i] - (i + 1) as f64).abs() < 1e-13);
    }

    // 3. 60x60 heavy fill-in arrow matrix (dense row 0 + dense col 0 + diagonal):
    // triggers Shell-sort path (`len > 24`) in `sort_sparse_lane`, heavy DFS fill-in,
    // and structural-zero-at-factor -> nonzero-at-refactor value transition!
    let n = 60;
    let mut coo_arrow = Coo::<f64, usize>::new(n, n);
    let mut zero_slots = Vec::new();
    coo_arrow.push(0, 0, 100.0);
    for i in 1..n {
        coo_arrow.push(i, i, 50.0 + (i % 7) as f64);
        // Initially stamp half of the arrow off-diagonals as exact 0.0 (structural zeros)
        let v_col = if i % 2 == 0 { 0.0 } else { 0.5 };
        let v_row = if i % 2 == 0 { 0.0 } else { -0.4 };
        let t_col = coo_arrow.push(i, 0, v_col);
        let t_row = coo_arrow.push(0, i, v_row);
        if i % 2 == 0 {
            zero_slots.push((t_col, t_row));
        }
    }
    let (mut arrow, map) = coo_arrow.compile_csc().unwrap();
    // Use Natural + no BTF to specifically exercise heavy fill-in (`len > 24` Shell-sort path).
    let nat_opts = LuOptions::new(gemmstone_sparse::Ordering::Natural, false);
    let sym = SymbolicLu::with_options(arrow.pattern(), nat_opts.symbolic).unwrap();
    let mut buf = MemBuffer::new(
        sym.refactor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut num = SparseLu::factor(
        arrow.as_view(),
        &sym,
        nat_opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    // Now turn on all structural-zero entries and refactor without repivoting!
    for &(tc, tr) in &zero_slots {
        arrow.values_mut()[map.slot(tc).offset()] = 0.7;
        arrow.values_mut()[map.slot(tr).offset()] = -0.6;
    }
    num = num
        .refactor(arrow.as_view(), Executor::Seq, MemStack::new(&mut buf))
        .unwrap();
    let status = num.status().unwrap();
    assert_eq!(status, RefactorStatus::Reused);
    // Heavy fill-in occurred in Natural order (columns > 24 entries in U!)
    assert!(num.u_nnz() > 1000);

    // Compare against AMD and COLAMD: both eliminate hub fill-in (>10x reduction in nnz(L + U))!
    for ord in [
        gemmstone_sparse::Ordering::Amd,
        gemmstone_sparse::Ordering::Colamd,
    ] {
        let ord_opts = LuOptions::new(ord, true);
        let sym_o = SymbolicLu::with_options(arrow.pattern(), ord_opts.symbolic).unwrap();
        let mut buf_o = MemBuffer::new(sym_o.factor_scratch_req::<f64>(Executor::Seq));
        let num_o = SparseLu::factor(
            arrow.as_view(),
            &sym_o,
            ord_opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf_o),
        )
        .unwrap();
        assert!(
            num_o.l_nnz() + num_o.u_nnz() < 200,
            "{ord:?} failed to eliminate arrow fill-in: L={} U={}",
            num_o.l_nnz(),
            num_o.u_nnz()
        );
    }

    let x_true: Vec<f64> = (0..n).map(|i| (i as f64) * 0.25 - 3.0).collect();
    let mut b = vec![0.0_f64; n];
    spmv(
        arrow.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let mut x_got = b.clone();
    num.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x_got),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let berr = sparse_componentwise_backward_error(
        arrow.as_view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x_got),
    )
    .unwrap();
    assert!(berr < 1e-13, "arrow refactor backward error={berr}");
    for i in 0..n {
        assert!((x_got[i] - x_true[i]).abs() < 1e-11);
    }
}

#[test]
fn freeze_then_refactor_and_pattern_mismatch_are_safe() {
    let opts = LuOptions::default();
    let mut coo1 = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo1.push(i, i, 5.0 + i as f64);
    }
    coo1.push(0, 1, 1.0);
    coo1.push(1, 0, -0.5);
    coo1.push(2, 3, 0.8);
    coo1.push(3, 2, -0.3);
    let (mut m1, _) = coo1.compile_csc().unwrap();

    // Same (n=4, nnz=8) but different sparsity pattern!
    let mut coo2 = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo2.push(i, i, 5.0 + i as f64);
    }
    coo2.push(0, 2, 1.0);
    coo2.push(2, 0, -0.5);
    coo2.push(1, 3, 0.8);
    coo2.push(3, 1, -0.3);
    let (m2, _) = coo2.compile_csc().unwrap();

    let sym = SymbolicLu::with_options(m1.pattern(), opts.symbolic).unwrap();
    let mut buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let mut num = SparseLu::factor(
        m1.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    // Different sparsity pattern with identical (n, nnz) must be rejected.
    assert!(
        SparseLu::factor(
            m2.as_view(),
            &sym,
            opts.numeric,
            Executor::Seq,
            MemStack::new(&mut buf)
        )
        .is_err()
    );
    assert!(
        num.clone()
            .refactor(m2.as_view(), Executor::Seq, MemStack::new(&mut buf))
            .is_err()
    );

    // Freeze then refactor and workspace reuse must rebuild inv_row_perm instead of panicking.
    num.freeze();
    for v in m1.values_mut() {
        *v *= 2.0;
    }
    num = num
        .refactor(m1.as_view(), Executor::Seq, MemStack::new(&mut buf))
        .unwrap();
    let st = num.status().unwrap();
    assert_eq!(st, RefactorStatus::Reused);
    num.freeze();
    let mut workspace = num.into_workspace();
    let num = workspace
        .factor(m1.as_view(), MemStack::new(&mut buf))
        .unwrap();
    let mut rhs = [1.0, 2.0, 3.0, 4.0];
    let orig_rhs = rhs;
    num.solve_vec_in_place(
        VectorViewMut::from_slice(&mut rhs),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let berr = sparse_componentwise_backward_error(
        m1.as_view(),
        VectorView::from_slice(&orig_rhs),
        VectorView::from_slice(&rhs),
    )
    .unwrap();
    assert!(berr < 1e-14, "post-freeze solve backward error={berr:e}");
}

#[test]
fn krylov_extreme_scale_inner_products_and_option_validation() {
    // 4x4 SPD tridiagonal matrix with extreme RHS scales 1e200 and 1e-200 where unscaled
    // inner_product overflows to Inf or underflows to 0.
    let mut coo = Coo::<f64, u32>::new(4, 4);
    for i in 0..4 {
        coo.push(i, i, 4.0);
        if i + 1 < 4 {
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -1.0);
        }
    }
    let (a, _) = coo.compile_csc().unwrap();
    let id = IdentityPreconditioner::new(4);
    let opts = IterativeOptions {
        max_iterations: 50,
        rtol: 1e-12,
        atol: 0.0,
        restart: 10,
        ..IterativeOptions::default()
    };

    let req = Cg::scratch_req(&a, &id, Executor::Seq)
        .or(BiCgStab::scratch_req(&a, &id, Executor::Seq))
        .or(Gmres::scratch_req(&a, &id, 10, Executor::Seq));
    let mut buf = MemBuffer::new(req);

    for scale in [1e200_f64, 1e-200_f64] {
        let x_true = [1.0 * scale, 2.0 * scale, -1.5 * scale, 0.5 * scale];
        let mut b = [0.0_f64; 4];
        spmv(
            a.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_true),
            VectorViewMut::from_slice(&mut b),
            Accum::Replace,
            1.0,
        )
        .unwrap();

        let mut x_cg = [0.0_f64; 4];
        let out_cg = Cg::solve_in_place(
            &a,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_cg),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out_cg.is_converged(),
            "CG failed at scale {scale:e}: {out_cg:?}"
        );
        for i in 0..4 {
            assert!((x_cg[i] - x_true[i]).abs() <= scale * 1e-11);
        }

        let mut x_bi = [0.0_f64; 4];
        let out_bi = BiCgStab::solve_in_place(
            &a,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_bi),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out_bi.is_converged(),
            "BiCgStab failed at scale {scale:e}: {out_bi:?}"
        );
        for i in 0..4 {
            assert!((x_bi[i] - x_true[i]).abs() <= scale * 1e-11);
        }

        let mut x_gm = [0.0_f64; 4];
        let out_gm = Gmres::solve_in_place(
            &a,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x_gm),
            opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();
        assert!(
            out_gm.is_converged(),
            "GMRES failed at scale {scale:e}: {out_gm:?}"
        );
        for i in 0..4 {
            assert!((x_gm[i] - x_true[i]).abs() <= scale * 1e-11);
        }
    }

    // Invalid tolerances are configuration errors.
    let bad_opts = IterativeOptions {
        max_iterations: 10,
        rtol: f64::NAN,
        atol: 0.0,
        restart: 4,
        ..IterativeOptions::default()
    };
    let b = [1.0, 2.0, 3.0, 4.0];
    let mut x = [0.0; 4];
    for out in [
        Cg::solve_in_place(
            &a,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            bad_opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        BiCgStab::solve_in_place(
            &a,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            bad_opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
        Gmres::solve_in_place(
            &a,
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            bad_opts,
            Executor::Seq,
            MemStack::new(&mut buf),
        ),
    ] {
        assert!(matches!(out, Err(SolveError::InvalidOption { .. })));
    }
}

#[test]
fn numeric_lu_preconditioner_zero_diag_jacobi_spmv_real_complex_and_trans_refine() {
    use gemmstone_sparse::spmv_real_complex;

    // 1. MNA-like matrix with a zero diagonal entry (voltage source branch row 3).
    let mut coo_mna = Coo::<f64, u32>::new(4, 4);
    coo_mna.push(0, 0, 2.0);
    coo_mna.push(0, 1, -1.0);
    coo_mna.push(0, 3, 1.0);
    coo_mna.push(1, 0, -1.0);
    coo_mna.push(1, 1, 3.0);
    coo_mna.push(1, 2, -1.0);
    coo_mna.push(2, 1, -1.0);
    coo_mna.push(2, 2, 2.5);
    coo_mna.push(3, 0, 1.0);
    // Notice (3, 3) is absent (0.0) — standard MNA voltage-source constraint!
    let (mna, _) = coo_mna.compile_csc().unwrap();

    // Standard Jacobi rejects zero diagonal; fallback Jacobi succeeds.
    assert_eq!(
        JacobiPreconditioner::from_compressed(mna.as_view()).unwrap_err(),
        SolveError::singular(3)
    );
    let jac = JacobiPreconditioner::from_compressed_with_fallback(mna.as_view(), 1.0).unwrap();
    let opts = IterativeOptions {
        max_iterations: 40,
        rtol: 1e-12,
        atol: 0.0,
        restart: 10,
        ..IterativeOptions::default()
    };
    let b = [1.0, 2.0, -1.0, 5.0];
    let mut x_jac = [0.0_f64; 4];
    let mut buf = MemBuffer::new(Gmres::scratch_req(&mna, &jac, 10, Executor::Seq));
    let out_jac = Gmres::solve_in_place(
        &mna,
        &jac,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_jac),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!(
        out_jac.is_converged(),
        "fallback Jacobi GMRES failed: {out_jac:?}"
    );

    // 2. SparseLuPreconditioner converges in 1 iteration on exact matrix and <= 3 on perturbed.
    let sym = SymbolicLu::with_options(mna.pattern(), LuOptions::default().symbolic).unwrap();
    let mut lu_buf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let num = SparseLu::factor(
        mna.as_view(),
        &sym,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut lu_buf),
    )
    .unwrap();
    let pre = gemmstone_sparse::Factorization::as_preconditioner(&num);
    let mut gm_buf = MemBuffer::new(Gmres::scratch_req(&mna, &pre, 10, Executor::Seq));
    let mut x_lu = [0.0_f64; 4];
    let out_lu = Gmres::solve_in_place(
        &mna,
        &pre,
        VectorView::from_slice(&b),
        VectorViewMut::from_slice(&mut x_lu),
        opts,
        Executor::Seq,
        MemStack::new(&mut gm_buf),
    )
    .unwrap();
    assert!(
        out_lu.is_converged() && out_lu.iterations() <= 1,
        "LU-preconditioned GMRES: {out_lu:?}"
    );
    for i in 0..4 {
        assert!((x_lu[i] - x_jac[i]).abs() < 1e-10);
    }

    // 3. spmv_real_complex matches dense complex product across NoTrans/Trans/ConjTrans and alpha.
    let x_c = [
        Complex::from_cartesian(1.0, -2.0),
        Complex::from_cartesian(0.5, 1.5),
        Complex::from_cartesian(-3.0, 0.25),
        Complex::from_cartesian(2.0, -0.5),
    ];
    let alpha_c = Complex::from_cartesian(0.5, -1.25);
    let dense_mna = mna.to_dense();
    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut y_got = [Complex::from_cartesian(1.0, 1.0); 4];
        spmv_real_complex(
            mna.as_view(),
            trans,
            VectorView::from_slice(&x_c),
            VectorViewMut::from_slice(&mut y_got),
            Accum::Add,
            alpha_c,
        )
        .unwrap();
        for r in 0..4 {
            let mut sum = Complex::ZERO;
            for c in 0..4 {
                let a_rc = match trans {
                    ConjTrans::NoTrans => dense_mna[(r, c)],
                    ConjTrans::Trans | ConjTrans::ConjTrans => dense_mna[(c, r)],
                };
                sum += x_c[c].scale(a_rc);
            }
            let expected = Complex::from_cartesian(1.0, 1.0) + KernelScalar::mul_fast(alpha_c, sum);
            assert!((y_got[r] - expected).abs() < 1e-13);
        }
    }

    // 4. Column-major spmm matches row-major spmm.
    let x_rm = Mat::from_fn(4, 3, |r, c| (r + 1) as f64 - 0.3 * (c as f64));
    let mut x_cm = Mat::<f64>::zeros_col_major(4, 3);
    for r in 0..4 {
        for c in 0..3 {
            x_cm[(r, c)] = x_rm[(r, c)];
        }
    }
    let mut y_rm = Mat::<f64>::zeros(4, 3);
    let mut y_cm = Mat::<f64>::zeros_col_major(4, 3);
    spmm(
        mna.as_view(),
        ConjTrans::NoTrans,
        x_rm.view(),
        y_rm.view_mut(),
        Accum::Replace,
        1.5,
    )
    .unwrap();
    spmm(
        mna.as_view(),
        ConjTrans::NoTrans,
        x_cm.view(),
        y_cm.view_mut(),
        Accum::Replace,
        1.5,
    )
    .unwrap();
    for r in 0..4 {
        for c in 0..3 {
            assert!((y_rm[(r, c)] - y_cm[(r, c)]).abs() < 1e-14);
        }
    }

    // 5. Sparse refine_with_trans_in_place on complex system (Trans & ConjTrans).
    let mut coo_c = Coo::<Complex<f32>, u32>::new(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            let base = 1.0_f32 / ((i + j + 1) as f32);
            coo_c.push(
                i,
                j,
                Complex::from_cartesian(
                    base,
                    if i == j {
                        0.02
                    } else {
                        0.01 * ((i as f32) - (j as f32))
                    },
                ),
            );
        }
    }
    let (mc, _) = coo_c.compile_csc().unwrap();
    let sym_c = SymbolicLu::with_options(mc.pattern(), LuOptions::default().symbolic).unwrap();
    let mut cbuf = MemBuffer::new(sym_c.factor_scratch_req::<Complex<f32>>(Executor::Seq));
    let num_c = SparseLu::factor(
        mc.as_view(),
        &sym_c,
        LuOptions::default().numeric,
        Executor::Seq,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    let mut rbuf = MemBuffer::new(
        sym_c
            .solve_scratch_req::<Complex<f32>>(1, Executor::Seq)
            .or(num_c.refine_scratch_req(Executor::Seq)),
    );
    let xc_true = [
        Complex::from_cartesian(1.0_f32, -0.5),
        Complex::from_cartesian(-2.0, 1.25),
        Complex::from_cartesian(0.75, 0.5),
    ];
    for trans in [ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut bc = [Complex::ZERO; 3];
        spmv(
            mc.as_view(),
            trans,
            VectorView::from_slice(&xc_true),
            VectorViewMut::from_slice(&mut bc),
            Accum::Replace,
            Complex::ONE,
        )
        .unwrap();
        let mut xc = bc;
        num_c
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut xc),
                trans,
                Executor::Seq,
                MemStack::new(&mut rbuf),
            )
            .unwrap();
        let rep = num_c
            .refine_with_trans_in_place(
                mc.as_view(),
                trans,
                VectorView::from_slice(&bc),
                VectorViewMut::from_slice(&mut xc),
                5,
                Executor::Seq,
                MemStack::new(&mut rbuf),
            )
            .unwrap();
        assert!(
            rep.final_backward_error <= rep.initial_backward_error
                && rep.final_backward_error < 1e-6,
            "sparse complex {trans:?} refine: {rep:?}"
        );
    }

    // 6. max_transversal prefers natural diagonal when full diagonal is present.
    let mut coo_diag = Coo::<f64, u32>::new(5, 5);
    for i in 0..5 {
        coo_diag.push(i, i, 10.0);
        coo_diag.push((i + 1) % 5, i, 1.0);
    }
    let (md, _) = coo_diag.compile_csc().unwrap();
    let (rm, cm, rank) = gemmstone_sparse::max_transversal(md.pattern()).unwrap();
    assert_eq!(rank, 5);
    assert_eq!(rm, vec![0, 1, 2, 3, 4]);
    assert_eq!(cm, vec![0, 1, 2, 3, 4]);

    // 7. compressed_norm_1 (CSC and CSR) and SparseLu::estimate_rcond_1 match dense Lu::estimate_rcond_1.
    let dense_norm = gemmstone_dense::matrix_norm_1(dense_mna.view()).unwrap();
    let csc_norm = gemmstone_sparse::compressed_norm_1(mna.as_view()).unwrap();
    let csr_mna = mna.clone().into_transpose();
    // Note: transpose flips columns <-> rows, so compile CSR directly to test identical matrix in CSR.
    let _ = csr_mna;
    let mut coo_csr = Coo::<f64, u32>::new(4, 4);
    for r in 0..4 {
        for c in 0..4 {
            if dense_mna[(r, c)] != 0.0 {
                coo_csr.push(r, c, dense_mna[(r, c)]);
            }
        }
    }
    let (mna_csr, _) = coo_csr.compile_csr().unwrap();
    let csr_norm = gemmstone_sparse::compressed_norm_1(mna_csr.as_view()).unwrap();
    assert!((csc_norm - dense_norm).abs() < 1e-14);
    assert!((csr_norm - dense_norm).abs() < 1e-14);

    let mut rc_buf = MemBuffer::new(
        num.rcond_scratch_req(Executor::Seq)
            .or(gemmstone_dense::Lu::<f64>::factor_scratch_req(
                4,
                Executor::Seq,
            ))
            .or(gemmstone_dense::Lu::<f64>::rcond_scratch_req(
                4,
                Executor::Seq,
            )),
    );
    let sparse_rc = num
        .estimate_rcond_1(csc_norm, Executor::Seq, MemStack::new(&mut rc_buf))
        .unwrap();
    let dense_lu = gemmstone_dense::Lu::factor_with_scratch(
        dense_mna.view(),
        gemmstone_dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut rc_buf),
    )
    .unwrap();
    let dense_rc = dense_lu
        .estimate_rcond_1(dense_norm, Executor::Seq, MemStack::new(&mut rc_buf))
        .unwrap();
    assert!(
        (sparse_rc - dense_rc).abs() < 1e-12,
        "sparse rcond {sparse_rc} vs dense rcond {dense_rc}"
    );

    let mc_dense = mc.to_dense();
    let mc_norm = gemmstone_sparse::compressed_norm_1(mc.as_view()).unwrap();
    assert!((mc_norm - gemmstone_dense::matrix_norm_1(mc_dense.view()).unwrap()).abs() < 1e-6);
    let mut rc_cbuf = MemBuffer::new(num_c.rcond_scratch_req(Executor::Seq));
    let mc_rc = num_c
        .estimate_rcond_1(mc_norm, Executor::Seq, MemStack::new(&mut rc_cbuf))
        .unwrap();
    assert!(mc_rc > 0.0 && mc_rc <= 1.0);
}

#[test]
fn ordering_and_matching_check_the_pattern_contract() {
    use gemmstone_sparse::{amd_order, btf_decompose, colamd_order, max_transversal};

    let csr = CompressedPattern::new(Major::Row, 1, 1, vec![0usize, 1], vec![0]).unwrap();
    let wrong_major = SolveError::Structure(StructureError::WrongMajor {
        expected: Major::Col,
        actual: Major::Row,
    });
    assert_eq!(amd_order(&csr).unwrap(), [0]);
    assert_eq!(colamd_order(&csr).unwrap_err(), wrong_major);
    assert_eq!(btf_decompose(&csr).unwrap_err(), wrong_major);
    assert_eq!(max_transversal(&csr).unwrap_err(), wrong_major);

    let tall = CompressedPattern::new(
        Major::Col,
        isize::MAX as usize,
        3,
        vec![0usize, 1, 1, 2],
        vec![0, isize::MAX as usize - 1],
    )
    .unwrap();
    let rectangular = SolveError::NonSquare;
    assert_eq!(amd_order(&tall).unwrap_err(), rectangular);
    assert_eq!(btf_decompose(&tall).unwrap_err(), rectangular);
    assert_eq!(max_transversal(&tall).unwrap_err(), rectangular);

    let mut perm = colamd_order(&tall).unwrap();
    perm.sort_unstable();
    assert_eq!(perm, [0, 1, 2]);
}

#[test]
fn ilut_rejects_rectangular_inputs_before_sizing_scratch() {
    use gemmstone_sparse::{IlutOptions, IlutPreconditioner, IlutWorkspace, StackReq};

    let pattern =
        CompressedPattern::new(Major::Col, isize::MAX as usize, 1, vec![0usize, 1], vec![0])
            .unwrap();
    let matrix = pattern.filled(1.0);
    let options = IlutOptions::default();
    assert!(matches!(
        IlutPreconditioner::factor(matrix.as_view(), options),
        Err(SolveError::NonSquare)
    ));

    let mut ws = IlutWorkspace::new();
    let mut scratch = MemBuffer::new(StackReq::EMPTY);
    assert!(matches!(
        ws.factor(matrix.as_view(), options, &mut scratch),
        Err(SolveError::NonSquare)
    ));
    assert!(scratch.is_empty());
}
