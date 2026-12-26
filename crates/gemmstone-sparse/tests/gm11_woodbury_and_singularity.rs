//! Integration tests for Sprint GM11 Track B:
//! - [`WoodburySolver`] incremental rank-`k` sparse updates over [`SparseLu`], [`SparseCholesky`],
//!   and [`SparseLdlt`] across `f32`, `f64`, `Complex32`, and `Complex64`, including `NoTrans`,
//!   `Trans`, `ConjTrans`, branch updates, switch flips, and `Factorization` / `Preconditioner`.
//! - Sparse [`SingularityWitness`] localization via [`diagnose_sparse_singularity`] and
//!   [`factor_or_diagnose`] on 200-node floating RC subcircuits, ideal voltage-source KCL loops,
//!   structural rank deficiencies, and complex RF AC MNA circuits.
#![forbid(unsafe_code)]

use gemmstone_core::{
    Complex, Complex32, Complex64, ConjTrans, Executor, Factorization, Float, KernelScalar,
    Magnitude, MemBuffer, MemStack, NumericError, Preconditioner, Scratch, SolveError,
    SolveWorkspace, VectorView, VectorViewMut,
};
use gemmstone_matrix::Mat;
use gemmstone_sparse::singularity::{
    SingularityOptions, diagnose_sparse_singularity, diagnose_sparse_singularity_with_options,
    factor_or_diagnose,
};
use gemmstone_sparse::woodbury::{WoodburyBranchUpdate, WoodburySolver};
use gemmstone_sparse::{
    CompressedMat, Coo, LuOptions, Major, NumericLuOptions, Ordering, SparseCholesky, SparseLdlt,
    SparseLu, SymbolicCholesky, SymbolicLu, SymbolicLuOptions,
};

fn build_unsymmetric_grid_csc<T: KernelScalar>(nx: usize, ny: usize) -> CompressedMat<T, usize> {
    let n = nx * ny;
    let mut coo = Coo::<T, usize>::new(n, n);

    for y in 0..ny {
        for x in 0..nx {
            let idx = y * nx + x;
            let diag_re = 6.0 + 0.1 * ((idx % 7) as f64);
            let diag_im = if T::IS_REAL {
                0.0
            } else {
                0.8 + 0.05 * ((idx % 5) as f64)
            };
            coo.push(
                idx,
                idx,
                T::from_real_imag(T::Real::from_f64(diag_re), T::Real::from_f64(diag_im)),
            );

            if x + 1 < nx {
                let right = idx + 1;
                coo.push(
                    idx,
                    right,
                    T::from_real_imag(
                        T::Real::from_f64(-1.1),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.25 }),
                    ),
                );
                coo.push(
                    right,
                    idx,
                    T::from_real_imag(
                        T::Real::from_f64(-0.85),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.15 }),
                    ),
                );
            }

            if y + 1 < ny {
                let up = idx + nx;
                coo.push(
                    idx,
                    up,
                    T::from_real_imag(
                        T::Real::from_f64(-0.95),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.2 }),
                    ),
                );
                coo.push(
                    up,
                    idx,
                    T::from_real_imag(
                        T::Real::from_f64(-1.05),
                        T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.3 }),
                    ),
                );
            }
        }
    }

    let (csc, _) = coo.compile_csc().expect("compile unsymmetric grid CSC");
    csc
}

fn build_hpd_grid_csc<T: KernelScalar>(nx: usize, ny: usize) -> CompressedMat<T, usize> {
    let n = nx * ny;
    let mut coo = Coo::<T, usize>::new(n, n);

    for y in 0..ny {
        for x in 0..nx {
            let idx = y * nx + x;
            let diag_re = 6.5 + 0.15 * ((idx % 5) as f64);
            coo.push(idx, idx, T::from_real(T::Real::from_f64(diag_re)));

            if x + 1 < nx {
                let right = idx + 1;
                let off = T::from_real_imag(
                    T::Real::from_f64(-1.0),
                    T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.2 }),
                );
                coo.push(idx, right, off);
                coo.push(right, idx, off.conj());
            }

            if y + 1 < ny {
                let up = idx + nx;
                let off = T::from_real_imag(
                    T::Real::from_f64(-0.9),
                    T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.15 }),
                );
                coo.push(idx, up, off);
                coo.push(up, idx, off.conj());
            }
        }
    }

    let (csc, _) = coo.compile_csc().expect("compile HPD grid CSC");
    csc
}

fn build_indefinite_hermitian_csc<T: KernelScalar>(
    n_primal: usize,
    n_dual: usize,
) -> CompressedMat<T, usize> {
    let n = n_primal + n_dual;
    let mut coo = Coo::<T, usize>::new(n, n);

    for i in 0..n_primal {
        coo.push(
            i,
            i,
            T::from_real(T::Real::from_f64(5.0 + 0.05 * ((i % 7) as f64))),
        );

        if i + 1 < n_primal {
            let off = T::from_real_imag(
                T::Real::from_f64(-0.8),
                T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.15 }),
            );
            coo.push(i, i + 1, off);
            coo.push(i + 1, i, off.conj());
        }
    }

    // Negative quasi-definite dual block coupled to primal nodes.
    for d in 0..n_dual {
        let row = n_primal + d;
        coo.push(
            row,
            row,
            T::from_real(T::Real::from_f64(-3.5 - 0.1 * ((d % 4) as f64))),
        );

        let p0 = (d * 5) % n_primal;
        let p1 = (d * 5 + 3) % n_primal;
        let c0 = T::from_real_imag(
            T::Real::from_f64(0.9),
            T::Real::from_f64(if T::IS_REAL { 0.0 } else { 0.25 }),
        );
        let c1 = T::from_real_imag(
            T::Real::from_f64(-0.7),
            T::Real::from_f64(if T::IS_REAL { 0.0 } else { -0.2 }),
        );
        coo.push(p0, row, c0);
        coo.push(row, p0, c0.conj());
        coo.push(p1, row, c1);
        coo.push(row, p1, c1.conj());
    }

    let (csc, _) = coo.compile_csc().expect("compile indefinite Hermitian CSC");
    csc
}

fn build_low_rank_factors<T: KernelScalar>(n: usize, k: usize) -> (Mat<T>, Mat<T>, Mat<T>) {
    let mut u = Mat::<T>::zeros(n, k);
    let mut v = Mat::<T>::zeros(n, k);
    let mut c = Mat::<T>::zeros(k, k);

    for j in 0..k {
        // Sparse-like structured basis columns with 4 nonzeros each so A + U C V^H stays sparse too.
        for s in 0..4 {
            let r_u = (j * 17 + s * 29 + 3) % n;
            let r_v = (j * 23 + s * 31 + 5) % n;
            let u_re = 0.6 + 0.15 * (s as f64) * if s % 2 == 0 { 1.0 } else { -1.0 };
            let u_im = if T::IS_REAL {
                0.0
            } else {
                0.25 - 0.1 * (s as f64)
            };
            let v_re = 0.5 - 0.12 * (s as f64) * if j % 2 == 0 { 1.0 } else { -1.0 };
            let v_im = if T::IS_REAL {
                0.0
            } else {
                -0.2 + 0.12 * (s as f64)
            };

            u[(r_u, j)] += T::from_real_imag(T::Real::from_f64(u_re), T::Real::from_f64(u_im));
            v[(r_v, j)] += T::from_real_imag(T::Real::from_f64(v_re), T::Real::from_f64(v_im));
        }
    }

    for i in 0..k {
        for j in 0..k {
            let re = if i == j {
                1.4 + 0.2 * (i as f64)
            } else {
                0.15 * if (i + j) % 2 == 0 { 1.0 } else { -1.0 }
            };
            let im = if T::IS_REAL {
                0.0
            } else if i == j {
                0.35
            } else {
                0.08 * ((i as f64) - (j as f64))
            };
            c[(i, j)] = T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im));
        }
    }

    (u, c, v)
}

fn form_modified_csc<T: KernelScalar>(
    base_csc: &CompressedMat<T, usize>,
    u: &Mat<T>,
    c: &Mat<T>,
    v: &Mat<T>,
) -> CompressedMat<T, usize> {
    let n = base_csc.nrows();
    let k = u.ncols();
    let mut coo = Coo::<T, usize>::new(n, n);

    for col in 0..n {
        let (rows, vals) = base_csc.as_view().lane(col);
        for (&r, &val) in rows.iter().zip(vals) {
            coo.push(r, col, val);
        }
    }

    // Collect nonzero entries of U and V to form U * C * V^H cleanly.
    let mut u_nz: Vec<Vec<(usize, T)>> = vec![Vec::new(); k];
    let mut v_nz: Vec<Vec<(usize, T)>> = vec![Vec::new(); k];

    for p in 0..k {
        for r in 0..n {
            if u[(r, p)] != T::ZERO {
                u_nz[p].push((r, u[(r, p)]));
            }
            if v[(r, p)] != T::ZERO {
                v_nz[p].push((r, v[(r, p)]));
            }
        }
    }

    for p in 0..k {
        for q in 0..k {
            let cpq = c[(p, q)];
            if cpq == T::ZERO {
                continue;
            }
            for &(r, urp) in &u_nz[p] {
                for &(col, vcq) in &v_nz[q] {
                    coo.push(r, col, urp * cpq * vcq.conj());
                }
            }
        }
    }

    let (csc, _) = coo.compile_csc().expect("compile modified CSC");
    csc
}

fn make_rhs<T: KernelScalar>(n: usize, nrhs: usize) -> Mat<T> {
    let mut b = Mat::<T>::zeros(n, nrhs);

    for col in 0..nrhs {
        for row in 0..n {
            let re = ((row * 3 + col * 7 + 1) as f64).sin() * 1.3 + 0.2;
            let im = if T::IS_REAL {
                0.0
            } else {
                ((row * 5 + col * 11 + 2) as f64).cos() * 0.9 - 0.1
            };
            b[(row, col)] = T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im));
        }
    }

    b
}

fn relative_mat_error<T: KernelScalar>(got: &Mat<T>, expected: &Mat<T>) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for col in 0..expected.ncols() {
        for row in 0..expected.nrows() {
            let d = Magnitude::abs(got[(row, col)] - expected[(row, col)]).to_f64();
            let r = Magnitude::abs(expected[(row, col)]).to_f64();
            diff_sq += d * d;
            ref_sq += r * r;
        }
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(1e-30)
}

fn relative_slice_error<T: KernelScalar>(got: &[T], expected: &[T]) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&g, &e) in got.iter().zip(expected) {
        let d = Magnitude::abs(g - e).to_f64();
        let r = Magnitude::abs(e).to_f64();
        diff_sq += d * d;
        ref_sq += r * r;
    }

    diff_sq.sqrt() / ref_sq.sqrt().max(1e-30)
}

fn verify_woodbury_against_reference<T: KernelScalar, B: Factorization<T>>(
    woodbury: &WoodburySolver<T, B>,
    ref_csc: &CompressedMat<T, usize>,
    tol: f64,
) {
    let n = woodbury.dim();
    let ref_lu = SparseLu::new(ref_csc.as_view()).expect("reference SparseLu succeeds");
    let rhs_mat = make_rhs::<T>(n, 3);
    let rhs_vec: Vec<T> = (0..n).map(|r| rhs_mat[(r, 0)]).collect();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x_wood = woodbury
            .solve_trans(rhs_mat.view(), mode)
            .expect("Woodbury multi-RHS solve");
        let x_ref = ref_lu
            .solve_trans(mode, rhs_mat.view())
            .expect("reference multi-RHS solve");
        let mat_err = relative_mat_error(&x_wood, &x_ref);

        assert!(
            mat_err < tol,
            "mode {mode:?} multi-RHS relative error {mat_err:.3e} >= {tol:.1e}"
        );

        let v_wood = woodbury
            .solve_vec_trans(&rhs_vec, mode)
            .expect("Woodbury vec solve");
        let v_ref: Vec<T> = (0..n).map(|r| x_ref[(r, 0)]).collect();
        let vec_err = relative_slice_error(&v_wood, &v_ref);

        assert!(
            vec_err < tol,
            "mode {mode:?} single-RHS relative error {vec_err:.3e} >= {tol:.1e}"
        );
    }
}

fn test_woodbury_lu_for_scalar<T: KernelScalar>(tol: f64) {
    let base_csc = build_unsymmetric_grid_csc::<T>(17, 17); // n = 289
    let n = base_csc.nrows();

    for k in [1usize, 4, 8] {
        let base_lu = SparseLu::new(base_csc.as_view()).expect("base SparseLu");
        let (u, c, v) = build_low_rank_factors::<T>(n, k);
        let woodbury = WoodburySolver::new(base_lu, u.view(), c.view(), v.view(), Executor::Seq)
            .expect("WoodburySolver::new");

        assert_eq!(woodbury.dim(), n);
        assert_eq!(woodbury.rank(), k);

        let ref_csc = form_modified_csc(&base_csc, &u, &c, &v);
        verify_woodbury_against_reference(&woodbury, &ref_csc, tol);
    }
}

fn test_woodbury_cholesky_for_scalar<T: KernelScalar>(tol: f64) {
    let base_csc = build_hpd_grid_csc::<T>(14, 12); // n = 168
    let n = base_csc.nrows();
    let k = 4;

    let sym = SymbolicCholesky::new(base_csc.pattern()).expect("SymbolicCholesky");
    let mut scratch = MemBuffer::new(sym.factor_scratch_req::<T>(Executor::Seq));
    let base_chol = SparseCholesky::factor(base_csc.as_view(), &sym, Executor::Seq, &mut scratch)
        .expect("SparseCholesky::factor");

    let (u, c, v) = build_low_rank_factors::<T>(n, k);
    let woodbury = WoodburySolver::new(base_chol, u.view(), c.view(), v.view(), Executor::Seq)
        .expect("Woodbury over SparseCholesky");

    let ref_csc = form_modified_csc(&base_csc, &u, &c, &v);
    verify_woodbury_against_reference(&woodbury, &ref_csc, tol);
}

fn test_woodbury_ldlt_for_scalar<T: KernelScalar>(tol: f64) {
    let base_csc = build_indefinite_hermitian_csc::<T>(140, 24); // n = 164
    let n = base_csc.nrows();
    let k = 4;

    let sym = SymbolicCholesky::new(base_csc.pattern()).expect("SymbolicCholesky for LDLT");
    let mut scratch = MemBuffer::new(sym.factor_scratch_req::<T>(Executor::Seq));
    let base_ldlt = SparseLdlt::factor(base_csc.as_view(), &sym, Executor::Seq, &mut scratch)
        .expect("SparseLdlt::factor");

    let (u, c, v) = build_low_rank_factors::<T>(n, k);
    let woodbury = WoodburySolver::new(base_ldlt, u.view(), c.view(), v.view(), Executor::Seq)
        .expect("Woodbury over SparseLdlt");

    let ref_csc = form_modified_csc(&base_csc, &u, &c, &v);
    verify_woodbury_against_reference(&woodbury, &ref_csc, tol);
}

#[test]
fn woodbury_sparse_lu_all_scalars_and_ranks() {
    test_woodbury_lu_for_scalar::<f32>(1e-5);
    test_woodbury_lu_for_scalar::<f64>(1e-13);
    test_woodbury_lu_for_scalar::<Complex32>(1e-5);
    test_woodbury_lu_for_scalar::<Complex64>(1e-13);
}

#[test]
fn woodbury_sparse_cholesky_all_scalars() {
    test_woodbury_cholesky_for_scalar::<f32>(1e-5);
    test_woodbury_cholesky_for_scalar::<f64>(1e-13);
    test_woodbury_cholesky_for_scalar::<Complex32>(1e-5);
    test_woodbury_cholesky_for_scalar::<Complex64>(1e-13);
}

#[test]
fn woodbury_sparse_ldlt_all_scalars() {
    test_woodbury_ldlt_for_scalar::<f32>(1e-5);
    test_woodbury_ldlt_for_scalar::<f64>(1e-13);
    test_woodbury_ldlt_for_scalar::<Complex32>(1e-5);
    test_woodbury_ldlt_for_scalar::<Complex64>(1e-13);
}

fn stamp_branch_updates_into_csc<T: KernelScalar>(
    base_csc: &CompressedMat<T, usize>,
    updates: &[WoodburyBranchUpdate<T>],
    deltas: &[T],
) -> CompressedMat<T, usize> {
    let n = base_csc.nrows();
    let mut coo = Coo::<T, usize>::new(n, n);

    for col in 0..n {
        let (rows, vals) = base_csc.as_view().lane(col);
        for (&r, &val) in rows.iter().zip(vals) {
            coo.push(r, col, val);
        }
    }

    for (upd, &delta) in updates.iter().zip(deltas) {
        if delta == T::ZERO {
            continue;
        }
        match (upd.pos, upd.neg) {
            (Some(p), Some(q)) if p == q => {}
            (Some(p), Some(q)) => {
                coo.push(p, p, delta);
                coo.push(q, q, delta);
                coo.push(p, q, -delta);
                coo.push(q, p, -delta);
            }
            (Some(p), None) | (None, Some(p)) => {
                coo.push(p, p, delta);
            }
            (None, None) => {}
        }
    }

    let (csc, _) = coo.compile_csc().expect("compile stamped branch CSC");
    csc
}

#[test]
fn woodbury_branch_switch_flips_and_alter_tweaks_without_refactor() {
    // 200-node grounded RC grid (10 x 20).
    let base_csc = build_hpd_grid_csc::<f64>(20, 10);
    let base_lu = SparseLu::new(base_csc.as_view()).expect("base SparseLu");

    let initial_updates = [
        WoodburyBranchUpdate::floating(5, 185, 25.0),
        WoodburyBranchUpdate::floating(24, 147, 10.0),
        WoodburyBranchUpdate::grounded(63, 40.0),
        WoodburyBranchUpdate::floating(88, 112, 15.0),
        WoodburyBranchUpdate::new(None, Some(151), 8.0),
        WoodburyBranchUpdate::floating(12, 179, 50.0),
    ];

    let mut woodbury =
        WoodburySolver::from_branch_updates(base_lu, &initial_updates, Executor::Seq)
            .expect("from_branch_updates");

    // 1. All 6 switches ON.
    let deltas_on = [25.0, 10.0, 40.0, 15.0, 8.0, 50.0];
    let ref_on = stamp_branch_updates_into_csc(&base_csc, &initial_updates, &deltas_on);
    verify_woodbury_against_reference(&woodbury, &ref_on, 1e-13);

    // 2. Toggle 3 switches OFF (delta = 0.0 -> singular C!) and tweak remaining 3 conductances.
    let deltas_mixed = [0.0, 120.0, 0.0, -0.4, 0.0, 3.5];
    woodbury
        .update_branch_deltas(&deltas_mixed)
        .expect("O(k^3) update with singular C");
    let ref_mixed = stamp_branch_updates_into_csc(&base_csc, &initial_updates, &deltas_mixed);
    verify_woodbury_against_reference(&woodbury, &ref_mixed, 1e-13);

    // 3. Toggle ALL 6 switches OFF (C = 0): must match immutable base factorization exactly.
    let deltas_zero = [0.0; 6];
    woodbury
        .update_branch_deltas(&deltas_zero)
        .expect("O(k^3) all-zero update");
    verify_woodbury_against_reference(&woodbury, &base_csc, 1e-13);

    // 4. Complex RF admittance switch sweep (Complex64).
    let base_rf = build_unsymmetric_grid_csc::<Complex64>(15, 12); // n = 180
    let base_rf_lu = SparseLu::new(base_rf.as_view()).expect("base RF SparseLu");
    let rf_updates = [
        WoodburyBranchUpdate::floating(3, 140, Complex::new(2.0, 5.0)),
        WoodburyBranchUpdate::grounded(77, Complex::new(0.0, 12.0)),
        WoodburyBranchUpdate::floating(41, 119, Complex::new(0.0, 0.0)),
    ];
    let mut rf_wood = WoodburySolver::from_branch_updates(base_rf_lu, &rf_updates, Executor::Seq)
        .expect("RF branch updates");

    let rf_deltas = [
        Complex::new(0.0, 0.0),
        Complex::new(4.0, -3.5),
        Complex::new(1.2, 8.4),
    ];
    rf_wood
        .update_branch_deltas(&rf_deltas)
        .expect("RF delta sweep");

    let ref_rf = stamp_branch_updates_into_csc(&base_rf, &rf_updates, &rf_deltas);
    verify_woodbury_against_reference(&rf_wood, &ref_rf, 1e-13);
}

#[test]
fn woodbury_edge_cases_traits_fixed_scratch_and_singular_capacitance() {
    // 1. k == 0 pass-through.
    let base_csc = build_unsymmetric_grid_csc::<f64>(8, 8);
    let n = base_csc.nrows();
    let base_lu = SparseLu::new(base_csc.as_view()).expect("base LU");
    let empty_wood = WoodburySolver::from_branch_updates(base_lu, &[], Executor::Seq)
        .expect("k == 0 pass-through");

    assert_eq!(empty_wood.dim(), n);
    assert_eq!(empty_wood.rank(), 0);
    verify_woodbury_against_reference(&empty_wood, &base_csc, 1e-14);
    let recovered = empty_wood.into_base();
    assert_eq!(recovered.nrows(), n);

    // 2. new_identity + update_coupling (non-diagonal C) + fixed-size Scratch::Fixed multi-RHS + Factorization + Preconditioner.
    let (u, _, v) = build_low_rank_factors::<f64>(n, 4);
    let eye_c = Mat::<f64>::identity(4);
    let mut wood_id = WoodburySolver::new_identity(recovered, u.view(), v.view(), Executor::Seq)
        .expect("new_identity");
    assert_eq!(wood_id.base().nrows(), n);
    let ref_id = form_modified_csc(&base_csc, &u, &eye_c, &v);
    let ref_lu = SparseLu::new(ref_id.as_view()).expect("ref LU");

    // Fixed scratch sized strictly to solve_scratch_req for 4 RHS across all modes.
    let nrhs = 4;
    let rhs = make_rhs::<f64>(n, nrhs);
    let req = wood_id.solve_scratch_req(nrhs, Executor::Seq);
    let mut fixed_buf = MemBuffer::new(req);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut x = rhs.clone();
        wood_id
            .solve_in_place(
                x.view_mut(),
                mode,
                Executor::Seq,
                Scratch::Fixed(MemStack::new(&mut fixed_buf)),
            )
            .expect("fixed-scratch solve_in_place");
        let x_ref = ref_lu.solve_trans(mode, rhs.view()).expect("ref solve");
        assert!(relative_mat_error(&x, &x_ref) < 1e-13);
    }

    // Non-diagonal O(k^3) update_coupling with singular rank-2 C (no base refactorization!).
    let mut dense_c = Mat::<f64>::zeros(4, 4);
    dense_c[(0, 0)] = 2.5;
    dense_c[(0, 1)] = -1.25;
    dense_c[(1, 0)] = 0.75;
    dense_c[(1, 1)] = 1.5;
    // Rows/cols 2 and 3 are zero -> C is singular!
    wood_id
        .update_coupling(dense_c.view())
        .expect("O(k^3) dense update_coupling with singular C");
    let ref_dense_c = form_modified_csc(&base_csc, &u, &dense_c, &v);
    verify_woodbury_against_reference(&wood_id, &ref_dense_c, 1e-13);
    let ref_lu = SparseLu::new(ref_dense_c.as_view()).expect("ref dense C LU");

    // Factorization trait via SolveWorkspace.
    let b0: Vec<f64> = (0..n).map(|r| rhs[(r, 0)]).collect();
    let mut x_ws = vec![0.0_f64; n];
    let mut ws = SolveWorkspace::seq();
    ws.solve_into(&wood_id, &b0, &mut x_ws)
        .expect("SolveWorkspace::solve_into");
    let x0_ref = wood_id.solve_vec(&b0).expect("solve_vec");
    assert!(relative_slice_error(&x_ws, &x0_ref) < 1e-14);

    // Preconditioner trait (single-RHS apply, apply_trans, and apply_block).
    let mut z_vec = vec![0.0_f64; n];
    let mut p_buf = MemBuffer::new(wood_id.apply_scratch_req(Executor::Seq));
    wood_id
        .apply(
            VectorView::from_slice(&b0),
            VectorViewMut::from_slice(&mut z_vec),
            Executor::Seq,
            MemStack::new(&mut p_buf),
        )
        .expect("Preconditioner::apply");
    assert!(relative_slice_error(&z_vec, &x0_ref) < 1e-14);

    let mut z_trans = vec![0.0_f64; n];
    wood_id
        .apply_trans(
            ConjTrans::Trans,
            VectorView::from_slice(&b0),
            VectorViewMut::from_slice(&mut z_trans),
            Executor::Seq,
            MemStack::new(&mut p_buf),
        )
        .expect("Preconditioner::apply_trans");
    let x0_trans = wood_id
        .solve_vec_trans(&b0, ConjTrans::Trans)
        .expect("solve_vec_trans");
    assert!(relative_slice_error(&z_trans, &x0_trans) < 1e-14);

    let mut z_block = Mat::<f64>::zeros(n, nrhs);
    let mut pb_buf =
        MemBuffer::new(wood_id.apply_block_scratch_req(ConjTrans::ConjTrans, nrhs, Executor::Seq));
    wood_id
        .apply_block(
            ConjTrans::ConjTrans,
            rhs.view(),
            z_block.view_mut(),
            Executor::Seq,
            MemStack::new(&mut pb_buf),
        )
        .expect("Preconditioner::apply_block");
    let x_adj_ref = ref_lu
        .solve_trans(ConjTrans::ConjTrans, rhs.view())
        .expect("ref adj");
    assert!(relative_mat_error(&z_block, &x_adj_ref) < 1e-13);

    // 3. Singular capacitance matrix detection & atomic rollback on update_branch_deltas / update_coupling.
    let mut diag_coo = Coo::<f64, usize>::new(4, 4);
    for i in 0..4 {
        diag_coo.push(i, i, 2.0);
    }
    let (diag_csc, _) = diag_coo.compile_csc().expect("diag CSC");
    let diag_lu = SparseLu::new(diag_csc.as_view()).expect("diag LU");

    // Removing the entire diagonal on node 1 (delta = -2.0) makes A + delta * e_1 e_1^T singular!
    let singular_attempt = WoodburySolver::from_branch_updates(
        diag_lu.clone(),
        &[WoodburyBranchUpdate::grounded(1, -2.0)],
        Executor::Seq,
    );
    assert!(matches!(
        singular_attempt,
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // Start valid (+3.0 -> diag becomes 5.0), attempt singular update (-2.0), verify state preserved!
    let mut atomic_wood = WoodburySolver::from_branch_updates(
        diag_lu,
        &[WoodburyBranchUpdate::grounded(1, 3.0)],
        Executor::Seq,
    )
    .expect("valid initial branch");

    assert!(matches!(
        atomic_wood.update_branch_deltas(&[-2.0]),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    let mut bad_c = Mat::<f64>::zeros(1, 1);
    bad_c[(0, 0)] = -2.0;
    assert!(matches!(
        atomic_wood.update_coupling(bad_c.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // Prior state (diag = [2, 5, 2, 2]) must remain intact!
    let x_preserved = atomic_wood
        .solve_vec(&[2.0, 5.0, 2.0, 2.0])
        .expect("preserved state still solves");
    assert!(relative_slice_error(&x_preserved, &[1.0, 1.0, 1.0, 1.0]) < 1e-14);
}

fn build_200_node_rc_with_floating_island(leakage_conductance: f64) -> CompressedMat<f64, usize> {
    let n = 200;
    let floating = [140usize, 141, 142, 143];
    let mut coo = Coo::<f64, usize>::new(n, n);

    let add_res = |c: &mut Coo<f64, usize>, i: usize, j: usize, g: f64| {
        c.push(i, i, g);
        c.push(j, j, g);
        c.push(i, j, -g);
        c.push(j, i, -g);
    };

    // 196 grounded RC mesh nodes arranged in a connected 2D-like mesh with power-of-two conductances.
    let grounded: Vec<usize> = (0..n).filter(|i| !floating.contains(i)).collect();
    for (idx, &node) in grounded.iter().enumerate() {
        coo.push(node, node, 0.25);

        if idx + 1 < grounded.len() {
            add_res(&mut coo, node, grounded[idx + 1], 1.0);
        }

        if idx + 14 < grounded.len() {
            add_res(&mut coo, node, grounded[idx + 14], 0.5);
        }
    }

    // 4-node floating high-Z subcircuit {140, 141, 142, 143} connected internally in a chain.
    // Power-of-two conductances guarantee an exact 0.0 final pivot when leakage == 0.0.
    add_res(&mut coo, 140, 141, 1.0);
    add_res(&mut coo, 141, 142, 2.0);
    add_res(&mut coo, 142, 143, 0.5);

    if leakage_conductance > 0.0 {
        // High-impedance leakage cut-set between floating node 140 and grounded node 139.
        add_res(&mut coo, 140, 139, leakage_conductance);
    }

    let (csc, _) = coo.compile_csc().expect("compile 200-node RC mesh");
    csc
}

#[test]
fn sparse_singularity_200_node_rc_mesh_exact_and_leakage_floating_island() {
    let floating = [140usize, 141, 142, 143];

    // Case A: Exact 0 S disconnection via factor_or_diagnose on both CSC and CSR.
    let exact_csc = build_200_node_rc_with_floating_island(0.0);
    let exact_csr = exact_csc.to_csr().expect("convert to CSR");

    for view in [exact_csc.as_view(), exact_csr.as_view()] {
        let outcome = factor_or_diagnose(
            view,
            LuOptions::default(),
            SingularityOptions::default(),
            Executor::Seq,
        )
        .expect("factor_or_diagnose succeeds");

        let witness = match outcome {
            Ok(_) => panic!("exact disconnected floating island must fail factorization"),
            Err(w) => w,
        };

        assert!(!witness.structurally_singular);
        assert!(
            witness.right_residual_ratio < 1e-12,
            "right residual ratio = {}",
            witness.right_residual_ratio
        );
        assert!(
            witness.left_residual_ratio < 1e-12,
            "left residual ratio = {}",
            witness.left_residual_ratio
        );
        assert_eq!(witness.top_columns.len(), 4);
        assert_eq!(witness.top_rows.len(), 4);

        let mut top_col_ids: Vec<usize> = witness.top_columns.iter().map(|e| e.index).collect();
        top_col_ids.sort_unstable();
        assert_eq!(top_col_ids, floating);

        let mut top_row_ids: Vec<usize> = witness.top_rows.iter().map(|e| e.index).collect();
        top_row_ids.sort_unstable();
        assert_eq!(top_row_ids, floating);

        for entry in &witness.top_columns {
            assert!(
                entry.relative_magnitude > 0.99,
                "floating node {} relative magnitude = {}",
                entry.index,
                entry.relative_magnitude
            );
        }

        for (node, &val) in witness.right_nullspace.iter().enumerate() {
            if !floating.contains(&node) {
                assert!(val.abs() < 1e-6, "grounded node {node} leaked: {val}");
            }
        }
    }

    // Case B: Near-singular 1e-16 S leakage cut-set (direct diagnosis AND factor_or_diagnose).
    let leakage_csc = build_200_node_rc_with_floating_island(1e-16);
    let w_direct = diagnose_sparse_singularity(leakage_csc.as_view(), None)
        .expect("direct diagnosis on 1e-16 S cut-set");

    assert!(w_direct.right_residual_ratio < 1e-12);
    assert!(w_direct.left_residual_ratio < 1e-12);

    let mut direct_cols: Vec<usize> = w_direct.top_columns.iter().map(|e| e.index).collect();
    direct_cols.sort_unstable();
    assert_eq!(direct_cols, floating);
    assert!(
        w_direct
            .top_columns
            .iter()
            .all(|e| e.relative_magnitude > 0.99)
    );

    for (node, &val) in w_direct.right_nullspace.iter().enumerate() {
        if !floating.contains(&node) {
            assert!(val.abs() < 1e-6);
        }
    }

    let strict_lu_opts = LuOptions {
        symbolic: SymbolicLuOptions {
            ordering: Ordering::Amd,
            use_btf: true,
        },
        numeric: NumericLuOptions {
            min_pivot_abs: 1e-12,
            ..NumericLuOptions::default()
        },
    };
    let leakage_outcome = factor_or_diagnose(
        leakage_csc.as_view(),
        strict_lu_opts,
        SingularityOptions::default(),
        Executor::Seq,
    )
    .expect("factor_or_diagnose with min_pivot_abs");

    let w_leak = match leakage_outcome {
        Ok(_) => panic!("1e-16 S leakage must trip min_pivot_abs = 1e-12"),
        Err(w) => w,
    };

    let mut leak_cols: Vec<usize> = w_leak.top_columns.iter().map(|e| e.index).collect();
    leak_cols.sort_unstable();
    assert_eq!(leak_cols, floating);
    assert!(w_leak.right_residual_ratio < 1e-12);
}

#[test]
fn sparse_singularity_200_node_mna_parallel_ideal_voltage_source_kcl_loop() {
    // 196 grounded resistive nodes + 4 ideal voltage sources:
    // - branch 196: valid grounded source on node 0
    // - branch 197: valid floating source between nodes (10, 25)
    // - branch 198 & branch 199: two parallel ideal voltage sources between nodes (42, 87) -> loop!
    let n_nodes = 196;
    let n = 200;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for i in 0..n_nodes {
        coo.push(i, i, 0.5);

        if i + 1 < n_nodes {
            coo.push(i, i, 1.0);
            coo.push(i + 1, i + 1, 1.0);
            coo.push(i, i + 1, -1.0);
            coo.push(i + 1, i, -1.0);
        }

        if i + 14 < n_nodes {
            coo.push(i, i, 0.5);
            coo.push(i + 14, i + 14, 0.5);
            coo.push(i, i + 14, -0.5);
            coo.push(i + 14, i, -0.5);
        }
    }

    // Valid source 196: node 0 to ground.
    coo.push(0, 196, 1.0);
    coo.push(196, 0, 1.0);

    // Valid source 197: node 10 to node 25.
    coo.push(10, 197, 1.0);
    coo.push(25, 197, -1.0);
    coo.push(197, 10, 1.0);
    coo.push(197, 25, -1.0);

    // Conflicting parallel sources 198 and 199 between nodes (42, 87).
    for branch in [198usize, 199] {
        coo.push(42, branch, 1.0);
        coo.push(87, branch, -1.0);
        coo.push(branch, 42, 1.0);
        coo.push(branch, 87, -1.0);
    }

    let (csc, _) = coo.compile_csc().expect("compile 200-node MNA KCL loop");

    let outcome = factor_or_diagnose(
        csc.as_view(),
        LuOptions::default(),
        SingularityOptions::default(),
        Executor::Seq,
    )
    .expect("factor_or_diagnose succeeds");

    let witness = match outcome {
        Ok(_) => panic!("parallel ideal voltage sources must fail factorization"),
        Err(w) => w,
    };

    assert!(
        witness.right_residual_ratio < 1e-12,
        "right residual = {}",
        witness.right_residual_ratio
    );
    assert!(
        witness.left_residual_ratio < 1e-12,
        "left residual = {}",
        witness.left_residual_ratio
    );
    assert_eq!(witness.top_columns.len(), 2);
    assert_eq!(witness.top_rows.len(), 2);

    let mut cols: Vec<usize> = witness.top_columns.iter().map(|e| e.index).collect();
    cols.sort_unstable();
    assert_eq!(cols, vec![198, 199]);

    let mut rows: Vec<usize> = witness.top_rows.iter().map(|e| e.index).collect();
    rows.sort_unstable();
    assert_eq!(rows, vec![198, 199]);

    for entry in &witness.top_columns {
        assert!(entry.relative_magnitude > 0.99);
    }

    for i in 0..198 {
        assert!(
            witness.right_nullspace[i].abs() < 1e-6,
            "non-loop index {i} leaked: {}",
            witness.right_nullspace[i]
        );
        assert!(
            witness.left_nullspace[i].abs() < 1e-6,
            "non-loop eq {i} leaked: {}",
            witness.left_nullspace[i]
        );
    }
}

#[test]
fn sparse_structural_singularity_and_complex_rf_mna_witness() {
    // 1. Hall-violating structural singularity (no zero row, no zero col, unmatched transversal).
    let mut hall_coo = Coo::<f64, usize>::new(6, 6);
    hall_coo.push(0, 0, 2.0);
    hall_coo.push(0, 1, 4.0);
    hall_coo.push(0, 2, 1.0);
    hall_coo.push(1, 2, 3.0);
    hall_coo.push(2, 2, 6.0); // rows 1 & 2 share only col 2!
    hall_coo.push(3, 3, 5.0);
    hall_coo.push(4, 4, 5.0);
    hall_coo.push(5, 5, 5.0);
    let (hall_csc, _) = hall_coo.compile_csc().expect("Hall CSC");

    let w_hall = diagnose_sparse_singularity(hall_csc.as_view(), None).expect("Hall diagnosis");

    assert!(w_hall.structurally_singular);
    assert!(w_hall.right_residual_ratio < 1e-12);
    assert!(w_hall.left_residual_ratio < 1e-12);

    let mut hall_cols = w_hall.offending_columns(0.1);
    hall_cols.sort_unstable();
    assert_eq!(hall_cols, vec![0, 1]);

    let mut hall_rows = w_hall.offending_rows(0.1);
    hall_rows.sort_unstable();
    assert_eq!(hall_rows, vec![1, 2]);

    // 2. Zero column & zero row structural fast path.
    let mut zrc_coo = Coo::<f64, usize>::new(5, 5);
    for i in 0..5 {
        if i != 3 {
            zrc_coo.push(i, i, 2.0);
        }
    }
    let (zrc_csc, _) = zrc_coo.compile_csc().expect("zero row/col CSC");
    let w_zrc = diagnose_sparse_singularity(zrc_csc.as_view(), None).expect("zero row/col");

    assert!(w_zrc.structurally_singular);
    assert_eq!(w_zrc.right_residual_ratio, 0.0);
    assert_eq!(w_zrc.left_residual_ratio, 0.0);
    assert_eq!(w_zrc.offending_columns(0.5), vec![3]);
    assert_eq!(w_zrc.offending_rows(0.5), vec![3]);

    // 3. Complex64 RF AC MNA circuit with floating 3-node reactive island {25, 26, 27}.
    let n = 48;
    let island = [25usize, 26, 27];
    let mut rf_coo = Coo::<Complex64, usize>::new(n, n);

    let stamp_y = |c: &mut Coo<Complex64, usize>, i: usize, j: usize, y: Complex64| {
        c.push(i, i, y);
        c.push(j, j, y);
        c.push(i, j, -y);
        c.push(j, i, -y);
    };

    let grounded: Vec<usize> = (0..n).filter(|i| !island.contains(i)).collect();
    for (idx, &node) in grounded.iter().enumerate() {
        rf_coo.push(node, node, Complex::new(0.25, 0.5));

        if idx + 1 < grounded.len() {
            stamp_y(
                &mut rf_coo,
                node,
                grounded[idx + 1],
                Complex::new(1.0, 0.75),
            );
        }

        if idx + 6 < grounded.len() {
            stamp_y(
                &mut rf_coo,
                node,
                grounded[idx + 6],
                Complex::new(0.5, -0.25),
            );
        }
    }

    // Floating complex reactive island {25, 26, 27} (no shunt path to ground).
    stamp_y(&mut rf_coo, 25, 26, Complex::new(1.0, 2.0));
    stamp_y(&mut rf_coo, 26, 27, Complex::new(0.5, -1.5));
    stamp_y(&mut rf_coo, 27, 25, Complex::new(0.25, 0.75));

    let (rf_csc, _) = rf_coo.compile_csc().expect("RF singular CSC");
    let rf_witness = diagnose_sparse_singularity_with_options(
        rf_csc.as_view(),
        None,
        SingularityOptions::default(),
        Executor::Seq,
    )
    .expect("RF Complex64 diagnosis");

    assert!(!rf_witness.structurally_singular);
    assert!(
        rf_witness.right_residual_ratio < 1e-12,
        "RF right residual = {}",
        rf_witness.right_residual_ratio
    );
    assert!(
        rf_witness.left_residual_ratio < 1e-12,
        "RF left residual = {}",
        rf_witness.left_residual_ratio
    );

    let mut rf_cols = rf_witness.offending_columns(0.1);
    rf_cols.sort_unstable();
    assert_eq!(rf_cols, island);

    let mut rf_rows = rf_witness.offending_rows(0.1);
    rf_rows.sort_unstable();
    assert_eq!(rf_rows, island);

    // 4. factor_or_diagnose happy path on a nonsingular system (both f32 and f64).
    let good_csc = build_unsymmetric_grid_csc::<f64>(6, 6);
    let good_outcome = factor_or_diagnose(
        good_csc.as_view(),
        LuOptions::default(),
        SingularityOptions::default(),
        Executor::Seq,
    )
    .expect("nonsingular factor_or_diagnose");
    let lu = match good_outcome {
        Ok(lu) => lu,
        Err(w) => panic!("expected Ok(lu), got witness {w:?}"),
    };
    let rhs = vec![1.0_f64; 36];
    let mut sol = vec![0.0_f64; 36];
    lu.solve_into(&rhs, &mut sol).expect("solve_into succeeds");
    assert!(sol.iter().all(|v| v.is_finite()));

    // 5. f32 & Complex32 sparse singularity sanity check.
    let mut f32_coo = Coo::<f32, u32>::new(6, 6);
    for i in 0..4usize {
        f32_coo.push(i, i, 2.0);
    }
    f32_coo.push(4, 4, 1.0);
    f32_coo.push(5, 5, 1.0);
    f32_coo.push(4, 5, -1.0);
    f32_coo.push(5, 4, -1.0);
    let (f32_csc, _) = f32_coo.compile_csc().expect("f32 CSC");
    let w_f32 = diagnose_sparse_singularity(f32_csc.as_view(), None).expect("f32 diagnosis");

    assert!(w_f32.right_residual_ratio < 1e-5);
    let mut f32_cols = w_f32.offending_columns(0.1);
    f32_cols.sort_unstable();
    assert_eq!(f32_cols, vec![4, 5]);

    let mut c32_coo = Coo::<Complex32, u32>::new(6, 6);
    for i in 0..4usize {
        c32_coo.push(i, i, Complex::new(2.0, 0.5));
    }
    let y32 = Complex::new(1.0_f32, 0.5);
    c32_coo.push(4, 4, y32);
    c32_coo.push(5, 5, y32);
    c32_coo.push(4, 5, -y32);
    c32_coo.push(5, 4, -y32);
    let (c32_csc, _) = c32_coo.compile_csc().expect("Complex32 CSC");
    let w_c32 = diagnose_sparse_singularity(c32_csc.as_view(), None).expect("Complex32 diagnosis");

    assert!(w_c32.right_residual_ratio < 1e-5);
    let mut c32_cols = w_c32.offending_columns(0.1);
    c32_cols.sort_unstable();
    assert_eq!(c32_cols, vec![4, 5]);

    // 6. Defective sparse Jordan-coupled singularity (u^H v == 0) exercising 2-vector refinement.
    let mut def_coo = Coo::<f64, usize>::new(8, 8);
    // 2x2 defective block on nodes (2, 3) rotated by 45 degrees so no zero row/col exists.
    // Q * [[0, 1], [0, 0]] * Q^T = [[0.5, 0.5], [-0.5, -0.5]]
    def_coo.push(2, 2, 0.5);
    def_coo.push(2, 3, 0.5);
    def_coo.push(3, 2, -0.5);
    def_coo.push(3, 3, -0.5);
    for i in 0..8 {
        if i != 2 && i != 3 {
            def_coo.push(i, i, 3.0 + 0.1 * (i as f64));
        }
    }
    let (def_csc, _) = def_coo.compile_csc().expect("defective sparse CSC");
    let w_def = diagnose_sparse_singularity(def_csc.as_view(), None).expect("defective diagnosis");

    assert!(
        w_def.right_residual_ratio < 1e-12,
        "defective sparse right residual = {}",
        w_def.right_residual_ratio
    );
    assert!(
        w_def.left_residual_ratio < 1e-12,
        "defective sparse left residual = {}",
        w_def.left_residual_ratio
    );
    let mut def_cols = w_def.offending_columns(0.1);
    def_cols.sort_unstable();
    assert_eq!(def_cols, vec![2, 3]);

    // Suppress unused import check for Major/SymbolicLu if needed in future expansions.
    let _ = (
        Major::Col,
        SymbolicLu::new(good_csc.pattern()).expect("sym"),
    );
}
