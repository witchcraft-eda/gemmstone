//! Integration tests for supernodal BLAS-3 `SparseCholesky` and `SparseLdlt` across
//! 2D (`20×20`) and 3D (`8×8×8`, `10×10×10`) SPD/HPD meshes, real and complex scalars
//! (`f32`, `f64`, `Complex32`, `Complex64`), `NoTrans`/`Trans`/`ConjTrans`, single and
//! multi-RHS solves, parallel `ThreadPool::new(4)` vs `Executor::Seq` parity, indefinite
//! Helmholtz and saddle-point KKT `SparseLdlt` accuracy, and strict `SolveWorkspace::prepared`
//! warm refactorization.

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Complex, Complex32, Complex64, ConjTrans, DirectWorkspace, Executor, Factorization, Float,
    KernelScalar, LinearSolver, Magnitude, MemBuffer, MemStack, SolveWorkspace, VectorView,
    VectorViewMut,
};
use gemmstone_dense::Mat;
use gemmstone_sparse::{
    CholeskyOptions, CompressedMat, Coo, Ordering, SparseCholesky, SparseCholeskyWorkspace,
    SparseLdlt, SparseLdltWorkspace, SymbolicCholesky, sparse_componentwise_backward_error,
    sparse_componentwise_backward_error_trans,
};

trait SupernodalScalar: KernelScalar {
    fn edge_coupling(u: usize, v: usize, axis: usize) -> Self;
    fn rhs_entry(row: usize, col: usize) -> Self;
    fn parity_tol() -> Self::Real;
    fn backward_tol(n: usize) -> Self::Real;
    fn bits_equal(a: Self, b: Self) -> bool;
}

impl SupernodalScalar for f32 {
    fn edge_coupling(u: usize, v: usize, axis: usize) -> Self {
        -(0.85 + (((u + v + axis) % 5) as f32) * 0.04)
    }

    fn rhs_entry(row: usize, col: usize) -> Self {
        (((row * 7 + col * 13) % 29) as f32 - 14.0) * 0.125
    }

    fn parity_tol() -> f32 {
        1e-4
    }

    fn backward_tol(n: usize) -> f32 {
        (n as f32) * f32::EPSILON * 8.0
    }

    fn bits_equal(a: Self, b: Self) -> bool {
        a.to_bits() == b.to_bits()
    }
}

impl SupernodalScalar for f64 {
    fn edge_coupling(u: usize, v: usize, axis: usize) -> Self {
        -(0.85 + (((u + v + axis) % 5) as f64) * 0.04)
    }

    fn rhs_entry(row: usize, col: usize) -> Self {
        (((row * 7 + col * 13) % 29) as f64 - 14.0) * 0.125
    }

    fn parity_tol() -> f64 {
        1e-12
    }

    fn backward_tol(n: usize) -> f64 {
        (n as f64) * f64::EPSILON * 8.0
    }

    fn bits_equal(a: Self, b: Self) -> bool {
        a.to_bits() == b.to_bits()
    }
}

impl SupernodalScalar for Complex32 {
    fn edge_coupling(u: usize, v: usize, axis: usize) -> Self {
        let re = -(0.85 + (((u + v + axis) % 5) as f32) * 0.04);
        let im = 0.18 * (axis as f32 + 1.0) * 0.5;
        Complex::from_cartesian(re, im)
    }

    fn rhs_entry(row: usize, col: usize) -> Self {
        Complex::from_cartesian(f32::rhs_entry(row, col), f32::rhs_entry(row + 5, col + 3))
    }

    fn parity_tol() -> f32 {
        2e-4
    }

    fn backward_tol(n: usize) -> f32 {
        (n as f32) * f32::EPSILON * 12.0
    }

    fn bits_equal(a: Self, b: Self) -> bool {
        a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
    }
}

impl SupernodalScalar for Complex64 {
    fn edge_coupling(u: usize, v: usize, axis: usize) -> Self {
        let re = -(0.85 + (((u + v + axis) % 5) as f64) * 0.04);
        let im = 0.18 * (axis as f64 + 1.0) * 0.5;
        Complex::from_cartesian(re, im)
    }

    fn rhs_entry(row: usize, col: usize) -> Self {
        Complex::from_cartesian(f64::rhs_entry(row, col), f64::rhs_entry(row + 5, col + 3))
    }

    fn parity_tol() -> f64 {
        1e-12
    }

    fn backward_tol(n: usize) -> f64 {
        (n as f64) * f64::EPSILON * 12.0
    }

    fn bits_equal(a: Self, b: Self) -> bool {
        a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
    }
}

fn push_hermitian_edge<T: SupernodalScalar>(coo: &mut Coo<T, u32>, u: usize, v: usize, g_uv: T) {
    let diag_add = T::from_real(g_uv.abs() * T::Real::from_f64(1.05));
    coo.push(u, u, diag_add);
    coo.push(v, v, diag_add);
    coo.push(u, v, g_uv);
    coo.push(v, u, g_uv.conj());
}

fn build_2d_spd_mesh<T: SupernodalScalar>(nx: usize, ny: usize) -> CompressedMat<T, u32> {
    let n = nx * ny;
    let mut coo = Coo::<T, u32>::with_capacity(n, n, 5 * n);

    for i in 0..n {
        let shunt = T::from_real(T::Real::from_f64(0.35 + ((i % 7) as f64) * 0.05));
        coo.push(i, i, shunt);
    }

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            if x + 1 < nx {
                let v = u + 1;
                push_hermitian_edge(&mut coo, u, v, T::edge_coupling(u, v, 0));
            }
            if y + 1 < ny {
                let v = u + nx;
                push_hermitian_edge(&mut coo, u, v, T::edge_coupling(u, v, 1));
            }
        }
    }

    coo.compile_csc().unwrap().0
}

fn build_3d_spd_mesh<T: SupernodalScalar>(
    nx: usize,
    ny: usize,
    nz: usize,
) -> CompressedMat<T, u32> {
    let n = nx * ny * nz;
    let mut coo = Coo::<T, u32>::with_capacity(n, n, 7 * n);

    for i in 0..n {
        let shunt = T::from_real(T::Real::from_f64(0.5 + ((i % 5) as f64) * 0.04));
        coo.push(i, i, shunt);
    }

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = (z * ny + y) * nx + x;
                if x + 1 < nx {
                    let v = u + 1;
                    push_hermitian_edge(&mut coo, u, v, T::edge_coupling(u, v, 0));
                }
                if y + 1 < ny {
                    let v = u + nx;
                    push_hermitian_edge(&mut coo, u, v, T::edge_coupling(u, v, 1));
                }
                if z + 1 < nz {
                    let v = u + nx * ny;
                    push_hermitian_edge(&mut coo, u, v, T::edge_coupling(u, v, 2));
                }
            }
        }
    }

    coo.compile_csc().unwrap().0
}

fn build_2d_helmholtz_real(nx: usize, ny: usize, shift: f64) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, 5 * n);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            coo.push(u, u, 4.0 - shift);
            if x + 1 < nx {
                coo.push(u, u + 1, -1.0);
                coo.push(u + 1, u, -1.0);
            }
            if y + 1 < ny {
                coo.push(u, u + nx, -1.0);
                coo.push(u + nx, u, -1.0);
            }
        }
    }

    coo.compile_csc().unwrap().0
}

fn build_2d_helmholtz_complex(nx: usize, ny: usize, shift: f64) -> CompressedMat<Complex64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<Complex64, u32>::with_capacity(n, n, 5 * n);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            coo.push(u, u, Complex64::new(4.0 - shift, 0.0));
            if x + 1 < nx {
                let g = Complex64::new(-1.0, 0.05);
                coo.push(u, u + 1, g);
                coo.push(u + 1, u, g.conj());
            }
            if y + 1 < ny {
                let g = Complex64::new(-1.0, -0.04);
                coo.push(u, u + nx, g);
                coo.push(u + nx, u, g.conj());
            }
        }
    }

    coo.compile_csc().unwrap().0
}

#[test]
fn supernodal_amalgamation_triggers_on_2d_and_3d_meshes_and_preserves_simplicial_on_trees() {
    let mesh_2d = build_2d_spd_mesh::<f64>(20, 20);
    let mesh_3d_8 = build_3d_spd_mesh::<f64>(8, 8, 8);
    let mesh_3d_10 = build_3d_spd_mesh::<f64>(10, 10, 10);

    for (label, mat) in [
        ("2D 20x20", &mesh_2d),
        ("3D 8x8x8", &mesh_3d_8),
        ("3D 10x10x10", &mesh_3d_10),
    ] {
        for ordering in [Ordering::Amd, Ordering::NestedDissection] {
            let sym = SymbolicCholesky::analyze(
                mat.pattern(),
                CholeskyOptions { ordering },
                Executor::Seq,
                MemStack::new(&mut []),
            )
            .unwrap();

            assert!(
                sym.uses_supernodal(),
                "{label} ({ordering:?}) should enable supernodal mode (avg_w={:.2})",
                sym.avg_supernode_width()
            );
            assert!(
                sym.avg_supernode_width() >= 3.0,
                "{label} ({ordering:?}) avg_supernode_width={:.2} < 3.0",
                sym.avg_supernode_width()
            );
            assert!(sym.num_supernodes() > 0 && sym.num_supernodes() < mat.nrows());
            assert!(sym.supernode_panel_len() >= sym.l_nnz() + mat.nrows());

            let forced_simp = sym.with_supernodal(false);
            assert!(!forced_simp.uses_supernodal());
            assert_eq!(forced_simp.supernode_panel_len(), 0);
        }
    }

    // Tridiagonal chain (tree-like graph) must stay on the simplicial fast path with zero panel overhead.
    let n_chain = 128usize;
    let mut coo_chain = Coo::<f64, u32>::with_capacity(n_chain, n_chain, 3 * n_chain);
    for i in 0..n_chain {
        coo_chain.push(i, i, 4.0);
        if i + 1 < n_chain {
            coo_chain.push(i, i + 1, -1.0);
            coo_chain.push(i + 1, i, -1.0);
        }
    }
    let (chain, _) = coo_chain.compile_csc().unwrap();
    let sym_chain = SymbolicCholesky::new(chain.pattern()).unwrap();

    assert!(
        !sym_chain.uses_supernodal(),
        "1D chain should preserve simplicial fast path (avg_w={:.2})",
        sym_chain.avg_supernode_width()
    );
    assert_eq!(sym_chain.supernode_panel_len(), 0);

    // Tiny dense matrix (`n < 16`) must also stay simplicial by default, while `with_supernodal(true)` overrides.
    let n_tiny = 10usize;
    let mut coo_tiny = Coo::<f64, u32>::new(n_tiny, n_tiny);
    for i in 0..n_tiny {
        for j in 0..n_tiny {
            coo_tiny.push(i, j, if i == j { 20.0 } else { 0.5 });
        }
    }
    let (tiny, _) = coo_tiny.compile_csc().unwrap();
    let sym_tiny = SymbolicCholesky::new(tiny.pattern()).unwrap();

    assert!(!sym_tiny.uses_supernodal());
    assert_eq!(sym_tiny.supernode_panel_len(), 0);

    let sym_tiny_sn = sym_tiny.with_supernodal(true);
    assert!(sym_tiny_sn.uses_supernodal());
    assert!(sym_tiny_sn.supernode_panel_len() >= sym_tiny_sn.l_nnz() + n_tiny);
}

fn verify_supernodal_vs_simplicial_parity<T: SupernodalScalar>() {
    let mat = build_2d_spd_mesh::<T>(20, 20);
    let n = mat.nrows();
    let nrhs = 5usize;

    let sym_sn = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert!(sym_sn.uses_supernodal());
    assert!(sym_sn.avg_supernode_width() >= 3.0);

    let sym_simp = sym_sn.with_supernodal(false);
    assert!(!sym_simp.uses_supernodal());

    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    let mut simp_buf = MemBuffer::new(
        sym_simp
            .factor_scratch_req::<T>(Executor::Seq)
            .or(sym_simp.solve_scratch_req::<T>(nrhs, Executor::Seq)),
    );
    let mut seq_buf = MemBuffer::new(
        sym_sn
            .factor_scratch_req::<T>(Executor::Seq)
            .or(sym_sn.solve_scratch_req::<T>(nrhs, Executor::Seq)),
    );
    let mut par_buf = MemBuffer::new(
        sym_sn
            .factor_scratch_req::<T>(par_exec)
            .or(sym_sn.solve_scratch_req::<T>(nrhs, par_exec)),
    );

    let chol_simp = SparseCholesky::factor(
        mat.as_view(),
        &sym_simp,
        Executor::Seq,
        MemStack::new(&mut simp_buf),
    )
    .unwrap();
    let chol_sn_seq = SparseCholesky::factor(
        mat.as_view(),
        &sym_sn,
        Executor::Seq,
        MemStack::new(&mut seq_buf),
    )
    .unwrap();
    let chol_sn_par = SparseCholesky::factor(
        mat.as_view(),
        &sym_sn,
        par_exec,
        MemStack::new(&mut par_buf),
    )
    .unwrap();

    assert!(!chol_simp.uses_supernodal());
    assert!(chol_sn_seq.uses_supernodal());
    assert!(chol_sn_par.uses_supernodal());
    assert_eq!(chol_sn_seq.nnz_l(), sym_sn.l_nnz());
    assert_eq!(chol_sn_seq.nnz_l(), chol_simp.nnz_l());

    // Parallel and sequential supernodal factors must match bit-for-bit.
    assert_eq!(chol_sn_seq.l_diag(), chol_sn_par.l_diag());
    assert_eq!(chol_sn_seq.l_values(), chol_sn_par.l_values());

    let tol = T::parity_tol();
    for (i, (&d_sn, &d_sp)) in chol_sn_seq
        .l_diag()
        .iter()
        .zip(chol_simp.l_diag().iter())
        .enumerate()
    {
        assert!(
            (d_sn - d_sp).abs() < tol,
            "l_diag mismatch at {i}: sn={d_sn:?} simp={d_sp:?}"
        );
    }

    for (pos, (&v_sn, &v_sp)) in chol_sn_seq
        .l_values()
        .iter()
        .zip(chol_simp.l_values().iter())
        .enumerate()
    {
        assert!(
            (v_sn - v_sp).abs() < tol,
            "l_values mismatch at {pos}: sn={v_sn:?} simp={v_sp:?}"
        );
    }

    let b_mat = Mat::from_fn(n, nrhs, |r, c| T::rhs_entry(r, c));
    let b_vec: Vec<T> = (0..n).map(|r| b_mat[(r, 0)]).collect();
    let berr_tol = T::backward_tol(n);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        // 1. Single-RHS parity and backward error.
        let mut x_simp = b_vec.clone();
        let mut x_seq = b_vec.clone();
        let mut x_par = b_vec.clone();

        chol_simp
            .solve_vec_with_scratch(
                VectorViewMut::from_slice(&mut x_simp),
                mode,
                Executor::Seq,
                MemStack::new(&mut simp_buf).into(),
            )
            .unwrap();
        chol_sn_seq
            .solve_vec_with_scratch(
                VectorViewMut::from_slice(&mut x_seq),
                mode,
                Executor::Seq,
                MemStack::new(&mut seq_buf).into(),
            )
            .unwrap();
        chol_sn_par
            .solve_vec_with_scratch(
                VectorViewMut::from_slice(&mut x_par),
                mode,
                par_exec,
                MemStack::new(&mut par_buf).into(),
            )
            .unwrap();

        for i in 0..n {
            assert!(
                T::bits_equal(x_seq[i], x_par[i]),
                "single-RHS seq vs par drift ({mode:?}) at {i}"
            );
            assert!(
                (x_seq[i] - x_simp[i]).abs() < tol,
                "single-RHS supernodal vs simplicial drift ({mode:?}) at {i}"
            );
        }

        let berr_single = sparse_componentwise_backward_error_trans(
            mat.as_view(),
            mode,
            VectorView::from_slice(&b_vec),
            VectorView::from_slice(&x_seq),
        )
        .unwrap();
        assert!(
            berr_single <= berr_tol,
            "single-RHS backward error too large ({mode:?}): {berr_single:?} > {berr_tol:?}"
        );

        // 2. Multi-RHS (`nrhs = 5`) parity and backward error.
        let mut m_simp = b_mat.clone();
        let mut m_seq = b_mat.clone();
        let mut m_par = b_mat.clone();

        chol_simp
            .solve_with_scratch(
                m_simp.view_mut(),
                mode,
                Executor::Seq,
                MemStack::new(&mut simp_buf).into(),
            )
            .unwrap();
        chol_sn_seq
            .solve_with_scratch(
                m_seq.view_mut(),
                mode,
                Executor::Seq,
                MemStack::new(&mut seq_buf).into(),
            )
            .unwrap();
        chol_sn_par
            .solve_with_scratch(
                m_par.view_mut(),
                mode,
                par_exec,
                MemStack::new(&mut par_buf).into(),
            )
            .unwrap();

        for col in 0..nrhs {
            for row in 0..n {
                assert!(
                    T::bits_equal(m_seq[(row, col)], m_par[(row, col)]),
                    "multi-RHS seq vs par drift ({mode:?}) at ({row}, {col})"
                );
                assert!(
                    (m_seq[(row, col)] - m_simp[(row, col)]).abs() < tol,
                    "multi-RHS supernodal vs simplicial drift ({mode:?}) at ({row}, {col})"
                );
            }

            let b_col: Vec<T> = (0..n).map(|r| b_mat[(r, col)]).collect();
            let x_col: Vec<T> = (0..n).map(|r| m_seq[(r, col)]).collect();
            let berr_col = sparse_componentwise_backward_error_trans(
                mat.as_view(),
                mode,
                VectorView::from_slice(&b_col),
                VectorView::from_slice(&x_col),
            )
            .unwrap();
            assert!(
                berr_col <= berr_tol,
                "multi-RHS col {col} backward error too large ({mode:?}): {berr_col:?}"
            );
        }
    }
}

#[test]
fn supernodal_matches_simplicial_across_all_fields_trans_rhs_and_threadpool() {
    verify_supernodal_vs_simplicial_parity::<f32>();
    verify_supernodal_vs_simplicial_parity::<f64>();
    verify_supernodal_vs_simplicial_parity::<Complex32>();
    verify_supernodal_vs_simplicial_parity::<Complex64>();
}

#[test]
fn supernodal_3d_laplacian_8x8x8_and_10x10x10_spd_and_parallel_parity() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();
    let nrhs = 5usize;

    // 1. 3D 8x8x8 (n = 512) Complex64 HPD mesh under AMD and NestedDissection.
    let mesh_c = build_3d_spd_mesh::<Complex64>(8, 8, 8);
    let nc = mesh_c.nrows();
    let bc = Mat::from_fn(nc, nrhs, Complex64::rhs_entry);

    for ordering in [Ordering::Amd, Ordering::NestedDissection] {
        let sym_sn = SymbolicCholesky::analyze(
            mesh_c.pattern(),
            CholeskyOptions { ordering },
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        assert!(sym_sn.uses_supernodal());
        assert!(sym_sn.avg_supernode_width() >= 3.0);

        let sym_sp = sym_sn.with_supernodal(false);
        let mut sp_buf = MemBuffer::new(
            sym_sp
                .factor_scratch_req::<Complex64>(Executor::Seq)
                .or(sym_sp.solve_scratch_req::<Complex64>(nrhs, Executor::Seq)),
        );
        let mut seq_buf = MemBuffer::new(
            sym_sn
                .factor_scratch_req::<Complex64>(Executor::Seq)
                .or(sym_sn.solve_scratch_req::<Complex64>(nrhs, Executor::Seq)),
        );
        let mut par_buf = MemBuffer::new(
            sym_sn
                .factor_scratch_req::<Complex64>(par_exec)
                .or(sym_sn.solve_scratch_req::<Complex64>(nrhs, par_exec)),
        );

        let chol_sp = SparseCholesky::factor(
            mesh_c.as_view(),
            &sym_sp,
            Executor::Seq,
            MemStack::new(&mut sp_buf),
        )
        .unwrap();
        let chol_seq = SparseCholesky::factor(
            mesh_c.as_view(),
            &sym_sn,
            Executor::Seq,
            MemStack::new(&mut seq_buf),
        )
        .unwrap();
        let chol_par = SparseCholesky::factor(
            mesh_c.as_view(),
            &sym_sn,
            par_exec,
            MemStack::new(&mut par_buf),
        )
        .unwrap();

        assert_eq!(chol_seq.l_diag(), chol_par.l_diag());
        assert_eq!(chol_seq.l_values(), chol_par.l_values());

        let mut x_sp = bc.clone();
        let mut x_seq = bc.clone();
        let mut x_par = bc.clone();

        chol_sp
            .solve_in_place(x_sp.view_mut(), Executor::Seq, MemStack::new(&mut sp_buf))
            .unwrap();
        chol_seq
            .solve_in_place(x_seq.view_mut(), Executor::Seq, MemStack::new(&mut seq_buf))
            .unwrap();
        chol_par
            .solve_in_place(x_par.view_mut(), par_exec, MemStack::new(&mut par_buf))
            .unwrap();

        for col in 0..nrhs {
            for row in 0..nc {
                assert!(Complex64::bits_equal(x_seq[(row, col)], x_par[(row, col)]));
                assert!((x_seq[(row, col)] - x_sp[(row, col)]).abs() < 1e-12);
            }

            let b_col: Vec<Complex64> = (0..nc).map(|r| bc[(r, col)]).collect();
            let x_col: Vec<Complex64> = (0..nc).map(|r| x_seq[(r, col)]).collect();
            let berr = sparse_componentwise_backward_error(
                mesh_c.as_view(),
                VectorView::from_slice(&b_col),
                VectorView::from_slice(&x_col),
            )
            .unwrap();
            assert!(berr < 1e-12, "3D 8x8x8 Complex64 backward error: {berr:e}");
        }
    }

    // 2. 3D 10x10x10 (n = 1000) real f64 SPD mesh under AMD and NestedDissection.
    let mesh_r = build_3d_spd_mesh::<f64>(10, 10, 10);
    let nr = mesh_r.nrows();
    let br = Mat::from_fn(nr, nrhs, f64::rhs_entry);

    for ordering in [Ordering::Amd, Ordering::NestedDissection] {
        let sym_sn = SymbolicCholesky::analyze(
            mesh_r.pattern(),
            CholeskyOptions { ordering },
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .unwrap();
        assert!(sym_sn.uses_supernodal());
        assert!(sym_sn.avg_supernode_width() >= 3.0);

        let sym_sp = sym_sn.with_supernodal(false);
        let mut sp_buf = MemBuffer::new(
            sym_sp
                .factor_scratch_req::<f64>(Executor::Seq)
                .or(sym_sp.solve_scratch_req::<f64>(nrhs, Executor::Seq)),
        );
        let mut par_buf = MemBuffer::new(
            sym_sn
                .factor_scratch_req::<f64>(par_exec)
                .or(sym_sn.solve_scratch_req::<f64>(nrhs, par_exec)),
        );

        let chol_sp = SparseCholesky::factor(
            mesh_r.as_view(),
            &sym_sp,
            Executor::Seq,
            MemStack::new(&mut sp_buf),
        )
        .unwrap();
        let chol_par = SparseCholesky::factor(
            mesh_r.as_view(),
            &sym_sn,
            par_exec,
            MemStack::new(&mut par_buf),
        )
        .unwrap();

        let mut x_sp = br.clone();
        let mut x_par = br.clone();

        chol_sp
            .solve_in_place(x_sp.view_mut(), Executor::Seq, MemStack::new(&mut sp_buf))
            .unwrap();
        chol_par
            .solve_in_place(x_par.view_mut(), par_exec, MemStack::new(&mut par_buf))
            .unwrap();

        for col in 0..nrhs {
            for row in 0..nr {
                assert!(
                    (x_par[(row, col)] - x_sp[(row, col)]).abs() < 1e-12,
                    "3D 10x10x10 ({ordering:?}) drift at ({row}, {col})"
                );
            }
        }

        let b0: Vec<f64> = (0..nr).map(|r| br[(r, 0)]).collect();
        let x0: Vec<f64> = (0..nr).map(|r| x_par[(r, 0)]).collect();
        let berr = sparse_componentwise_backward_error(
            mesh_r.as_view(),
            VectorView::from_slice(&b0),
            VectorView::from_slice(&x0),
        )
        .unwrap();
        assert!(berr < 1e-12, "3D 10x10x10 backward error: {berr:e}");
    }
}

#[test]
fn supernodal_ldlt_spd_helmholtz_and_saddle_point_kkt_real_and_complex() {
    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    // 1. 3D 8x8x8 SPD real & complex: SparseLdlt uses static supernodal path without 2x2 fallback.
    let spd_r = build_3d_spd_mesh::<f64>(8, 8, 8);
    let sym_spd_r = SymbolicCholesky::new(spd_r.pattern()).unwrap();
    assert!(sym_spd_r.uses_supernodal());

    let mut spd_r_buf = MemBuffer::new(
        sym_spd_r
            .factor_scratch_req::<f64>(par_exec)
            .or(sym_spd_r.solve_scratch_req::<f64>(5, par_exec)),
    );
    let ldlt_spd_r = SparseLdlt::factor(
        spd_r.as_view(),
        &sym_spd_r,
        par_exec,
        MemStack::new(&mut spd_r_buf),
    )
    .unwrap();

    assert!(ldlt_spd_r.uses_supernodal());
    assert!(!ldlt_spd_r.has_2x2_pivots());
    assert!(ldlt_spd_r.is_positive_definite());
    assert_eq!(ldlt_spd_r.inertia(), (spd_r.nrows(), 0, 0));

    let b_spd: Vec<f64> = (0..spd_r.nrows()).map(|i| f64::rhs_entry(i, 0)).collect();
    let mut x_spd = b_spd.clone();
    ldlt_spd_r
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_spd),
            par_exec,
            MemStack::new(&mut spd_r_buf),
        )
        .unwrap();

    let berr_spd = sparse_componentwise_backward_error(
        spd_r.as_view(),
        VectorView::from_slice(&b_spd),
        VectorView::from_slice(&x_spd),
    )
    .unwrap();
    assert!(berr_spd < 1e-12, "3D SPD LDLT backward error: {berr_spd:e}");

    // 2. Indefinite 2D 20x20 Helmholtz (real f64 and complex Hermitian Complex64).
    let helm_r = build_2d_helmholtz_real(20, 20, 0.33);
    let sym_hr = SymbolicCholesky::new(helm_r.pattern()).unwrap();
    assert!(sym_hr.uses_supernodal());

    let sym_hr_sp = sym_hr.with_supernodal(false);
    let mut hr_buf = MemBuffer::new(
        sym_hr
            .factor_scratch_req::<f64>(par_exec)
            .or(sym_hr.solve_scratch_req::<f64>(1, par_exec)),
    );
    let mut hr_sp_buf = MemBuffer::new(
        sym_hr_sp
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_hr_sp.solve_scratch_req::<f64>(1, Executor::Seq)),
    );

    let ldlt_hr = SparseLdlt::factor(
        helm_r.as_view(),
        &sym_hr,
        par_exec,
        MemStack::new(&mut hr_buf),
    )
    .unwrap();
    let ldlt_hr_sp = SparseLdlt::factor(
        helm_r.as_view(),
        &sym_hr_sp,
        Executor::Seq,
        MemStack::new(&mut hr_sp_buf),
    )
    .unwrap();

    assert!(!ldlt_hr.is_positive_definite());
    assert_eq!(ldlt_hr.inertia(), (392, 8, 0));
    assert_eq!(ldlt_hr.inertia(), ldlt_hr_sp.inertia());

    let b_hr: Vec<f64> = (0..helm_r.nrows()).map(|i| f64::rhs_entry(i, 1)).collect();
    let mut x_hr = b_hr.clone();
    let mut x_hr_sp = b_hr.clone();

    ldlt_hr
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_hr),
            par_exec,
            MemStack::new(&mut hr_buf),
        )
        .unwrap();
    ldlt_hr_sp
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_hr_sp),
            Executor::Seq,
            MemStack::new(&mut hr_sp_buf),
        )
        .unwrap();

    let berr_hr = sparse_componentwise_backward_error(
        helm_r.as_view(),
        VectorView::from_slice(&b_hr),
        VectorView::from_slice(&x_hr),
    )
    .unwrap();
    assert!(
        berr_hr < 1e-12,
        "real Helmholtz LDLT backward error: {berr_hr:e}"
    );
    for (i, (&a, &b)) in x_hr.iter().zip(x_hr_sp.iter()).enumerate() {
        assert!((a - b).abs() < 1e-11, "real Helmholtz drift at {i}");
    }

    let helm_c = build_2d_helmholtz_complex(20, 20, 0.33);
    let sym_hc = SymbolicCholesky::new(helm_c.pattern()).unwrap();
    assert!(sym_hc.uses_supernodal());

    let mut hc_buf = MemBuffer::new(
        sym_hc
            .factor_scratch_req::<Complex64>(Executor::Seq)
            .or(sym_hc.solve_scratch_req::<Complex64>(1, Executor::Seq)),
    );
    let ldlt_hc = SparseLdlt::factor(
        helm_c.as_view(),
        &sym_hc,
        Executor::Seq,
        MemStack::new(&mut hc_buf),
    )
    .unwrap();

    let (pos_c, neg_c, zero_c) = ldlt_hc.inertia();
    assert!(pos_c > 0 && neg_c > 0 && zero_c == 0);
    assert_eq!(pos_c + neg_c, helm_c.nrows());

    let b_hc: Vec<Complex64> = (0..helm_c.nrows())
        .map(|i| Complex64::rhs_entry(i, 2))
        .collect();
    let mut x_hc = b_hc.clone();
    ldlt_hc
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_hc),
            Executor::Seq,
            MemStack::new(&mut hc_buf),
        )
        .unwrap();

    let berr_hc = sparse_componentwise_backward_error(
        helm_c.as_view(),
        VectorView::from_slice(&b_hc),
        VectorView::from_slice(&x_hc),
    )
    .unwrap();
    assert!(
        berr_hc < 1e-12,
        "complex Helmholtz LDLT backward error: {berr_hc:e}"
    );

    // 3. Indefinite saddle-point KKT system with zero-diagonal primal & dual blocks requiring
    //    seamless fallback from supernodal LDLT to 2x2 Hermitian Bunch–Kaufman pivoting.
    let n_grid = 16 * 16;
    let n_dual = 24usize;
    let n_kkt = n_grid + n_dual;
    let mut coo_kkt_r = Coo::<f64, u32>::new(n_kkt, n_kkt);
    let mut coo_kkt_c = Coo::<Complex64, u32>::new(n_kkt, n_kkt);

    for y in 0..16usize {
        for x in 0..16usize {
            let u = y * 16 + x;
            // Deliberately zero out diagonal of nodes 0 and 1 to force 2x2 BK fallback!
            if u >= 2 {
                coo_kkt_r.push(u, u, 4.5);
                coo_kkt_c.push(u, u, Complex64::new(4.5, 0.0));
            }
            if x + 1 < 16 {
                let v = u + 1;
                coo_kkt_r.push(u, v, -1.0);
                coo_kkt_r.push(v, u, -1.0);
                let gc = Complex64::new(-1.0, 0.12);
                coo_kkt_c.push(u, v, gc);
                coo_kkt_c.push(v, u, gc.conj());
            }
            if y + 1 < 16 {
                let v = u + 16;
                coo_kkt_r.push(u, v, -1.0);
                coo_kkt_r.push(v, u, -1.0);
                let gc = Complex64::new(-1.0, -0.09);
                coo_kkt_c.push(u, v, gc);
                coo_kkt_c.push(v, u, gc.conj());
            }
        }
    }

    for d in 0..n_dual {
        let row_d = n_grid + d;
        let p0 = (d * 9) % n_grid;
        let p1 = (d * 9 + 5) % n_grid;
        coo_kkt_r.push(row_d, p0, 1.0);
        coo_kkt_r.push(p0, row_d, 1.0);
        coo_kkt_r.push(row_d, p1, -0.5);
        coo_kkt_r.push(p1, row_d, -0.5);

        let c0 = Complex64::new(1.0, 0.25);
        let c1 = Complex64::new(-0.5, -0.15);
        coo_kkt_c.push(row_d, p0, c0);
        coo_kkt_c.push(p0, row_d, c0.conj());
        coo_kkt_c.push(row_d, p1, c1);
        coo_kkt_c.push(p1, row_d, c1.conj());
    }

    let (kkt_r, _) = coo_kkt_r.compile_csc().unwrap();
    let (kkt_c, _) = coo_kkt_c.compile_csc().unwrap();

    let sym_kkt_r = SymbolicCholesky::analyze_matrix_with_supernodal(
        kkt_r.as_view(),
        CholeskyOptions::default(),
        Some(true),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert!(sym_kkt_r.uses_supernodal());

    let mut kkt_rbuf = MemBuffer::new(
        sym_kkt_r
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_kkt_r.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let ldlt_kkt_r = SparseLdlt::factor(
        kkt_r.as_view(),
        &sym_kkt_r,
        Executor::Seq,
        MemStack::new(&mut kkt_rbuf),
    )
    .unwrap();

    let (kp_r, kn_r, kz_r) = ldlt_kkt_r.inertia();
    assert_eq!(kz_r, 0);
    assert_eq!(kp_r + kn_r, n_kkt);
    assert!(kn_r >= n_dual);

    let b_kkt_r: Vec<f64> = (0..n_kkt).map(|i| f64::rhs_entry(i, 3)).collect();
    let mut x_kkt_r = b_kkt_r.clone();
    ldlt_kkt_r
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_kkt_r),
            Executor::Seq,
            MemStack::new(&mut kkt_rbuf),
        )
        .unwrap();

    let berr_kkt_r = sparse_componentwise_backward_error(
        kkt_r.as_view(),
        VectorView::from_slice(&b_kkt_r),
        VectorView::from_slice(&x_kkt_r),
    )
    .unwrap();
    assert!(
        berr_kkt_r < 1e-12,
        "real KKT saddle-point backward error: {berr_kkt_r:e}"
    );

    let sym_kkt_c = SymbolicCholesky::analyze_matrix_with_supernodal(
        kkt_c.as_view(),
        CholeskyOptions::default(),
        Some(true),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert!(sym_kkt_c.uses_supernodal());

    let mut kkt_cbuf = MemBuffer::new(
        sym_kkt_c
            .factor_scratch_req::<Complex64>(Executor::Seq)
            .or(sym_kkt_c.solve_scratch_req::<Complex64>(1, Executor::Seq)),
    );
    let ldlt_kkt_c = SparseLdlt::factor(
        kkt_c.as_view(),
        &sym_kkt_c,
        Executor::Seq,
        MemStack::new(&mut kkt_cbuf),
    )
    .unwrap();

    let (kp_c, kn_c, kz_c) = ldlt_kkt_c.inertia();
    assert_eq!(kz_c, 0);
    assert_eq!(kp_c + kn_c, n_kkt);
    assert!(kn_c >= n_dual);

    let b_kkt_c: Vec<Complex64> = (0..n_kkt).map(|i| Complex64::rhs_entry(i, 4)).collect();
    let mut x_kkt_c = b_kkt_c.clone();
    ldlt_kkt_c
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_kkt_c),
            Executor::Seq,
            MemStack::new(&mut kkt_cbuf),
        )
        .unwrap();

    let berr_kkt_c = sparse_componentwise_backward_error(
        kkt_c.as_view(),
        VectorView::from_slice(&b_kkt_c),
        VectorView::from_slice(&x_kkt_c),
    )
    .unwrap();
    assert!(
        berr_kkt_c < 1e-12,
        "complex KKT saddle-point backward error: {berr_kkt_c:e}"
    );

    // 4. Explicitly verify supernodal -> 2x2 Bunch–Kaufman fallback when a leading diagonal is zero.
    let n_bk = 32usize;
    let mut coo_bk = Coo::<f64, u32>::new(n_bk, n_bk);
    for i in 0..n_bk {
        if i >= 2 {
            coo_bk.push(i, i, if i.is_multiple_of(3) { -3.5 } else { 4.0 });
        }
        if i + 1 < n_bk {
            coo_bk.push(i, i + 1, 1.0);
            coo_bk.push(i + 1, i, 1.0);
        }
        if i + 4 < n_bk {
            coo_bk.push(i, i + 4, -0.35);
            coo_bk.push(i + 4, i, -0.35);
        }
    }
    let (mat_bk, _) = coo_bk.compile_csc().unwrap();
    let sym_bk = SymbolicCholesky::analyze_with_supernodal(
        mat_bk.pattern(),
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        Some(true),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert!(sym_bk.uses_supernodal());

    let mut bk_buf = MemBuffer::new(
        sym_bk
            .factor_scratch_req::<f64>(Executor::Seq)
            .or(sym_bk.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let ldlt_bk = SparseLdlt::factor(
        mat_bk.as_view(),
        &sym_bk,
        Executor::Seq,
        MemStack::new(&mut bk_buf),
    )
    .unwrap();
    assert!(ldlt_bk.has_2x2_pivots());
    assert!(!ldlt_bk.uses_supernodal());

    let b_bk: Vec<f64> = (0..n_bk).map(|i| f64::rhs_entry(i, 5)).collect();
    let mut x_bk = b_bk.clone();
    ldlt_bk
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x_bk),
            Executor::Seq,
            MemStack::new(&mut bk_buf),
        )
        .unwrap();
    let berr_bk = sparse_componentwise_backward_error(
        mat_bk.as_view(),
        VectorView::from_slice(&b_bk),
        VectorView::from_slice(&x_bk),
    )
    .unwrap();
    assert!(
        berr_bk < 1e-12,
        "supernodal->BK fallback backward error: {berr_bk:e}"
    );
}

#[test]
fn prepared_fixed_scratch_warm_refactor_and_solve_cholesky_and_ldlt() {
    let side = 20usize;
    let n = side * side;
    let nrhs = 5usize;

    let mut coo = Coo::<Complex64, u32>::with_capacity(n, n, 5 * n);
    let mut diag_handles = Vec::with_capacity(n);

    for i in 0..n {
        diag_handles.push(coo.push(i, i, Complex64::new(0.6, 0.0)));
    }
    for y in 0..side {
        for x in 0..side {
            let u = y * side + x;
            if x + 1 < side {
                push_hermitian_edge(&mut coo, u, u + 1, Complex64::edge_coupling(u, u + 1, 0));
            }
            if y + 1 < side {
                push_hermitian_edge(
                    &mut coo,
                    u,
                    u + side,
                    Complex64::edge_coupling(u, u + side, 1),
                );
            }
        }
    }

    let (mut mat, stamp_map) = coo.compile_csc().unwrap();
    let diag_slots: Vec<_> = diag_handles
        .into_iter()
        .map(|h| stamp_map.slot(h))
        .collect();

    let pool = ThreadPool::new(4);
    let b_mat = Mat::from_fn(n, nrhs, Complex64::rhs_entry);
    let b_vec: Vec<Complex64> = (0..n).map(|i| b_mat[(i, 0)]).collect();

    for exec in [Executor::Seq, pool.executor()] {
        let mut chol_ws =
            SparseCholeskyWorkspace::<Complex64, u32>::analyze(mat.pattern()).unwrap();
        let mut ldlt_ws = SparseLdltWorkspace::<Complex64, u32>::analyze(mat.pattern()).unwrap();
        assert!(chol_ws.symbolic().uses_supernodal());
        assert!(ldlt_ws.symbolic().uses_supernodal());

        let exact_req = chol_ws
            .symbolic()
            .factor_scratch_req::<Complex64>(exec)
            .or(chol_ws
                .symbolic()
                .solve_scratch_req::<Complex64>(nrhs, exec))
            .or(chol_ws.symbolic().solve_scratch_req::<Complex64>(1, exec));

        // Strict fixed-budget `SolveWorkspace::prepared` refuses to grow — proves scratch sizing is exact!
        let mut prepared = SolveWorkspace::prepared(exec, exact_req).unwrap();
        assert!(prepared.is_fixed());

        for step in 0..3usize {
            let shift = Complex64::new(0.25 * (step as f64 + 1.0), 0.0);
            for &slot in &diag_slots {
                mat.stamp(slot, shift);
            }

            // Cold (step 0) and warm (steps 1..3) factorizations in SparseCholeskyWorkspace.
            let chol = chol_ws.factor(mat.as_view(), &mut prepared).unwrap();
            assert!(chol.uses_supernodal());
            assert_eq!(chol.nnz_l(), chol.symbolic().l_nnz());

            let mut x_c = vec![Complex64::new(0.0, 0.0); n];
            prepared.solve_into(chol, &b_vec, &mut x_c).unwrap();
            let berr_c = sparse_componentwise_backward_error(
                mat.as_view(),
                VectorView::from_slice(&b_vec),
                VectorView::from_slice(&x_c),
            )
            .unwrap();
            assert!(
                berr_c < 1e-12,
                "prepared Cholesky step {step} backward error: {berr_c:e}"
            );

            let mut m_c = b_mat.clone();
            prepared
                .solve_in_place(chol, m_c.view_mut(), ConjTrans::Trans)
                .unwrap();
            let x_c_col0: Vec<Complex64> = (0..n).map(|i| m_c[(i, 0)]).collect();
            let berr_c_t = sparse_componentwise_backward_error_trans(
                mat.as_view(),
                ConjTrans::Trans,
                VectorView::from_slice(&b_vec),
                VectorView::from_slice(&x_c_col0),
            )
            .unwrap();
            assert!(
                berr_c_t < 1e-12,
                "prepared Cholesky Trans multi-RHS step {step} backward error: {berr_c_t:e}"
            );

            // Cold (step 0) and warm (steps 1..3) factorizations in SparseLdltWorkspace.
            let ldlt = ldlt_ws.factor(mat.as_view(), &mut prepared).unwrap();
            assert!(ldlt.uses_supernodal());
            assert!(!ldlt.has_2x2_pivots());

            let mut x_l = vec![Complex64::new(0.0, 0.0); n];
            prepared.solve_into(ldlt, &b_vec, &mut x_l).unwrap();
            let berr_l = sparse_componentwise_backward_error(
                mat.as_view(),
                VectorView::from_slice(&b_vec),
                VectorView::from_slice(&x_l),
            )
            .unwrap();
            assert!(
                berr_l < 1e-12,
                "prepared LDLT step {step} backward error: {berr_l:e}"
            );

            for i in 0..n {
                assert!((x_c[i] - x_l[i]).abs() < 1e-12);
            }
        }

        // Also verify `LinearSolver::prepared` and `DirectWorkspace::into_solver`.
        let ws_direct = SparseCholeskyWorkspace::<Complex64, u32>::analyze(mat.pattern()).unwrap();
        let req_direct = ws_direct.factor_scratch_req(exec);
        let mut solver = LinearSolver::prepared(ws_direct, exec, req_direct).unwrap();
        let _ = solver.factor(mat.as_view()).unwrap();
        let mut x_dir = vec![Complex64::new(0.0, 0.0); n];
        solver.solve_into(&b_vec, &mut x_dir).unwrap();
        let berr_dir = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&b_vec),
            VectorView::from_slice(&x_dir),
        )
        .unwrap();
        assert!(berr_dir < 1e-12);

        let mut grow_solver = SparseLdltWorkspace::<Complex64, u32>::analyze(mat.pattern())
            .unwrap()
            .into_solver(exec);
        let mut x_grow = vec![Complex64::new(0.0, 0.0); n];
        grow_solver
            .factor_and_solve_into(mat.as_view(), &b_vec, &mut x_grow)
            .unwrap();
        let berr_grow = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&b_vec),
            VectorView::from_slice(&x_grow),
        )
        .unwrap();
        assert!(berr_grow < 1e-12);
    }
}
