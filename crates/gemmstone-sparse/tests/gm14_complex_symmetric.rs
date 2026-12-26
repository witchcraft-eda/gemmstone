//! Comprehensive integration tests for Track C (`gemmstone-sparse::complex_symmetric`):
//! - 2D (`30×30`, `n = 900`) and 3D (`10×10×10`, `n = 1000`) reciprocal RF RLC impedance meshes
//!   (`Y = G + j ω C + (j ω L)⁻¹`, `Y = Yᵀ ≠ Yᴴ`) verifying supernodal BLAS-3 activation,
//!   `< 1e-13` backward error across `NoTrans`/`Trans`/`ConjTrans`, `SparseLu` parity, and
//!   `~2×` factor memory savings (`nnz_l <= 0.58 * lu_nnz`) plus speedup telemetry.
//! - `Complex32` (`< 1e-5` backward error) and `u32` / `i64` `SparseIndex` parity.
//! - Lower-triangle-only CSC inputs, all symmetric orderings (`Natural`, `Amd`, `Rcm`,
//!   `NestedDissection`), Hermitian mismatch rejection, and multi-threaded `Executor` parity.
//! - AC frequency-sweep `refactor` across 5 frequencies, `SparseComplexSymmetricLdltWorkspace`,
//!   `Factorization<Complex<R>>`, and `Preconditioner<Complex<R>>`.
//! - Zero-diagonal / lossless resonant LC complex-symmetric systems (`n = 128`) triggering
//!   `num_2x2_pivots() > 0` with `< 1e-13` backward error.
//! - Complex-symmetric breakdown trap (`d_1 = 1, d_2 = -1, e = i` where `d_1 d_2 - e² = 0`)
//!   embedded in a sparse reciprocal matrix, verifying the determinant guard avoids singular
//!   `2 × 2` pivots and solves cleanly to `< 1e-13`.
//! - Singular complex-symmetric detection (`SolveError::Numeric(NumericError::Singular { .. })`).

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{
    Accum, Complex, ConjTrans, DirectWorkspace, Executor, Factorization, KernelReal, Magnitude,
    MemBuffer, MemStack, NumericError, Preconditioner, SolveError, SolveWorkspace, VectorView,
    VectorViewMut,
};
use gemmstone_sparse::complex_symmetric::{
    ComplexSymmetricOptions, SparseComplexSymmetricLdlt, SparseComplexSymmetricLdltWorkspace,
    SymbolicComplexSymmetric,
};
use gemmstone_sparse::{
    Col, CompressedMat, CompressedView, Coo, Mat, NumericLuOptions, Ordering, SparseIndex,
    SparseLu, SymbolicLu, sparse_componentwise_backward_error_trans, spmv,
};
use std::time::Instant;

/// Build a 2D `nx × ny` reciprocal RF RLC admittance matrix `Y = G + j ω C + (j ω L)⁻¹`
/// satisfying `Y = Yᵀ ≠ Yᴴ`.
fn build_rf_rlc_2d<R: KernelReal, I: SparseIndex>(
    nx: usize,
    ny: usize,
    freq_hz: f64,
    lower_only: bool,
) -> CompressedMat<Complex<R>, I> {
    let n = nx * ny;
    let omega = 2.0 * std::f64::consts::PI * freq_hz;
    let mut diag = vec![Complex::new(0.0_f64, 0.0_f64); n];
    let mut edges: Vec<(usize, usize, Complex<f64>)> = Vec::with_capacity(2 * n);

    for iy in 0..ny {
        for ix in 0..nx {
            let u = iy * nx + ix;

            // Shunt lossy RLC to ground: G_shunt + j ω C_shunt + 1 / (R_s + j ω L_shunt).
            let g_sh = 1.5e-2 + 2.0e-3 * (((ix * 3 + iy * 5) % 7) as f64);
            let c_sh = (0.4 + 0.05 * (((ix + 2 * iy) % 5) as f64)) * 1e-10;
            let l_sh = (8.0 + 0.7 * (((ix * 7 + iy) % 6) as f64)) * 1e-9;
            let y_l_sh = Complex::new(0.0, -1.0 / (omega * l_sh));
            diag[u] += Complex::new(g_sh, omega * c_sh) + y_l_sh;

            // Horizontal reciprocal branch (u -> right).
            if ix + 1 < nx {
                let v = u + 1;
                let g_br = 0.08 + 0.01 * (((ix + iy) % 4) as f64);
                let c_br = (0.25 + 0.03 * (((ix * 5 + iy) % 4) as f64)) * 1e-10;
                let l_br = (4.5 + 0.4 * (((ix + iy * 3) % 5) as f64)) * 1e-9;
                let y_br = Complex::new(g_br, omega * c_br - 1.0 / (omega * l_br));
                diag[u] += y_br;
                diag[v] += y_br;
                edges.push((u, v, -y_br));
            }

            // Vertical reciprocal branch (u -> up).
            if iy + 1 < ny {
                let v = u + nx;
                let g_br = 0.07 + 0.012 * (((ix * 2 + iy) % 5) as f64);
                let c_br = (0.31 + 0.02 * (((ix + iy * 7) % 4) as f64)) * 1e-10;
                let l_br = (5.2 + 0.35 * (((ix * 3 + iy) % 6) as f64)) * 1e-9;
                let y_br = Complex::new(g_br, omega * c_br - 1.0 / (omega * l_br));
                diag[u] += y_br;
                diag[v] += y_br;
                edges.push((u, v, -y_br));
            }
        }
    }

    let mut coo = Coo::<Complex<R>, I>::new(n, n);

    for (i, &d) in diag.iter().enumerate() {
        coo.push(i, i, Complex::new(R::from_f64(d.re), R::from_f64(d.im)));
    }

    for &(u, v, val) in &edges {
        let cval = Complex::new(R::from_f64(val.re), R::from_f64(val.im));
        let (hi, lo) = if u > v { (u, v) } else { (v, u) };
        coo.push(hi, lo, cval);

        if !lower_only {
            coo.push(lo, hi, cval);
        }
    }

    coo.compile_csc().expect("valid 2D RF RLC CSC").0
}

/// Build a 3D `nx × ny × nz` reciprocal RF/EM RLC admittance mesh (`Y = Yᵀ ≠ Yᴴ`).
fn build_rf_rlc_3d<R: KernelReal, I: SparseIndex>(
    nx: usize,
    ny: usize,
    nz: usize,
    freq_hz: f64,
) -> CompressedMat<Complex<R>, I> {
    let n = nx * ny * nz;
    let omega = 2.0 * std::f64::consts::PI * freq_hz;
    let mut diag = vec![Complex::new(0.0_f64, 0.0_f64); n];
    let mut edges: Vec<(usize, usize, Complex<f64>)> = Vec::with_capacity(3 * n);

    let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = idx(x, y, z);

                // Shunt admittance to reference plane.
                let g_sh = 2.0e-2 + 1.5e-3 * (((x + 3 * y + 5 * z) % 7) as f64);
                let c_sh = (0.35 + 0.04 * (((x * 2 + y + z) % 5) as f64)) * 1e-10;
                let l_sh = (9.0 + 0.6 * (((x + y * 2 + z * 3) % 6) as f64)) * 1e-9;
                diag[u] += Complex::new(g_sh, omega * c_sh - 1.0 / (omega * l_sh));

                let mut add_branch = |v: usize, axis: usize| {
                    let g_br = 0.06 + 0.015 * ((axis + ((x + y + z) % 4)) as f64);
                    let c_br = (0.22 + 0.03 * (((x * 3 + y + z + axis) % 5) as f64)) * 1e-10;
                    let l_br = (4.8 + 0.3 * (((x + y * 5 + z + axis) % 5) as f64)) * 1e-9;
                    let y_br = Complex::new(g_br, omega * c_br - 1.0 / (omega * l_br));
                    diag[u] += y_br;
                    diag[v] += y_br;
                    edges.push((u, v, -y_br));
                };

                if x + 1 < nx {
                    add_branch(idx(x + 1, y, z), 0);
                }

                if y + 1 < ny {
                    add_branch(idx(x, y + 1, z), 1);
                }

                if z + 1 < nz {
                    add_branch(idx(x, y, z + 1), 2);
                }
            }
        }
    }

    let mut coo = Coo::<Complex<R>, I>::new(n, n);

    for (i, &d) in diag.iter().enumerate() {
        coo.push(i, i, Complex::new(R::from_f64(d.re), R::from_f64(d.im)));
    }

    for &(u, v, val) in &edges {
        let cval = Complex::new(R::from_f64(val.re), R::from_f64(val.im));
        coo.push(u, v, cval);
        coo.push(v, u, cval);
    }

    coo.compile_csc().expect("valid 3D RF RLC CSC").0
}

fn make_rhs_vec<R: KernelReal>(n: usize, seed: usize) -> Col<Complex<R>> {
    Col::from_fn(n, |i| {
        let re = ((((i * 17 + seed * 31) % 97) as f64) - 48.0) * 0.03125;
        let im = ((((i * 23 + seed * 13 + 7) % 89) as f64) - 44.0) * 0.03125;
        Complex::new(R::from_f64(re), R::from_f64(im))
    })
}

fn make_rhs_mat<R: KernelReal>(n: usize, nrhs: usize, seed: usize) -> Mat<Complex<R>> {
    Mat::from_fn(n, nrhs, |i, j| {
        let re = ((((i * 19 + j * 41 + seed * 7) % 101) as f64) - 50.0) * 0.03125;
        let im = ((((i * 29 + j * 11 + seed * 13) % 83) as f64) - 41.0) * 0.03125;
        Complex::new(R::from_f64(re), R::from_f64(im))
    })
}

/// Normwise relative backward error `||op(A) x - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)`.
fn normwise_backward_error<R: KernelReal, I: SparseIndex>(
    mat: CompressedView<'_, Complex<R>, I>,
    mode: ConjTrans,
    x: &[Complex<R>],
    b: &[Complex<R>],
) -> f64 {
    let n = mat.nrows();
    let mut ax = vec![Complex::<R>::ZERO; n];

    spmv(
        mat,
        mode,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        Complex::<R>::ONE,
    )
    .expect("spmv");

    let mut res_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;

    for i in 0..n {
        let r = (ax[i] - b[i]).abs().to_f64();

        if r > res_inf {
            res_inf = r;
        }

        let xa = x[i].abs().to_f64();

        if xa > x_inf {
            x_inf = xa;
        }

        let ba = b[i].abs().to_f64();

        if ba > b_inf {
            b_inf = ba;
        }
    }

    let mut row_sums = vec![0.0_f64; n];

    for col in 0..n {
        let (rows, vals) = mat.lane(col);

        for (&r_idx, &v) in rows.iter().zip(vals.iter()) {
            let r = r_idx.to_usize();
            row_sums[r] += v.abs().to_f64();
        }
    }

    let a_inf = row_sums.into_iter().fold(0.0_f64, f64::max);
    let denom = (a_inf * x_inf + b_inf).max(1e-30);
    res_inf / denom
}

fn max_rel_diff<R: KernelReal>(a: &[Complex<R>], b: &[Complex<R>]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff_inf = 0.0_f64;
    let mut ref_inf = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        diff_inf = diff_inf.max((x - y).abs().to_f64());
        ref_inf = ref_inf.max(y.abs().to_f64());
    }

    diff_inf / ref_inf.max(1e-30)
}

#[test]
fn rf_rlc_2d_mesh_900_supernodal_accuracy_memory_and_lu_parity() {
    let mat = build_rf_rlc_2d::<f64, usize>(30, 30, 1.5e9, false);
    let n = mat.nrows();
    assert_eq!(n, 900);

    // Confirm genuine complex-symmetry (A = Aᵀ ≠ Aᴴ): nonzero imaginary off-diagonal entries.
    let mut max_offdiag_im = 0.0_f64;

    for col in 0..n {
        let (rows, vals) = mat.as_view().lane(col);

        for (&r, &v) in rows.iter().zip(vals.iter()) {
            if r != col {
                max_offdiag_im = max_offdiag_im.max(v.im.abs());
            }
        }
    }

    assert!(
        max_offdiag_im > 1e-3,
        "matrix must have strong non-Hermitian imaginary off-diagonals"
    );

    let options = ComplexSymmetricOptions::default();
    let sym = SymbolicComplexSymmetric::analyze(
        &mat.as_view().to_pattern(),
        options,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("symbolic analysis");

    assert_eq!(sym.dim(), 900);
    assert!(
        sym.uses_supernodal(),
        "30×30 RF RLC mesh should engage supernodal BLAS-3 path"
    );
    assert!(sym.num_supernodes() > 0 && sym.num_supernodes() < n);

    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let t0 = Instant::now();
    let factor =
        SparseComplexSymmetricLdlt::factor(mat.as_view(), &sym, options, Executor::Seq, &mut fbuf)
            .expect("complex-symmetric LDL^T factor");
    let csym_time = t0.elapsed();

    assert!(factor.uses_supernodal());
    assert_eq!(factor.num_2x2_pivots(), 0);
    assert_eq!(factor.dim(), n);
    assert_eq!(factor.d().len(), n);

    let sym_lu = SymbolicLu::new(&mat.as_view().to_pattern()).expect("SparseLu symbolic");
    let mut lu_buf = MemBuffer::new(sym_lu.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    let t1 = Instant::now();
    let lu = SparseLu::factor(
        mat.as_view(),
        &sym_lu,
        NumericLuOptions::default(),
        Executor::Seq,
        &mut lu_buf,
    )
    .expect("SparseLu factor");
    let lu_time = t1.elapsed();

    let lu_nnz = lu.l_nnz() + lu.u_nnz() + lu.off_diag_nnz();
    let csym_nnz_l = factor.nnz_l();
    let ratio = (csym_nnz_l as f64) / (lu_nnz as f64);

    println!(
        "[2D 30x30 n=900] nnz_l={csym_nnz_l} stored_l={} vs SparseLu={lu_nnz} (ratio={ratio:.3}), csym={csym_time:?} vs lu={lu_time:?} (speedup={:.2}x), snodes={} (avg_w={:.2})",
        factor.stored_l_len(),
        lu_time.as_secs_f64() / csym_time.as_secs_f64().max(1e-9),
        sym.num_supernodes(),
        sym.avg_supernode_width(),
    );

    assert!(
        csym_nnz_l <= (0.58 * (lu_nnz as f64)) as usize,
        "expected ~2x smaller factor than SparseLu: nnz_l={csym_nnz_l}, lu_nnz={lu_nnz}, ratio={ratio:.3}"
    );

    // Check single-RHS and multi-RHS solves across NoTrans, Trans, and ConjTrans against SparseLu.
    let rhs_vec = make_rhs_vec::<f64>(n, 1);
    let rhs_mat = make_rhs_mat::<f64>(n, 4, 2);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x_csym = factor
            .solve_vec_trans(rhs_vec.view(), mode)
            .expect("csym solve_vec_trans");
        let x_lu = lu
            .solve_vec_trans(mode, rhs_vec.view())
            .expect("lu solve_vec_trans");

        let berr =
            normwise_backward_error(mat.as_view(), mode, x_csym.as_slice(), rhs_vec.as_slice());
        let cw_berr = sparse_componentwise_backward_error_trans(
            mat.as_view(),
            mode,
            rhs_vec.view(),
            x_csym.view(),
        )
        .expect("cw backward error");
        let rel = max_rel_diff(x_csym.as_slice(), x_lu.as_slice());

        assert!(
            berr < 1e-13,
            "2D n=900 {mode:?} normwise backward error {berr:e} >= 1e-13"
        );
        assert!(
            cw_berr < 1e-13,
            "2D n=900 {mode:?} componentwise backward error {cw_berr:e} >= 1e-13"
        );
        assert!(
            rel < 1e-12,
            "2D n=900 {mode:?} SparseLu mismatch {rel:e} >= 1e-12"
        );

        let x_mat = factor
            .solve_trans(rhs_mat.view(), mode)
            .expect("csym multi-RHS solve");
        let x_lu_mat = lu
            .solve_trans(mode, rhs_mat.view())
            .expect("lu multi-RHS solve");

        for col in 0..rhs_mat.ncols() {
            let mut x_col = vec![Complex::ZERO; n];
            let mut b_col = vec![Complex::ZERO; n];
            let mut lu_col = vec![Complex::ZERO; n];

            for i in 0..n {
                x_col[i] = x_mat[(i, col)];
                b_col[i] = rhs_mat[(i, col)];
                lu_col[i] = x_lu_mat[(i, col)];
            }

            let m_berr = normwise_backward_error(mat.as_view(), mode, &x_col, &b_col);
            let m_rel = max_rel_diff(&x_col, &lu_col);

            assert!(
                m_berr < 1e-13,
                "multi-RHS col {col} {mode:?} berr={m_berr:e}"
            );
            assert!(m_rel < 1e-12, "multi-RHS col {col} {mode:?} rel={m_rel:e}");
        }
    }
}

#[test]
fn rf_rlc_3d_mesh_1000_supernodal_accuracy_memory_and_speedup() {
    let mat = build_rf_rlc_3d::<f64, usize>(10, 10, 10, 2.4e9);
    let n = mat.nrows();
    assert_eq!(n, 1000);

    let sym_lu = SymbolicLu::new(&mat.as_view().to_pattern()).expect("SparseLu 3D symbolic");
    let mut lu_buf = MemBuffer::new(sym_lu.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    let t_lu = Instant::now();
    let lu = SparseLu::factor(
        mat.as_view(),
        &sym_lu,
        NumericLuOptions::default(),
        Executor::Seq,
        &mut lu_buf,
    )
    .expect("SparseLu 3D");
    let lu_time = t_lu.elapsed();
    let lu_nnz = lu.l_nnz() + lu.u_nnz() + lu.off_diag_nnz();

    let rhs_vec = make_rhs_vec::<f64>(n, 7);
    let rhs_mat = make_rhs_mat::<f64>(n, 6, 9);

    for ordering in [Ordering::Amd, Ordering::NestedDissection] {
        let options = ComplexSymmetricOptions::default().with_ordering(ordering);
        let sym = SymbolicComplexSymmetric::analyze(
            &mat.as_view().to_pattern(),
            options,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .expect("3D symbolic");

        assert!(
            sym.uses_supernodal(),
            "3D 10×10×10 mesh ({ordering:?}) should activate supernodal BLAS-3"
        );

        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let t0 = Instant::now();
        let factor = SparseComplexSymmetricLdlt::factor(
            mat.as_view(),
            &sym,
            options,
            Executor::Seq,
            &mut fbuf,
        )
        .expect("3D complex-symmetric factor");
        let csym_time = t0.elapsed();

        assert!(factor.uses_supernodal());
        assert_eq!(factor.num_2x2_pivots(), 0);

        let ratio = (factor.nnz_l() as f64) / (lu_nnz as f64);
        println!(
            "[3D 10x10x10 n=1000 {ordering:?}] nnz_l={} stored_l={} vs SparseLu={lu_nnz} (ratio={ratio:.3}), csym={csym_time:?} vs lu={lu_time:?} (speedup={:.2}x), snodes={} (avg_w={:.2})",
            factor.nnz_l(),
            factor.stored_l_len(),
            lu_time.as_secs_f64() / csym_time.as_secs_f64().max(1e-9),
            sym.num_supernodes(),
            sym.avg_supernode_width(),
        );

        assert!(
            factor.nnz_l() <= (0.58 * (lu_nnz as f64)) as usize,
            "3D {ordering:?} expected nnz_l <= 0.58 * lu_nnz: nnz_l={}, lu_nnz={lu_nnz}, ratio={ratio:.3}",
            factor.nnz_l()
        );

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let x = factor
                .solve_vec_trans(rhs_vec.view(), mode)
                .expect("3D solve");
            let x_lu = lu
                .solve_vec_trans(mode, rhs_vec.view())
                .expect("3D lu solve");

            let berr =
                normwise_backward_error(mat.as_view(), mode, x.as_slice(), rhs_vec.as_slice());
            let rel = max_rel_diff(x.as_slice(), x_lu.as_slice());

            assert!(berr < 1e-13, "3D {ordering:?} {mode:?} berr={berr:e}");
            assert!(rel < 1e-12, "3D {ordering:?} {mode:?} lu_rel={rel:e}");
        }

        // Verify multi-threaded parallel factorization and multi-RHS solve parity.
        let pool = ThreadPool::new(4);
        let exec_par = Executor::from_backend(&pool);
        let mut pbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(exec_par));
        let factor_par =
            SparseComplexSymmetricLdlt::factor(mat.as_view(), &sym, options, exec_par, &mut pbuf)
                .expect("3D parallel factor");

        assert!(factor_par.uses_supernodal());

        let mut x_seq = rhs_mat.clone();
        let mut x_par = rhs_mat.clone();
        let mut sbuf_seq =
            MemBuffer::new(sym.solve_scratch_req::<f64>(rhs_mat.ncols(), Executor::Seq));
        let mut sbuf_par = MemBuffer::new(sym.solve_scratch_req::<f64>(rhs_mat.ncols(), exec_par));

        factor
            .solve_in_place(
                x_seq.view_mut(),
                ConjTrans::NoTrans,
                Executor::Seq,
                &mut sbuf_seq,
            )
            .expect("seq multi-RHS");
        factor_par
            .solve_in_place(
                x_par.view_mut(),
                ConjTrans::NoTrans,
                exec_par,
                &mut sbuf_par,
            )
            .expect("par multi-RHS");

        for col in 0..rhs_mat.ncols() {
            let mut s_col = vec![Complex::ZERO; n];
            let mut p_col = vec![Complex::ZERO; n];

            for i in 0..n {
                s_col[i] = x_seq[(i, col)];
                p_col[i] = x_par[(i, col)];
            }

            let diff = max_rel_diff(&p_col, &s_col);
            assert!(diff < 1e-13, "parallel vs seq parity diff={diff:e}");
        }
    }
}

#[test]
fn rf_rlc_complex32_and_index_types_parity() {
    // 1. Complex<f32> supernodal accuracy across NoTrans / Trans / ConjTrans.
    let mat32 = build_rf_rlc_2d::<f32, usize>(20, 20, 1.2e9, false);
    let n = mat32.nrows();
    let options = ComplexSymmetricOptions::default();
    let sym32 = SymbolicComplexSymmetric::analyze(
        &mat32.as_view().to_pattern(),
        options,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("f32 symbolic");

    assert!(sym32.uses_supernodal());

    let mut fbuf32 = MemBuffer::new(sym32.factor_scratch_req::<f32>(Executor::Seq));
    let factor32 = SparseComplexSymmetricLdlt::factor(
        mat32.as_view(),
        &sym32,
        options,
        Executor::Seq,
        &mut fbuf32,
    )
    .expect("f32 factor");

    assert!(factor32.uses_supernodal());

    let rhs32 = make_rhs_vec::<f32>(n, 3);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x = factor32
            .solve_vec_trans(rhs32.view(), mode)
            .expect("f32 solve");
        let berr = normwise_backward_error(mat32.as_view(), mode, x.as_slice(), rhs32.as_slice());

        assert!(
            berr < 1e-5,
            "Complex32 {mode:?} backward error {berr:e} >= 1e-5"
        );
    }

    // 2. u32 SparseIndex with Complex<f64> and i64 SparseIndex with Complex<f32>.
    let mat_u32 = build_rf_rlc_2d::<f64, u32>(16, 16, 1.8e9, false);
    let mat_usize = build_rf_rlc_2d::<f64, usize>(16, 16, 1.8e9, false);
    let f_u32 = SparseComplexSymmetricLdlt::new(mat_u32.as_view()).expect("u32 factor");
    let f_usize = SparseComplexSymmetricLdlt::new(mat_usize.as_view()).expect("usize factor");

    assert_eq!(f_u32.nnz_l(), f_usize.nnz_l());
    assert!(f_u32.uses_supernodal());

    let rhs64 = make_rhs_vec::<f64>(256, 5);
    let x_u32 = f_u32.solve_vec(rhs64.view()).expect("u32 solve");
    let x_usize = f_usize.solve_vec(rhs64.view()).expect("usize solve");

    assert!(max_rel_diff(x_u32.as_slice(), x_usize.as_slice()) < 1e-14);
    assert!(
        normwise_backward_error(
            mat_u32.as_view(),
            ConjTrans::NoTrans,
            x_u32.as_slice(),
            rhs64.as_slice(),
        ) < 1e-13
    );

    let mat_i64 = build_rf_rlc_2d::<f32, i64>(16, 16, 1.8e9, false);
    let f_i64 = SparseComplexSymmetricLdlt::new(mat_i64.as_view()).expect("i64 f32 factor");

    assert!(f_i64.uses_supernodal());

    let rhs_i64 = make_rhs_vec::<f32>(256, 11);
    let x_i64 = f_i64
        .solve_vec_trans(rhs_i64.view(), ConjTrans::ConjTrans)
        .expect("i64 f32 solve");

    assert!(
        normwise_backward_error(
            mat_i64.as_view(),
            ConjTrans::ConjTrans,
            x_i64.as_slice(),
            rhs_i64.as_slice(),
        ) < 1e-5
    );
}

#[test]
fn lower_triangle_only_orderings_simplicial_and_hermitian_rejection() {
    let mat_full = build_rf_rlc_2d::<f64, usize>(16, 16, 1.0e9, false);
    let mat_lower = build_rf_rlc_2d::<f64, usize>(16, 16, 1.0e9, true);
    let n = mat_full.nrows();
    let rhs = make_rhs_vec::<f64>(n, 17);

    // 1. Lower-triangle-only CSC matches full symmetric CSC identically.
    let f_full = SparseComplexSymmetricLdlt::new(mat_full.as_view()).expect("full factor");
    let f_lower = SparseComplexSymmetricLdlt::new(mat_lower.as_view()).expect("lower-only factor");

    assert_eq!(f_full.nnz_l(), f_lower.nnz_l());
    assert_eq!(f_full.uses_supernodal(), f_lower.uses_supernodal());

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let xf = f_full
            .solve_vec_trans(rhs.view(), mode)
            .expect("full solve");
        let xl = f_lower
            .solve_vec_trans(rhs.view(), mode)
            .expect("lower solve");

        assert!(max_rel_diff(xf.as_slice(), xl.as_slice()) < 1e-14);
        assert!(
            normwise_backward_error(mat_full.as_view(), mode, xl.as_slice(), rhs.as_slice())
                < 1e-13
        );
    }

    // 2. All 4 supported orderings + explicit simplicial (`use_supernodal: false`) solve cleanly.
    for (ordering, use_supernodal) in [
        (Ordering::Natural, true),
        (Ordering::Amd, false),
        (Ordering::Rcm, true),
        (Ordering::NestedDissection, true),
    ] {
        let opts = ComplexSymmetricOptions::default()
            .with_ordering(ordering)
            .with_use_supernodal(use_supernodal);
        let sym = SymbolicComplexSymmetric::analyze(
            &mat_full.as_view().to_pattern(),
            opts,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .expect("ordering symbolic");
        let mut buf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let factor = SparseComplexSymmetricLdlt::factor(
            mat_full.as_view(),
            &sym,
            opts,
            Executor::Seq,
            &mut buf,
        )
        .expect("ordering factor");

        if !use_supernodal {
            assert!(!factor.uses_supernodal());
        }

        for mode in [ConjTrans::NoTrans, ConjTrans::ConjTrans] {
            let x = factor.solve_vec_trans(rhs.view(), mode).expect("solve");
            let berr =
                normwise_backward_error(mat_full.as_view(), mode, x.as_slice(), rhs.as_slice());
            assert!(
                berr < 1e-13,
                "ordering={ordering:?} supernodal={use_supernodal} mode={mode:?} berr={berr:e}"
            );
        }
    }

    // 3. A Hermitian (non-complex-symmetric) matrix with imaginary off-diagonals must be rejected!
    let mut coo = Coo::<Complex<f64>>::new(3, 3);
    coo.push(0, 0, Complex::new(4.0, 0.0));
    coo.push(1, 1, Complex::new(5.0, 0.0));
    coo.push(2, 2, Complex::new(6.0, 0.0));
    coo.push(0, 1, Complex::new(1.0, 2.0));
    coo.push(1, 0, Complex::new(1.0, -2.0)); // Hermitian mirror, NOT complex-symmetric!
    let herm = coo.compile_csc().expect("herm csc").0;

    assert_eq!(
        SparseComplexSymmetricLdlt::new(herm.as_view()).unwrap_err(),
        SolveError::NotHermitian
    );
}

#[test]
fn ac_frequency_sweep_refactor_workspace_and_preconditioner() {
    let freqs = [1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10];
    let mat0 = build_rf_rlc_2d::<f64, usize>(20, 20, freqs[0], false);
    let n = mat0.nrows();
    let options = ComplexSymmetricOptions::default();

    let sym = SymbolicComplexSymmetric::analyze(
        &mat0.as_view().to_pattern(),
        options,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("sweep symbolic");

    let mut fixed_fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let mut factor = SparseComplexSymmetricLdlt::factor(
        mat0.as_view(),
        &sym,
        options,
        Executor::Seq,
        MemStack::new(&mut fixed_fbuf),
    )
    .expect("initial factor");

    let mut ws = SparseComplexSymmetricLdltWorkspace::<f64>::new(&sym, options);
    let mut sws = SolveWorkspace::prepared(
        Executor::Seq,
        ws.factor_scratch_req(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(2, Executor::Seq)),
    )
    .expect("prepared solve workspace");

    let rhs_vec = make_rhs_vec::<f64>(n, 23);
    let rhs_mat = make_rhs_mat::<f64>(n, 2, 29);

    for (step, &freq) in freqs.iter().enumerate() {
        let mat_f = build_rf_rlc_2d::<f64, usize>(20, 20, freq, false);

        // Reuse factor buffers in place with strict fixed MemStack!
        factor
            .refactor(
                mat_f.as_view(),
                &sym,
                options,
                Executor::Seq,
                MemStack::new(&mut fixed_fbuf),
            )
            .expect("sweep refactor");

        // Fresh reference factor for parity comparison.
        let mut fresh_buf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let fresh = SparseComplexSymmetricLdlt::factor(
            mat_f.as_view(),
            &sym,
            options,
            Executor::Seq,
            &mut fresh_buf,
        )
        .expect("fresh factor");

        // Also update via workspace + DirectWorkspace.
        let ws_factor = ws
            .factor(mat_f.as_view(), sws.context())
            .expect("workspace factor");

        assert!(factor.uses_supernodal());
        assert!(ws_factor.uses_supernodal());

        for mode in [ConjTrans::NoTrans, ConjTrans::ConjTrans] {
            let x_refact = factor
                .solve_vec_trans(rhs_vec.view(), mode)
                .expect("refactor solve");
            let x_fresh = fresh
                .solve_vec_trans(rhs_vec.view(), mode)
                .expect("fresh solve");
            let x_ws = ws_factor
                .solve_vec_trans(rhs_vec.view(), mode)
                .expect("ws solve");

            let diff_fresh = max_rel_diff(x_refact.as_slice(), x_fresh.as_slice());
            let diff_ws = max_rel_diff(x_ws.as_slice(), x_fresh.as_slice());
            let berr = normwise_backward_error(
                mat_f.as_view(),
                mode,
                x_refact.as_slice(),
                rhs_vec.as_slice(),
            );

            assert!(
                diff_fresh < 1e-13,
                "freq step {step} ({freq:e} Hz) {mode:?} refactor vs fresh diff={diff_fresh:e}"
            );
            assert!(
                diff_ws < 1e-13,
                "freq step {step} ({freq:e} Hz) {mode:?} ws vs fresh diff={diff_ws:e}"
            );
            assert!(
                berr < 1e-13,
                "freq step {step} ({freq:e} Hz) {mode:?} berr={berr:e}"
            );
        }

        // Exercise Preconditioner<Complex<f64>> (single & block) + Factorization<Complex<f64>>.
        let mut z_prec = vec![Complex::ZERO; n];
        let mut pbuf = MemBuffer::new(factor.apply_scratch_req(Executor::Seq));
        factor
            .apply(
                rhs_vec.view(),
                VectorViewMut::from_slice(&mut z_prec),
                Executor::Seq,
                MemStack::new(&mut pbuf),
            )
            .expect("preconditioner apply");

        let berr_p = normwise_backward_error(
            mat_f.as_view(),
            ConjTrans::NoTrans,
            &z_prec,
            rhs_vec.as_slice(),
        );
        assert!(berr_p < 1e-13, "Preconditioner::apply berr={berr_p:e}");

        let mut z_block = Mat::zeros(n, 2);
        let mut pbuf_blk =
            MemBuffer::new(factor.apply_block_scratch_req(ConjTrans::ConjTrans, 2, Executor::Seq));
        factor
            .apply_block(
                ConjTrans::ConjTrans,
                rhs_mat.view(),
                z_block.view_mut(),
                Executor::Seq,
                MemStack::new(&mut pbuf_blk),
            )
            .expect("preconditioner apply_block");

        let x_mat_ref = factor
            .solve_trans(rhs_mat.view(), ConjTrans::ConjTrans)
            .expect("ref block solve");

        let mut fac_out = vec![Complex::ZERO; n];
        let mut fac_buf =
            MemBuffer::new(Factorization::solve_scratch_req(&factor, 1, Executor::Seq));
        Factorization::solve_slice_into(
            &factor,
            rhs_vec.as_slice(),
            &mut fac_out,
            Executor::Seq,
            (&mut fac_buf).into(),
        )
        .expect("Factorization::solve_slice_into");
        assert!(max_rel_diff(&fac_out, &z_prec) < 1e-14);

        for col in 0..2 {
            for i in 0..n {
                assert!((z_block[(i, col)] - x_mat_ref[(i, col)]).abs() < 1e-13);
            }
        }
    }

    // Verify DirectWorkspace::into_solver single-object convenience.
    let mut solver = ws.into_solver(Executor::Seq);
    solver.factor(mat0.as_view()).expect("LinearSolver factor");
    let mut out = vec![Complex::ZERO; n];
    solver
        .solve_into(rhs_vec.as_slice(), &mut out)
        .expect("LinearSolver solve_into");
    assert!(
        normwise_backward_error(mat0.as_view(), ConjTrans::NoTrans, &out, rhs_vec.as_slice(),)
            < 1e-13
    );
}

/// Build an `n = 128` zero-diagonal complex-symmetric saddle/lossless-LC network:
/// 64 nodal variables (lossless resonant LC with `G = 0` on half the nodes, and zero diagonal on
/// the remaining ideal nodes) coupled via 64 zero-diagonal ideal branch variables (`C = 0`).
fn build_zero_diag_lc_saddle<R: KernelReal>() -> CompressedMat<Complex<R>> {
    let n_v = 64usize;
    let n_i = 64usize;
    let n = n_v + n_i;
    let mut coo = Coo::<Complex<R>>::new(n, n);

    // Primal LC ring with purely imaginary reactive couplings and some zero diagonals (exact LC
    // resonance where ωC - 1/(ωL) = 0).
    for i in 0..n_v {
        if i % 4 != 0 {
            let re = if i % 3 == 0 { 0.0 } else { 0.02 };
            let im = if i % 2 == 0 { 1.2 } else { -0.9 };
            coo.push(i, i, Complex::new(R::from_f64(re), R::from_f64(im)));
        }

        let j = (i + 1) % n_v;
        let y_edge = Complex::new(R::from_f64(0.0), R::from_f64(-0.65));
        coo.push(i, j, y_edge);
        coo.push(j, i, y_edge);
    }

    // Ideal branch constraint equations (strictly zero diagonal on rows `n_v..n`) with complex
    // reciprocal impedance couplings `B = Bᵀ`.
    for b in 0..n_i {
        let row_b = n_v + b;
        let v0 = b;
        let v1 = (b + 7) % n_v;

        let c0 = Complex::new(R::from_f64(1.0), R::from_f64(0.35 * ((b % 3) as f64 + 1.0)));
        let c1 = Complex::new(R::from_f64(-0.75), R::from_f64(0.45));

        coo.push(row_b, v0, c0);
        coo.push(v0, row_b, c0);

        coo.push(row_b, v1, c1);
        coo.push(v1, row_b, c1);
    }

    coo.compile_csc().expect("zero-diag LC saddle CSC").0
}

#[test]
fn zero_diagonal_lossless_resonant_lc_network_2x2_pivots() {
    let mat = build_zero_diag_lc_saddle::<f64>();
    let n = mat.nrows();
    assert_eq!(n, 128);

    let factor = SparseComplexSymmetricLdlt::new(mat.as_view()).expect("zero-diag BK factor");
    let sym_lu = SymbolicLu::new(&mat.as_view().to_pattern()).expect("zero-diag SymbolicLu");
    let lu_num_opts = NumericLuOptions {
        pivot_tolerance: 1.0,
        ..NumericLuOptions::default()
    };
    let mut lu_buf = MemBuffer::new(sym_lu.factor_scratch_req::<Complex<f64>>(Executor::Seq));
    let lu = SparseLu::factor(
        mat.as_view(),
        &sym_lu,
        lu_num_opts,
        Executor::Seq,
        &mut lu_buf,
    )
    .expect("zero-diag SparseLu");

    assert!(
        factor.num_2x2_pivots() > 0,
        "zero-diagonal LC saddle network must trigger 2×2 complex-symmetric pivots"
    );
    assert!(factor.has_2x2_pivots());
    assert!(!factor.uses_supernodal());

    let rhs_vec = make_rhs_vec::<f64>(n, 41);
    let rhs_mat = make_rhs_mat::<f64>(n, 3, 43);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x = factor
            .solve_vec_trans(rhs_vec.view(), mode)
            .expect("BK solve_vec");
        let x_lu = lu
            .solve_vec_trans(mode, rhs_vec.view())
            .expect("LU solve_vec");

        let berr = normwise_backward_error(mat.as_view(), mode, x.as_slice(), rhs_vec.as_slice());
        let berr_lu =
            normwise_backward_error(mat.as_view(), mode, x_lu.as_slice(), rhs_vec.as_slice());
        let rel = max_rel_diff(x.as_slice(), x_lu.as_slice());

        println!(
            "[zero-diag LC {mode:?}] num_2x2={}, berr_csym={berr:e}, berr_lu={berr_lu:e}, rel_diff={rel:e}",
            factor.num_2x2_pivots()
        );
        assert!(berr < 1e-13, "zero-diag LC {mode:?} berr={berr:e}");
        assert!(rel < 1e-12, "zero-diag LC {mode:?} LU diff={rel:e}");

        let xm = factor
            .solve_trans(rhs_mat.view(), mode)
            .expect("BK multi-RHS");

        for col in 0..3 {
            let mut x_col = vec![Complex::ZERO; n];
            let mut b_col = vec![Complex::ZERO; n];

            for i in 0..n {
                x_col[i] = xm[(i, col)];
                b_col[i] = rhs_mat[(i, col)];
            }

            let m_berr = normwise_backward_error(mat.as_view(), mode, &x_col, &b_col);
            assert!(
                m_berr < 1e-13,
                "zero-diag LC multi-RHS col {col} {mode:?} berr={m_berr:e}"
            );
        }
    }

    // Complex<f32> parity on the same zero-diagonal LC network.
    let mat32 = build_zero_diag_lc_saddle::<f32>();
    let factor32 = SparseComplexSymmetricLdlt::new(mat32.as_view()).expect("f32 zero-diag BK");
    assert!(factor32.num_2x2_pivots() > 0);
    let rhs32 = make_rhs_vec::<f32>(n, 47);
    let x32 = factor32.solve_vec(rhs32.view()).expect("f32 BK solve");
    let berr32 = normwise_backward_error(
        mat32.as_view(),
        ConjTrans::NoTrans,
        x32.as_slice(),
        rhs32.as_slice(),
    );
    assert!(berr32 < 1e-5, "f32 zero-diag LC berr={berr32:e}");
}

#[test]
fn complex_symmetric_breakdown_trap_guard() {
    // Subtest A: Embed multiple `[[1, i], [i, -1]]` breakdown traps (d_1 * d_2 - e² = -1 - (-1) = 0!)
    // inside a nonsingular n = 64 sparse complex-symmetric reciprocal matrix.
    let n = 64usize;
    let mut coo = Coo::<Complex<f64>>::new(n, n);

    for blk in 0..8 {
        let b = blk * 4;
        // Exact complex-symmetric cancellation 2×2 block at (b, b + 1):
        // d_1 = 1, d_2 = -1, e = i => d_1 d_2 - e² = 0!
        coo.push(b, b, Complex::new(1.0, 0.0));
        coo.push(b + 1, b + 1, Complex::new(-1.0, 0.0));
        coo.push(b, b + 1, Complex::new(0.0, 1.0));
        coo.push(b + 1, b, Complex::new(0.0, 1.0));

        // Nonsingular reciprocal couplings to nodes (b + 2, b + 3) so the full matrix is
        // well-conditioned and nonsingular.
        let c02 = Complex::new(2.0, 0.5);
        let c12 = Complex::new(3.0, -0.75);
        let c13 = Complex::new(0.5, 1.25);
        let c23 = Complex::new(-0.4, 0.8);

        coo.push(b, b + 2, c02);
        coo.push(b + 2, b, c02);

        coo.push(b + 1, b + 2, c12);
        coo.push(b + 2, b + 1, c12);

        coo.push(b + 1, b + 3, c13);
        coo.push(b + 3, b + 1, c13);

        coo.push(b + 2, b + 2, Complex::new(4.0, 1.5));
        coo.push(b + 3, b + 3, Complex::new(3.5, -2.0));
        coo.push(b + 2, b + 3, c23);
        coo.push(b + 3, b + 2, c23);
    }

    // Remaining nodes 32..64: reciprocal RLC chain coupled back to the trap blocks.
    for i in 32..n {
        coo.push(
            i,
            i,
            Complex::new(2.5, 1.1 * if i % 2 == 0 { 1.0 } else { -1.0 }),
        );

        if i + 1 < n {
            let e = Complex::new(-0.3, 0.7);
            coo.push(i, i + 1, e);
            coo.push(i + 1, i, e);
        }

        let target = (i - 32) % 32;
        let link = Complex::new(0.25, -0.4);
        coo.push(i, target, link);
        coo.push(target, i, link);
    }

    let mat = coo.compile_csc().expect("breakdown trap CSC").0;
    let lu = SparseLu::new(mat.as_view()).expect("breakdown trap SparseLu");
    let rhs = make_rhs_vec::<f64>(n, 53);

    for (ordering, use_supernodal) in [
        (Ordering::Natural, true),
        (Ordering::Natural, false),
        (Ordering::Amd, true),
        (Ordering::Amd, false),
    ] {
        let opts = ComplexSymmetricOptions::default()
            .with_ordering(ordering)
            .with_use_supernodal(use_supernodal);
        let sym = SymbolicComplexSymmetric::analyze(
            &mat.as_view().to_pattern(),
            opts,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .expect("trap symbolic");
        let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
        let factor =
            SparseComplexSymmetricLdlt::factor(mat.as_view(), &sym, opts, Executor::Seq, &mut fbuf)
                .expect("breakdown trap must factor cleanly without singular 2×2 pivot");

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let x = factor
                .solve_vec_trans(rhs.view(), mode)
                .expect("trap solve");
            let x_lu = lu.solve_vec_trans(mode, rhs.view()).expect("lu solve");
            let berr = normwise_backward_error(mat.as_view(), mode, x.as_slice(), rhs.as_slice());
            let rel = max_rel_diff(x.as_slice(), x_lu.as_slice());

            assert!(
                berr < 1e-13,
                "trap A ({ordering:?}, sn={use_supernodal}, {mode:?}) berr={berr:e}"
            );
            assert!(
                rel < 1e-12,
                "trap A ({ordering:?}, sn={use_supernodal}, {mode:?}) rel={rel:e}"
            );
        }
    }

    // Subtest B: Direct 2×2 candidate cancellation trap (`d_0 = 1e-3, d_1 = -1e3, e = i`, so
    // `d_0 * d_1 - e² = -1 - (-1) = 0`) paired with strong off-diagonal couplings so BK evaluates
    // the cancelling 2×2 pair and the determinant guard must divert to a nonsingular alternative.
    let mut coo_b = Coo::<Complex<f64>>::new(4, 4);
    coo_b.push(0, 0, Complex::new(1.0e-3, 0.0));
    coo_b.push(1, 1, Complex::new(-1.0e3, 0.0));
    coo_b.push(0, 1, Complex::new(0.0, 1.0));
    coo_b.push(1, 0, Complex::new(0.0, 1.0));

    coo_b.push(0, 2, Complex::new(0.9, 0.2));
    coo_b.push(2, 0, Complex::new(0.9, 0.2));

    coo_b.push(1, 3, Complex::new(1.0e6, 0.0));
    coo_b.push(3, 1, Complex::new(1.0e6, 0.0));

    coo_b.push(2, 2, Complex::new(0.0, 0.0));
    coo_b.push(3, 3, Complex::new(0.0, 0.0));

    coo_b.push(2, 3, Complex::new(1.5, -0.5));
    coo_b.push(3, 2, Complex::new(1.5, -0.5));

    let mat_b = coo_b.compile_csc().expect("trap B CSC").0;
    let opts_b = ComplexSymmetricOptions::default()
        .with_ordering(Ordering::Natural)
        .with_pivot_threshold(0.5);
    let sym_b = SymbolicComplexSymmetric::analyze(
        &mat_b.as_view().to_pattern(),
        opts_b,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("trap B sym");
    let mut fbuf_b = MemBuffer::new(sym_b.factor_scratch_req::<f64>(Executor::Seq));
    let factor_b = SparseComplexSymmetricLdlt::factor(
        mat_b.as_view(),
        &sym_b,
        opts_b,
        Executor::Seq,
        &mut fbuf_b,
    )
    .expect("trap B factor");

    let rhs_b = make_rhs_vec::<f64>(4, 61);
    let x_b = factor_b.solve_vec(rhs_b.view()).expect("trap B solve");
    let berr_b = normwise_backward_error(
        mat_b.as_view(),
        ConjTrans::NoTrans,
        x_b.as_slice(),
        rhs_b.as_slice(),
    );
    assert!(berr_b < 1e-13, "trap B berr={berr_b:e}");
}

#[test]
fn singular_complex_symmetric_detection() {
    // 1. Standalone 2×2 complex-symmetric breakdown matrix [[1, i], [i, -1]] (det = 0).
    let mut coo1 = Coo::<Complex<f64>>::new(2, 2);
    coo1.push(0, 0, Complex::new(1.0, 0.0));
    coo1.push(1, 1, Complex::new(-1.0, 0.0));
    coo1.push(0, 1, Complex::new(0.0, 1.0));
    coo1.push(1, 0, Complex::new(0.0, 1.0));
    let m1 = coo1.compile_csc().expect("m1").0;
    assert!(matches!(
        SparseComplexSymmetricLdlt::new(m1.as_view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // 2. Floating complex-symmetric RLC Laplacian (no shunt to ground -> constant vector in nullspace).
    let n2 = 32usize;
    let mut coo2 = Coo::<Complex<f64>>::new(n2, n2);
    let y_edge = Complex::new(0.5, 1.25);

    for i in 0..n2 {
        let left = (i + n2 - 1) % n2;
        let right = (i + 1) % n2;
        coo2.push(i, i, y_edge + y_edge);
        coo2.push(i, left, -y_edge);
        coo2.push(i, right, -y_edge);
    }

    let m2 = coo2.compile_csc().expect("m2").0;
    assert!(matches!(
        SparseComplexSymmetricLdlt::new(m2.as_view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // 3. Matrix with an isolated zero row/column.
    let mut coo3 = Coo::<Complex<f64>>::new(16, 16);

    for i in 0..16 {
        if i != 7 {
            coo3.push(i, i, Complex::new(2.0, 1.0));
        }
    }

    let m3 = coo3.compile_csc().expect("m3").0;
    assert!(matches!(
        SparseComplexSymmetricLdlt::new(m3.as_view()),
        Err(SolveError::Numeric(NumericError::Singular { pivot: 7 }))
    ));

    // 4. Rank-2 complex-symmetric 4×4 matrix (A = u uᵀ + v vᵀ, unconjugated!).
    let u = [
        Complex::new(1.0, 0.5),
        Complex::new(-0.7, 1.2),
        Complex::new(0.3, -0.8),
        Complex::new(1.5, 0.2),
    ];
    let v = [
        Complex::new(0.2, -1.1),
        Complex::new(1.3, 0.4),
        Complex::new(-0.9, 0.6),
        Complex::new(0.5, -0.3),
    ];
    let mut coo4 = Coo::<Complex<f64>>::new(4, 4);

    for i in 0..4 {
        for j in 0..4 {
            let val = u[i] * u[j] + v[i] * v[j];
            coo4.push(i, j, val);
        }
    }

    let m4 = coo4.compile_csc().expect("m4").0;
    assert!(matches!(
        SparseComplexSymmetricLdlt::new(m4.as_view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // 5. Explicit `min_pivot_abs` floor rejects tiny complex pivot.
    let mut coo5 = Coo::<Complex<f64>>::new(3, 3);
    coo5.push(0, 0, Complex::new(2.0, 1.0));
    coo5.push(1, 1, Complex::new(1.0e-8, 1.0e-8));
    coo5.push(2, 2, Complex::new(3.0, -0.5));
    let m5 = coo5.compile_csc().expect("m5").0;
    let opts5 = ComplexSymmetricOptions::default().with_min_pivot_abs(1.0e-4);
    let sym5 = SymbolicComplexSymmetric::analyze(
        &m5.as_view().to_pattern(),
        opts5,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("sym5");
    let mut fbuf5 = MemBuffer::new(sym5.factor_scratch_req::<f64>(Executor::Seq));
    assert!(matches!(
        SparseComplexSymmetricLdlt::factor(m5.as_view(), &sym5, opts5, Executor::Seq, &mut fbuf5,),
        Err(SolveError::Numeric(NumericError::Singular { pivot: 1 }))
    ));
}

#[test]
fn edge_cases_error_paths_and_mode_transitions() {
    // 1. Option validation errors.
    for bad in [
        ComplexSymmetricOptions::default().with_pivot_threshold(-0.01),
        ComplexSymmetricOptions::default().with_pivot_threshold(1.01),
        ComplexSymmetricOptions::default().with_pivot_threshold(f64::NAN),
        ComplexSymmetricOptions::default().with_min_pivot_abs(-1.0),
        ComplexSymmetricOptions::default().with_min_pivot_abs(f64::INFINITY),
    ] {
        assert!(matches!(
            bad.validate(),
            Err(SolveError::InvalidOption { .. })
        ));
    }

    // 2. Empty (0×0) and 1×1 complex-symmetric systems across NoTrans / Trans / ConjTrans.
    let m0 = Coo::<Complex<f64>>::new(0, 0).compile_csc().expect("0x0").0;
    let f0 = SparseComplexSymmetricLdlt::new(m0.as_view()).expect("0x0 factor");
    assert_eq!(f0.dim(), 0);
    assert_eq!(f0.nnz_l(), 0);
    assert!(!f0.uses_supernodal());
    assert!(f0.d().is_empty());

    let mut coo1 = Coo::<Complex<f64>>::new(1, 1);
    coo1.push(0, 0, Complex::new(3.0, 4.0));
    let m1 = coo1.compile_csc().expect("1x1").0;
    let f1 = SparseComplexSymmetricLdlt::new(m1.as_view()).expect("1x1 factor");
    let b1 = Col::from_fn(1, |_| Complex::new(25.0, 0.0));
    let x1_no = f1.solve_vec(b1.view()).expect("1x1 NoTrans");
    let x1_ct = f1
        .solve_vec_trans(b1.view(), ConjTrans::ConjTrans)
        .expect("1x1 ConjTrans");
    assert!((x1_no[0] - Complex::new(3.0, -4.0)).abs() < 1e-14);
    assert!((x1_ct[0] - Complex::new(3.0, 4.0)).abs() < 1e-14);

    // 3. Seamless refactor transition: supernodal -> BK (resonant zero diagonal) -> supernodal,
    //    plus failed-refactor invalidation and recovery.
    let mat_ok = build_rf_rlc_2d::<f64, usize>(8, 8, 1.0e9, false);
    let n = mat_ok.nrows();
    let pat = mat_ok.as_view().to_pattern();
    let opts = ComplexSymmetricOptions::default();
    let sym = SymbolicComplexSymmetric::analyze(&pat, opts, Executor::Seq, MemStack::new(&mut []))
        .expect("8x8 sym");

    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let mut factor =
        SparseComplexSymmetricLdlt::factor(mat_ok.as_view(), &sym, opts, Executor::Seq, &mut fbuf)
            .expect("initial 8x8 factor");
    assert!(factor.uses_supernodal());

    // Zero out diagonal at the very first eliminated vertex (`sym.perm()[0]`) so it receives no
    // prior Schur fill-in and deterministically triggers dynamic BK 2×2 fallback on refactor.
    let first_node = sym.perm()[0];
    let mut vals_zero_diag = mat_ok.as_view().values().to_vec();
    let mut diag_pos_first = None;
    let (rows_first, _) = mat_ok.as_view().lane(first_node);
    let col_start_first = pat.ptrs()[first_node];

    for (off, &r) in rows_first.iter().enumerate() {
        if r == first_node {
            diag_pos_first = Some(col_start_first + off);
            break;
        }
    }

    vals_zero_diag[diag_pos_first.expect("diag first_node")] = Complex::ZERO;
    let view_zero_diag = CompressedView::from_parts(&pat, &vals_zero_diag).expect("zero diag view");

    factor
        .refactor(view_zero_diag, &sym, opts, Executor::Seq, &mut fbuf)
        .expect("BK transition refactor");
    assert!(!factor.uses_supernodal());

    let rhs = make_rhs_vec::<f64>(n, 71);
    let x_bk = factor.solve_vec(rhs.view()).expect("BK solve");
    assert!(
        normwise_backward_error(
            view_zero_diag,
            ConjTrans::NoTrans,
            x_bk.as_slice(),
            rhs.as_slice()
        ) < 1e-13
    );

    // Failed refactor (all-zero singular matrix) invalidates state cleanly.
    let vals_zero = vec![Complex::ZERO; pat.nnz()];
    let view_zero = CompressedView::from_parts(&pat, &vals_zero).expect("all zero view");
    assert!(matches!(
        factor.refactor(view_zero, &sym, opts, Executor::Seq, &mut fbuf),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));
    assert!(!factor.is_valid());
    assert_eq!(factor.nnz_l(), 0);
    assert!(factor.d().is_empty());
    assert_eq!(
        factor.solve_vec(rhs.view()).unwrap_err(),
        SolveError::InvalidFactorization
    );

    // Subsequent valid refactor restores supernodal fast path cleanly.
    factor
        .refactor(mat_ok.as_view(), &sym, opts, Executor::Seq, &mut fbuf)
        .expect("recovery refactor");
    assert!(factor.is_valid());
    assert!(factor.uses_supernodal());
    let x_rec = factor.solve_vec(rhs.view()).expect("recovered solve");
    assert!(
        normwise_backward_error(
            mat_ok.as_view(),
            ConjTrans::NoTrans,
            x_rec.as_slice(),
            rhs.as_slice(),
        ) < 1e-13
    );
}
