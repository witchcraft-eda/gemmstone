//! Exercise public entry points with each feature independently and in combination.
#[cfg(any(feature = "dense", feature = "sparse"))]
use gemmstone::{ConjTrans, MemBuffer, VectorViewMut};
#[cfg(feature = "kernels")]
use gemmstone::{Executor, MemStack};

#[cfg(feature = "fixed")]
#[test]
fn fixed_system_uses_only_arrays() -> Result<(), gemmstone::SolveError> {
    let lu = gemmstone::fixed::Lu::new([[0.0_f64, 2.0], [4.0, 0.0]])?;
    let mut x = [0.0; 2];

    lu.solve(&[6.0, 8.0], &mut x)?;
    assert_eq!(x, [2.0, 3.0]);
    assert_eq!(lu.solve_array(&[6.0, 8.0])?, [2.0, 3.0]);
    assert_eq!(lu.determinant(), -8.0);

    let clu = gemmstone::fixed::Lu::new([
        [
            gemmstone::Complex64::new(0.0, 2.0),
            gemmstone::Complex64::new(0.0, 0.0),
        ],
        [
            gemmstone::Complex64::new(0.0, 0.0),
            gemmstone::Complex64::new(4.0, 0.0),
        ],
    ])?;
    let cx = clu.solve_array(&[
        gemmstone::Complex64::new(0.0, 6.0),
        gemmstone::Complex64::new(8.0, 0.0),
    ])?;
    assert!((cx[0] - gemmstone::Complex64::new(3.0, 0.0)).norm() < 1e-13);
    assert!((cx[1] - gemmstone::Complex64::new(2.0, 0.0)).norm() < 1e-13);

    Ok(())
}

#[cfg(feature = "matrix")]
#[test]
fn matrix_prelude_supports_owned_products() -> Result<(), gemmstone::ShapeError> {
    use gemmstone::prelude::*;

    let a: gemmstone::matrix::Mat<_> = mat![[2.0_f64, 1.0], [1.0, 3.0]];
    let b = col![1.0, 2.0];

    assert_eq!(a.try_mul_vec(b.view())?, col![4.0, 7.0]);
    assert_eq!(&a * a.adjoint(), mat![[5.0, 5.0], [5.0, 10.0]]);

    Ok(())
}

#[cfg(all(feature = "matrix", feature = "serde"))]
#[test]
fn matrix_serde_round_trips_logical_entries() -> Result<(), serde_json::Error> {
    use gemmstone::{Mat, mat};

    let a = mat![[1., 2., 3.], [4., 5., 6.]];
    let encoded = serde_json::to_value(&a)?;

    assert_eq!(encoded["data"], serde_json::json!([1., 2., 3., 4., 5., 6.]));
    let decoded: Mat<f64> = serde_json::from_value(encoded)?;
    assert_eq!(decoded, a);
    assert!(decoded.as_col_major_slice().is_some());

    Ok(())
}

#[cfg(feature = "sparse")]
#[test]
fn sparse_pointer_errors_keep_the_original_offset() {
    use gemmstone::{CompressedPattern, Major, SolveError, StructureError};
    use std::error::Error;

    let error = CompressedPattern::<u32>::new(Major::Row, 1, 1, vec![1, 1], vec![0]).unwrap_err();
    assert_eq!(error, StructureError::FirstPointerNotZero { actual: 1 });
    assert_eq!(
        error.to_string(),
        "first sparse pointer must be zero, got 1"
    );

    let solve = SolveError::from(error);
    let source = solve.source().unwrap().downcast_ref::<StructureError>();
    assert_eq!(
        source,
        Some(&StructureError::FirstPointerNotZero { actual: 1 })
    );

    let error =
        CompressedPattern::<u32>::new(Major::Col, 1, 2, vec![0, 1, 0], vec![0]).unwrap_err();
    assert!(matches!(
        error,
        StructureError::NonMonotonicPointers {
            lane: 1,
            prev: 1,
            next: 0
        }
    ));
}

#[cfg(feature = "iterative")]
#[test]
fn iterative_solvers_work_with_just_a_borrowed_view() {
    use gemmstone::iterative::{BiCgStab, Cg, Fgmres, Gmres, IterativeOptions, Minres};
    use gemmstone::{IdentityPreconditioner, MatrixView, VectorView};

    let a = MatrixView::from_col_major(&[4.0_f64, 1.0, 1.0, 3.0], 2, 2).unwrap();
    let b = VectorView::from_slice(&[5.0, 4.0]);
    let identity = IdentityPreconditioner::new(2);
    let options = IterativeOptions::default();
    for result in [
        Cg::solve(&a, &identity, b, options),
        Minres::solve(&a, &identity, b, options),
        BiCgStab::solve(&a, &identity, b, options),
        Gmres::solve(&a, &identity, b, options),
        Fgmres::solve(&a, &identity, b, options),
    ] {
        let x = result.unwrap();
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12);
    }
}

#[cfg(feature = "dense")]
#[test]
fn facade_dense_lu_solve() {
    use gemmstone::dense::{Lu, Mat};
    let a = Mat::from_row_major_vec(2, 2, vec![4.0_f64, 1.0, 2.0, 3.0]).unwrap();
    let mut buf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(2, Executor::Seq).or(Lu::<f64>::solve_scratch_req_for(
            2,
            1,
            Executor::Seq,
        )),
    );
    let lu = Lu::factor_with_scratch(
        a.view(),
        gemmstone::dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x = [5.0_f64, 5.0];
    lu.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-14);
    assert!((x[1] - 1.0).abs() < 1e-14);
}

#[cfg(feature = "sparse")]
#[test]
fn facade_sparse_lu_solve() {
    use gemmstone::sparse::{Coo, LuOptions, SparseLu, SymbolicLu};
    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 4.0);
    coo.push(0, 1, 1.0);
    coo.push(1, 0, 2.0);
    coo.push(1, 1, 3.0);
    let (mat, _) = coo.compile_csc().unwrap();
    let opts = LuOptions::default();
    let sym = SymbolicLu::with_options(mat.pattern(), opts.symbolic).unwrap();
    let mut buf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(1, Executor::Seq)),
    );
    let num = SparseLu::factor(
        mat.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    let mut x = [5.0_f64, 5.0];
    num.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-14);
    assert!((x[1] - 1.0).abs() < 1e-14);
}

#[cfg(all(feature = "dense", feature = "sparse"))]
#[test]
fn batched_multi_rhs_sparse_and_dense_solves_match_single_vector_bit_identically() {
    use cauldrun_scheduler::Sme2Governor;
    use gemmstone::dense::{ConjTrans, Lu, Mat};
    use gemmstone::sparse::{Coo, LuOptions, Ordering, SparseLu, SymbolicLu};
    use gemmstone::{Complex, MatrixViewMut};

    // Build a 2-block + singleton sparse matrix (n = 34) with off-diagonal BTF coupling.
    let n = 34usize;
    let nrhs = 20usize; // > 16 to cover full 16-col block + 4-col tail
    let mut coo_r = Coo::<f64, u32>::new(n, n);
    let mut coo_c = Coo::<Complex<f64>, u32>::new(n, n);
    for blk in 0..2usize {
        let base = blk * 16;
        for i in 0..16 {
            let r = base + i;
            let diag = 4.5 + (i % 5) as f64 * 0.25;
            coo_r.push(r, r, diag);
            coo_c.push(r, r, Complex::from_cartesian(diag, 0.3 + i as f64 * 0.05));
            if i + 1 < 16 {
                coo_r.push(r, r + 1, -0.7);
                coo_r.push(r + 1, r, -0.5);
                coo_c.push(r, r + 1, Complex::from_cartesian(-0.7, 0.15));
                coo_c.push(r + 1, r, Complex::from_cartesian(-0.5, -0.2));
            }
        }
    }
    coo_r.push(3, 18, -0.25);
    coo_r.push(32, 32, 3.0);
    coo_r.push(33, 33, 2.5);
    coo_r.push(5, 32, -0.15);
    coo_r.push(20, 33, -0.2);

    coo_c.push(3, 18, Complex::from_cartesian(-0.25, 0.1));
    coo_c.push(32, 32, Complex::from_cartesian(3.0, -0.4));
    coo_c.push(33, 33, Complex::from_cartesian(2.5, 0.6));
    coo_c.push(5, 32, Complex::from_cartesian(-0.15, -0.05));
    coo_c.push(20, 33, Complex::from_cartesian(-0.2, 0.08));

    let (mat_r, _) = coo_r.compile_csc().unwrap();
    let (mat_c, _) = coo_c.compile_csc().unwrap();
    let opts = LuOptions::new(Ordering::Amd, true);
    let sym = SymbolicLu::with_options(mat_r.pattern(), opts.symbolic).unwrap();

    // Real f64 batched vs single-vector bit-identical parity across NoTrans and Trans
    let mut rbuf = MemBuffer::new(
        sym.factor_scratch_req::<f64>(Executor::Seq)
            .or(sym.solve_scratch_req::<f64>(nrhs, Executor::Seq)),
    );
    let lu_r = SparseLu::factor(
        mat_r.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut rbuf),
    )
    .unwrap();
    let before = Sme2Governor::global().stats().sme2_batched;
    for trans in [ConjTrans::NoTrans, ConjTrans::Trans] {
        let mut rhs_batch = vec![0.0_f64; n * nrhs];
        for i in 0..n {
            for j in 0..nrhs {
                rhs_batch[i * nrhs + j] = ((i * 7 + j * 13) % 31) as f64 * 0.125 - 1.5;
            }
        }
        let orig = rhs_batch.clone();
        lu_r.solve_in_place(
            MatrixViewMut::from_row_major(&mut rhs_batch, n, nrhs).unwrap(),
            trans,
            Executor::Seq,
            MemStack::new(&mut rbuf),
        )
        .unwrap();
        for j in 0..nrhs {
            let mut col: Vec<f64> = (0..n).map(|i| orig[i * nrhs + j]).collect();
            lu_r.solve_vec_in_place(
                VectorViewMut::from_slice(&mut col),
                trans,
                Executor::Seq,
                MemStack::new(&mut rbuf),
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(
                    rhs_batch[i * nrhs + j].to_bits(),
                    col[i].to_bits(),
                    "sparse f64 batched drift at ({i},{j}) {trans:?}"
                );
            }
        }
    }
    assert!(Sme2Governor::global().stats().sme2_batched > before);

    // Complex<f64> batched vs single-vector bit-identical parity across NoTrans and ConjTrans
    let mut cbuf = MemBuffer::new(
        sym.factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym.solve_scratch_req::<Complex<f64>>(nrhs, Executor::Seq)),
    );
    let lu_c = SparseLu::factor(
        mat_c.as_view(),
        &sym,
        opts.numeric,
        Executor::Seq,
        MemStack::new(&mut cbuf),
    )
    .unwrap();
    for trans in [ConjTrans::NoTrans, ConjTrans::ConjTrans] {
        let mut rhs_batch: Vec<Complex<f64>> = (0..n * nrhs)
            .map(|k| {
                Complex::from_cartesian(
                    ((k * 5 + 3) % 29) as f64 * 0.1 - 1.2,
                    ((k * 11 + 7) % 23) as f64 * 0.1 - 1.0,
                )
            })
            .collect();
        let orig = rhs_batch.clone();
        lu_c.solve_in_place(
            MatrixViewMut::from_row_major(&mut rhs_batch, n, nrhs).unwrap(),
            trans,
            Executor::Seq,
            MemStack::new(&mut cbuf),
        )
        .unwrap();
        for j in 0..nrhs {
            let mut col: Vec<Complex<f64>> = (0..n).map(|i| orig[i * nrhs + j]).collect();
            lu_c.solve_vec_in_place(
                VectorViewMut::from_slice(&mut col),
                trans,
                Executor::Seq,
                MemStack::new(&mut cbuf),
            )
            .unwrap();
            for i in 0..n {
                assert_eq!(
                    rhs_batch[i * nrhs + j].re.to_bits(),
                    col[i].re.to_bits(),
                    "sparse Complex re drift at ({i},{j}) {trans:?}"
                );
                assert_eq!(
                    rhs_batch[i * nrhs + j].im.to_bits(),
                    col[i].im.to_bits(),
                    "sparse Complex im drift at ({i},{j}) {trans:?}"
                );
            }
        }
    }

    // Dense Lu::solve_mat_in_place with 40 RHS columns (> 32 panel width)
    let dn = 80usize;
    let dnrhs = 40usize;
    let a = Mat::from_fn(dn, dn, |r, c| {
        if r == c {
            (dn as f64) * 2.0
        } else {
            (((r * 13 + c * 7) % 19) as f64 - 9.0) * 0.02
        }
    });
    let mut dbuf = MemBuffer::new(
        Lu::<f64>::factor_scratch_req(dn, Executor::Seq).or(Lu::<f64>::solve_scratch_req_for(
            dn,
            dnrhs,
            Executor::Seq,
        )),
    );
    let dlu = Lu::factor_with_scratch(
        a.view(),
        gemmstone::dense::LuOptions::default(),
        Executor::Seq,
        MemStack::new(&mut dbuf),
    )
    .unwrap();
    let x_true = Mat::from_fn(dn, dnrhs, |r, c| ((r * 3 + c * 5) % 17) as f64 * 0.1 - 0.8);
    let mut b = Mat::from_fn(dn, dnrhs, |r, c| {
        (0..dn).map(|k| a[(r, k)] * x_true[(k, c)]).sum::<f64>()
    });
    dlu.solve_in_place(
        b.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        MemStack::new(&mut dbuf),
    )
    .unwrap();
    for r in 0..dn {
        for c in 0..dnrhs {
            assert!(
                (b[(r, c)] - x_true[(r, c)]).abs() < 1e-11,
                "dense 40-RHS solve error at ({r},{c})"
            );
        }
    }
}

#[cfg(all(feature = "dense", feature = "sparse"))]
#[test]
fn facade_reexports_dense_and_sparse_numerics_cleanly() {
    use gemmstone::dense::{GeneralizedSchur, Givens, Qz, matrix_norm_1};
    use gemmstone::iterative::{Gmres, IterativeOptions};
    use gemmstone::sparse::{
        AmgOptions, AmgPreconditioner, CholeskyOptions, Ic0Options, Ic0Preconditioner,
        Ilu0Preconditioner, IlutOptions, IlutPreconditioner, SymbolicCholesky,
        compressed_hermitian_norm_1, compressed_hermitian_norm_1_scratch_req,
        compressed_hermitian_norm_1_with_scratch, compressed_norm_1,
    };
    use gemmstone::{
        ColPivQr, Complex, Coo, HermitianEigen, Lu, Magnitude, Mat, Side, SparseCholesky,
        SparseLdlt, Svd, SvdJob, VectorView,
    };

    // Verify HermitianEigen, Givens, Amg/Ic0, and compressed_hermitian_norm_1* root exports:
    let (rot, r_giv) = Givens::<f64>::lartg(3.0, 4.0);
    assert!((r_giv - 5.0).abs() < 1e-14 && rot.c > 0.0);
    let _amg_opts = AmgOptions::default();
    let _ic0_opts = Ic0Options::default();
    let _amg_type: Option<AmgPreconditioner> = None;
    let _ic0_type: Option<Ic0Preconditioner<f64>> = None;
    let h_mat = Mat::from_row_major_vec(
        2,
        2,
        vec![
            Complex::new(3.0_f64, 0.0),
            Complex::new(0.0, -1.0),
            Complex::new(0.0, 1.0),
            Complex::new(3.0, 0.0),
        ],
    )
    .unwrap();
    let mut hbuf = MemBuffer::new(HermitianEigen::<Complex<f64>>::compute_scratch_req(
        2,
        Executor::Seq,
    ));
    let heig = HermitianEigen::compute(
        h_mat.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut hbuf),
    )
    .unwrap();
    assert!((heig.eigenvalues()[0] - 2.0).abs() < 1e-13);
    assert!((heig.eigenvalues()[1] - 4.0).abs() < 1e-13);

    // 1. Dense ColPivQr, rcond_1, Svd, and GeneralizedSchur (Qz) via top-level `gemmstone` crate:
    let a = Mat::from_row_major_vec(3, 2, vec![3.0_f64, 1.0, 0.0, 2.0, 4.0, 1.0]).unwrap();
    let mut dbuf = MemBuffer::new(
        ColPivQr::<f64>::factor_scratch_req(3, 2, Executor::Seq)
            .or(ColPivQr::<f64>::solve_scratch_req(3, 2, 1, Executor::Seq))
            .or(Svd::<f64>::compute_scratch_req(
                3,
                2,
                SvdJob::Thin,
                Executor::Seq,
            ))
            .or(Lu::<f64>::factor_scratch_req(2, Executor::Seq))
            .or(Lu::<f64>::rcond_scratch_req(2, Executor::Seq))
            .or(GeneralizedSchur::<f64>::compute_scratch_req(
                2,
                Executor::Seq,
            )),
    );
    let cpqr = ColPivQr::factor(a.view(), Executor::Seq, MemStack::new(&mut dbuf)).unwrap();
    assert_eq!(cpqr.numerical_rank(1e-12), 2);
    let rhs = Mat::from_row_major_vec(3, 1, vec![5.0, 4.0, 6.0]).unwrap();
    let mut sol = Mat::<f64>::zeros(2, 1);
    cpqr.solve_least_squares_into(
        rhs.view(),
        sol.view_mut(),
        None,
        Executor::Seq,
        MemStack::new(&mut dbuf),
    )
    .unwrap();
    assert!((sol[(0, 0)] - 1.0).abs() < 1e-12 && (sol[(1, 0)] - 2.0).abs() < 1e-12);

    let svd = Svd::compute(
        a.view(),
        SvdJob::Thin,
        Executor::Seq,
        MemStack::new(&mut dbuf),
    )
    .unwrap();
    let sol_svd = svd.solve_min_norm(rhs.view(), None).unwrap();
    assert!((sol_svd[(0, 0)] - 1.0).abs() < 1e-12 && (sol_svd[(1, 0)] - 2.0).abs() < 1e-12);
    assert!(svd.spectral_norm() > 0.0 && svd.cond_2() >= 1.0);

    let sq = Mat::from_row_major_vec(2, 2, vec![2.0_f64, -1.0, 0.0, 4.0]).unwrap();
    let lu = Lu::factor_with_scratch(
        sq.view(),
        gemmstone::dense::LuOptions::default().equilibrate(false),
        Executor::Seq,
        MemStack::new(&mut dbuf),
    )
    .unwrap();
    let rc = lu
        .estimate_rcond_1(
            matrix_norm_1(sq.view()).unwrap(),
            Executor::Seq,
            MemStack::new(&mut dbuf),
        )
        .unwrap();
    assert!(rc > 0.0 && rc <= 1.0);

    let b_pen = Mat::from_row_major_vec(2, 2, vec![1.0_f64, 0.0, 0.0, 0.0]).unwrap();
    let qz: Qz<f64> = GeneralizedSchur::compute(
        sq.view(),
        b_pen.view(),
        Executor::Seq,
        MemStack::new(&mut dbuf),
    )
    .unwrap();
    assert_eq!(qz.finite_eigenvalues(1e-12).len(), 1);

    // 2. Sparse SparseCholesky, SparseLdlt, compressed_norm_1, Ilu0Preconditioner, IlutPreconditioner:
    let mut coo = Coo::<Complex<f64>, u32>::new(3, 3);
    for i in 0..3 {
        coo.push(i, i, Complex::from_cartesian(4.0, 0.0));
        if i + 1 < 3 {
            coo.push(i, i + 1, Complex::from_cartesian(-1.0, 0.2));
            coo.push(i + 1, i, Complex::from_cartesian(-1.0, -0.2));
        }
    }
    let (smat, _) = coo.compile_csc().unwrap();
    let snorm = compressed_norm_1(smat.as_view()).unwrap();
    let hnorm = compressed_hermitian_norm_1(smat.as_view()).unwrap();
    let mut hnorm_buf = MemBuffer::new(compressed_hermitian_norm_1_scratch_req::<Complex<f64>>(3));
    let hnorm2 =
        compressed_hermitian_norm_1_with_scratch(smat.as_view(), MemStack::new(&mut hnorm_buf))
            .unwrap();
    assert!(snorm > 0.0 && (hnorm - hnorm2).abs() < 1e-14);

    let sym = SymbolicCholesky::analyze(
        smat.pattern(),
        CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let mut sbuf = MemBuffer::new(
        sym.factor_scratch_req::<Complex<f64>>(Executor::Seq)
            .or(sym.solve_scratch_req::<Complex<f64>>(1, Executor::Seq)),
    );
    let schol = SparseCholesky::factor(
        smat.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    let sldlt = SparseLdlt::factor(
        smat.as_view(),
        &sym,
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();

    let b_c = [
        Complex::from_cartesian(1.0, 0.5),
        Complex::from_cartesian(2.0, -1.0),
        Complex::from_cartesian(0.5, 0.25),
    ];
    let mut x1 = b_c;
    let mut x2 = b_c;
    schol
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x1),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();
    sldlt
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x2),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        )
        .unwrap();

    let ilu0 = Ilu0Preconditioner::factor(smat.as_view()).unwrap();
    let ilut = IlutPreconditioner::factor(smat.as_view(), IlutOptions::default()).unwrap();
    let mut gbuf = MemBuffer::new(
        Gmres::scratch_req(&smat, &ilu0, 3, Executor::Seq).or(Gmres::scratch_req(
            &smat,
            &ilut,
            3,
            Executor::Seq,
        )),
    );
    let mut x3 = [Complex::ZERO; 3];
    let out = Gmres::solve_in_place(
        &smat,
        &ilut,
        VectorView::from_slice(&b_c),
        VectorViewMut::from_slice(&mut x3),
        IterativeOptions {
            restart: 3,
            rtol: 1e-13,
            ..IterativeOptions::default()
        },
        Executor::Seq,
        MemStack::new(&mut gbuf),
    )
    .unwrap();
    assert!(out.is_converged());
    for i in 0..3 {
        assert!((x1[i] - x2[i]).abs() < 1e-13);
        assert!((x1[i] - x3[i]).abs() < 1e-12);
    }
}

#[test]
fn facade_root_core_enums_and_complex_ergonomics() {
    use gemmstone::{Complex, ConjTrans, Diag, Layout, OpSide, Side};

    let _ = (ConjTrans::NoTrans, Side::Lower, Diag::NonUnit, OpSide::Left);
    let layout = Layout::strided(3, 4, 4, 1).unwrap();
    assert_eq!(layout.row_stride(), 4);
    assert_eq!(layout.col_stride(), 1);

    let mut z = Complex::new(3.0_f64, -4.0);
    assert_eq!(format!("{z}"), "3 - 4i");
    z *= Complex::new(0.0, 1.0);
    assert_eq!(z, Complex::new(4.0, 3.0));
}

#[cfg(feature = "kernels")]
#[test]
fn facade_root_gemm_and_error_reexports() {
    use gemmstone::kernels::{
        Conj, GemmShape, MixedInput, gemm, gemm_conj, gemm_field_scratch_req,
        gemm_field_scratch_req_with_shape, gemm_field_slice, gemm_field_slice_with_shape,
        gemm_mixed, gemm_mixed_scratch_req, gemm_scratch_req,
    };
    use gemmstone::{
        Accum, MatrixView, MatrixViewMut, RefinementReport, RefinementStatus, SolveError,
    };

    #[repr(align(128))]
    struct AlignedScratch([core::mem::MaybeUninit<u8>; 65536]);

    // Both `gemmstone::kernels::gemm(...)` function and `gemmstone::kernels::*` module namespace work simultaneously.
    let _ = gemmstone::kernels::Accum::Replace;
    let _ = gemmstone::kernels::gemm_with_options::<f64>;
    let _ = gemmstone::kernels::gemm_conj_with_options::<f64>;

    let _ = (SolveError::singular(0), RefinementStatus::Converged);
    let _rep = RefinementReport {
        status: RefinementStatus::Converged,
        iterations: 0,
        initial_backward_error: 0.0_f64,
        final_backward_error: 0.0_f64,
    };

    let a = [1.0_f64, 2.0, 3.0, 4.0];
    let b = [5.0_f64, 6.0, 7.0, 8.0];
    let mut c = [0.0_f64; 4];
    let req = gemm_scratch_req::<f64>(2, 2, 2, Executor::Seq)
        .or(gemm_mixed_scratch_req::<f64>(2, 2, 2, Executor::Seq))
        .or(gemm_field_scratch_req::<f64>(2, 2, 2, Executor::Seq));
    let shape = GemmShape::mnk(2, 2, 2);
    assert_eq!(
        gemm_field_scratch_req_with_shape::<f64>(shape, Executor::Seq),
        gemm_field_scratch_req::<f64>(2, 2, 2, Executor::Seq)
    );
    let mut raw_buf = AlignedScratch([core::mem::MaybeUninit::uninit(); 65536]);
    assert!(req.size_bytes() <= raw_buf.0.len());
    let buf: &mut [core::mem::MaybeUninit<u8>] = &mut raw_buf.0;

    let av = MatrixView::from_row_major(&a, 2, 2).unwrap();
    let bv = MatrixView::from_row_major(&b, 2, 2).unwrap();
    gemm(
        av,
        bv,
        MatrixViewMut::from_row_major(&mut c, 2, 2).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(buf),
    )
    .unwrap();
    assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);

    gemm_conj(
        av,
        Conj::No,
        bv,
        Conj::No,
        MatrixViewMut::from_row_major(&mut c, 2, 2).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(buf),
    )
    .unwrap();
    assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);

    let a32 = [1.0_f32, 2.0, 3.0, 4.0];
    let av32 = MatrixView::from_row_major(&a32, 2, 2).unwrap();
    gemm_mixed::<f64>(
        MixedInput::F32(av32),
        MixedInput::F64(bv),
        MatrixViewMut::from_row_major(&mut c, 2, 2).unwrap(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(buf),
    )
    .unwrap();
    assert!((c[0] - 19.0).abs() < 1e-12);

    gemm_field_slice(
        &a,
        &b,
        &mut c,
        2,
        2,
        2,
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(buf),
    )
    .unwrap();
    assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);

    gemm_field_slice_with_shape(
        &a,
        &b,
        &mut c,
        shape,
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(buf),
    )
    .unwrap();
    assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn facade_complex_zero_copy_views() {
    use gemmstone::{Complex, MatrixView, VectorView};
    let vals = [Complex::new(1.0_f64, 2.0), Complex::new(3.0, -4.0)];
    let vv = VectorView::from_slice(&vals);
    assert!(std::ptr::eq(&vv[0], &vals[0]));
    assert_eq!(vv.len(), 2);
    let mv = MatrixView::from_row_major(&vals, 1, 2).unwrap();
    assert!(std::ptr::eq(&mv[(0, 1)], &vals[1]));
    assert_eq!(mv[(0, 1)], Complex::new(3.0, -4.0));
}

#[cfg(feature = "std")]
#[test]
fn facade_interoperates_with_cauldrun_parallel_backend() {
    use cauldrun_scheduler::ThreadPool;
    use gemmstone::execution::ParallelBackend;
    use gemmstone::{Executor, MemBuffer, MemStack, StackReq};

    let pool = ThreadPool::new(2);
    let backend: &dyn ParallelBackend = &pool;
    let exec = Executor::from_backend(backend);

    assert_eq!(exec.lanes(), 2);

    let mut buf = MemBuffer::new(exec.fission_scratch_req(StackReq::new::<u64>(8)));
    let (l, r) = exec.join(MemStack::new(&mut buf), |_, _| 21usize, |_, _| 21usize);

    assert_eq!(l + r, 42);
}

#[cfg(all(feature = "dense", feature = "lowrank"))]
#[test]
fn facade_gm07_matfun_riccati_and_lowrank() -> Result<(), gemmstone::SolveError> {
    use gemmstone::{
        AcaOptions, ClusterTree, HMatrix, HMatrixOptions, Mat, care_residual, dare_residual, expm,
        logm, powm, rsvd, signm, solve_care, solve_dare, sqrtm,
    };

    let a = Mat::from_row_major_vec(2, 2, vec![4.0_f64, 1.0, 0.0, 9.0])?;
    let s = sqrtm(a.view())?;
    let l = logm(a.view())?;
    let e = expm(l.view())?;
    let p = powm(a.view(), 0.5)?;
    let sg = signm(a.view())?;

    for i in 0..2 {
        for j in 0..2 {
            assert!((e[(i, j)] - a[(i, j)]).abs() < 1e-12);
            assert!((p[(i, j)] - s[(i, j)]).abs() < 1e-12);
            let expected_sign = if i == j { 1.0 } else { 0.0 };
            assert!((sg[(i, j)] - expected_sign).abs() < 1e-12);
        }
    }

    let ca = Mat::from_row_major_vec(2, 2, vec![0.0_f64, 1.0, 0.0, 0.0])?;
    let cb = Mat::from_row_major_vec(2, 1, vec![0.0_f64, 1.0])?;
    let cq = Mat::identity(2);
    let cr = Mat::identity(1);
    let x_care = solve_care(ca.view(), cb.view(), cq.view(), cr.view())?;
    assert!(
        care_residual(ca.view(), cb.view(), cq.view(), cr.view(), x_care.view())?.norm_frobenius()
            < 1e-12
    );

    let da = Mat::from_row_major_vec(2, 2, vec![0.0_f64, 1.0, 0.0, 0.0])?;
    let x_dare = solve_dare(da.view(), cb.view(), cq.view(), cr.view())?;
    assert!(
        dare_residual(da.view(), cb.view(), cq.view(), cr.view(), x_dare.view())?.norm_frobenius()
            < 1e-12
    );

    let low = Mat::from_fn(24, 16, |i, j| {
        ((i + 1) as f64) * 0.1 * ((j + 1) as f64) + ((i as f64).sin()) * ((j as f64).cos())
    });
    let svd = rsvd(low.view(), 2)?;
    let rec = svd.reconstruct();
    for i in 0..24 {
        for j in 0..16 {
            assert!((rec[(i, j)] - low[(i, j)]).abs() < 1e-11);
        }
    }

    let pts: Vec<[f64; 3]> = (0..32).map(|k| [k as f64 * 0.25, 0.0, 0.0]).collect();
    let tree = ClusterTree::from_points_3d(&pts, 8)?;
    let hmat = HMatrix::assemble_symmetric_kernel(
        tree,
        |i, j| {
            if i == j {
                2.0_f64
            } else {
                let d = (pts[i][0] - pts[j][0]).abs();
                1.0 / (1.0 + d)
            }
        },
        HMatrixOptions {
            aca: AcaOptions {
                tolerance: 1e-8,
                max_rank: 16,
            },
            ..HMatrixOptions::default()
        },
    )?;
    assert_eq!(hmat.nrows(), 32);

    Ok(())
}

#[cfg(all(
    feature = "dense",
    feature = "sparse",
    feature = "iterative",
    feature = "tensor",
    feature = "verified",
    feature = "double-double"
))]
#[test]
fn facade_gm10_and_gm11_reexports() -> Result<(), gemmstone::SolveError> {
    use gemmstone::sparse::SymbolicLu;
    use gemmstone::{
        Coo, DdLu, DoubleDouble, GcroDr, GcroDrOptions, IdentityPreconditioner, Mat, SparseLu,
        Tensor, TtOptions, VectorView, WoodburyBranchUpdate, WoodburySolver, diagnose_singularity,
        diagnose_sparse_singularity, tt_svd, verify_linear_system,
    };

    let a = Mat::from_row_major_vec(2, 2, vec![4.0_f64, 1.0, 1.0, 3.0])?;
    let b = [5.0_f64, 4.0];
    let verified = verify_linear_system(a.view(), VectorView::from_slice(&b))?;
    assert!(verified.contains_point(&[1.0, 1.0]));

    let dd_a = Mat::from_row_major_vec(
        2,
        2,
        vec![
            DoubleDouble::from(4.0),
            DoubleDouble::from(1.0),
            DoubleDouble::from(1.0),
            DoubleDouble::from(3.0),
        ],
    )?;
    let dd_sol = DdLu::factor(dd_a.view())?
        .solve_vec(&[DoubleDouble::from(5.0), DoubleDouble::from(4.0)])?;
    assert!((dd_sol[0].parts::<f64>().0 - 1.0).abs() < 1e-15);

    let tensor = Tensor::from_fn(&[3, 3, 3], |idx| {
        ((idx[0] + 1) * (idx[1] + 2) * (idx[2] + 1)) as f64
    });
    let tt = tt_svd(&tensor, TtOptions::default())?;
    assert!(tensor.relative_error(&tt.to_tensor()?)? < 1e-13);

    let mut gcro = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(2)
            .with_recycle_dim(1),
    );
    let x = gcro
        .solve(
            &a.view(),
            &IdentityPreconditioner::new(2),
            VectorView::from_slice(&b),
        )
        .unwrap();
    assert!((x[0] - 1.0).abs() < 1e-11 && (x[1] - 1.0).abs() < 1e-11);

    let mut coo = Coo::<f64, u32>::new(2, 2);
    coo.push(0, 0, 4.0);
    coo.push(1, 1, 3.0);
    let (smat, _) = coo.compile_csc()?;
    let sym = SymbolicLu::with_options(smat.pattern(), Default::default())?;
    let mut buf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let base = SparseLu::factor(
        smat.as_view(),
        &sym,
        Default::default(),
        Executor::Seq,
        MemStack::new(&mut buf),
    )?;
    let wb = WoodburySolver::from_branch_updates(
        base,
        &[WoodburyBranchUpdate::grounded(0, 1.0)],
        Executor::Seq,
    )?;
    let wb_x = wb.solve_vec(&[5.0, 3.0])?;
    assert!((wb_x[0] - 1.0).abs() < 1e-13 && (wb_x[1] - 1.0).abs() < 1e-13);

    let sing_dense = Mat::from_row_major_vec(2, 2, vec![1.0_f64, -1.0, -1.0, 1.0])?;
    let wd = diagnose_singularity(sing_dense.view(), None)?;
    assert!(wd.right_residual_ratio < 1e-12);

    let mut scoo = Coo::<f64, u32>::new(2, 2);
    scoo.push(0, 0, 1.0);
    scoo.push(0, 1, -1.0);
    scoo.push(1, 0, -1.0);
    scoo.push(1, 1, 1.0);
    let (sing_sp, _) = scoo.compile_csc()?;
    let ws = diagnose_sparse_singularity(sing_sp.as_view(), None)?;
    assert!(ws.right_residual_ratio < 1e-12);

    Ok(())
}

#[cfg(all(
    feature = "std",
    feature = "dense",
    feature = "sparse",
    feature = "lowrank",
    feature = "iterative"
))]
#[test]
fn facade_gm14_to_gm18_reexports() -> Result<(), gemmstone::SolveError> {
    use gemmstone::{
        AdaptiveSolver, AmsOptions, AmsPreconditioner, Complex64, Coo, Executor, FeastContour,
        FeastOptions, KernelLinOp, Mat, NepNewtonOptions, NystromPcgOptions, OocCholesky,
        OocOptions, VectorView, feast_hermitian_generalized, nystrom_pcg_solve, solve_nep_newton,
        solve_pep,
    };

    // AdaptiveSolver + PEP + NEP (dense)
    let a = Mat::from_row_major_vec(2, 2, vec![4.0_f64, 1.0, 1.0, 3.0])?;
    let b_vec = [5.0_f64, 4.0];
    let (sol, _) = AdaptiveSolver::solve(a.view(), VectorView::from_slice(&b_vec))?;
    assert!((sol[0] - 1.0).abs() < 1e-13 && (sol[1] - 1.0).abs() < 1e-13);

    let a0 = Mat::from_row_major_vec(2, 2, vec![2.0_f64, 0.0, 0.0, 6.0])?;
    let a1 = Mat::from_row_major_vec(2, 2, vec![3.0_f64, 0.0, 0.0, 5.0])?;
    let a2 = Mat::identity(2);
    let pep = solve_pep(&[a0.view(), a1.view(), a2.view()])?;
    assert_eq!(pep.eigenvalues.len(), 4);
    assert!(pep.backward_errors.iter().all(|&e| e < 1e-12));

    let nep = solve_nep_newton(
        1,
        |z: Complex64| Mat::from_fn(1, 1, |_, _| z - Complex64::new(2.0, 0.0)),
        |_z: Complex64| Mat::from_fn(1, 1, |_, _| Complex64::new(1.0, 0.0)),
        Complex64::new(1.5, 0.2),
        None,
        NepNewtonOptions::default(),
    )?;
    assert!(nep.converged && (nep.eigenvalue - Complex64::new(2.0, 0.0)).norm() < 1e-13);

    // NystromPcg + KernelLinOp (lowrank)
    let k = Mat::from_row_major_vec(2, 2, vec![2.0_f64, 0.5, 0.5, 2.0])?;
    let rhs = [3.5_f64, 3.5];
    let (nx, nrep) = nystrom_pcg_solve(
        k.view(),
        1.0,
        VectorView::from_slice(&rhs),
        NystromPcgOptions::new(2).with_adaptive_rank_doubling(false),
        Executor::Seq,
    )?;
    assert!(nrep.converged && (nx[0] - 1.0).abs() < 1e-10);
    let _kop = KernelLinOp::new(2, |i, j| if i == j { 2.0_f64 } else { 0.5 });

    // OocCholesky + FEAST + AMS (sparse)
    let mut scoo = Coo::<f64, u32>::new(3, 3);
    for i in 0..3 {
        scoo.push(i, i, 4.0 + i as f64);
    }
    let (smat, _) = scoo.compile_csc()?;
    let ooc = OocCholesky::factor(smat.as_view(), OocOptions::default(), Executor::Seq)?;
    let ox = ooc.solve_vec(&[4.0, 5.0, 6.0], Executor::Seq)?;
    assert!((ox[0] - 1.0).abs() < 1e-13 && (ox[2] - 1.0).abs() < 1e-13);

    let feast = feast_hermitian_generalized(
        smat.as_view(),
        None,
        FeastContour::RealInterval {
            lower: 3.5,
            upper: 5.5,
        },
        FeastOptions::default().with_subspace_dim(3),
        Executor::Seq,
    )?;
    assert_eq!(feast.eigenvalues.len(), 2);

    let mut g_coo = Coo::<f64, u32>::new(3, 3);
    g_coo.push(0, 0, -1.0);
    g_coo.push(0, 1, 1.0);
    g_coo.push(1, 1, -1.0);
    g_coo.push(1, 2, 1.0);
    g_coo.push(2, 2, -1.0);
    g_coo.push(2, 0, 1.0);
    let (g_mat, _) = g_coo.compile_csr()?;
    let coords = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let ams = AmsPreconditioner::build(
        smat.as_view(),
        g_mat.as_view(),
        &coords,
        AmsOptions::default(),
    )?;
    assert_eq!(ams.dim(), 3);

    Ok(())
}
