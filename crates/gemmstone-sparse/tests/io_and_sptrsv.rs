//! Tests for Matrix Market (`.mtx`) I/O and zero-allocation `sptrsv` sparse triangular solve.

use gemmstone_core::{
    Accum, Complex64, ConjTrans, Diag, Magnitude, Side, SolveError, VectorView, VectorViewMut,
};
use gemmstone_sparse::{
    Coo, MatrixMarketError, MatrixMarketField, MatrixMarketFormat, MatrixMarketSymmetry,
    read_matrix_market_csc, read_matrix_market_csr, read_matrix_market_header, spmv, sptrsv,
    write_matrix_market,
};
use std::io::Cursor;

#[test]
fn matrix_market_coordinate_and_array_round_trips_and_symmetries() {
    // 1. General real coordinate round-trip.
    let mut coo = Coo::<f64, u32>::new(4, 3);
    coo.push(0, 0, 1.25);
    coo.push(1, 2, -3.5);
    coo.push(3, 1, 7.125);
    let (orig, _) = coo.compile_csc().unwrap();

    let mut buf = Vec::new();
    write_matrix_market(&mut buf, orig.as_view(), MatrixMarketSymmetry::General).unwrap();

    let mut cur = Cursor::new(&buf);
    let hdr = read_matrix_market_header(&mut cur).unwrap();
    assert_eq!(hdr.format, MatrixMarketFormat::Coordinate);
    assert_eq!(hdr.field, MatrixMarketField::Real);
    assert_eq!(hdr.symmetry, MatrixMarketSymmetry::General);
    assert_eq!((hdr.nrows, hdr.ncols, hdr.stored_entries), (4, 3, 3));

    let (loaded, _) = read_matrix_market_csc::<f64, u32, _>(Cursor::new(&buf)).unwrap();
    assert_eq!(loaded.shape(), (4, 3));
    assert_eq!(loaded.nnz(), 3);
    assert!((loaded.get(0, 0).unwrap() - 1.25).abs() < 1e-15);
    assert!((loaded.get(1, 2).unwrap() - (-3.5)).abs() < 1e-15);
    assert!((loaded.get(3, 1).unwrap() - 7.125).abs() < 1e-15);

    // 2. Symmetric real coordinate expansion + round-trip.
    let sym_mtx = "\
%%MatrixMarket matrix coordinate real symmetric
% Lower triangle only
3 3 5
1 1 4.0
2 1 -1.5
2 2 5.0
3 1 0.25
3 3 6.0
";
    let (sym_mat, sym_hdr) =
        read_matrix_market_csr::<f64, usize, _>(Cursor::new(sym_mtx.as_bytes())).unwrap();
    assert_eq!(sym_hdr.symmetry, MatrixMarketSymmetry::Symmetric);
    assert_eq!(sym_mat.nnz(), 7);
    assert_eq!(sym_mat.get(0, 1).copied(), Some(-1.5));
    assert_eq!(sym_mat.get(1, 0).copied(), Some(-1.5));
    assert_eq!(sym_mat.get(0, 2).copied(), Some(0.25));
    assert_eq!(sym_mat.get(2, 0).copied(), Some(0.25));

    let mut sym_out = Vec::new();
    write_matrix_market(
        &mut sym_out,
        sym_mat.as_view(),
        MatrixMarketSymmetry::Symmetric,
    )
    .unwrap();
    let (sym_rt, _) = read_matrix_market_csr::<f64, usize, _>(Cursor::new(&sym_out)).unwrap();
    assert_eq!(sym_rt.nnz(), sym_mat.nnz());
    for (r, c, &v) in sym_mat.iter() {
        assert!((*sym_rt.get(r, c).unwrap() - v).abs() < 1e-15);
    }

    // 3. Complex Hermitian coordinate expansion + round-trip.
    let herm_mtx = "\
%%MatrixMarket matrix coordinate complex hermitian
2 2 3
1 1 3.0 0.0
2 1 1.5 -2.25
2 2 4.0 0.0
";
    let (hmat, hhdr) =
        read_matrix_market_csc::<Complex64, usize, _>(Cursor::new(herm_mtx.as_bytes())).unwrap();
    assert_eq!(hhdr.symmetry, MatrixMarketSymmetry::Hermitian);
    assert_eq!(hmat.get(1, 0).copied(), Some(Complex64::new(1.5, -2.25)));
    assert_eq!(hmat.get(0, 1).copied(), Some(Complex64::new(1.5, 2.25)));

    let mut herm_out = Vec::new();
    write_matrix_market(
        &mut herm_out,
        hmat.as_view(),
        MatrixMarketSymmetry::Hermitian,
    )
    .unwrap();
    let (h_rt, _) = read_matrix_market_csc::<Complex64, usize, _>(Cursor::new(&herm_out)).unwrap();
    assert_eq!(h_rt.get(0, 1).copied(), Some(Complex64::new(1.5, 2.25)));

    // 4. Skew-symmetric, pattern, integer, and array formats.
    let skew_mtx = "\
%%MatrixMarket matrix coordinate integer skew-symmetric
3 3 2
2 1 5
3 2 -2
";
    let (smat, _) =
        read_matrix_market_csc::<f64, usize, _>(Cursor::new(skew_mtx.as_bytes())).unwrap();
    assert_eq!(smat.get(1, 0).copied(), Some(5.0));
    assert_eq!(smat.get(0, 1).copied(), Some(-5.0));
    assert_eq!(smat.get(2, 1).copied(), Some(-2.0));
    assert_eq!(smat.get(1, 2).copied(), Some(2.0));

    let pat_mtx = "\
%%MatrixMarket matrix coordinate pattern general
2 2 2
1 2
2 1
";
    let (pmat, _) =
        read_matrix_market_csc::<f64, usize, _>(Cursor::new(pat_mtx.as_bytes())).unwrap();
    assert_eq!(pmat.get(0, 1).copied(), Some(1.0));
    assert_eq!(pmat.get(1, 0).copied(), Some(1.0));

    let arr_mtx = "\
%%MatrixMarket matrix array real general
2 3
1.0
2.0
3.0
4.0
5.0
6.0
";
    let (amat, _) =
        read_matrix_market_csc::<f64, usize, _>(Cursor::new(arr_mtx.as_bytes())).unwrap();
    // Column-major: col 0 = [1, 2], col 1 = [3, 4], col 2 = [5, 6].
    assert_eq!(amat.get(0, 0).copied(), Some(1.0));
    assert_eq!(amat.get(1, 0).copied(), Some(2.0));
    assert_eq!(amat.get(0, 1).copied(), Some(3.0));
    assert_eq!(amat.get(1, 2).copied(), Some(6.0));

    // 5. Reject malformed header, complex-into-real, and out-of-bounds indices.
    assert!(matches!(
        read_matrix_market_csc::<f64, usize, _>(Cursor::new(herm_mtx.as_bytes())),
        Err(MatrixMarketError::UnsupportedType(_))
    ));
    let oob_mtx = "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1.0\n";
    assert!(matches!(
        read_matrix_market_csc::<f64, usize, _>(Cursor::new(oob_mtx.as_bytes())),
        Err(MatrixMarketError::IndexOutOfBounds { .. })
    ));
    let bad_hdr = "NotAMatrixMarketHeader\n";
    assert!(matches!(
        read_matrix_market_csc::<f64, usize, _>(Cursor::new(bad_hdr.as_bytes())),
        Err(MatrixMarketError::InvalidHeader(_))
    ));
}

#[test]
fn sptrsv_matches_spmv_across_all_majors_sides_diags_trans_real_and_complex() {
    let n = 10usize;
    let mut coo_c = Coo::<Complex64, u32>::new(n, n);
    // Store entries in BOTH triangles to confirm `sptrsv` reads strictly the requested triangle!
    for i in 0..n {
        coo_c.push(
            i,
            i,
            Complex64::new(3.5 + 0.2 * i as f64, -0.4 + 0.1 * i as f64),
        );
        if i + 1 < n {
            coo_c.push(i + 1, i, Complex64::new(-0.6, 0.35));
            coo_c.push(i, i + 1, Complex64::new(0.45, -0.25));
        }
        if i + 3 < n {
            coo_c.push(i + 3, i, Complex64::new(0.2, -0.15));
            coo_c.push(i, i + 3, Complex64::new(-0.3, 0.2));
        }
    }
    let (csc_full, _) = coo_c.clone().compile_csc().unwrap();
    let (csr_full, _) = coo_c.compile_csr().unwrap();

    let x_true: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((i as f64 * 0.5).cos(), (i as f64 * 0.7).sin()))
        .collect();

    for side in [Side::Lower, Side::Upper] {
        for diag in [Diag::NonUnit, Diag::Unit] {
            // Build exact masked triangle matrix `T_exact` matching `(side, diag)`.
            let mut t_coo = Coo::<Complex64, u32>::new(n, n);
            for (r, c, &v) in csc_full.iter() {
                let in_tri = match side {
                    Side::Lower => r >= c,
                    Side::Upper => r <= c,
                };
                if !in_tri {
                    continue;
                }
                if r == c {
                    t_coo.push(
                        r,
                        c,
                        match diag {
                            Diag::Unit => Complex64::new(1.0, 0.0),
                            Diag::NonUnit => v,
                        },
                    );
                } else {
                    t_coo.push(r, c, v);
                }
            }
            let (t_exact, _) = t_coo.compile_csc().unwrap();

            for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
                let mut b = vec![Complex64::new(0.0, 0.0); n];
                spmv(
                    t_exact.as_view(),
                    trans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b),
                    Accum::Replace,
                    Complex64::new(1.0, 0.0),
                )
                .unwrap();

                for mat_view in [csc_full.as_view(), csr_full.as_view()] {
                    let mut x = b.clone();
                    sptrsv(
                        mat_view,
                        side,
                        diag,
                        trans,
                        VectorViewMut::from_slice(&mut x),
                    )
                    .unwrap();

                    for i in 0..n {
                        assert!(
                            (x[i] - x_true[i]).abs() < 1e-12,
                            "sptrsv mismatch ({side:?}, {diag:?}, {trans:?}, {:?}) at {i}",
                            mat_view.major()
                        );
                    }
                }
            }
        }
    }

    // Missing diagonal in NonUnit mode must return Singular; Unit mode succeeds.
    let mut nodiag = Coo::<f64>::new(3, 3);
    nodiag.push(0, 0, 2.0);
    nodiag.push(2, 0, 1.0);
    nodiag.push(2, 2, 3.0);
    let (m_nd, _) = nodiag.compile_csr().unwrap();

    let mut rhs = [2.0, 4.0, 7.0];
    assert!(matches!(
        sptrsv(
            m_nd.as_view(),
            Side::Lower,
            Diag::NonUnit,
            ConjTrans::NoTrans,
            VectorViewMut::from_slice(&mut rhs),
        ),
        Err(SolveError::Numeric(
            gemmstone_core::NumericError::Singular { pivot: 1 }
        ))
    ));

    let mut rhs_u = [2.0, 4.0, 7.0];
    sptrsv(
        m_nd.as_view(),
        Side::Lower,
        Diag::Unit,
        ConjTrans::NoTrans,
        VectorViewMut::from_slice(&mut rhs_u),
    )
    .unwrap();
    assert!((rhs_u[0] - 2.0).abs() < 1e-14);
    assert!((rhs_u[1] - 4.0).abs() < 1e-14);
    assert!((rhs_u[2] - 5.0).abs() < 1e-14);
}
