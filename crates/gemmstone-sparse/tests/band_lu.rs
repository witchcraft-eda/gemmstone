//! Integration tests for `BandLuWorkspace`, `BlockLuWorkspace`, `BlockCsr` factorization,
//! and `rcm_order` bandwidth reduction.

use gemmstone_sparse::*;
#[test]
fn pivoting_and_transpose() {
    let mut ws = BandLuWorkspace::default();
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    for n in 1usize..18 {
        for (lower, upper) in [(1, 1), (3, 2), (1, 4), (2, 0)] {
            let a = |i: usize, j: usize| {
                if i > j + lower || j > i + upper {
                    0.
                } else if i == j {
                    3.
                } else if i == j + 1 {
                    4.
                } else {
                    ((17 * i + 9 * j) % 11) as f64 / 19.
                }
            };
            let lu = ws.factor(n, lower, upper, a).unwrap();
            for mode in [ConjTrans::NoTrans, ConjTrans::Trans] {
                let mut rhs: Vec<f64> = (0..n)
                    .map(|i| {
                        (0..n)
                            .map(|j| {
                                (if mode == ConjTrans::NoTrans {
                                    a(i, j)
                                } else {
                                    a(j, i)
                                }) * (j + 1) as f64
                            })
                            .sum()
                    })
                    .collect();
                lu.solve_vec_with_scratch(
                    VectorViewMut::from_slice(&mut rhs),
                    mode,
                    Executor::Seq,
                    (&mut buf).into(),
                )
                .unwrap();
                for (i, &v) in rhs.iter().enumerate() {
                    assert!((v - (i + 1) as f64).abs() < 1e-8);
                }
            }
        }
    }
    assert!(ws.tridiagonal(&[], &[0.], &[]).is_err());
    let mut x = [6., 4.];
    ws.tridiagonal(&[2.], &[0., 0.], &[3.])
        .unwrap()
        .solve_in_place(&mut x)
        .unwrap();
    assert_eq!(x, [2., 2.]);
}
#[test]
fn cross_block_pivot_and_scatter_reuse() {
    let mut a = BlockCsr::<2>::tridiagonal(2, |i, j| {
        if i == j {
            [[0.; 2]; 2]
        } else {
            [[2., 0.], [0., 3.]]
        }
    })
    .unwrap();
    let mut ws = BandLuWorkspace::new();
    assert!(ws.current().is_none());
    let mut general = BlockLuWorkspace::analyze(&a).unwrap();
    let mut scratch = MemBuffer::new(StackReq::EMPTY);
    for scale in [1., 2.] {
        let mut rhs = [2., 3., 2. * scale, 3.];
        a.blocks_mut()[2][0][0] = 2. * scale;
        let mut y = [0.; 4];
        general
            .factor(&a, &mut scratch)
            .unwrap()
            .solve_into(&rhs, &mut y)
            .unwrap();
        assert!(general.current().is_some());
        ws.block_chain(&a)
            .unwrap()
            .solve_in_place(&mut rhs)
            .unwrap();
        assert!(ws.current().is_some());
        assert_eq!(rhs, [1.; 4]);
        assert_eq!(rhs, y);
    }
}

#[test]
fn nonlocal_block_uses_sparse_fallback_and_supports_transpose() {
    let pattern =
        CompressedPattern::new(Major::Row, 3, 3, vec![0, 2, 3, 4], vec![0, 2, 1, 2]).unwrap();
    let mut a = BlockCsr::<1>::zeros(pattern).unwrap();
    a.blocks_mut()
        .copy_from_slice(&[[[2.]], [[1.]], [[3.]], [[4.]]]);
    assert!(BandLuWorkspace::default().block_chain(&a).is_err());
    let mut solution = [0.; 3];
    a.factor()
        .unwrap()
        .solve_into(&[5., 6., 12.], &mut solution)
        .unwrap();
    assert_eq!(solution, [1., 2., 3.]);
    let mut result = [1.; 3];
    a.apply_trans(
        ConjTrans::Trans,
        VectorView::from_slice(&solution),
        VectorViewMut::from_slice(&mut result),
        Accum::Add,
        2.,
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    assert_eq!(result, [5., 13., 27.]);
}

#[test]
fn rcm_order_reduces_bandwidth_and_band_lu_factors_sparse_csc_and_csr() {
    // 2D 5x6 grid (n = 30) scrambled with a deterministic permutation that explodes its raw
    // bandwidth (~25), then reordered via `rcm_order` to restore narrow bandwidth (<= 6),
    // factored via `BandLuWorkspace::factor_sparse` (both CSC and CSR), AND solved via
    // `Ordering::Rcm` in both `SparseLu` and `SparseCholesky`.
    let nx = 5usize;
    let ny = 6usize;
    let n = nx * ny;
    let scramble: Vec<usize> = (0..n).map(|i| (i * 11 + 7) % n).collect();

    let mut coo_raw = Coo::<f64, u32>::new(n, n);
    for y in 0..ny {
        for x in 0..nx {
            let u = scramble[y * nx + x];
            let mut diag = 5.0;
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx_i = x as isize + dx;
                let ny_i = y as isize + dy;
                if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                    let v = scramble[(ny_i as usize) * nx + (nx_i as usize)];
                    coo_raw.push(u, v, -1.0);
                    diag += 0.2;
                }
            }
            coo_raw.push(u, u, diag);
        }
    }
    let (mat_raw_csc, _) = coo_raw.clone().compile_csc().unwrap();
    let (raw_lo, raw_hi) = BandLuWorkspace::pattern_bandwidth(mat_raw_csc.pattern()).unwrap();
    assert!(
        raw_lo.max(raw_hi) >= 15,
        "scrambled bandwidth should be wide, got ({raw_lo}, {raw_hi})"
    );

    // 1. Compute RCM ordering and verify bandwidth drops sharply (for 5x6 grid, RCM <= 6).
    let perm = rcm_order(mat_raw_csc.pattern()).unwrap();
    let mut inv_perm = vec![0usize; n];
    for (new_i, &orig_i) in perm.iter().enumerate() {
        inv_perm[orig_i] = new_i;
    }

    let mut coo_rcm = Coo::<f64, u32>::new(n, n);
    for (r, c, &v) in mat_raw_csc.as_view().iter() {
        coo_rcm.push(inv_perm[r], inv_perm[c], v);
    }
    let (mat_rcm_csc, _) = coo_rcm.clone().compile_csc().unwrap();
    let (mat_rcm_csr, _) = coo_rcm.compile_csr().unwrap();
    let (rcm_lo, rcm_hi) = BandLuWorkspace::pattern_bandwidth(mat_rcm_csc.pattern()).unwrap();
    assert!(
        rcm_lo.max(rcm_hi) <= 6,
        "RCM should compress 5x6 grid bandwidth to <= 6, got ({rcm_lo}, {rcm_hi})"
    );

    // 2. Factor via `BandLuWorkspace::factor_sparse` for both CSC & CSR and verify exact solve.
    let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() + 1.0).collect();
    let mut rhs = vec![0.0_f64; n];
    spmv(
        mat_rcm_csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut rhs),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let mut band_ws = BandLuWorkspace::new();
    // Guarded max_bandwidth rejects scrambled matrix before allocating wide band.
    assert!(
        band_ws
            .factor_sparse_with_max_bandwidth(mat_raw_csc.as_view(), 6)
            .is_err()
    );
    for view in [mat_rcm_csc.as_view(), mat_rcm_csr.as_view()] {
        let factor = band_ws.factor_sparse_with_max_bandwidth(view, 6).unwrap();
        let mut sol = rhs.clone();
        factor.solve_in_place(&mut sol).unwrap();
        for (i, (&got, &want)) in sol.iter().zip(&x_true).enumerate() {
            assert!(
                (got - want).abs() < 1e-12,
                "BandLu::factor_sparse mismatch at {i}: {got} vs {want}"
            );
        }
    }

    // 3. Verify `Ordering::Rcm` works directly inside both `SparseLu` and `SparseCholesky`.
    let sym_lu = SymbolicLu::with_options(
        mat_raw_csc.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::Rcm,
            use_btf: true,
        },
    )
    .unwrap();
    let mut lu_ws =
        SparseLuWorkspace::<f64, u32>::from_symbolic(sym_lu, NumericLuOptions::default()).unwrap();
    let mut ctx = SolveWorkspace::seq();
    let lu = lu_ws.factor(mat_raw_csc.as_view(), &mut ctx).unwrap();
    let mut rhs_raw = vec![0.0_f64; n];
    spmv(
        mat_raw_csc.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut rhs_raw),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let mut sol_lu = vec![0.0_f64; n];
    ctx.solve_into(lu, &rhs_raw, &mut sol_lu).unwrap();
    for (&got, &want) in sol_lu.iter().zip(&x_true) {
        assert!((got - want).abs() < 1e-12);
    }

    let mut chol_ws = SparseCholeskyWorkspace::<f64, u32>::analyze_with_options(
        mat_raw_csc.pattern(),
        CholeskyOptions {
            ordering: Ordering::Rcm,
        },
    )
    .unwrap();
    let chol = chol_ws.factor(mat_raw_csc.as_view(), &mut ctx).unwrap();
    let mut sol_chol = vec![0.0_f64; n];
    ctx.solve_into(chol, &rhs_raw, &mut sol_chol).unwrap();
    for (&got, &want) in sol_chol.iter().zip(&x_true) {
        assert!((got - want).abs() < 1e-12);
    }
}
