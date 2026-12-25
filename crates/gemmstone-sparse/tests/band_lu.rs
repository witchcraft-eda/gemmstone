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
