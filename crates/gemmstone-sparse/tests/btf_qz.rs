//! Integration tests for sparse and dense BTF-decomposed QZ generalized eigenvalue solves.
#![cfg(feature = "dense")]
use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{Complex, Executor, Magnitude, SolveError};
use gemmstone_sparse::{BtfQzOptions, Coo, Mat, btf_qz, btf_qz_dense};

#[test]
fn btf_qz_preserves_exact_repeated_cascade_eigenvalues_and_infinite_modes() {
    // 3 cascaded identical 2x2 damped oscillator stages (eigenvalues -2 ± 3i, multiplicity 3!)
    // plus a 2x2 purely algebraic block (B_blk == 0 -> 2 infinite eigenvalues)
    // plus a 1x1 singleton stage (eigenvalue -5.0), coupled strictly upper-block-triangularly
    // and permuted arbitrarily so BTF must discover all 5 blocks!
    let n = 9usize;
    let perm = [3usize, 7, 0, 5, 2, 8, 1, 6, 4];

    let mut a_dense = Mat::<f64>::zeros(n, n);
    let mut b_dense = Mat::<f64>::zeros(n, n);
    let mut a_coo = Coo::<f64, u32>::new(n, n);
    let mut b_coo = Coo::<f64, u32>::new(n, n);

    let mut set_a = |r: usize, c: usize, v: f64| {
        let pr = perm[r];
        let pc = perm[c];
        a_dense[(pr, pc)] = v;
        a_coo.push(pr, pc, v);
    };
    let mut set_b = |r: usize, c: usize, v: f64| {
        let pr = perm[r];
        let pc = perm[c];
        b_dense[(pr, pc)] = v;
        b_coo.push(pr, pc, v);
    };

    // 3 cascaded 2x2 blocks at (0..2), (2..4), (4..6) scaled by wildly different decades!
    let stage_scales = [1e-9_f64, 1.0, 1e9];
    for (stage, &sc) in stage_scales.iter().enumerate() {
        let o = 2 * stage;
        set_a(o, o, -2.0 * sc);
        set_a(o, o + 1, 3.0 * sc);
        set_a(o + 1, o, -3.0 * sc);
        set_a(o + 1, o + 1, -2.0 * sc);
        set_b(o, o, sc);
        set_b(o + 1, o + 1, sc);
        // Feed-forward coupling to next stage (strictly upper block-triangular).
        if stage + 1 < 3 {
            set_a(o, o + 2, 0.7 * sc);
            set_b(o + 1, o + 3, -0.2 * sc);
        }
    }

    // 2x2 algebraic block at (6..8): B == 0, nonsingular A -> 2 infinite eigenvalues.
    set_a(6, 6, 4.0);
    set_a(6, 7, -1.0);
    set_a(7, 6, 2.0);
    set_a(7, 7, 3.0);
    // Upper coupling from stage 2 into algebraic block.
    set_a(4, 6, 0.5);

    // 1x1 singleton block at (8..9): eigenvalue -5.0.
    set_a(8, 8, -10.0);
    set_b(8, 8, 2.0);
    set_a(0, 8, 1.0);

    let (a_csc, _) = a_coo.clone().compile_csc().unwrap();
    let (b_csr, _) = b_coo.compile_csr().unwrap(); // Mixed CSC + CSR test!

    let res_sparse = btf_qz(
        a_csc.as_view(),
        b_csr.as_view(),
        BtfQzOptions::default(),
        Executor::Seq,
    )
    .expect("sparse btf_qz");
    let res_dense = btf_qz_dense(
        a_dense.view(),
        b_dense.view(),
        BtfQzOptions::default(),
        Executor::Seq,
    )
    .expect("dense btf_qz");

    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();
    let res_sparse_par = btf_qz(
        a_csc.as_view(),
        b_csr.as_view(),
        BtfQzOptions::default(),
        par_exec,
    )
    .expect("parallel sparse btf_qz");
    let res_dense_par = btf_qz_dense(
        a_dense.view(),
        b_dense.view(),
        BtfQzOptions::default(),
        par_exec,
    )
    .expect("parallel dense btf_qz");

    assert_eq!(res_sparse, res_sparse_par);
    assert_eq!(res_dense, res_dense_par);

    for res in [&res_sparse, &res_dense, &res_sparse_par, &res_dense_par] {
        assert_eq!(res.structural_rank, n);
        assert_eq!(res.num_blocks(), 5);
        assert_eq!(res.max_block_size(), 2);
        assert_eq!(res.eigenvalues.len(), n);

        let mut finite = res.finite_eigenvalues(1e-12);
        assert_eq!(
            finite.len(),
            7,
            "expected 6 oscillatory + 1 singleton finite eigenvalues"
        );
        finite.sort_by(|u, v| u.re.total_cmp(&v.re).then_with(|| u.im.total_cmp(&v.im)));

        // First: -5.0
        assert!((finite[0] - Complex::from_cartesian(-5.0, 0.0)).abs() < 1e-13);
        // Next three: -2.0 - 3.0i (exact multiplicity preserved with ~1e-14 accuracy!)
        for &e in &finite[1..4] {
            assert!(
                (e - Complex::from_cartesian(-2.0, -3.0)).abs() < 1e-12,
                "got {e:?}"
            );
        }
        // Final three: -2.0 + 3.0i
        for &e in &finite[4..7] {
            assert!(
                (e - Complex::from_cartesian(-2.0, 3.0)).abs() < 1e-12,
                "got {e:?}"
            );
        }
    }
}

#[test]
fn btf_qz_rejects_structurally_and_numerically_singular_pencils() {
    // 1. Structurally singular pencil (zero column).
    let mut a = Mat::<f64>::zeros(3, 3);
    let mut b = Mat::<f64>::zeros(3, 3);
    a[(0, 0)] = 1.0;
    a[(1, 1)] = 2.0;
    b[(0, 0)] = 1.0;
    b[(1, 1)] = 1.0;
    let err = btf_qz_dense(a.view(), b.view(), BtfQzOptions::default(), Executor::Seq).unwrap_err();
    assert!(matches!(err, SolveError::Numeric(_)));

    // 2. Numerically singular purely algebraic 2x2 block (`B == 0`, rank-1 `A`).
    let mut a2 = Mat::<f64>::zeros(2, 2);
    let b2 = Mat::<f64>::zeros(2, 2);
    a2[(0, 0)] = 1.0;
    a2[(0, 1)] = 2.0;
    a2[(1, 0)] = 2.0;
    a2[(1, 1)] = 4.0;
    let err2 =
        btf_qz_dense(a2.view(), b2.view(), BtfQzOptions::default(), Executor::Seq).unwrap_err();
    assert!(matches!(err2, SolveError::Numeric(_)));

    // 3. Complex64 singleton + 2x2 pencil.
    let c = Complex::from_cartesian;
    let mut ac = Coo::<Complex<f64>, u32>::new(2, 2);
    let mut bc = Coo::<Complex<f64>, u32>::new(2, 2);
    ac.push(0, 0, c(0.0, 4.0));
    bc.push(0, 0, c(0.0, 2.0)); // lambda = 2.0
    ac.push(1, 1, c(-3.0, 1.0));
    bc.push(1, 1, c(1.0, 0.0)); // lambda = -3 + i
    ac.push(0, 1, c(5.0, -2.0));
    let (ac_mat, _) = ac.compile_csc().unwrap();
    let (bc_mat, _) = bc.compile_csc().unwrap();
    let res = btf_qz(
        ac_mat.as_view(),
        bc_mat.as_view(),
        BtfQzOptions::default(),
        Executor::Seq,
    )
    .unwrap();
    let mut eigs = res.finite_eigenvalues(1e-12);
    eigs.sort_by(|u, v| u.re.total_cmp(&v.re));
    assert_eq!(eigs.len(), 2);
    assert!((eigs[0] - c(-3.0, 1.0)).abs() < 1e-13);
    assert!((eigs[1] - c(2.0, 0.0)).abs() < 1e-13);
}
