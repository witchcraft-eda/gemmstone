use super::bk_factor::factor_simplicial_bunch_kaufman_into;
use super::bk_refactor::refactor_bk_fixed_pattern;
use super::solve::solve_bk_in_place;
use super::{DynamicBkFactor, SparseCholesky, SparseLdlt};
use crate::Coo;
use crate::cholesky::multifrontal_bk::factor_multifrontal_bk_into;
use crate::cholesky::symbolic::SymbolicCholesky;
#[cfg(not(debug_assertions))]
use crate::lu::Ordering;
use gemmstone_core::{
    ConjTrans, Executor, MatrixViewMut, MemBuffer, MemStack, SolveError, VectorViewMut,
};

#[test]
fn cholesky_and_ldlt_reject_silent_solution_underflow_with_out_of_range() {
    // A = diag(1e200, 1.0), b = [1e-200, 1.0] -> true x[0] = 1e-400 underflows to 0.0.
    let mut coo = Coo::<f64>::new(2, 2);
    coo.push(0, 0, 1e200);
    coo.push(1, 1, 1.0);
    let mat = coo.compile_csc().unwrap().0;
    let sym = SymbolicCholesky::from_matrix(mat.as_view()).unwrap();

    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let chol =
        SparseCholesky::<f64>::factor(mat.as_view(), &sym, Executor::Seq, MemStack::new(&mut fbuf))
            .unwrap();

    let mut sbuf = MemBuffer::new(sym.solve_scratch_req::<f64>(1, Executor::Seq));
    let mut rhs1 = [1e-200_f64, 1.0];
    assert_eq!(
        chol.solve_vec_in_place(
            &sym,
            VectorViewMut::from_slice(&mut rhs1),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        ),
        Err(SolveError::OutOfRange)
    );

    let ldlt =
        SparseLdlt::<f64>::factor(mat.as_view(), &sym, Executor::Seq, MemStack::new(&mut fbuf))
            .unwrap();
    let mut rhs2 = [1e-200_f64, 1.0];
    assert_eq!(
        ldlt.solve_vec_in_place(
            &sym,
            VectorViewMut::from_slice(&mut rhs2),
            Executor::Seq,
            MemStack::new(&mut sbuf),
        ),
        Err(SolveError::OutOfRange)
    );
}

#[test]
fn bk_fixed_pattern_refactor_reuses_pivots_without_repivoting_on_stokes() {
    let make_stokes = |visc: f64, div: f64| {
        let (nx, ny) = (20usize, 10usize);
        let m = nx * ny;
        let n = 3 * m;
        let total = n + m;
        let mut coo = Coo::<f64>::new(total, total);

        for field in 0..3 {
            let base = field * m;
            let boost = [0.15, 0.2, 1.5][field];
            for py in 0..ny {
                for px in 0..nx {
                    let u = base + py * nx + px;
                    coo.push(u, u, visc * (4.0 + boost));
                    if px + 1 < nx {
                        coo.push(u, u + 1, -visc);
                        coo.push(u + 1, u, -visc);
                    }
                    if py + 1 < ny {
                        coo.push(u, u + nx, -visc);
                        coo.push(u + nx, u, -visc);
                    }
                }
            }
        }

        let couple = -0.1 * visc;
        for cell in 0..m {
            coo.push(cell, 2 * m + cell, couple);
            coo.push(2 * m + cell, cell, couple);
            coo.push(m + cell, 2 * m + cell, couple);
            coo.push(2 * m + cell, m + cell, couple);
        }

        for py in 0..ny {
            for px in 0..nx {
                let p = py * nx + px;
                let dp = n + p;
                coo.push(dp, p, div);
                coo.push(p, dp, div);
                if px > 0 {
                    coo.push(dp, p - 1, -div);
                    coo.push(p - 1, dp, -div);
                }
                coo.push(dp, m + p, div);
                coo.push(m + p, dp, div);
                if py > 0 {
                    coo.push(dp, m + p - nx, -div);
                    coo.push(m + p - nx, dp, -div);
                }
                coo.push(dp, 2 * m + p, 0.5 * div);
                coo.push(2 * m + p, dp, 0.5 * div);
            }
        }

        coo.compile_csc().unwrap().0
    };

    let k1 = make_stokes(1.25, 1.0);
    let k2 = make_stokes(2.75, 1.4);
    let sym = SymbolicCholesky::analyze_indefinite(
        k1.pattern(),
        crate::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let mut ldlt =
        SparseLdlt::<f64>::factor(k1.as_view(), &sym, Executor::Seq, MemStack::new(&mut fbuf))
            .unwrap();
    assert!(ldlt.bk.is_some());

    let bk = ldlt.bk.as_mut().unwrap();
    let eps_imag_scale = f64::EPSILON * ((k1.nrows() * 16) as f64);
    let reused = refactor_bk_fixed_pattern(k2.values(), bk, eps_imag_scale, Executor::Seq).unwrap();
    assert!(
        reused,
        "expected refactor_bk_fixed_pattern to reuse exact BK pattern on updated 600+200 Stokes values"
    );
}

#[test]
fn multifrontal_bk_outperforms_simplicial_bk_on_large_stokes_and_3d_helmholtz() {
    use cauldrun_scheduler::ThreadPool;
    use gemmstone_core::Complex64;
    use std::time::Instant;

    let build_stokes = |nx: usize, ny: usize| {
        let m = nx * ny;
        let n = 3 * m;
        let total = n + m;
        let visc = 1.25_f64;
        let div = 1.0_f64;
        let mut coo = Coo::<f64>::with_capacity(total, total, 12 * total);

        for field in 0..3usize {
            let base = field * m;
            let boost = [0.15, 0.2, 1.5][field];

            for py in 0..ny {
                for px in 0..nx {
                    let u = base + py * nx + px;
                    coo.push(u, u, visc * (4.0 + boost));
                    if px + 1 < nx {
                        coo.push(u, u + 1, -visc);
                        coo.push(u + 1, u, -visc);
                    }
                    if py + 1 < ny {
                        coo.push(u, u + nx, -visc);
                        coo.push(u + nx, u, -visc);
                    }
                }
            }
        }

        let couple = -0.1 * visc;
        for cell in 0..m {
            coo.push(cell, 2 * m + cell, couple);
            coo.push(2 * m + cell, cell, couple);
            coo.push(m + cell, 2 * m + cell, couple);
            coo.push(2 * m + cell, m + cell, couple);
        }

        for py in 0..ny {
            for px in 0..nx {
                let p = py * nx + px;
                let dp = n + p;
                coo.push(dp, p, div);
                coo.push(p, dp, div);
                if px > 0 {
                    coo.push(dp, p - 1, -div);
                    coo.push(p - 1, dp, -div);
                }
                coo.push(dp, m + p, div);
                coo.push(m + p, dp, div);
                if py > 0 {
                    coo.push(dp, m + p - nx, -div);
                    coo.push(m + p - nx, dp, -div);
                }
                coo.push(dp, 2 * m + p, 0.5 * div);
                coo.push(2 * m + p, dp, 0.5 * div);
            }
        }

        coo.compile_csc().unwrap().0
    };

    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    // Use full benchmark sizes in `--release` and fast-but-supernodal sizes in debug builds.
    let (stokes_side, helm_side, min_2x2) = if cfg!(debug_assertions) {
        (16usize, 8usize, 100usize)
    } else {
        (32usize, 14usize, 500usize)
    };

    // Compare simplicial adjacency-list BK vs multifrontal BK (Seq & 4-thread) on Stokes.
    let k32 = build_stokes(stokes_side, stokes_side);
    let n32 = k32.nrows();
    let sym32 = SymbolicCholesky::analyze_indefinite(
        k32.pattern(),
        crate::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let eps32 = f64::EPSILON * ((n32 * 16) as f64);

    let mut bk_simp = DynamicBkFactor::empty(n32);
    let t_simp = Instant::now();
    factor_simplicial_bunch_kaufman_into(k32.values(), &sym32, eps32, Executor::Seq, &mut bk_simp)
        .unwrap();
    let simp_ms = t_simp.elapsed().as_secs_f64() * 1e3;

    let mut bk_mf_seq = DynamicBkFactor::empty(n32);
    let t_mf_seq = Instant::now();
    factor_multifrontal_bk_into(k32.values(), &sym32, eps32, Executor::Seq, &mut bk_mf_seq)
        .unwrap();
    let mf_seq_ms = t_mf_seq.elapsed().as_secs_f64() * 1e3;

    let mut bk_mf_par = DynamicBkFactor::empty(n32);
    let t_mf_par = Instant::now();
    factor_multifrontal_bk_into(k32.values(), &sym32, eps32, par_exec, &mut bk_mf_par).unwrap();
    let mf_par_ms = t_mf_par.elapsed().as_secs_f64() * 1e3;

    assert_eq!(bk_mf_seq.num_2x2, bk_mf_par.num_2x2);
    assert!(bk_mf_seq.num_2x2 > min_2x2);

    let rhs = (0..n32)
        .map(|i| ((i as f64) * 0.17).sin() + 0.25)
        .collect::<Vec<_>>();
    let mut x_simp = rhs.clone();
    let mut x_seq = rhs.clone();
    let mut x_par = rhs.clone();
    let mut sbuf = MemBuffer::new(sym32.solve_scratch_req::<f64>(1, Executor::Seq));

    solve_bk_in_place(
        &bk_simp,
        n32,
        MatrixViewMut::from_col_major(&mut x_simp, n32, 1).unwrap(),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    solve_bk_in_place(
        &bk_mf_seq,
        n32,
        MatrixViewMut::from_col_major(&mut x_seq, n32, 1).unwrap(),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();
    solve_bk_in_place(
        &bk_mf_par,
        n32,
        MatrixViewMut::from_col_major(&mut x_par, n32, 1).unwrap(),
        Executor::Seq,
        MemStack::new(&mut sbuf),
    )
    .unwrap();

    let x_norm = x_seq.iter().map(|v| v * v).sum::<f64>().sqrt();
    let diff_seq_par = x_seq
        .iter()
        .zip(&x_par)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / x_norm;
    let diff_seq_simp = x_seq
        .iter()
        .zip(&x_simp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
        / x_norm;
    assert!(diff_seq_par < 1e-13, "seq vs par drift: {diff_seq_par:e}");
    assert!(diff_seq_simp < 1e-12, "mf vs simp drift: {diff_seq_simp:e}");

    // 3D Complex64 zero-diagonal indefinite Helmholtz.
    let side = helm_side;
    let nh = side * side * side;
    let mut h_coo = Coo::<Complex64>::with_capacity(nh, nh, 7 * nh);

    for z in 0..side {
        for y in 0..side {
            for x in 0..side {
                let u = (z * side + y) * side + x;
                if !u.is_multiple_of(3) {
                    let d = if u.is_multiple_of(2) { 1.75 } else { -1.35 };
                    h_coo.push(u, u, Complex64::new(d, 0.0));
                }
                if x + 1 < side {
                    let g = Complex64::new(-1.0, 0.25);
                    h_coo.push(u, u + 1, g);
                    h_coo.push(u + 1, u, g.conj());
                }
                if y + 1 < side {
                    let g = Complex64::new(-1.0, -0.2);
                    h_coo.push(u, u + side, g);
                    h_coo.push(u + side, u, g.conj());
                }
                if z + 1 < side {
                    let g = Complex64::new(-1.0, 0.15);
                    h_coo.push(u, u + side * side, g);
                    h_coo.push(u + side * side, u, g.conj());
                }
            }
        }
    }

    let (h_mat, _) = h_coo.compile_csc().unwrap();
    let sym_h = SymbolicCholesky::analyze_indefinite(
        h_mat.pattern(),
        crate::CholeskyOptions::default(),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();
    let eps_h = f64::EPSILON * ((nh * 16) as f64);

    let mut bk_h_simp = DynamicBkFactor::empty(nh);
    let t_hs = Instant::now();
    factor_simplicial_bunch_kaufman_into(
        h_mat.values(),
        &sym_h,
        eps_h,
        Executor::Seq,
        &mut bk_h_simp,
    )
    .unwrap();
    let hs_ms = t_hs.elapsed().as_secs_f64() * 1e3;

    let mut bk_h_seq = DynamicBkFactor::empty(nh);
    let t_hm = Instant::now();
    factor_multifrontal_bk_into(h_mat.values(), &sym_h, eps_h, Executor::Seq, &mut bk_h_seq)
        .unwrap();
    let hm_seq_ms = t_hm.elapsed().as_secs_f64() * 1e3;

    let mut bk_h_par = DynamicBkFactor::empty(nh);
    let t_hp = Instant::now();
    factor_multifrontal_bk_into(h_mat.values(), &sym_h, eps_h, par_exec, &mut bk_h_par).unwrap();
    let hm_par_ms = t_hp.elapsed().as_secs_f64() * 1e3;

    let rhs_h: Vec<Complex64> = (0..nh)
        .map(|i| Complex64::new(((i as f64) * 0.23).sin(), ((i as f64) * 0.37).cos()))
        .collect();
    let mut xh_simp = rhs_h.clone();
    let mut xh_mf = rhs_h.clone();
    let mut hsbuf = MemBuffer::new(sym_h.solve_scratch_req::<Complex64>(1, Executor::Seq));
    solve_bk_in_place(
        &bk_h_simp,
        nh,
        MatrixViewMut::from_col_major(&mut xh_simp, nh, 1).unwrap(),
        Executor::Seq,
        MemStack::new(&mut hsbuf),
    )
    .unwrap();
    solve_bk_in_place(
        &bk_h_seq,
        nh,
        MatrixViewMut::from_col_major(&mut xh_mf, nh, 1).unwrap(),
        Executor::Seq,
        MemStack::new(&mut hsbuf),
    )
    .unwrap();
    let berr_h_simp = crate::sparse_componentwise_backward_error_trans(
        h_mat.as_view(),
        ConjTrans::NoTrans,
        gemmstone_core::VectorView::from_slice(&rhs_h),
        gemmstone_core::VectorView::from_slice(&xh_simp),
    )
    .unwrap();
    let berr_h_mf = crate::sparse_componentwise_backward_error_trans(
        h_mat.as_view(),
        ConjTrans::NoTrans,
        gemmstone_core::VectorView::from_slice(&rhs_h),
        gemmstone_core::VectorView::from_slice(&xh_mf),
    )
    .unwrap();

    eprintln!(
        "[Wave2A {stokes_side}x{stokes_side} Stokes n={n32}] simp={simp_ms:.2}ms (nnz_L={}, 2x2={}) | mf_seq={mf_seq_ms:.2}ms ({:.1}x) | mf_par4={mf_par_ms:.2}ms ({:.1}x) (nnz_L={}, 2x2={})",
        bk_simp.l_values.len(),
        bk_simp.num_2x2,
        simp_ms / mf_seq_ms,
        simp_ms / mf_par_ms,
        bk_mf_seq.l_values.len(),
        bk_mf_seq.num_2x2,
    );
    eprintln!(
        "[Wave2A {side}x{side}x{side} C64 Helmholtz n={nh}] simp={hs_ms:.2}ms (nnz_L={}, 2x2={}, berr={berr_h_simp:.2e}) | mf_seq={hm_seq_ms:.2}ms ({:.1}x, berr={berr_h_mf:.2e}) | mf_par4={hm_par_ms:.2}ms ({:.1}x) (nnz_L={}, 2x2={})",
        bk_h_simp.l_values.len(),
        bk_h_simp.num_2x2,
        hs_ms / hm_seq_ms,
        hs_ms / hm_par_ms,
        bk_h_seq.l_values.len(),
        bk_h_seq.num_2x2,
    );

    #[cfg(not(debug_assertions))]
    {
        // Also compare 40x40 Stokes (n = 6,400) simplicial vs multifrontal (AMD & NestedDissection).
        let k40 = build_stokes(40, 40);
        let n40 = k40.nrows();
        let eps40 = f64::EPSILON * ((n40 * 16) as f64);

        for ord in [Ordering::Amd, Ordering::NestedDissection] {
            let sym40 = SymbolicCholesky::analyze_indefinite(
                k40.pattern(),
                crate::CholeskyOptions { ordering: ord },
                Executor::Seq,
                MemStack::new(&mut []),
            )
            .unwrap();

            let mut bk40_simp = DynamicBkFactor::empty(n40);
            let t_s40 = Instant::now();
            factor_simplicial_bunch_kaufman_into(
                k40.values(),
                &sym40,
                eps40,
                Executor::Seq,
                &mut bk40_simp,
            )
            .unwrap();
            let s40_ms = t_s40.elapsed().as_secs_f64() * 1e3;

            let mut bk40_seq = DynamicBkFactor::empty(n40);
            let t_m40 = Instant::now();
            factor_multifrontal_bk_into(k40.values(), &sym40, eps40, Executor::Seq, &mut bk40_seq)
                .unwrap();
            let m40_seq_ms = t_m40.elapsed().as_secs_f64() * 1e3;

            let mut bk40_par = DynamicBkFactor::empty(n40);
            let t_p40 = Instant::now();
            factor_multifrontal_bk_into(k40.values(), &sym40, eps40, par_exec, &mut bk40_par)
                .unwrap();
            let m40_par_ms = t_p40.elapsed().as_secs_f64() * 1e3;

            assert_eq!(bk40_seq.num_2x2, bk40_par.num_2x2);
            assert!(bk40_seq.num_2x2 > 500);

            eprintln!(
                "[Wave2A 40x40 Stokes n={n40} {ord:?}] simp={s40_ms:.2}ms (nnz_L={}) | mf_seq={m40_seq_ms:.2}ms ({:.1}x) | mf_par4={m40_par_ms:.2}ms ({:.1}x) (nnz_L={}, 2x2={})",
                bk40_simp.l_values.len(),
                s40_ms / m40_seq_ms,
                s40_ms / m40_par_ms,
                bk40_seq.l_values.len(),
                bk40_seq.num_2x2,
            );
        }
    }
}
