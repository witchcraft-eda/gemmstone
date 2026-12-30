//! GM24 parity tests for Morton Z-order `TileMat<T>` and wave-free dynamic critical-path Tile-DAG
//! dense factorizations (`tile_cholesky`, `tile_qr`, `tile_calu`) across real & complex scalars,
//! non-multiple edge tiles, and sequential vs multi-lane parallel execution.

use cauldrun_scheduler::{HardwareTopology, SchedulerPolicy, WorkScheduler};
use gemmstone_core::{Complex64, ConjTrans, Executor, Side};
use gemmstone_dense::{
    Cholesky, HermitianDiagPolicy, Mat, TileCaluWorkspace, TileCholeskyWorkspace, TileMat,
    TileQrWorkspace, morton_encode, tile_calu, tile_calu_solve_in_place, tile_cholesky,
    tile_cholesky_in_place, tile_cholesky_solve_in_place, tile_qr, tile_qr_apply_qh,
    tile_qr_form_q, tile_qr_solve_in_place,
};

fn make_pool(lanes: usize) -> WorkScheduler {
    let mut policy = SchedulerPolicy::from_hardware(HardwareTopology::detect());
    policy.fast_lanes = lanes;
    WorkScheduler::with_policy(policy)
}

fn make_spd_f64(n: usize) -> Mat<f64> {
    let mut a = Mat::try_zeros(n, n).unwrap();

    for j in 0..n {
        for i in 0..n {
            let val = if i == j {
                (n as f64) * 1.2 + 5.0 + ((i % 7) as f64) * 0.3
            } else {
                let d = (i as f64 - j as f64).abs();
                (((i * 3 + j * 5) as f64 * 0.17).sin()) / (1.0 + d * 0.5)
            };
            a[(i, j)] = val;
        }
    }

    // Symmetrize strictly: A <- 0.5 * (A + A^T).
    for j in 0..n {
        for i in (j + 1)..n {
            let sym = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = sym;
            a[(j, i)] = sym;
        }
    }

    a
}

fn make_hpd_c64(n: usize) -> Mat<Complex64> {
    let mut a = Mat::try_zeros(n, n).unwrap();

    for i in 0..n {
        a[(i, i)] = Complex64::from_cartesian((n as f64) * 1.4 + 4.0, 0.0);

        for j in (i + 1)..n {
            let d = (j - i) as f64;
            let re = (((i * 7 + j * 3) as f64) * 0.11).cos() / (1.0 + d * 0.4);
            let im = (((i as isize * 5 - j as isize * 2) as f64) * 0.13).sin() / (1.0 + d * 0.4);
            a[(i, j)] = Complex64::from_cartesian(re, im);
            a[(j, i)] = Complex64::from_cartesian(re, -im);
        }
    }

    a
}

fn rel_residual_f64(a: &Mat<f64>, trans: ConjTrans, x: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let m = b.nrows();
    let k = x.nrows();
    let nrhs = b.ncols();
    let mut err_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for c in 0..nrhs {
        for r in 0..m {
            let mut ax = 0.0_f64;

            for j in 0..k {
                let aij = match trans {
                    ConjTrans::NoTrans => a[(r, j)],
                    ConjTrans::Trans | ConjTrans::ConjTrans => a[(j, r)],
                };
                ax += aij * x[(j, c)];
            }

            let d = ax - b[(r, c)];
            err_sq += d * d;
            b_sq += b[(r, c)] * b[(r, c)];
        }
    }

    err_sq.sqrt() / b_sq.sqrt().max(1.0)
}

fn rel_residual_c64(
    a: &Mat<Complex64>,
    trans: ConjTrans,
    x: &Mat<Complex64>,
    b: &Mat<Complex64>,
) -> f64 {
    let m = b.nrows();
    let k = x.nrows();
    let nrhs = b.ncols();
    let mut err_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for c in 0..nrhs {
        for r in 0..m {
            let mut ax = Complex64::from_cartesian(0.0, 0.0);

            for j in 0..k {
                let aij = match trans {
                    ConjTrans::NoTrans => a[(r, j)],
                    ConjTrans::Trans => a[(j, r)],
                    ConjTrans::ConjTrans => Complex64::from_cartesian(a[(j, r)].re, -a[(j, r)].im),
                };
                ax += aij * x[(j, c)];
            }

            let d = ax - b[(r, c)];
            err_sq += d.re * d.re + d.im * d.im;
            b_sq += b[(r, c)].re * b[(r, c)].re + b[(r, c)].im * b[(r, c)].im;
        }
    }

    err_sq.sqrt() / b_sq.sqrt().max(1.0)
}

#[test]
fn morton_tile_mat_roundtrip_z_order_and_edge_tiles() {
    // Verify 2D Morton Z-order codes on a 4x4 grid (row in even bits, col in odd bits).
    assert_eq!(morton_encode(0, 0), 0);
    assert_eq!(morton_encode(1, 0), 1);
    assert_eq!(morton_encode(0, 1), 2);
    assert_eq!(morton_encode(1, 1), 3);
    assert_eq!(morton_encode(2, 0), 4);
    assert_eq!(morton_encode(0, 2), 8);

    // Non-multiple dimensions (197 x 143 with 64 x 48 tiles).
    let mut src = Mat::try_zeros(197, 143).unwrap();

    for c in 0..143 {
        for r in 0..197 {
            src[(r, c)] = (r as f64) * 1000.0 + (c as f64);
        }
    }

    let mut tiled = TileMat::try_from_matrix_view(src.view(), 64, 48).unwrap();
    assert_eq!(tiled.shape(), (197, 143));
    assert_eq!(tiled.num_tile_rows(), 4);
    assert_eq!(tiled.num_tile_cols(), 3);
    assert_eq!(tiled.tile_shape(3, 2), (5, 47));

    // Morton order sequence must have strictly increasing Morton codes.
    let order = tiled.morton_order();

    for w in order.windows(2) {
        assert!(
            morton_encode(w[0].0 as u32, w[0].1 as u32)
                < morton_encode(w[1].0 as u32, w[1].1 as u32)
        );
    }

    assert_eq!(tiled.get(196, 142), Some(196_142.0));
    tiled.set(196, 142, -999.0).unwrap();
    assert_eq!(tiled.get(196, 142), Some(-999.0));
    tiled.set(196, 142, 196_142.0).unwrap();

    let back = tiled.try_to_mat().unwrap();
    assert_eq!(src, back);
}

#[test]
fn tile_cholesky_lower_upper_real_complex_seq_and_parallel_parity() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();

    // Real SPD with non-multiple edge tile (`n = 197, nb = 48`).
    let a = make_spd_f64(197);
    let mut b = Mat::try_zeros(197, 5).unwrap();

    for c in 0..5 {
        for r in 0..197 {
            b[(r, c)] = (((r * 7 + c * 11) as f64) * 0.09).sin();
        }
    }

    let mut ws = TileCholeskyWorkspace::<f64>::new();

    for side in [Side::Lower, Side::Upper] {
        // Compare against dense reference Cholesky.
        let mut ref_buf =
            gemmstone_core::MemBuffer::new(Cholesky::<f64>::factor_scratch_req(197, Executor::Seq));
        let chol_ref = Cholesky::factor(
            a.view(),
            side,
            Executor::Seq,
            gemmstone_core::MemStack::new(ref_buf.as_mut()),
        )
        .unwrap();

        for cur_exec in [Executor::Seq, exec] {
            let factor = tile_cholesky(a.view(), side, 48, cur_exec, &mut ws).unwrap();
            let mut x = b.clone();
            tile_cholesky_solve_in_place(&factor, side, x.view_mut(), cur_exec, &mut ws).unwrap();

            let res = rel_residual_f64(&a, ConjTrans::NoTrans, &x, &b);
            assert!(
                res <= 1e-12,
                "tile_cholesky {side:?} residual too large: {res:.3e}"
            );

            // Check factor triangle parity against dense `Cholesky`.
            let fmat = factor.try_to_mat().unwrap();
            let ref_mat = chol_ref.factors();
            let mut max_diff = 0.0_f64;

            for j in 0..197 {
                for i in 0..197 {
                    let in_tri = match side {
                        Side::Lower => i >= j,
                        Side::Upper => i <= j,
                    };

                    if in_tri {
                        max_diff = max_diff.max((fmat[(i, j)] - ref_mat[(i, j)]).abs());
                    }
                }
            }

            assert!(
                max_diff <= 1e-12,
                "tile_cholesky {side:?} factor diff vs Cholesky: {max_diff:.3e}"
            );
        }
    }

    // Complex64 HPD with both Lower and Upper on 4-lane parallel DAG.
    let ah = make_hpd_c64(145);
    let mut bh = Mat::try_zeros(145, 3).unwrap();

    for c in 0..3 {
        for r in 0..145 {
            bh[(r, c)] = Complex64::from_cartesian(
                ((r + c * 5) as f64 * 0.13).sin(),
                ((r * 2 + c) as f64 * 0.07).cos(),
            );
        }
    }

    let mut cws = TileCholeskyWorkspace::<Complex64>::new();

    for side in [Side::Lower, Side::Upper] {
        let mut tiled = TileMat::try_from_matrix_view(ah.view(), 40, 40).unwrap();
        tile_cholesky_in_place(
            &mut tiled,
            side,
            HermitianDiagPolicy::Strict,
            exec,
            &mut cws,
        )
        .unwrap();
        let mut xh = bh.clone();
        tile_cholesky_solve_in_place(&tiled, side, xh.view_mut(), exec, &mut cws).unwrap();

        let res = rel_residual_c64(&ah, ConjTrans::NoTrans, &xh, &bh);
        assert!(
            res <= 1e-12,
            "complex tile_cholesky {side:?} residual too large: {res:.3e}"
        );
    }
}

#[test]
fn tile_qr_square_tall_real_complex_seq_and_parallel_parity() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();

    // Tall rectangular real matrix (`m = 215, n = 149, nb = 48`).
    let m = 215usize;
    let n = 149usize;
    let mut a = Mat::try_zeros(m, n).unwrap();

    for j in 0..n {
        for i in 0..m {
            let diag_boost = if i == j { 4.0 } else { 0.0 };
            a[(i, j)] = diag_boost + (((i * 11 + j * 17 + 3) as f64) * 0.073).sin();
        }
    }

    let mut b = Mat::try_zeros(m, 4).unwrap();

    for c in 0..4 {
        for r in 0..m {
            b[(r, c)] = (((r * 3 + c * 19) as f64) * 0.061).cos();
        }
    }

    let mut ws = TileQrWorkspace::<f64>::new();

    for cur_exec in [Executor::Seq, exec] {
        let factors = tile_qr(a.view(), 48, cur_exec, &mut ws).unwrap();

        // 1. Form thin Q and verify ||Q^T Q - I|| <= 1e-12 and ||Q R - A|| / ||A|| <= 1e-12.
        let q = tile_qr_form_q(&factors, true, cur_exec, &mut ws).unwrap();
        let mut ortho_err = 0.0_f64;

        for j in 0..n {
            for i in 0..n {
                let mut dot = 0.0_f64;

                for r in 0..m {
                    dot += q[(r, i)] * q[(r, j)];
                }

                let target = if i == j { 1.0 } else { 0.0 };
                ortho_err = ortho_err.max((dot - target).abs());
            }
        }

        assert!(ortho_err <= 1e-12, "tile_qr Q^T Q - I = {ortho_err:.3e}");

        // Check Q * R == A.
        let r_mat = factors.tiles().try_to_mat().unwrap();
        let mut recon_sq = 0.0_f64;
        let mut a_sq = 0.0_f64;

        for j in 0..n {
            for i in 0..m {
                let mut sum = 0.0_f64;

                for k in 0..=j {
                    sum += q[(i, k)] * r_mat[(k, j)];
                }

                let d = sum - a[(i, j)];
                recon_sq += d * d;
                a_sq += a[(i, j)] * a[(i, j)];
            }
        }

        let recon_err = recon_sq.sqrt() / a_sq.sqrt();
        assert!(
            recon_err <= 1e-12,
            "tile_qr ||QR - A||/||A|| = {recon_err:.3e}"
        );

        // 2. Verify least-squares normal-equation optimality A^T (A X - B) = 0.
        let mut x_ls = b.clone();
        tile_qr_solve_in_place(&factors, x_ls.view_mut(), cur_exec, &mut ws).unwrap();

        let mut ne_err = 0.0_f64;

        for c in 0..4 {
            let mut resid = vec![0.0_f64; m];

            for i in 0..m {
                let mut ax = 0.0_f64;

                for j in 0..n {
                    ax += a[(i, j)] * x_ls[(j, c)];
                }

                resid[i] = ax - b[(i, c)];
            }

            for j in 0..n {
                let mut at_r = 0.0_f64;

                for i in 0..m {
                    at_r += a[(i, j)] * resid[i];
                }

                ne_err = ne_err.max(at_r.abs());
            }
        }

        assert!(
            ne_err <= 1e-11,
            "tile_qr normal equation optimality error = {ne_err:.3e}"
        );

        // 3. Verify tile_qr_apply_qh matches explicit Q^T * B.
        let mut qtb = b.clone();
        tile_qr_apply_qh(&factors, qtb.view_mut(), cur_exec, &mut ws).unwrap();
        let mut apply_err = 0.0_f64;

        for c in 0..4 {
            for j in 0..n {
                let mut dot = 0.0_f64;

                for i in 0..m {
                    dot += q[(i, j)] * b[(i, c)];
                }

                apply_err = apply_err.max((dot - qtb[(j, c)]).abs());
            }
        }

        assert!(
            apply_err <= 1e-12,
            "tile_qr_apply_qh error = {apply_err:.3e}"
        );
    }

    // Complex64 square tile_qr + solve on 4-lane parallel DAG.
    let cn = 135usize;
    let mut ca = Mat::try_zeros(cn, cn).unwrap();
    let mut cb = Mat::try_zeros(cn, 3).unwrap();

    for j in 0..cn {
        for i in 0..cn {
            let diag = if i == j { 3.5 } else { 0.0 };
            ca[(i, j)] = Complex64::from_cartesian(
                diag + (((i * 7 + j * 13) as f64) * 0.09).sin(),
                (((i as isize * 5 - j as isize * 11) as f64) * 0.07).cos(),
            );
        }
    }

    for c in 0..3 {
        for r in 0..cn {
            cb[(r, c)] = Complex64::from_cartesian(
                ((r + c * 3) as f64 * 0.11).sin(),
                ((r as isize * 2 - c as isize) as f64 * 0.05).cos(),
            );
        }
    }

    let mut cws = TileQrWorkspace::<Complex64>::new();
    let cfac = tile_qr(ca.view(), 40, exec, &mut cws).unwrap();
    let mut cx = cb.clone();
    tile_qr_solve_in_place(&cfac, cx.view_mut(), exec, &mut cws).unwrap();
    let cres = rel_residual_c64(&ca, ConjTrans::NoTrans, &cx, &cb);
    assert!(cres <= 1e-12, "complex tile_qr residual = {cres:.3e}");
}

#[test]
fn tile_calu_pivoting_real_complex_all_trans_seq_and_parallel() {
    let sched = make_pool(4);
    let exec = sched.fast_executor();

    // Anti-diagonal dominant matrix with ZEROS on the main diagonal (forces extensive global
    // tournament pivoting across every tile boundary!).
    let n = 197usize;
    let mut a = Mat::try_zeros(n, n).unwrap();

    for j in 0..n {
        for i in 0..n {
            if i == j {
                a[(i, j)] = 0.0;
            } else if i + j == n - 1 {
                a[(i, j)] = 15.0 + ((i % 9) as f64) * 0.5;
            } else {
                a[(i, j)] = (((i * 13 + j * 7 + 1) as f64) * 0.083).sin() * 0.25;
            }
        }
    }

    let mut b = Mat::try_zeros(n, 4).unwrap();

    for c in 0..4 {
        for r in 0..n {
            b[(r, c)] = (((r * 5 + c * 17) as f64) * 0.071).cos();
        }
    }

    let mut ws = TileCaluWorkspace::<f64>::new();

    for cur_exec in [Executor::Seq, exec] {
        let factors = tile_calu(a.view(), 48, cur_exec, &mut ws).unwrap();

        for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut x = b.clone();
            tile_calu_solve_in_place(&factors, trans, x.view_mut(), cur_exec, &mut ws).unwrap();
            let res = rel_residual_f64(&a, trans, &x, &b);
            assert!(res <= 1e-12, "tile_calu {trans:?} residual = {res:.3e}");
        }
    }

    // Complex64 anti-diagonal indefinite matrix on 4-lane parallel DAG across NoTrans / Trans /
    // ConjTrans.
    let cn = 141usize;
    let mut ca = Mat::try_zeros(cn, cn).unwrap();
    let mut cb = Mat::try_zeros(cn, 3).unwrap();

    for j in 0..cn {
        for i in 0..cn {
            if i == j {
                ca[(i, j)] = Complex64::from_cartesian(0.0, 0.0);
            } else if i + j == cn - 1 {
                ca[(i, j)] = Complex64::from_cartesian(12.0, -3.5);
            } else {
                ca[(i, j)] = Complex64::from_cartesian(
                    (((i * 7 + j * 11) as f64) * 0.09).sin() * 0.2,
                    (((i as isize * 3 - j as isize * 13) as f64) * 0.07).cos() * 0.2,
                );
            }
        }
    }

    for c in 0..3 {
        for r in 0..cn {
            cb[(r, c)] = Complex64::from_cartesian(
                ((r * 5 + c) as f64 * 0.11).sin(),
                ((r + c * 7) as f64 * 0.09).cos(),
            );
        }
    }

    let mut cws = TileCaluWorkspace::<Complex64>::new();
    let cfac = tile_calu(ca.view(), 40, exec, &mut cws).unwrap();

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut cx = cb.clone();
        tile_calu_solve_in_place(&cfac, trans, cx.view_mut(), exec, &mut cws).unwrap();
        let res = rel_residual_c64(&ca, trans, &cx, &cb);
        assert!(
            res <= 1e-12,
            "complex tile_calu {trans:?} residual = {res:.3e}"
        );
    }
}
