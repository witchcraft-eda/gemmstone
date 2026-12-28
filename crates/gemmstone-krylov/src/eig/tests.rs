use super::EigenWhich;
use super::basis::{
    DetRng, basis_axpy_sub_tiled, basis_dot_conj_tiled, initialize_start_vector,
    scale_div_slice_real,
};
use super::ira::{krylov_schur_analyze_and_order, krylov_schur_lock_and_truncate};
use crate::norm2 as vec_norm2;
use alloc::{vec, vec::Vec};
use gemmstone_core::{Accum, Executor, LinOp, MemBuffer, MemStack, VectorView, VectorViewMut};
use gemmstone_matrix::Mat;

#[test]
fn krylov_schur_locking_preserves_exact_invariants_for_1x1_and_2x2_blocks() {
    let n = 40usize;
    let nev = 4usize;
    let m = 10usize;
    let tol = 1e-10_f64;

    // Well-separated 2x2 conjugate pair (18 +/- 6i) + separated real mode (11.0) + tightly
    // clustered remaining real modes so 18 +/- 6i and 11.0 converge and lock early while
    // the 4th eigenvalue requires multiple subsequent Krylov-Schur cycles!
    let a = Mat::from_fn(n, n, |i, j| {
        if i == 0 && j == 0 {
            18.0_f64
        } else if i == 0 && j == 1 {
            6.0
        } else if i == 1 && j == 0 {
            -6.0
        } else if i == 1 && j == 1 {
            18.0
        } else if i == 2 && j == 2 {
            11.0
        } else if i == j {
            3.0 - 0.04 * ((i - 3) as f64)
        } else if j == i + 1 && i >= 3 {
            0.25
        } else if i == j + 1 && j >= 3 {
            -0.12
        } else if i < 3 && j >= 3 && (i + j) % 5 == 0 {
            0.15
        } else {
            0.0
        }
    });

    let mut rng = DetRng::new(0x10c4_2222_abcd_0001);
    let mut v_basis = vec![0.0_f64; (m + 1) * n];
    let mut v_scratch = vec![0.0_f64; m * n];
    let mut w = vec![0.0_f64; n];
    let mut proj_buf = vec![0.0_f64; m];
    let mut h_mat = vec![0.0_f64; m * m];
    let mut op_buf = MemBuffer::new(a.apply_scratch_req(Executor::Seq));
    let dgks_eta = core::f64::consts::FRAC_1_SQRT_2;

    initialize_start_vector(None, n, &mut v_basis[0..n], &mut rng).unwrap();

    let mut locked = 0usize;
    let mut start_step = 0usize;
    let mut observed_locked_2x2 = false;
    let mut observed_locked_preserved = false;

    for _cycle in 0..80 {
        let mut beta_m = 0.0_f64;

        for j in start_step..m {
            a.view()
                .apply(
                    VectorView::from_slice(&v_basis[j * n..(j + 1) * n]),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    1.0,
                    Executor::Seq,
                    MemStack::new(&mut op_buf),
                )
                .unwrap();

            let w_norm = vec_norm2(&w);
            h_mat[j * m..j * m + j + 1].fill(0.0);

            let mut cur_norm = w_norm;
            let mut beta_next = 0.0_f64;

            for _pass in 0..3 {
                basis_dot_conj_tiled(
                    &v_basis,
                    n,
                    j + 1,
                    &w,
                    (1.0, 1.0),
                    cur_norm,
                    &mut proj_buf[..=j],
                )
                .unwrap();

                for i in 0..=j {
                    h_mat[j * m + i] += proj_buf[i];
                }

                basis_axpy_sub_tiled(&v_basis, n, j + 1, &proj_buf[..=j], &mut w);
                beta_next = vec_norm2(&w);

                if beta_next >= dgks_eta * cur_norm || beta_next <= f64::EPSILON * w_norm {
                    break;
                }

                cur_norm = beta_next;
            }

            if j + 1 < m {
                h_mat[j * m + (j + 1)] = beta_next;
                scale_div_slice_real(&w, beta_next, &mut v_basis[(j + 1) * n..(j + 2) * n]);
            } else {
                beta_m = beta_next;
                scale_div_slice_real(&w, beta_next, &mut v_basis[m * n..(m + 1) * n]);
            }
        }

        let h_norm = h_mat.iter().map(|x| x * x).sum::<f64>().sqrt().max(1.0);
        let mut step = krylov_schur_analyze_and_order(
            &h_mat,
            m,
            m,
            locked,
            nev,
            beta_m,
            h_norm,
            EigenWhich::LargestReal,
            false,
            tol,
        )
        .unwrap();

        if step.converged_count == nev {
            break;
        }

        let prev_locked = locked;
        let locked_v_snapshot = v_basis[..prev_locked * n].to_vec();
        let h_ref = &h_mat;
        let locked_t11_snapshot: Vec<f64> = (0..prev_locked)
            .flat_map(|c| (0..prev_locked).map(move |r| h_ref[c * m + r]))
            .collect();

        let k_total = krylov_schur_lock_and_truncate(
            &mut v_basis,
            &mut v_scratch,
            &mut h_mat,
            &mut step,
            n,
            m,
            nev,
            &mut locked,
            beta_m,
            h_norm,
            false,
            false,
            tol,
            &mut rng,
        )
        .unwrap()
        .unwrap();

        if locked >= 2 {
            observed_locked_2x2 = true;
        }

        // 1. Previously locked basis columns and T_11 are bit-for-bit untouched.
        if prev_locked > 0 {
            assert_eq!(&v_basis[..prev_locked * n], locked_v_snapshot.as_slice());

            let h_after = &h_mat;
            let t11_after: Vec<f64> = (0..prev_locked)
                .flat_map(|c| (0..prev_locked).map(move |r| h_after[c * m + r]))
                .collect();
            assert_eq!(t11_after, locked_t11_snapshot);
            observed_locked_preserved = true;
        }

        // 2. Sub-block H[locked..m, 0..locked] and residual row H[k_total, 0..locked] are 0.
        for c in 0..locked {
            for r in locked..m {
                assert_eq!(
                    h_mat[c * m + r],
                    0.0,
                    "nonzero below locked col {c} row {r}"
                );
            }
        }

        // 3. Exact Krylov-Schur relation ||A V_k - V_{k+1} H_bar||_F <= tol * ||H||.
        let mut ks_err_sq = 0.0_f64;

        for c in 0..k_total {
            a.view()
                .apply(
                    VectorView::from_slice(&v_basis[c * n..(c + 1) * n]),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    1.0,
                    Executor::Seq,
                    MemStack::new(&mut op_buf),
                )
                .unwrap();

            for r in 0..=k_total {
                let hrc = h_mat[c * m + r];
                let vr = &v_basis[r * n..(r + 1) * n];

                for row in 0..n {
                    w[row] -= hrc * vr[row];
                }
            }

            for &val in &w {
                ks_err_sq += val * val;
            }
        }

        let ks_err = ks_err_sq.sqrt();
        assert!(
            ks_err < 1e-8 * h_norm,
            "Krylov-Schur relation error too large after locking (locked={locked}): {ks_err:.3e}"
        );

        start_step = k_total;
    }

    assert!(
        observed_locked_2x2,
        "expected Krylov-Schur locking to lock converged 2x2/1x1 Schur blocks"
    );
    assert!(
        observed_locked_preserved,
        "expected locked columns to remain bit-for-bit untouched across subsequent cycles"
    );
}
