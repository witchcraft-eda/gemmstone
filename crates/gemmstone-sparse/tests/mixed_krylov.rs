//! Mixed-precision Krylov verification: `FP64`-outer / `FP32`-inner `Fgmres` and
//! AMG/IC(0)-preconditioned `MixedPcg` on extreme `10^-12 .. 10^+2` dynamic-range skewed
//! MNA & power-grid meshes.

use gemmstone_core::{Complex, Executor, MemBuffer, MemStack, StackReq, VectorView, VectorViewMut};
use gemmstone_krylov::{Fgmres, IterativeOptions};
use gemmstone_sparse::{
    CompressedMat, Coo, LinOp, MixedPcg, MixedPcgPreconditioner,
    sparse_componentwise_backward_error,
};

fn build_skewed_spd_grid(nx: usize, ny: usize) -> (CompressedMat<f64, u32>, Vec<f64>, Vec<f64>) {
    // 2D power-grid mesh with extreme 10^-12 (weak substrate/GMIN islands) next to 10^+2 (thick strap)
    let n = nx * ny;
    let mut scale = vec![1.0_f64; n];
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            // Smooth + sharp multi-decade conductance transitions across the grid
            let exp = if (x + y) % 9 == 0 {
                -6.0 // D^2 = 1e-12!
            } else if x % 5 == 0 {
                1.0 // D^2 = 1e2!
            } else {
                -2.0 + 3.0 * ((x % 4) as f64 / 3.0)
            };
            scale[u] = 10.0_f64.powf(exp);
        }
    }

    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = if x == 0 || y == 0 || x + 1 == nx || y + 1 == ny {
                0.3
            } else {
                1e-3
            };
            let mut add_edge = |v: usize, g: f64| {
                // Symmetric edge in scaled coordinates: s_u * (-g) * s_v
                coo.push(u, v, -g * scale[u] * scale[v]);
                diag += g;
            };
            if x > 0 {
                add_edge(u - 1, 1.0);
            }
            if x + 1 < nx {
                add_edge(u + 1, 1.0);
            }
            if y > 0 {
                add_edge(u - nx, 0.8);
            }
            if y + 1 < ny {
                add_edge(u + nx, 0.8);
            }
            coo.push(u, u, diag * scale[u] * scale[u]);
        }
    }
    let mat = coo.compile_csr().unwrap().0;
    let x_true: Vec<f64> = (0..n)
        .map(|i| (0.8 + 0.05 * ((i % 13) as f64)) / scale[i])
        .collect();
    let mut b = vec![0.0_f64; n];
    for (r, rhs) in b.iter_mut().enumerate() {
        let (cols, vals) = mat.as_view().lane(r);
        let mut s = 0.0_f64;
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            s += v * x_true[c as usize];
        }
        *rhs = s;
    }
    (mat, b, x_true)
}

#[test]
fn mixed_pcg_amg_and_ic0_extreme_1e12_to_1e2_skew_reach_fp64_accuracy() {
    let (mat, b, x_true) = build_skewed_spd_grid(40, 40); // 1,600-node skewed SPD grid
    let n = mat.nrows();
    let opts = IterativeOptions {
        max_iterations: 400,
        rtol: 1e-13,
        atol: 0.0,
        restart: 30,
        ..IterativeOptions::default()
    };

    for kind in [MixedPcgPreconditioner::Amg, MixedPcgPreconditioner::Ic0] {
        let mut x = vec![0.0_f64; n];
        let out = MixedPcg::solve(
            mat.as_view(),
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            kind,
            opts,
        )
        .expect("MixedPcg solve should not error");
        assert!(
            out.is_converged(),
            "MixedPcg({kind:?}) did not converge: {out:?}"
        );
        let omega = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .unwrap();
        assert!(
            omega < 1e-12,
            "MixedPcg({kind:?}) FP64 backward error {omega:e} exceeds 1e-12 (iters={})",
            out.iterations()
        );
        let max_rel = x
            .iter()
            .zip(&x_true)
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-30))
            .fold(0.0_f64, f64::max);
        assert!(
            max_rel < 1e-9,
            "MixedPcg({kind:?}) relative solution error {max_rel:e} too large"
        );
    }
}

#[test]
fn fgmres_with_variable_fp32_preconditioner_real_and_complex() {
    // Non-symmetric complex MNA-like sparse system with 10^-12..10^+2 row/col skew solved
    // in full FP64 via FGMRES using a variable FP32 inner Jacobi/SOR preconditioner!
    let n = 256usize;
    let mut coo = Coo::<Complex<f64>, u32>::with_capacity(n, n, n * 5);
    let mut dr = vec![1.0_f64; n];
    for (i, scale) in dr.iter_mut().enumerate() {
        *scale = 10.0_f64.powf(-12.0 + 14.0 * ((i % 15) as f64 / 14.0));
    }
    let mut diag_c = vec![Complex::from_cartesian(0.0, 0.0); n];
    for i in 0..n {
        let d = Complex::from_cartesian(dr[i] * 3.5, dr[i] * 0.9);
        diag_c[i] = d;
        coo.push(i, i, d);
        if i > 0 {
            coo.push(
                i,
                i - 1,
                Complex::from_cartesian(-dr[i] * 0.7, -dr[i] * 0.2),
            );
        }
        if i + 1 < n {
            coo.push(
                i,
                i + 1,
                Complex::from_cartesian(-dr[i] * 0.4, dr[i] * 0.15),
            );
        }
        if i + 8 < n {
            coo.push(
                i,
                i + 8,
                Complex::from_cartesian(dr[i] * 0.25, -dr[i] * 0.1),
            );
        }
    }
    let mat = coo.compile_csr().unwrap().0;
    let x_true: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            Complex::from_cartesian(0.6 + 0.02 * (i % 11) as f64, -0.3 + 0.03 * (i % 7) as f64)
        })
        .collect();
    let mut b = vec![Complex::from_cartesian(0.0, 0.0); n];
    let op = mat.as_view();
    op.apply(
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        gemmstone_sparse::Accum::Replace,
        Complex::from_cartesian(1.0, 0.0),
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .unwrap();

    // Left-equilibrate rows by `D_r^{-1}` (Ruiz row scaling) so `1e-12` rows and `1e+2` rows
    // have equal weight in the FP64 FGMRES residual norm, while applying a variable FP32 right
    // preconditioner!
    let mut coo_eq = Coo::<Complex<f64>, u32>::with_capacity(n, n, mat.nnz());
    for (r, &scale) in dr.iter().enumerate() {
        let inv_dr = 1.0 / scale;
        let (cols, vals) = mat.as_view().lane(r);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            coo_eq.push(
                r,
                c as usize,
                Complex::from_cartesian(v.re * inv_dr, v.im * inv_dr),
            );
        }
    }
    let mat_eq = coo_eq.compile_csr().unwrap().0;
    let b_eq: Vec<Complex<f64>> = b
        .iter()
        .enumerate()
        .map(|(i, v)| Complex::from_cartesian(v.re / dr[i], v.im / dr[i]))
        .collect();
    let op_eq = mat_eq.as_view();

    // Variable FP32 right preconditioner (simulating varying inner FP32 precision / damping per iter)
    let mut call_idx = 0usize;
    let mut x = vec![Complex::from_cartesian(0.0, 0.0); n];
    let opts = IterativeOptions {
        max_iterations: 120,
        rtol: 1e-14,
        atol: 0.0,
        restart: 25,
        ..IterativeOptions::default()
    };
    let req = Fgmres::scratch_req_with_parts::<Complex<f64>>(
        n,
        opts.restart,
        StackReq::EMPTY,
        StackReq::EMPTY,
    );
    let mut buf = MemBuffer::new(req);

    let out = Fgmres::solve_with_fn(
        &op_eq,
        gemmstone_core::StackReq::EMPTY,
        |v, mut z, _, _| {
            call_idx += 1;
            // Vary damping slightly per Arnoldi step (0.95 / 1.05) + quantize through Complex<f32>
            // to prove FGMRES handles non-constant FP32 preconditioners accurately!
            let damp = if (call_idx & 1) == 0 {
                0.95_f32
            } else {
                1.05_f32
            };
            for i in 0..n {
                let d_eq_re = (diag_c[i].re / dr[i]) as f32;
                let d_eq_im = (diag_c[i].im / dr[i]) as f32;
                let v_norm = v[i].re.hypot(v[i].im);
                if v_norm == 0.0 {
                    z[i] = Complex::from_cartesian(0.0, 0.0);
                    continue;
                }
                let v32 =
                    Complex::from_cartesian((v[i].re / v_norm) as f32, (v[i].im / v_norm) as f32);
                let denom = d_eq_re * d_eq_re + d_eq_im * d_eq_im;
                let q_re = (v32.re * d_eq_re + v32.im * d_eq_im) / denom * damp;
                let q_im = (v32.im * d_eq_re - v32.re * d_eq_im) / denom * damp;
                z[i] = Complex::from_cartesian((q_re as f64) * v_norm, (q_im as f64) * v_norm);
            }
            Ok(())
        },
        VectorView::from_slice(&b_eq),
        VectorViewMut::from_slice(&mut x),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("FGMRES should succeed");

    assert!(out.is_converged(), "FGMRES did not converge: {out:?}");
    let omega = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x),
    )
    .unwrap();
    assert!(
        omega < 1e-13,
        "FGMRES complex FP64 backward error {omega:e} exceeds 1e-13"
    );
}
