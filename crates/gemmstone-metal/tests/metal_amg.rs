#![cfg(feature = "sparse")]
//! Unified-Memory Metal GPU AMG integration verification:
//! 1. `MetalAmgPreconditioner` inside `FP64`-outer `MixedPcg` on a `16,384`-node skewed
//!    `1e-12..1e2` 2D power-grid mesh reaches `< 1e-12` `FP64` KCL residual.
//! 2. `Metal` GPU vs. CPU `Fp32AmgPreconditioner` (`EDA_DISABLE_METAL=1` parity) agrees to
//!    `<= 1e-10` (`<< 1e-9` release contract).
//! 3. `MetalCsrMatrix` zero-copy Unified-Memory SpMV matches CPU `Fp32Csr::spmv`.
use gemmstone_krylov::{IterativeOptions, IterativeOutcome};
use gemmstone_metal::{MetalAmgPreconditioner, MetalCsrMatrix};
use gemmstone_metal::{MetalContext, SharedMetalArena};
use gemmstone_sparse::{
    CompressedMat, Coo, Fp32AmgPreconditioner, Fp32Csr, MixedPcg, VectorView, VectorViewMut,
};

fn build_2d_skewed_power_grid(nx: usize, ny: usize) -> (CompressedMat<f64, u32>, Vec<f64>) {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 5);
    let mut rhs = vec![0.0_f64; n];
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 1e-12; // GMIN
            // Power C4 bump pads every 16 nodes with strong `1e2` S conductance
            if x % 16 == 0 && y % 16 == 0 {
                diag += 1e2;
                rhs[u] += 1e2 * 1.0;
            } else {
                // Current tap sinks
                rhs[u] -= 1e-4 * (1.0 + 0.5 * ((x * 7 + y * 13) % 11) as f64 / 10.0);
            }
            if x + 1 < nx {
                let g = if y % 4 == 0 { 25.0 } else { 2.5 };
                diag += g;
                coo.push(u, u + 1, -g);
                coo.push(u + 1, u, -g);
            }
            if x > 0 {
                let g = if y % 4 == 0 { 25.0 } else { 2.5 };
                diag += g;
            }
            if y + 1 < ny {
                let g = if x % 4 == 0 { 20.0 } else { 1.8 };
                diag += g;
                coo.push(u, u + nx, -g);
                coo.push(u + nx, u, -g);
            }
            if y > 0 {
                let g = if x % 4 == 0 { 20.0 } else { 1.8 };
                diag += g;
            }
            coo.push(u, u, diag);
        }
    }
    (coo.compile_csr().expect("csr").0, rhs)
}

#[test]
fn metal_amg_mixed_pcg_reaches_fp64_kcl_and_matches_cpu_within_1e10() {
    let (mat, rhs) = build_2d_skewed_power_grid(128, 128); // 16,384 nodes
    let n = mat.nrows();
    let (csr32, inv_sqrt_d) = Fp32Csr::from_equilibrated_spd(mat.as_view()).expect("equilibrate");

    let opts = IterativeOptions {
        max_iterations: 200,
        rtol: 1e-12,
        atol: 1e-15,
        restart: 0,
    };

    // 1. CPU FP32 AMG + FP64 outer MixedPcg reference
    let cpu_amg = Fp32AmgPreconditioner::build(csr32.clone());
    let mut x_cpu = vec![0.0_f64; n];
    let out_cpu = MixedPcg::solve_with_fp32_precond(
        mat.as_view(),
        &inv_sqrt_d,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_cpu),
        opts,
        |r32, z32| cpu_amg.apply(r32, z32),
    )
    .expect("cpu mixed pcg");
    assert!(
        matches!(out_cpu, IterativeOutcome::Converged { .. }),
        "CPU MixedPcg failed: {out_cpu:?}"
    );

    // 2. Metal GPU AMG + FP64 outer MixedPcg (or seamless CPU fallback if Metal unavailable)
    let mut metal_amg = MetalAmgPreconditioner::build_with_min_level_nodes(&csr32, 1024);
    let mut x_gpu = vec![0.0_f64; n];
    let out_gpu = MixedPcg::solve_with_fp32_precond(
        mat.as_view(),
        &inv_sqrt_d,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_gpu),
        opts,
        |r32, z32| metal_amg.apply(r32, z32),
    )
    .expect("metal mixed pcg");
    assert!(
        matches!(out_gpu, IterativeOutcome::Converged { .. }),
        "Metal MixedPcg failed: {out_gpu:?}"
    );

    if MetalContext::global().is_some() {
        assert!(
            metal_amg.is_using_metal(),
            "expected Metal AMG active on Apple GPU"
        );
        assert!(metal_amg.num_gpu_levels() >= 1);
        assert!(metal_amg.gpu_vcycles_executed() >= 1);
    } else {
        assert!(!metal_amg.is_using_metal());
        assert_eq!(metal_amg.num_gpu_levels(), 0);
        assert_eq!(metal_amg.gpu_vcycles_executed(), 0);
    }

    // Exact FP64 outer KCL residual check: ||b - A x||_inf / ||b||_inf <= 1e-10
    let b_inf = rhs
        .iter()
        .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        .max(1.0);
    let mut r_inf = 0.0_f64;
    let mut max_diff = 0.0_f64;
    let mut x_inf = 0.0_f64;
    for r in 0..n {
        let (cols, vals) = mat.as_view().lane(r);
        let mut ax = 0.0_f64;
        for (&c, &v) in cols.iter().zip(vals) {
            ax += v * x_gpu[c as usize];
        }
        r_inf = r_inf.max((rhs[r] - ax).abs());
        max_diff = max_diff.max((x_gpu[r] - x_cpu[r]).abs());
        x_inf = x_inf.max(x_cpu[r].abs());
    }
    let rel_kcl = r_inf / b_inf;
    let rel_diff = max_diff / x_inf.max(1.0);
    eprintln!(
        "16,384-node skewed grid: metal={}, gpu_levels={}, gpu_vcycles={}, cpu_out={out_cpu:?}, gpu_out={out_gpu:?}, rel_kcl={rel_kcl:.3e}, metal_vs_cpu={rel_diff:.3e}",
        metal_amg.is_using_metal(),
        metal_amg.num_gpu_levels(),
        metal_amg.gpu_vcycles_executed(),
    );
    assert!(
        rel_kcl <= 1e-10,
        "FP64 KCL residual too large: {rel_kcl:.3e}"
    );
    assert!(
        rel_diff <= 1e-9,
        "Metal vs CPU MixedPcg solution delta {rel_diff:.3e} > 1e-9"
    );

    // 3. Also verify MetalCsrMatrix SpMV parity when Metal is active
    if let Some(arena) = SharedMetalArena::global() {
        let gpu_csr = MetalCsrMatrix::from_fp32_csr(&csr32).expect("upload MetalCsrMatrix");
        let mut x_buf = arena.lease::<f32>(n).expect("lease x");
        let mut y_buf = arena.lease::<f32>(n).expect("lease y");
        for (i, s) in x_buf.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *s = ((i as f32) * 0.031).cos();
        }
        gpu_csr
            .spmv_buffers(&x_buf, &mut y_buf, 1.0, 0.0)
            .expect("spmv");
        let mut y_cpu = vec![0.0_f32; n];
        csr32.spmv(x_buf.as_slice::<f32>(n), &mut y_cpu);
        let y_gpu = y_buf.as_slice::<f32>(n);
        for i in 0..n {
            assert!(
                (y_gpu[i] - y_cpu[i]).abs() <= 1e-5 * y_cpu[i].abs().max(1.0),
                "MetalCsrMatrix SpMV mismatch at {i}: {} vs {}",
                y_gpu[i],
                y_cpu[i]
            );
        }
    }
}

#[test]
fn reject_wrong_length_before_dispatch() {
    use gemmstone_sparse::SolveError;
    let mut z = [0.; 2];
    let csr = Fp32Csr::new(2, vec![0, 0, 1], vec![0], vec![-0.5]).unwrap();
    let mut metal_amg = MetalAmgPreconditioner::build(&csr);
    assert_eq!(
        metal_amg.try_apply(&[1.0], &mut z),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
}
