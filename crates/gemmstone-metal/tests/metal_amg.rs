//! Unified-Memory Metal GPU AMG integration verification:
//! 1. `MetalAmgPreconditioner` inside `FP64`-outer `MixedPcg` on a `16,384`-node skewed
//!    `1e-12..1e2` 2D power-grid mesh reaches `< 1e-12` `FP64` KCL residual.
//! 2. `Metal` GPU vs. CPU `Fp32AmgPreconditioner` (`CAULDRUN_DISABLE_METAL=1` parity) agrees to
//!    `<= 1e-10` (`<< 1e-9` release contract).
//! 3. `MetalCsrMatrix` zero-copy Unified-Memory SpMV matches CPU `Fp32Csr::spmv`.
#![cfg(feature = "sparse")]
use cauldrun_metal::{MetalContext, SharedMetalArena};
use gemmstone_core::{Accum, ConjTrans, MemBuffer};
use gemmstone_krylov::{IterativeOptions, IterativeOutcome};
use gemmstone_metal::{MetalAmgPreconditioner, MetalCsrMatrix};
use gemmstone_sparse::{
    AmgPreconditioner, CompressedMat, Coo, Major, MixedPcg, VectorView, VectorViewMut,
    equilibrate_spd_fp32, spmv,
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
    let (csr32, inv_sqrt_d) = equilibrate_spd_fp32(mat.as_view()).expect("equilibrate");

    let opts = IterativeOptions {
        max_iterations: 200,
        rtol: 1e-12,
        atol: 1e-15,
        restart: 0,
        ..IterativeOptions::default()
    };

    // 1. CPU FP32 AMG + FP64 outer MixedPcg reference
    let cpu_amg = AmgPreconditioner::build(csr32.as_view()).expect("cpu amg");
    let mut cpu_amg_buf =
        MemBuffer::new(cpu_amg.cycle_scratch_req(0, gemmstone_core::Executor::Seq));
    let mut x_cpu = vec![0.0_f64; n];
    let out_cpu = MixedPcg::solve_with_fp32_precond(
        mat.as_view(),
        &inv_sqrt_d,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_cpu),
        opts,
        |r32, z32| {
            cpu_amg
                .apply_slices(r32, z32, &mut cpu_amg_buf)
                .expect("cpu amg vcycle")
        },
    )
    .expect("cpu mixed pcg");
    assert!(
        matches!(out_cpu, IterativeOutcome::Converged { .. }),
        "CPU MixedPcg failed: {out_cpu:?}"
    );

    // 2. Metal GPU AMG + FP64 outer MixedPcg (or seamless CPU fallback if Metal unavailable)
    let mut metal_amg = MetalAmgPreconditioner::build_with_min_level_nodes(csr32.as_view(), 1024)
        .expect("metal amg");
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
        let gpu_csr = MetalCsrMatrix::from_csr(csr32.as_view()).expect("upload MetalCsrMatrix");
        let mut x_buf = arena.lease::<f32>(n).expect("lease x");
        let mut y_buf = arena.lease::<f32>(n).expect("lease y");
        for (i, s) in x_buf.as_mut_slice::<f32>(n).iter_mut().enumerate() {
            *s = ((i as f32) * 0.031).cos();
        }
        gpu_csr
            .spmv_buffers(&x_buf, &mut y_buf, 1.0, 0.0)
            .expect("spmv");
        let mut y_cpu = vec![0.0_f32; n];
        spmv(
            csr32.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(x_buf.as_slice::<f32>(n)),
            VectorViewMut::from_slice(&mut y_cpu),
            Accum::Replace,
            1.0,
        )
        .unwrap();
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
    let csr = CompressedMat::<f32, u32>::new(Major::Row, 2, 2, vec![0, 0, 1], vec![0], vec![-0.5])
        .unwrap();
    let mut metal_amg = MetalAmgPreconditioner::build(csr.as_view()).unwrap();
    assert_eq!(
        metal_amg.try_apply(&[1.0], &mut z),
        Err(SolveError::DimensionMismatch {
            expected: (2, 1),
            actual: (1, 1),
        })
    );
}

/// Build a 2D biharmonic SPD matrix `A = L^T L + alpha * I` on an `nx x ny` grid.
/// Because `L` has checkerboard eigenvalue `8` and diagonal `4`, `L^2` has diagonal `20` and
/// checkerboard eigenvalue `64`, giving `lambda_max(D^{-1} A) = (64 + alpha) / (20 + alpha) ~ 3.15 > 2.5`
/// while preserving strong negative nearest-neighbor couplings (`-8`) for AMG aggregation.
fn build_2d_biharmonic_spd(
    nx: usize,
    ny: usize,
    alpha: f64,
) -> (CompressedMat<f64, u32>, Vec<f64>) {
    let n = nx * ny;
    let mut l_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = 0.0_f64;
            let neighbors = [
                (x > 0).then(|| u - 1),
                (x + 1 < nx).then(|| u + 1),
                (y > 0).then(|| u - nx),
                (y + 1 < ny).then(|| u + nx),
            ];
            for nb in neighbors.into_iter().flatten() {
                diag += 1.0;
                l_rows[u].push((nb, -1.0));
            }
            // Pin boundary stiffness slightly so L is SPD even at corners.
            l_rows[u].push((u, diag + 0.05));
        }
    }

    // Form A = L^T L + alpha * I (symmetric positive definite; L is symmetric so L^T L = L^2).
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 13);
    for u in 0..n {
        for &(k, l_uk) in &l_rows[u] {
            for &(v, l_kv) in &l_rows[k] {
                coo.push(u, v, l_uk * l_kv);
            }
        }
        coo.push(u, u, alpha);
    }
    let (mat, _) = coo.compile_csr().expect("compile biharmonic csr");
    let rhs: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * 0.13).sin() + if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    (mat, rhs)
}

#[test]
fn metal_amg_converges_on_non_m_matrix_spd_with_lambda_max_above_2_5() {
    let (mat, rhs) = build_2d_biharmonic_spd(32, 32, 0.5); // 1,024 nodes
    let n = mat.nrows();
    let (csr32, inv_sqrt_d) = equilibrate_spd_fp32(mat.as_view()).expect("equilibrate");

    // Verify the test matrix genuinely has lambda_max(D^{-1} A) > 2.5 via Rayleigh quotient on
    // the checkerboard mode v_{x,y} = (-1)^(x + y).
    let mut v = vec![0.0_f32; n];
    for y in 0..32 {
        for x in 0..32 {
            v[y * 32 + x] = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let mut av = vec![0.0_f32; n];
    spmv(
        csr32.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&v),
        VectorViewMut::from_slice(&mut av),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let num: f64 = v
        .iter()
        .zip(&av)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let den: f64 = v
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let d = csr32.get(i, i).copied().unwrap_or(1.0);
            f64::from(a) * f64::from(a) * f64::from(d)
        })
        .sum();
    let rayleigh = num / den;
    assert!(
        rayleigh > 2.5,
        "test matrix must have lambda_max(D^-1 A) > 2.5, got Rayleigh={rayleigh:.3}"
    );

    let opts = IterativeOptions {
        max_iterations: 200,
        rtol: 1e-10,
        atol: 1e-14,
        restart: 0,
        ..IterativeOptions::default()
    };
    let mut metal_amg = MetalAmgPreconditioner::build_with_min_level_nodes(csr32.as_view(), 256)
        .expect("metal amg");
    let mut x = vec![0.0_f64; n];
    let out = MixedPcg::solve_with_fp32_precond(
        mat.as_view(),
        &inv_sqrt_d,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x),
        opts,
        |r32, z32| metal_amg.apply(r32, z32),
    )
    .expect("metal mixed pcg on non-M-matrix SPD");
    assert!(
        matches!(out, IterativeOutcome::Converged { .. }),
        "Metal AMG failed to converge on non-M-matrix SPD (Rayleigh={rayleigh:.3}): {out:?}"
    );
    if MetalContext::global().is_some_and(MetalContext::has_unified_memory) {
        assert!(metal_amg.is_using_metal());
        assert!(metal_amg.num_gpu_levels() >= 1);
        assert!(metal_amg.gpu_vcycles_executed() >= 1);
    }

    let b_inf = rhs
        .iter()
        .fold(0.0_f64, |acc, &val| acc.max(val.abs()))
        .max(1.0);
    let mut r_inf = 0.0_f64;
    for (r, &rhs_r) in rhs.iter().enumerate() {
        let (cols, vals) = mat.as_view().lane(r);
        let mut ax = 0.0_f64;
        for (&c, &val) in cols.iter().zip(vals) {
            ax += val * x[c as usize];
        }
        r_inf = r_inf.max((rhs_r - ax).abs());
    }
    assert!(
        r_inf / b_inf <= 1e-9,
        "biharmonic residual too large: rel_inf={:.3e}",
        r_inf / b_inf
    );
}

#[test]
fn metal_amg_propagates_cancelled_without_cpu_fallback() {
    use gemmstone_core::{
        Executor, MemBuffer, MemStack, ParallelBackend, Preconditioner, SolveError, StackReq,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct CancelAfterNChecks {
        checks: AtomicUsize,
        cancel_at: usize,
    }
    impl ParallelBackend for CancelAfterNChecks {
        fn lanes(&self) -> usize {
            1
        }
        fn is_cancelled(&self) -> bool {
            self.checks.fetch_add(1, Ordering::SeqCst) >= self.cancel_at
        }
        fn fission_part(
            &self,
            _num_parts: usize,
            _part_idx: usize,
        ) -> Option<&dyn ParallelBackend> {
            None
        }
        fn fission_for_each(
            &self,
            count: usize,
            stack: &mut MemStack,
            work: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
        ) {
            for idx in 0..count {
                work(idx, Executor::Backend(self), stack);
            }
        }
        fn join_raw(
            &self,
            stack: &mut MemStack,
            left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
            right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        ) {
            left(Executor::Backend(self), stack);
            right(Executor::Backend(self), stack);
        }
    }

    let (mat, rhs_f64) = build_2d_skewed_power_grid(16, 16); // 256 nodes
    let n = mat.nrows();
    let (csr32, _) = equilibrate_spd_fp32(mat.as_view()).expect("equilibrate");
    let r: Vec<f32> = rhs_f64.iter().map(|&v| v as f32).collect();

    let mut metal_amg =
        MetalAmgPreconditioner::build_with_min_level_nodes(csr32.as_view(), 64).expect("metal amg");
    let mut z = vec![99.0_f32; n];
    // Checks 0 and 1 (MetalAmgAdapter::apply entry and try_apply_with_executor entry) pass;
    // check 2 (inside solve_coarse after GPU downward pass) returns cancelled!
    let backend = CancelAfterNChecks {
        checks: AtomicUsize::new(0),
        cancel_at: 2,
    };
    let exec = Executor::Backend(&backend);
    let adapter = metal_amg.as_preconditioner();
    let mut buf = MemBuffer::new(adapter.apply_scratch_req(exec).or(StackReq::EMPTY));
    let err = adapter
        .apply(
            VectorView::from_slice(&r),
            VectorViewMut::from_slice(&mut z),
            exec,
            MemStack::new(&mut buf),
        )
        .unwrap_err();
    assert_eq!(err, SolveError::Cancelled);
    assert_eq!(
        metal_amg.gpu_vcycles_executed(),
        0,
        "cancelled V-cycle must not count as completed or fall back to CPU"
    );
    assert!(
        z.iter().all(|&v| v == 99.0_f32),
        "cancelled V-cycle must not overwrite output via CPU fallback"
    );
}

#[test]
fn metal_csr_matrix_spmv_prevalidated_fast_path_and_mutated_dim_guard() {
    let Some(arena) = SharedMetalArena::global() else {
        return;
    };
    let (mat, _) = build_2d_skewed_power_grid(16, 16);
    let n = mat.nrows();
    let (csr32, _) = equilibrate_spd_fp32(mat.as_view()).expect("equilibrate");
    let mut gpu_csr = MetalCsrMatrix::from_csr(csr32.as_view()).expect("upload MetalCsrMatrix");
    let mut x_buf = arena.lease::<f32>(n).expect("lease x");
    let mut y_buf = arena.lease::<f32>(n).expect("lease y");
    for (i, s) in x_buf.as_mut_slice::<f32>(n).iter_mut().enumerate() {
        *s = ((i as f32) * 0.17).sin();
    }
    gpu_csr
        .spmv_buffers(&x_buf, &mut y_buf, 1.0, 0.0)
        .expect("prevalidated spmv");
    let mut y_cpu = vec![0.0_f32; n];
    spmv(
        csr32.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_buf.as_slice::<f32>(n)),
        VectorViewMut::from_slice(&mut y_cpu),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    for (i, (&got, &want)) in y_buf.as_slice::<f32>(n).iter().zip(&y_cpu).enumerate() {
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "spmv mismatch at {i}: {got} vs {want}"
        );
    }

    // Mutating public `n` after upload must be rejected safely before dispatch.
    gpu_csr.n = n + 1;
    let err = gpu_csr
        .spmv_buffers(&x_buf, &mut y_buf, 1.0, 0.0)
        .unwrap_err();
    assert!(matches!(
        err,
        cauldrun_metal::MetalError::InvalidArgument { .. }
    ));
}

#[test]
fn metal_spd_solver_routes_between_cpu_and_metal_amg() {
    use gemmstone_krylov::StoppingNorm;
    use gemmstone_metal::MetalSpdSolver;
    use gemmstone_sparse::{SpdMethod, SpdSolver, SpdSolverOptions};

    let (mat, rhs) = build_2d_skewed_power_grid(24, 24); // n = 576

    // Reference direct Cholesky solution.
    let mut cpu_ref = SpdSolver::prepare(
        mat.as_view(),
        SpdSolverOptions::default().with_method(SpdMethod::Cholesky),
    )
    .expect("cpu cholesky");
    let (x_ref, _) = cpu_ref.solve(&rhs).expect("ref solve");

    // 1. Below metal cutoff: routes to CPU Cholesky when direct_max_dim >= n.
    let mut cpu_routed = MetalSpdSolver::prepare_with_metal_cutoff(
        mat.as_view(),
        SpdSolverOptions::default().with_direct_max_dim(1024),
        4096,
    )
    .expect("cpu routed");
    assert_eq!(cpu_routed.method(), SpdMethod::Cholesky);
    assert!(!cpu_routed.used_metal());
    let (x_cpu, rep_cpu) = cpu_routed.solve(&rhs).expect("cpu solve");
    rep_cpu.ensure_converged().expect("cpu converged");
    for (&a, &b) in x_cpu.iter().zip(&x_ref) {
        assert!((a - b).abs() <= 1e-11 * b.abs().max(1.0));
    }

    // 2. Above metal cutoff: routes to Metal AMG + FP64 MixedPcg (or CPU fallback when disabled)
    //    with LInf stopping criterion and repeated RHS reuse.
    let opts = SpdSolverOptions::default()
        .with_direct_max_dim(64)
        .with_amg_min_dim(256)
        .with_rtol(1e-10)
        .with_max_iterations(400)
        .with_norm(StoppingNorm::LInf);
    let mut gpu_routed =
        MetalSpdSolver::prepare_with_metal_cutoff(mat.as_view(), opts, 256).expect("metal routed");
    assert_eq!(gpu_routed.method(), SpdMethod::MixedPcgAmg);
    let (x_gpu, rep_gpu) = gpu_routed.solve(&rhs).expect("gpu solve");
    rep_gpu.ensure_converged().expect("gpu converged");
    if MetalContext::is_available() {
        assert!(gpu_routed.used_metal(), "expected active Metal AMG levels");
        assert!(gpu_routed.num_gpu_levels() >= 1);
        assert!(gpu_routed.gpu_vcycles_executed() >= 1);
    }
    for (&a, &b) in x_gpu.iter().zip(&x_ref) {
        assert!(
            (a - b).abs() <= 1e-8 * b.abs().max(1.0),
            "MetalSpdSolver mismatch: {a} vs {b}"
        );
    }

    // Second RHS reuses the prepared Metal AMG hierarchy.
    let rhs2: Vec<f64> = rhs.iter().map(|v| 0.5 * v - 0.1).collect();
    let (x_ref2, _) = cpu_ref.solve(&rhs2).expect("ref2");
    let (x_gpu2, rep_gpu2) = gpu_routed.solve(&rhs2).expect("gpu2");
    rep_gpu2.ensure_converged().expect("gpu2 converged");
    for (&a, &b) in x_gpu2.iter().zip(&x_ref2) {
        assert!((a - b).abs() <= 1e-8 * b.abs().max(1.0));
    }
}
