//! Integration tests for `GM27` strong-admissibility $O(N)$ $\mathcal{H}^2$-matrices
//! (`H2Matrix`, `H2ClusterTree`, `H2MatvecWorkspace`, `H2Preconditioner`):
//! - 2D `log r` and 3D `1/r` BEM kernels achieving `<= 1e-8` relative error vs exact direct sums.
//! - Complex 3D Helmholtz `exp(i k r) / r` kernel with `NoTrans`, `Trans`, and `ConjTrans`.
//! - Linear $O(N)$ memory and storage scaling verification across problem sizes.
//! - Preconditioned CG and GMRES convergence on a 3D $1/r$ BEM linear system using
//!   `H2Preconditioner` (`BlockJacobi` and `TwoLevelHierarchical`).

use gemmstone_core::{
    Accum, Complex64, ConjTrans, Executor, IdentityPreconditioner, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{Cg, Gmres, IterativeOptions};
use gemmstone_lowrank::{H2Matrix, H2Options, H2PrecondKind, H2PrecondOptions, H2Preconditioner};

/// Quasi-uniform points on the unit 3D sphere S^2 via golden-angle Fibonacci spiral (classic 3D
/// BEM surface discretization).
fn fibonacci_sphere_3d(n: usize) -> Vec<[f64; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut pts = Vec::with_capacity(n);

    for i in 0..n {
        let z = 1.0 - (2.0 * (i as f64) + 1.0) / (n as f64);
        let rho = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden_angle * (i as f64);
        pts.push([rho * phi.cos(), rho * phi.sin(), z]);
    }

    pts
}

/// Points on a 2D closed boundary curve (deformed ellipse) for 2D `log r` BEM tests.
fn boundary_curve_2d(n: usize) -> Vec<[f64; 2]> {
    (0..n)
        .map(|i| {
            let t = std::f64::consts::TAU * (i as f64) / (n as f64);
            let r = 1.0 + 0.25 * (3.0 * t).cos();
            [r * t.cos(), 0.8 * r * t.sin()]
        })
        .collect()
}

#[inline]
fn bem_3d_kernel(x: &[f64; 3], y: &[f64; 3], diag_val: f64) -> f64 {
    let dx = x[0] - y[0];
    let dy = x[1] - y[1];
    let dz = x[2] - y[2];
    let r2 = dx * dx + dy * dy + dz * dz;

    if r2 < 1e-24 {
        diag_val
    } else {
        1.0 / r2.sqrt()
    }
}

#[inline]
fn bem_2d_log_kernel(x: &[f64; 2], y: &[f64; 2], diag_val: f64) -> f64 {
    let dx = x[0] - y[0];
    let dy = x[1] - y[1];
    let r2 = dx * dx + dy * dy;

    if r2 < 1e-24 { diag_val } else { -0.5 * r2.ln() }
}

/// Exact direct $O(N)$ evaluation of `y_exact[row] = sum_j K(pts[row], pts[j]) * x[j]` on a set
/// of sampled rows (never materializes an `N × N` matrix!).
fn exact_sampled_rows_3d(pts: &[[f64; 3]], x: &[f64], rows: &[usize], diag_val: f64) -> Vec<f64> {
    rows.iter()
        .map(|&r| {
            let pr = &pts[r];
            let mut sum = 0.0_f64;

            for (c, pc) in pts.iter().enumerate() {
                sum += bem_3d_kernel(pr, pc, diag_val) * x[c];
            }

            sum
        })
        .collect()
}

#[test]
fn h2_2d_log_kernel_accuracy_and_unsymmetric_transpose() {
    let n = 640usize;
    let pts = boundary_curve_2d(n);
    let diag_val = 4.0_f64;
    let opts = H2Options::default()
        .with_leaf_size(24)
        .with_eta(0.85)
        .with_tol(1e-9)
        .with_max_rank(48);

    let h2 = H2Matrix::<f64>::from_kernel_proxy_2d(
        &pts,
        |a, b| bem_2d_log_kernel(a, b, diag_val),
        opts,
        Executor::Seq,
    )
    .unwrap();

    let stats = h2.stats();
    assert!(stats.num_far_blocks > 0);
    assert!(stats.total_entries < n * n);

    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin() + 0.3).collect();
    let y_h2 = h2.apply_alloc(&x, Executor::Seq).unwrap();

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for i in 0..n {
        let mut exact = 0.0_f64;

        for j in 0..n {
            exact += bem_2d_log_kernel(&pts[i], &pts[j], diag_val) * x[j];
        }

        let d = y_h2[i] - exact;
        err_sq += d * d;
        ref_sq += exact * exact;
    }

    let rel_err = (err_sq / ref_sq).sqrt();
    assert!(
        rel_err <= 1e-8,
        "2D log(r) H2Matrix relative error {rel_err:e} > 1e-8 (stats={stats:?})"
    );

    // Unsymmetric complex 3D kernel (Helmholtz-like with dipole drift) verifying NoTrans, Trans,
    // and ConjTrans against exact matrix-vector products.
    let n3 = 256usize;
    let pts3 = fibonacci_sphere_3d(n3);
    let k_wave = 1.2_f64;
    let kernel_c = |a: &[f64; 3], b: &[f64; 3]| -> Complex64 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();

        if r < 1e-12 {
            Complex64::new(6.0, 0.5)
        } else {
            let kr = k_wave * r;
            let asym = 1.0 + 0.15 * a[0] - 0.1 * b[2];
            Complex64::new(kr.cos() * asym / r, kr.sin() * asym / r)
        }
    };

    let h2_c = H2Matrix::<Complex64>::from_kernel_proxy_3d(
        &pts3,
        kernel_c,
        H2Options::default()
            .with_leaf_size(24)
            .with_eta(0.85)
            .with_tol(1e-9)
            .with_max_rank(64)
            .with_symmetric(false),
        Executor::Seq,
    )
    .unwrap();

    let xc: Vec<Complex64> = (0..n3)
        .map(|i| Complex64::new(((i as f64) * 0.31).cos(), ((i as f64) * 0.19).sin()))
        .collect();
    let mut ws = h2_c.create_workspace();

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut yc = vec![Complex64::new(0.0, 0.0); n3];
        h2_c.apply_into(
            trans,
            VectorView::from_slice(&xc),
            VectorViewMut::from_slice(&mut yc),
            Accum::Replace,
            Complex64::new(1.0, 0.0),
            &mut ws,
            Executor::Seq,
        )
        .unwrap();

        let mut e2 = 0.0_f64;
        let mut r2 = 0.0_f64;

        for i in 0..n3 {
            let mut exact = Complex64::new(0.0, 0.0);

            for j in 0..n3 {
                let kij = match trans {
                    ConjTrans::NoTrans => kernel_c(&pts3[i], &pts3[j]),
                    ConjTrans::Trans => kernel_c(&pts3[j], &pts3[i]),
                    ConjTrans::ConjTrans => kernel_c(&pts3[j], &pts3[i]).conj(),
                };
                exact += kij * xc[j];
            }

            let d = yc[i] - exact;
            e2 += d.re * d.re + d.im * d.im;
            r2 += exact.re * exact.re + exact.im * exact.im;
        }

        let rel = (e2 / r2).sqrt();
        assert!(
            rel <= 1e-8,
            "Complex unsymmetric 3D H2Matrix ({trans:?}) error {rel:e} > 1e-8"
        );
    }
}

#[test]
fn h2_3d_inverse_r_linear_scaling_and_sampled_row_accuracy() {
    let mut entries_per_dof = Vec::new();
    let mut max_ranks = Vec::new();

    // Keep debug test snappy while still testing deep O(N) trees (full 131k scaling runs in bench).
    let sizes: &[usize] = if cfg!(debug_assertions) {
        &[1024, 2048, 4096]
    } else {
        &[1024, 4096, 16384]
    };

    for &n in sizes {
        let pts = fibonacci_sphere_3d(n);
        let h_panel = (4.0 * std::f64::consts::PI / (n as f64)).sqrt();
        let diag_val = 2.0 / h_panel;

        let opts = H2Options::default()
            .with_leaf_size(24)
            .with_eta(1.0)
            .with_tol(1e-8)
            .with_max_rank(64);

        let h2 = H2Matrix::<f64>::from_kernel_proxy_3d(
            &pts,
            |a, b| bem_3d_kernel(a, b, diag_val),
            opts,
            Executor::Seq,
        )
        .unwrap();

        let stats = h2.stats();
        let epd = (stats.total_entries as f64) / (n as f64);
        entries_per_dof.push(epd);
        max_ranks.push(stats.max_rank);

        // Verify accuracy against exact O(N) direct row sums on 24 evenly spaced sample rows.
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin() + 0.25).collect();
        let y_h2 = h2.apply_alloc(&x, Executor::Seq).unwrap();
        let sample_rows: Vec<usize> = (0..24).map(|k| (k * n) / 24).collect();
        let y_exact = exact_sampled_rows_3d(&pts, &x, &sample_rows, diag_val);

        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;

        for (&row, &ex) in sample_rows.iter().zip(&y_exact) {
            let d = y_h2[row] - ex;
            err_sq += d * d;
            ref_sq += ex * ex;
        }

        let rel_err = (err_sq / ref_sq).sqrt();
        assert!(
            rel_err <= 1e-8,
            "3D 1/r H2Matrix (N={n}) sampled relative error {rel_err:e} > 1e-8 (stats={stats:?})"
        );
    }

    // Verify true linear O(N) storage scaling: entries/DOF at N=16384 must stay well within 1.4x
    // of N=4096 (and far below O(N^2) quadratic growth!).
    let growth_ratio = entries_per_dof[2] / entries_per_dof[1];
    assert!(
        growth_ratio <= 1.40,
        "Expected O(N) linear storage scaling (entries/DOF ratio <= 1.40), got {growth_ratio:.2}x (entries/DOF={entries_per_dof:?}, max_ranks={max_ranks:?})"
    );
}

#[test]
fn h2_preconditioned_cg_and_gmres_on_3d_bem_system() {
    let n = 1024usize;
    // Use a slender 3D BEM ellipsoid (aspect ratio 1:1:5) with panel-area self-integral diagonal
    // so the 1st-kind single-layer operator has meaningful geometric conditioning.
    let pts: Vec<[f64; 3]> = fibonacci_sphere_3d(n)
        .into_iter()
        .map(|p| [p[0], p[1], 5.0 * p[2]])
        .collect();
    let area = 4.0 * std::f64::consts::PI * 3.2 / (n as f64);
    let diag_val = 2.0 * (std::f64::consts::PI / area).sqrt();

    let h2 = H2Matrix::<f64>::from_kernel_proxy_3d(
        &pts,
        |a, b| bem_3d_kernel(a, b, diag_val) * area,
        H2Options::default()
            .with_leaf_size(32)
            .with_eta(0.85)
            .with_tol(1e-9)
            .with_max_rank(56),
        Executor::Seq,
    )
    .unwrap();

    // Smooth + oscillatory BEM right-hand side.
    let rhs: Vec<f64> = pts
        .iter()
        .enumerate()
        .map(|(i, p)| 1.0 + 0.7 * p[0] - 0.5 * p[1] * p[2] + 0.25 * ((i as f64) * 0.13).sin())
        .collect();
    let exec = Executor::Seq;
    let opts = IterativeOptions::default()
        .with_rtol(1e-8)
        .with_max_iterations(150);

    // 1. Unpreconditioned CG baseline.
    let id = IdentityPreconditioner::new(n);
    let mut x_id = vec![0.0_f64; n];
    let mut buf_id = MemBuffer::new(Cg::scratch_req(&h2, &id, exec));
    let out_id = Cg::solve_in_place(
        &h2,
        &id,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_id),
        opts,
        exec,
        MemStack::new(&mut buf_id),
    )
    .unwrap();
    assert!(out_id.is_converged());

    // 2. Leaf Block-Jacobi H2Preconditioner + CG.
    let pre_bj = H2Preconditioner::build(
        &h2,
        H2PrecondOptions::default().with_kind(H2PrecondKind::BlockJacobi),
        exec,
    )
    .unwrap();
    let mut x_bj = vec![0.0_f64; n];
    let mut buf_bj = MemBuffer::new(Cg::scratch_req(&h2, &pre_bj, exec));
    let out_bj = Cg::solve_in_place(
        &h2,
        &pre_bj,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_bj),
        opts,
        exec,
        MemStack::new(&mut buf_bj),
    )
    .unwrap();
    assert!(out_bj.is_converged());
    assert!(
        out_bj.iterations() < out_id.iterations(),
        "Expected H2 BlockJacobi ({}) < unpreconditioned CG ({})",
        out_bj.iterations(),
        out_id.iterations()
    );

    // 3. Two-Level Hierarchical H2Preconditioner + CG & GMRES.
    let pre_2l = H2Preconditioner::build(
        &h2,
        H2PrecondOptions::default().with_kind(H2PrecondKind::TwoLevelHierarchical {
            max_coarse_dim: 64,
            coarse_shift: 0.0,
        }),
        exec,
    )
    .unwrap();
    assert!(pre_2l.coarse_dim() > 0);

    let mut x_2l = vec![0.0_f64; n];
    let mut buf_2l = MemBuffer::new(Cg::scratch_req(&h2, &pre_2l, exec));
    let out_2l = Cg::solve_in_place(
        &h2,
        &pre_2l,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_2l),
        opts,
        exec,
        MemStack::new(&mut buf_2l),
    )
    .unwrap();
    assert!(out_2l.is_converged(), "2-level H2 CG failed: {out_2l:?}");
    assert!(
        out_2l.iterations() <= out_bj.iterations()
            && out_2l.iterations() * 3 <= out_id.iterations() * 2 + 6,
        "Expected 2-level H2 CG to significantly beat unpreconditioned CG, got 2L={} (BlockJacobi={}, unprecond={})",
        out_2l.iterations(),
        out_bj.iterations(),
        out_id.iterations()
    );

    let mut x_gmres = vec![0.0_f64; n];
    let mut buf_g = MemBuffer::new(Gmres::scratch_req(&h2, &pre_2l, 30, exec));
    let out_g = Gmres::solve_in_place(
        &h2,
        &pre_2l,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_gmres),
        IterativeOptions::default()
            .with_rtol(1e-8)
            .with_max_iterations(60)
            .with_restart(30),
        exec,
        MemStack::new(&mut buf_g),
    )
    .unwrap();
    assert!(out_g.is_converged(), "2-level H2 GMRES failed: {out_g:?}");

    // Verify all solutions agree closely.
    let diff: f64 = x_id
        .iter()
        .zip(&x_2l)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let xnorm: f64 = x_id.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(diff / xnorm <= 1e-6);
    assert_eq!(h2.nrows(), n);
}
