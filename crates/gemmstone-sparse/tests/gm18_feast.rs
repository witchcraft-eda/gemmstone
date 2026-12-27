//! Integration tests for Polizzi's `FEAST` contour-integral and shift-invert sparse eigensolvers.
#![cfg(feature = "dense")]

use cauldrun_scheduler::ThreadPool;
use gemmstone_core::{Arithmetic, Complex, Complex64, Executor, Magnitude, Side, SolveError};
use gemmstone_dense::{GeneralizedEigen, GeneralizedHermitianEigen, HermitianEigen, Mat};
use gemmstone_sparse::feast::{
    FeastContour, FeastOptions, ShiftInvertOptions, feast_general, feast_hermitian_generalized,
    shift_invert_eigenvalues,
};
use gemmstone_sparse::{BtfQzOptions, CompressedMat, CompressedView, Coo, btf_qz};

fn sparse_to_dense_f64(view: CompressedView<'_, f64, u32>) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(view.nrows(), view.ncols());

    for (r, c, &v) in view.iter() {
        out[(r, c)] = v;
    }

    out
}

fn sparse_to_dense_c64(view: CompressedView<'_, Complex64, u32>) -> Mat<Complex64> {
    let mut out = Mat::<Complex64>::zeros(view.nrows(), view.ncols());

    for (r, c, &v) in view.iter() {
        out[(r, c)] = v;
    }

    out
}

fn match_complex_spectra(computed: &[Complex64], expected: &[Complex64]) -> f64 {
    assert_eq!(
        computed.len(),
        expected.len(),
        "spectrum count mismatch: computed {} ({computed:?}) vs expected {} ({expected:?})",
        computed.len(),
        expected.len()
    );
    let mut used = vec![false; expected.len()];
    let mut max_diff = 0.0_f64;

    for &c in computed {
        let mut best_j = 0usize;
        let mut best_d = f64::INFINITY;

        for (j, &e) in expected.iter().enumerate() {
            if used[j] {
                continue;
            }

            let d = (c - e).abs();

            if d < best_d {
                best_d = d;
                best_j = j;
            }
        }

        used[best_j] = true;
        max_diff = max_diff.max(best_d);
    }

    max_diff
}

/// Build 2D `nx × ny` 5-point Dirichlet Laplacian `A` and SPD consistent mass matrix `B`.
fn build_2d_laplacian_and_mass(
    nx: usize,
    ny: usize,
) -> (CompressedMat<f64, u32>, CompressedMat<f64, u32>) {
    let n = nx * ny;
    let mut a_coo = Coo::<f64, u32>::new(n, n);
    let mut b_coo = Coo::<f64, u32>::new(n, n);

    for r in 0..ny {
        for c in 0..nx {
            let u = r * nx + c;
            a_coo.push(u, u, 4.0);
            b_coo.push(u, u, 1.0 + 0.05 * ((u % 5) as f64));

            if c + 1 < nx {
                let v = u + 1;
                a_coo.push(u, v, -1.0);
                a_coo.push(v, u, -1.0);
                b_coo.push(u, v, 0.08);
                b_coo.push(v, u, 0.08);
            }

            if r + 1 < ny {
                let v = u + nx;
                a_coo.push(u, v, -1.0);
                a_coo.push(v, u, -1.0);
                b_coo.push(u, v, 0.06);
                b_coo.push(v, u, 0.06);
            }
        }
    }

    let (a_csc, _) = a_coo.compile_csc().expect("laplacian csc");
    let (b_csr, _) = b_coo.compile_csr().expect("mass csr");
    (a_csc, b_csr)
}

/// Build a 2D complex Hermitian Peierls-phase (magnetic) Laplacian `A` and HPD complex mass `B`.
fn build_complex_hermitian_pencil(
    nx: usize,
    ny: usize,
) -> (CompressedMat<Complex64, u32>, CompressedMat<Complex64, u32>) {
    let n = nx * ny;
    let mut a_coo = Coo::<Complex64, u32>::new(n, n);
    let mut b_coo = Coo::<Complex64, u32>::new(n, n);

    for r in 0..ny {
        for c in 0..nx {
            let u = r * nx + c;
            a_coo.push(u, u, Complex64::new(4.2 + 0.04 * (u as f64), 0.0));
            b_coo.push(u, u, Complex64::new(1.5, 0.0));

            if c + 1 < nx {
                let v = u + 1;
                let phase = 0.27 * ((r + 1) as f64);
                let hop = Complex64::new(-phase.cos(), -phase.sin());
                a_coo.push(u, v, hop);
                a_coo.push(v, u, hop.conj());

                let b_hop = Complex64::new(0.08, 0.05);
                b_coo.push(u, v, b_hop);
                b_coo.push(v, u, b_hop.conj());
            }

            if r + 1 < ny {
                let v = u + nx;
                let hop = Complex64::new(-0.9, 0.25);
                a_coo.push(u, v, hop);
                a_coo.push(v, u, hop.conj());

                let b_hop = Complex64::new(0.06, -0.04);
                b_coo.push(u, v, b_hop);
                b_coo.push(v, u, b_hop.conj());
            }
        }
    }

    let (a_csc, _) = a_coo.compile_csc().expect("complex hermitian A");
    let (b_csc, _) = b_coo.compile_csc().expect("complex hermitian B");
    (a_csc, b_csc)
}

/// Build a 2D non-symmetric convection-diffusion sparse operator with complex eigenvalues.
fn build_convection_diffusion_2d(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);
    let beta_x = 1.6_f64;
    let beta_y = -1.2_f64;

    for r in 0..ny {
        for c in 0..nx {
            let u = r * nx + c;
            coo.push(u, u, 4.0 + 0.03 * ((u % 7) as f64));

            if c + 1 < nx {
                let v = u + 1;
                coo.push(u, v, -1.0 + beta_x);
                coo.push(v, u, -1.0 - beta_x);
            }

            if r + 1 < ny {
                let v = u + nx;
                coo.push(u, v, -1.0 + beta_y);
                coo.push(v, u, -1.0 - beta_y);
            }
        }
    }

    let (mat, _) = coo.compile_csc().expect("convection-diffusion csc");
    mat
}

/// Build a non-symmetric MNA circuit pole-zero pencil `(-G) x = s C x` with:
/// - RLC / transconductance dynamic blocks (complex conjugate and real finite poles),
/// - Purely resistive algebraic nodes and ideal voltage-source saddle rows (singular `C`!).
fn build_mna_singular_mass_pencil() -> (CompressedMat<f64, u32>, CompressedMat<f64, u32>) {
    // 4 stages × 6 variables + 2 algebraic coupler nodes = 26 unknowns.
    // Per stage: 3 dynamic capacitor/inductor nodes + 1 resistive node + 1 ideal VCVS saddle branch + 1 RC node.
    let num_stages = 4usize;
    let stage_dim = 6usize;
    let n = num_stages * stage_dim + 2;

    let mut g_coo = Coo::<f64, u32>::new(n, n);
    let mut c_coo = Coo::<f64, u32>::new(n, n);

    for s in 0..num_stages {
        let o = s * stage_dim;
        let f_scale = 1.0 + 0.35 * (s as f64);

        // Damped RLC resonator pair (o, o+1):
        //   G_00 v + i_L + g_c (v - v_alg) = 0,  C dv/dt
        //   -v + R_L i_L = 0,                    L di_L/dt
        g_coo.push(o, o, 0.6 * f_scale);
        g_coo.push(o, o + 1, 1.5 * f_scale);
        g_coo.push(o + 1, o, -1.5 * f_scale);
        g_coo.push(o + 1, o + 1, 0.5 * f_scale);
        c_coo.push(o, o, 1.0);
        c_coo.push(o + 1, o + 1, 1.0);

        // Extra dynamic RC node o+2 with unsymmetric transconductance gm from o:
        g_coo.push(o + 2, o + 2, 2.2 * f_scale);
        g_coo.push(o + 2, o, 0.45);
        g_coo.push(o, o + 2, -0.2);
        c_coo.push(o + 2, o + 2, 0.8);

        // Purely resistive algebraic node o+3 (zero row/col in C!):
        g_coo.push(o + 3, o + 3, 3.0);
        g_coo.push(o + 3, o, -0.5);
        g_coo.push(o, o + 3, -0.5);
        g_coo.push(o + 3, o + 2, -0.4);
        g_coo.push(o + 2, o + 3, -0.4);

        // Ideal voltage-source / constraint saddle pair (o+4, o+5) (zero diagonal in G & zero in C!):
        g_coo.push(o + 4, o + 4, 2.5);
        g_coo.push(o + 4, o + 2, -0.3);
        g_coo.push(o + 2, o + 4, -0.3);
        g_coo.push(o + 4, o + 5, 1.0);
        g_coo.push(o + 5, o + 4, 1.0);
        g_coo.push(o + 5, o + 1, -0.25);

        // Stage-to-stage coupling:
        if s + 1 < num_stages {
            let next = (s + 1) * stage_dim;
            g_coo.push(next, o + 2, -0.3);
            g_coo.push(o + 2, next, 0.15);
        }
    }

    // Two global resistive algebraic nodes (zero in C):
    let a_node0 = num_stages * stage_dim;
    let a_node1 = a_node0 + 1;
    g_coo.push(a_node0, a_node0, 4.0);
    g_coo.push(a_node0, 0, -0.6);
    g_coo.push(0, a_node0, -0.6);
    g_coo.push(a_node1, a_node1, 3.5);
    g_coo.push(a_node1, stage_dim, -0.5);
    g_coo.push(stage_dim, a_node1, -0.5);
    g_coo.push(a_node0, a_node1, -0.2);
    g_coo.push(a_node1, a_node0, -0.2);

    // Pencil is `A x = λ B x` with `A = -G`, `B = C` so `G x + λ C x = 0`.
    let (mut a_mat, _) = g_coo.compile_csc().expect("mna G csc");
    a_mat.scale(-1.0);
    let (b_mat, _) = c_coo.compile_csc().expect("mna C csc");
    (a_mat, b_mat)
}

#[test]
fn feast_hermitian_real_2d_laplacian_and_generalized_spd_oracle() {
    let (a_csc, b_csr) = build_2d_laplacian_and_mass(7, 7);
    let n = a_csc.nrows();
    let a_dense = sparse_to_dense_f64(a_csc.as_view());
    let b_dense = sparse_to_dense_f64(b_csr.as_view());

    // 1. Standard symmetric eigenproblem (B = None) including multiplicity-2 modes of 7x7 grid.
    let std_oracle = HermitianEigen::new(a_dense.view(), Side::Lower).expect("dense std oracle");
    let contour_std = FeastContour::RealInterval {
        lower: 0.7,
        upper: 2.35,
    };
    let expected_std: Vec<Complex64> = std_oracle
        .eigenvalues()
        .iter()
        .copied()
        .filter(|&lam| contour_std.contains(Complex64::new(lam, 0.0)))
        .map(|lam| Complex64::new(lam, 0.0))
        .collect();
    assert!(expected_std.len() >= 6, "expected multiple interior modes");

    // Overestimate subspace_dim intentionally (`m_0 = 20` for ~7-9 eigenvalues).
    let opts = FeastOptions::default()
        .with_subspace_dim(20)
        .with_quadrature_nodes(8)
        .with_rtol(1e-11);

    let res_std =
        feast_hermitian_generalized(a_csc.as_view(), None, contour_std, opts, Executor::Seq)
            .expect("feast standard hermitian");

    assert!(res_std.converged, "standard FEAST failed to converge");
    assert!(res_std.total_linear_solves > 0);
    assert_eq!(res_std.eigenvalues.len(), expected_std.len());
    assert_eq!(res_std.eigenvectors.shape(), (n, expected_std.len()));

    for &lam in &res_std.eigenvalues {
        assert_eq!(
            lam.im, 0.0,
            "Hermitian FEAST eigenvalue must have exact im == 0"
        );
    }

    for pair in res_std.eigenvalues.windows(2) {
        assert!(
            pair[0].re <= pair[1].re,
            "Hermitian eigenvalues must be sorted ascending"
        );
    }

    let max_diff_std = match_complex_spectra(&res_std.eigenvalues, &expected_std);
    let max_res_std = res_std.residuals.iter().copied().fold(0.0, f64::max);
    assert!(max_diff_std < 1e-11, "std eig diff = {max_diff_std:.3e}");
    assert!(max_res_std < 1e-11, "std max residual = {max_res_std:.3e}");

    // 2. Generalized symmetric-definite pencil (mixed CSC A + CSR B).
    let gen_oracle = GeneralizedHermitianEigen::new(a_dense.view(), b_dense.view(), Side::Lower)
        .expect("dense gen oracle");
    let contour_gen = FeastContour::RealInterval {
        lower: 0.9,
        upper: 2.6,
    };
    let expected_gen: Vec<Complex64> = gen_oracle
        .eigenvalues()
        .iter()
        .copied()
        .filter(|&lam| contour_gen.contains(Complex64::new(lam, 0.0)))
        .map(|lam| Complex64::new(lam, 0.0))
        .collect();
    assert!(expected_gen.len() >= 5);

    let res_gen = feast_hermitian_generalized(
        a_csc.as_view(),
        Some(b_csr.as_view()),
        contour_gen,
        opts,
        Executor::Seq,
    )
    .expect("feast generalized hermitian");

    assert!(res_gen.converged);
    assert_eq!(res_gen.eigenvalues.len(), expected_gen.len());
    let max_diff_gen = match_complex_spectra(&res_gen.eigenvalues, &expected_gen);
    let max_res_gen = res_gen.residuals.iter().copied().fold(0.0, f64::max);
    assert!(max_diff_gen < 1e-11, "gen eig diff = {max_diff_gen:.3e}");
    assert!(max_res_gen < 1e-11, "gen max residual = {max_res_gen:.3e}");

    // Verify unit 2-norm eigenvectors and mutual B-orthogonality across all extracted modes.
    let k_gen = res_gen.eigenvalues.len();

    for i in 0..k_gen {
        let mut norm_sq = 0.0_f64;

        for r in 0..n {
            norm_sq += res_gen.eigenvectors[(r, i)].abs_sq();
        }

        assert!((norm_sq.sqrt() - 1.0).abs() < 1e-12);

        for j in (i + 1)..k_gen {
            let mut dot_b = Complex64::new(0.0, 0.0);

            for r in 0..n {
                let mut bx_r = Complex64::new(0.0, 0.0);

                for c in 0..n {
                    let brc = b_dense[(r, c)];

                    if brc != 0.0 {
                        bx_r += res_gen.eigenvectors[(c, j)].scale(brc);
                    }
                }

                dot_b += res_gen.eigenvectors[(r, i)].conj() * bx_r;
            }

            assert!(
                dot_b.abs() < 1e-10,
                "eigenvectors {i} and {j} not B-orthogonal: |x_i^H B x_j| = {:.3e}",
                dot_b.abs()
            );
        }
    }

    // 3. 3D 4×4×4 Dirichlet Laplacian (n = 64, high multiplicities!) + f32 scalar path.
    let n3 = 64usize;
    let mut lap3_coo = Coo::<f32, u32>::new(n3, n3);

    for z in 0..4usize {
        for y in 0..4usize {
            for x in 0..4usize {
                let u = (z * 4 + y) * 4 + x;
                lap3_coo.push(u, u, 6.0_f32);

                if x + 1 < 4 {
                    lap3_coo.push(u, u + 1, -1.0_f32);
                    lap3_coo.push(u + 1, u, -1.0_f32);
                }

                if y + 1 < 4 {
                    lap3_coo.push(u, u + 4, -1.0_f32);
                    lap3_coo.push(u + 4, u, -1.0_f32);
                }

                if z + 1 < 4 {
                    lap3_coo.push(u, u + 16, -1.0_f32);
                    lap3_coo.push(u + 16, u, -1.0_f32);
                }
            }
        }
    }

    let (lap3_csc, _) = lap3_coo.compile_csc().expect("3D laplacian f32");
    let mut lap3_dense = Mat::<f64>::zeros(n3, n3);

    for (r, c, &v) in lap3_csc.iter() {
        lap3_dense[(r, c)] = f64::from(v);
    }

    let oracle_3d = HermitianEigen::new(lap3_dense.view(), Side::Lower).expect("3D oracle");
    let contour_3d = FeastContour::RealInterval {
        lower: 1.0,
        upper: 3.9,
    };
    let expected_3d: Vec<Complex64> = oracle_3d
        .eigenvalues()
        .iter()
        .copied()
        .filter(|&lam| contour_3d.contains(Complex64::new(lam, 0.0)))
        .map(|lam| Complex64::new(lam, 0.0))
        .collect();
    assert!(
        expected_3d.len() >= 8,
        "3D 4x4x4 grid has repeated modes in [1.0, 3.9]"
    );

    let res_3d = feast_hermitian_generalized(
        lap3_csc.as_view(),
        None,
        contour_3d,
        FeastOptions::default()
            .with_subspace_dim(expected_3d.len() + 8)
            .with_quadrature_nodes(8),
        Executor::Seq,
    )
    .expect("3D f32 feast");

    assert!(res_3d.converged);
    assert_eq!(res_3d.eigenvalues.len(), expected_3d.len());
    assert!(match_complex_spectra(&res_3d.eigenvalues, &expected_3d) < 1e-11);
    assert!(res_3d.residuals.iter().all(|&r| r < 1e-11));

    // 4. Empty interval strictly between eigenvalues (eigenvalues exist both below and above).
    let all_eigs = std_oracle.eigenvalues();
    let (gap_lo, gap_hi) = all_eigs
        .windows(2)
        .map(|w| (w[0], w[1]))
        .max_by(|a, b| (a.1 - a.0).total_cmp(&(b.1 - b.0)))
        .expect("largest spectral gap");
    let margin = 0.25 * (gap_hi - gap_lo);
    let empty_contour = FeastContour::RealInterval {
        lower: gap_lo + margin,
        upper: gap_hi - margin,
    };

    let res_empty = feast_hermitian_generalized(
        a_csc.as_view(),
        None,
        empty_contour,
        FeastOptions::default().with_subspace_dim(8),
        Executor::Seq,
    )
    .expect("feast empty interval");

    assert!(res_empty.converged);
    assert!(
        res_empty.eigenvalues.is_empty(),
        "expected 0 eigenvalues in gap [{}, {}], got {:?}",
        gap_lo + margin,
        gap_hi - margin,
        res_empty.eigenvalues
    );
}

#[test]
fn feast_hermitian_complex_generalized_pencil() {
    let (a_csc, b_csc) = build_complex_hermitian_pencil(6, 6);
    let a_dense = sparse_to_dense_c64(a_csc.as_view());
    let b_dense = sparse_to_dense_c64(b_csc.as_view());

    let oracle = GeneralizedHermitianEigen::new(a_dense.view(), b_dense.view(), Side::Lower)
        .expect("complex hermitian dense oracle");
    let contour = FeastContour::RealInterval {
        lower: 1.5,
        upper: 3.3,
    };
    let expected: Vec<Complex64> = oracle
        .eigenvalues()
        .iter()
        .copied()
        .filter(|&lam| contour.contains(Complex64::new(lam, 0.0)))
        .map(|lam| Complex64::new(lam, 0.0))
        .collect();
    assert!(expected.len() >= 5, "expected >= 5 complex hermitian modes");

    let opts = FeastOptions::default()
        .with_subspace_dim(expected.len() + 8)
        .with_quadrature_nodes(8)
        .with_rtol(1e-11);

    let res = feast_hermitian_generalized(
        a_csc.as_view(),
        Some(b_csc.as_view()),
        contour,
        opts,
        Executor::Seq,
    )
    .expect("complex hermitian feast");

    assert!(res.converged);
    assert_eq!(res.eigenvalues.len(), expected.len());
    assert!(res.eigenvalues.iter().all(|z| z.im == 0.0));

    let max_diff = match_complex_spectra(&res.eigenvalues, &expected);
    let max_res = res.residuals.iter().copied().fold(0.0, f64::max);
    assert!(max_diff < 1e-11, "complex hermitian diff = {max_diff:.3e}");
    assert!(max_res < 1e-11, "complex hermitian max res = {max_res:.3e}");

    // Also verify Ellipse contour on the complex Hermitian pencil.
    let ellipse = FeastContour::Ellipse {
        center: Complex64::new(2.4, 0.0),
        radius_re: 0.9,
        radius_im: 0.45,
        rotation_rad: 0.0,
    };
    let res_ellipse = feast_hermitian_generalized(
        a_csc.as_view(),
        Some(b_csc.as_view()),
        ellipse,
        FeastOptions::default_general().with_subspace_dim(expected.len() + 8),
        Executor::Seq,
    )
    .expect("complex hermitian ellipse feast");

    assert!(res_ellipse.converged);
    assert_eq!(res_ellipse.eigenvalues.len(), expected.len());
    assert!(match_complex_spectra(&res_ellipse.eigenvalues, &expected) < 1e-11);
}

#[test]
fn feast_parallel_executor_parity_with_seq() {
    let (a_csc, b_csr) = build_2d_laplacian_and_mass(6, 6);
    let contour = FeastContour::RealInterval {
        lower: 1.0,
        upper: 2.8,
    };
    let opts = FeastOptions::default()
        .with_subspace_dim(16)
        .with_quadrature_nodes(8);

    let pool = ThreadPool::new(4);
    let par_exec = pool.executor();

    let seq_res = feast_hermitian_generalized(
        a_csc.as_view(),
        Some(b_csr.as_view()),
        contour,
        opts,
        Executor::Seq,
    )
    .expect("seq hermitian feast");
    let par_res = feast_hermitian_generalized(
        a_csc.as_view(),
        Some(b_csr.as_view()),
        contour,
        opts,
        par_exec,
    )
    .expect("par hermitian feast");

    assert!(seq_res.converged && par_res.converged);
    assert_eq!(seq_res.eigenvalues.len(), par_res.eigenvalues.len());
    let herm_diff = match_complex_spectra(&par_res.eigenvalues, &seq_res.eigenvalues);
    assert!(
        herm_diff < 1e-13,
        "Hermitian seq vs par diff = {herm_diff:.3e}"
    );

    // Parallel parity on general non-Hermitian convection-diffusion as well.
    let cd = build_convection_diffusion_2d(6, 6);
    let circle = FeastContour::Circle {
        center: Complex64::new(4.0, 2.3),
        radius: 1.3,
    };
    let gen_opts = FeastOptions::default_general().with_subspace_dim(18);

    let seq_gen = feast_general(cd.as_view(), None, circle, gen_opts, Executor::Seq)
        .expect("seq general feast");
    let par_gen =
        feast_general(cd.as_view(), None, circle, gen_opts, par_exec).expect("par general feast");

    assert!(
        seq_gen.converged && par_gen.converged,
        "seq converged={} (iters={}, k={}, max_res={:.3e}), par converged={} (iters={}, k={}, max_res={:.3e})",
        seq_gen.converged,
        seq_gen.iterations,
        seq_gen.eigenvalues.len(),
        seq_gen.residuals.iter().copied().fold(0.0, f64::max),
        par_gen.converged,
        par_gen.iterations,
        par_gen.eigenvalues.len(),
        par_gen.residuals.iter().copied().fold(0.0, f64::max),
    );
    assert!(seq_gen.eigenvalues.len() >= 4);
    assert_eq!(seq_gen.eigenvalues.len(), par_gen.eigenvalues.len());
    let gen_diff = match_complex_spectra(&par_gen.eigenvalues, &seq_gen.eigenvalues);
    assert!(gen_diff < 1e-13, "General seq vs par diff = {gen_diff:.3e}");
}

#[test]
fn feast_general_non_hermitian_convection_diffusion_and_complex_cavity() {
    // 1. Real non-symmetric 2D convection-diffusion with complex spectrum.
    let cd = build_convection_diffusion_2d(6, 6);
    let cd_dense = sparse_to_dense_f64(cd.as_view());
    let eye = Mat::<f64>::identity(cd.nrows());
    let oracle = GeneralizedEigen::new(cd_dense.view(), eye.view()).expect("dense cd oracle");
    let all_eigs = oracle.finite_eigenvalues(1e-12);

    // Circle enclosing upper-plane complex eigenvalues.
    let circle = FeastContour::Circle {
        center: Complex64::new(4.0, 2.2),
        radius: 1.5,
    };
    let expected_circle: Vec<Complex64> = all_eigs
        .iter()
        .copied()
        .filter(|&z| circle.contains(z))
        .collect();
    assert!(
        expected_circle.len() >= 3,
        "expected >= 3 complex modes in circle, got {expected_circle:?}"
    );

    let opts = FeastOptions::default_general()
        .with_subspace_dim(expected_circle.len() + 8)
        .with_quadrature_nodes(16)
        .with_rtol(1e-11);

    let res_circle =
        feast_general(cd.as_view(), None, circle, opts, Executor::Seq).expect("cd circle feast");

    assert!(res_circle.converged);
    assert_eq!(res_circle.eigenvalues.len(), expected_circle.len());
    let diff_circle = match_complex_spectra(&res_circle.eigenvalues, &expected_circle);
    let max_res_circle = res_circle.residuals.iter().copied().fold(0.0, f64::max);
    assert!(diff_circle < 1e-11, "cd circle diff = {diff_circle:.3e}");
    assert!(
        max_res_circle < 1e-11,
        "cd circle res = {max_res_circle:.3e}"
    );

    // Rotated ellipse enclosing a different complex spectral slice.
    let ellipse = FeastContour::Ellipse {
        center: Complex64::new(4.0, -1.8),
        radius_re: 1.8,
        radius_im: 1.1,
        rotation_rad: 0.45,
    };
    let expected_ellipse: Vec<Complex64> = all_eigs
        .iter()
        .copied()
        .filter(|&z| ellipse.contains(z))
        .collect();
    assert!(expected_ellipse.len() >= 3);

    let res_ellipse = feast_general(
        cd.as_view(),
        None,
        ellipse,
        FeastOptions::default_general().with_subspace_dim(expected_ellipse.len() + 8),
        Executor::Seq,
    )
    .expect("cd rotated ellipse feast");

    assert!(res_ellipse.converged);
    assert_eq!(res_ellipse.eigenvalues.len(), expected_ellipse.len());
    let diff_ellipse = match_complex_spectra(&res_ellipse.eigenvalues, &expected_ellipse);
    let max_res_ellipse = res_ellipse.residuals.iter().copied().fold(0.0, f64::max);
    assert!(diff_ellipse < 1e-11, "cd ellipse diff = {diff_ellipse:.3e}");
    assert!(
        max_res_ellipse < 1e-11,
        "cd ellipse res = {max_res_ellipse:.3e}"
    );

    // 2. Complex non-Hermitian damped RF cavity generalized pencil.
    let n = 25usize;
    let mut a_coo = Coo::<Complex64, u32>::new(n, n);
    let mut b_coo = Coo::<Complex64, u32>::new(n, n);

    for i in 0..n {
        let diag_a = Complex64::new(3.0 + 0.15 * (i as f64), -0.4 - 0.04 * ((i % 5) as f64));
        a_coo.push(i, i, diag_a);
        b_coo.push(i, i, Complex64::new(1.2, 0.08 * ((i % 3) as f64)));

        if i + 1 < n {
            a_coo.push(i, i + 1, Complex64::new(-0.9, 0.2));
            a_coo.push(i + 1, i, Complex64::new(-0.7, -0.35));
            b_coo.push(i, i + 1, Complex64::new(0.05, 0.02));
            b_coo.push(i + 1, i, Complex64::new(0.04, -0.01));
        }

        if i + 5 < n {
            a_coo.push(i, i + 5, Complex64::new(-0.5, 0.1));
            a_coo.push(i + 5, i, Complex64::new(-0.6, 0.15));
        }
    }

    let (a_rf, _) = a_coo.compile_csc().expect("rf A");
    let (b_rf, _) = b_coo.compile_csc().expect("rf B");
    let rf_oracle = GeneralizedEigen::new(
        sparse_to_dense_c64(a_rf.as_view()).view(),
        sparse_to_dense_c64(b_rf.as_view()).view(),
    )
    .expect("rf dense oracle");
    let rf_all = rf_oracle.finite_eigenvalues(1e-12);

    let rf_contour = FeastContour::Circle {
        center: Complex64::new(3.5, -0.5),
        radius: 1.4,
    };
    let expected_rf: Vec<Complex64> = rf_all
        .iter()
        .copied()
        .filter(|&z| rf_contour.contains(z))
        .collect();
    assert!(expected_rf.len() >= 4, "expected >= 4 RF cavity modes");

    let res_rf = feast_general(
        a_rf.as_view(),
        Some(b_rf.as_view()),
        rf_contour,
        FeastOptions::default_general().with_subspace_dim(expected_rf.len() + 8),
        Executor::Seq,
    )
    .expect("rf cavity feast");

    assert!(res_rf.converged);
    assert_eq!(res_rf.eigenvalues.len(), expected_rf.len());
    assert!(match_complex_spectra(&res_rf.eigenvalues, &expected_rf) < 1e-11);
    assert!(res_rf.residuals.iter().all(|&r| r < 1e-11));

    // Empty complex contour far away from spectrum.
    let empty_rf = feast_general(
        a_rf.as_view(),
        Some(b_rf.as_view()),
        FeastContour::Circle {
            center: Complex64::new(-15.0, 10.0),
            radius: 1.0,
        },
        FeastOptions::default_general().with_subspace_dim(8),
        Executor::Seq,
    )
    .expect("empty rf feast");

    assert!(empty_rf.converged);
    assert!(empty_rf.eigenvalues.is_empty());
}

#[test]
fn feast_general_singular_mass_mna_circuit_pole_zero_pencil() {
    let (a_mna, b_mna) = build_mna_singular_mass_pencil();

    // Exact finite poles from sparse BTF-QZ oracle (which isolates all infinite algebraic modes).
    let oracle = btf_qz(
        a_mna.as_view(),
        b_mna.as_view(),
        BtfQzOptions::default(),
        Executor::Seq,
    )
    .expect("btf_qz oracle on MNA");
    let finite_poles = oracle.finite_eigenvalues(1e-11);
    assert_eq!(
        finite_poles.len(),
        12,
        "4 stages × 3 dynamic states = 12 finite poles"
    );

    // Circle enclosing the lower-frequency oscillatory complex poles near (-0.6, +2.0).
    let circle = FeastContour::Circle {
        center: Complex64::new(-0.8, 2.0),
        radius: 1.5,
    };
    let expected_circle: Vec<Complex64> = finite_poles
        .iter()
        .copied()
        .filter(|&z| circle.contains(z))
        .collect();
    assert!(
        expected_circle.len() >= 2,
        "expected >= 2 MNA poles in circle, all finite poles = {finite_poles:?}"
    );

    let res = feast_general(
        a_mna.as_view(),
        Some(b_mna.as_view()),
        circle,
        FeastOptions::default_general()
            .with_subspace_dim(expected_circle.len() + 6)
            .with_quadrature_nodes(16)
            .with_rtol(1e-11),
        Executor::Seq,
    )
    .expect("MNA singular-B feast_general");

    assert!(res.converged);
    assert_eq!(res.eigenvalues.len(), expected_circle.len());
    let diff = match_complex_spectra(&res.eigenvalues, &expected_circle);
    let max_res = res.residuals.iter().copied().fold(0.0, f64::max);
    assert!(diff < 1e-11, "MNA pole diff = {diff:.3e}");
    assert!(max_res < 1e-11, "MNA pole max residual = {max_res:.3e}");

    // Larger ellipse capturing ALL 12 finite poles simultaneously while annihilating all 14 infinite modes!
    let all_ellipse = FeastContour::Ellipse {
        center: Complex64::new(-3.5, 0.0),
        radius_re: 5.5,
        radius_im: 5.0,
        rotation_rad: 0.0,
    };
    let expected_all: Vec<Complex64> = finite_poles
        .iter()
        .copied()
        .filter(|&z| all_ellipse.contains(z))
        .collect();
    assert_eq!(expected_all.len(), 12);

    let res_all = feast_general(
        a_mna.as_view(),
        Some(b_mna.as_view()),
        all_ellipse,
        FeastOptions::default_general()
            .with_subspace_dim(18)
            .with_quadrature_nodes(16),
        Executor::Seq,
    )
    .expect("MNA all finite poles feast_general");

    assert!(res_all.converged);
    assert_eq!(res_all.eigenvalues.len(), 12);
    assert!(match_complex_spectra(&res_all.eigenvalues, &expected_all) < 1e-11);
    assert!(res_all.residuals.iter().all(|&r| r < 1e-11));
}

#[test]
fn shift_invert_targeted_eigenvalues_hermitian_and_mna() {
    // 1. Interior eigenvalues nearest real shift σ = 2.15 on 2D Laplacian generalized pencil.
    let (a_lap, b_lap) = build_2d_laplacian_and_mass(7, 7);
    let oracle = GeneralizedHermitianEigen::new(
        sparse_to_dense_f64(a_lap.as_view()).view(),
        sparse_to_dense_f64(b_lap.as_view()).view(),
        Side::Lower,
    )
    .expect("dense oracle");

    let shift_real = Complex64::new(2.15, 0.0);
    let mut all_lap: Vec<Complex64> = oracle
        .eigenvalues()
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    all_lap.sort_by(|a, b| (a - shift_real).abs().total_cmp(&(b - shift_real).abs()));
    let expected_lap = &all_lap[..5];

    let si_lap = shift_invert_eigenvalues(
        a_lap.as_view(),
        Some(b_lap.as_view()),
        shift_real,
        ShiftInvertOptions::default()
            .with_num_eigenvalues(5)
            .with_rtol(1e-11),
        Executor::Seq,
    )
    .expect("shift-invert laplacian");

    assert!(si_lap.converged);
    assert_eq!(si_lap.eigenvalues.len(), 5);
    assert!(match_complex_spectra(&si_lap.eigenvalues, expected_lap) < 1e-11);
    assert!(si_lap.residuals.iter().all(|&r| r < 1e-11));

    // 2. Complex target shift on singular-mass MNA circuit pencil!
    let (a_mna, b_mna) = build_mna_singular_mass_pencil();
    let mna_oracle = btf_qz(
        a_mna.as_view(),
        b_mna.as_view(),
        BtfQzOptions::default(),
        Executor::Seq,
    )
    .expect("mna btf_qz");
    let mut all_mna = mna_oracle.finite_eigenvalues(1e-11);
    let shift_mna = Complex64::new(-0.9, 2.1);
    all_mna.sort_by(|a, b| (a - shift_mna).abs().total_cmp(&(b - shift_mna).abs()));
    let expected_mna = &all_mna[..4];

    let si_mna = shift_invert_eigenvalues(
        a_mna.as_view(),
        Some(b_mna.as_view()),
        shift_mna,
        ShiftInvertOptions::default()
            .with_num_eigenvalues(4)
            .with_rtol(1e-11),
        Executor::Seq,
    )
    .expect("shift-invert MNA");

    assert!(si_mna.converged);
    assert_eq!(si_mna.eigenvalues.len(), 4);
    assert!(match_complex_spectra(&si_mna.eigenvalues, expected_mna) < 1e-11);
    assert!(si_mna.residuals.iter().all(|&r| r < 1e-11));
}

#[test]
fn feast_validation_and_error_handling() {
    let cd = build_convection_diffusion_2d(4, 4);
    let contour = FeastContour::RealInterval {
        lower: 1.0,
        upper: 5.0,
    };

    // Non-Hermitian matrix rejected by Hermitian FEAST.
    assert_eq!(
        feast_hermitian_generalized(
            cd.as_view(),
            None,
            contour,
            FeastOptions::default(),
            Executor::Seq,
        )
        .unwrap_err(),
        SolveError::NotHermitian
    );

    // Invalid contour bounds.
    assert!(matches!(
        FeastContour::RealInterval {
            lower: 3.0,
            upper: 3.0,
        }
        .validate(),
        Err(SolveError::InvalidOption {
            name: "contour",
            ..
        })
    ));
    assert!(matches!(
        FeastContour::Circle {
            center: Complex::ZERO,
            radius: 0.0,
        }
        .validate(),
        Err(SolveError::InvalidOption { name: "radius", .. })
    ));

    // Invalid options.
    assert!(matches!(
        FeastOptions::default().with_quadrature_nodes(1).validate(),
        Err(SolveError::InvalidOption {
            name: "quadrature_nodes",
            ..
        })
    ));
    assert!(matches!(
        ShiftInvertOptions::default()
            .with_num_eigenvalues(0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "num_eigenvalues",
            ..
        })
    ));
}

#[test]
fn feast_adaptive_subspace_expansion_recovers_all_modes_from_undersized_m0() {
    // 1. Hermitian real-symmetric generalized pencil: 7x7 Laplacian + mass has >= 6 interior
    //    eigenvalues, yet we deliberately start with an undersized `subspace_dim = 3`!
    let (a_csc, b_csr) = build_2d_laplacian_and_mass(7, 7);
    let gen_oracle = GeneralizedHermitianEigen::new(
        sparse_to_dense_f64(a_csc.as_view()).view(),
        sparse_to_dense_f64(b_csr.as_view()).view(),
        Side::Lower,
    )
    .expect("dense gen oracle");
    let contour_gen = FeastContour::RealInterval {
        lower: 0.9,
        upper: 2.6,
    };
    let expected_gen: Vec<Complex64> = gen_oracle
        .eigenvalues()
        .iter()
        .copied()
        .filter(|&lam| contour_gen.contains(Complex64::new(lam, 0.0)))
        .map(|lam| Complex64::new(lam, 0.0))
        .collect();
    assert!(
        expected_gen.len() >= 6,
        "need >= 6 interior modes to test expansion from m0=3"
    );

    let res_herm = feast_hermitian_generalized(
        a_csc.as_view(),
        Some(b_csr.as_view()),
        contour_gen,
        FeastOptions::default()
            .with_subspace_dim(3)
            .with_quadrature_nodes(8)
            .with_max_refinements(15)
            .with_rtol(1e-11),
        Executor::Seq,
    )
    .expect("adaptive Hermitian FEAST");

    assert!(
        res_herm.converged,
        "adaptive Hermitian FEAST did not converge"
    );
    assert_eq!(res_herm.eigenvalues.len(), expected_gen.len());
    assert!(match_complex_spectra(&res_herm.eigenvalues, &expected_gen) < 1e-11);
    assert!(res_herm.residuals.iter().all(|&r| r < 1e-11));

    // 2. General non-Hermitian singular-mass MNA pencil: ALL 12 finite poles inside ellipse,
    //    starting from deliberately undersized `subspace_dim = 4`!
    let (a_mna, b_mna) = build_mna_singular_mass_pencil();
    let oracle_mna = btf_qz(
        a_mna.as_view(),
        b_mna.as_view(),
        BtfQzOptions::default(),
        Executor::Seq,
    )
    .expect("mna btf_qz oracle");
    let all_ellipse = FeastContour::Ellipse {
        center: Complex64::new(-3.5, 0.0),
        radius_re: 5.5,
        radius_im: 5.0,
        rotation_rad: 0.0,
    };
    let expected_mna: Vec<Complex64> = oracle_mna
        .finite_eigenvalues(1e-11)
        .into_iter()
        .filter(|&z| all_ellipse.contains(z))
        .collect();
    assert_eq!(expected_mna.len(), 12);

    let res_mna = feast_general(
        a_mna.as_view(),
        Some(b_mna.as_view()),
        all_ellipse,
        FeastOptions::default_general()
            .with_subspace_dim(4)
            .with_quadrature_nodes(16)
            .with_max_refinements(15)
            .with_rtol(1e-11),
        Executor::Seq,
    )
    .expect("adaptive general FEAST on MNA");

    assert!(res_mna.converged, "adaptive general FEAST did not converge");
    assert_eq!(res_mna.eigenvalues.len(), 12);
    assert!(match_complex_spectra(&res_mna.eigenvalues, &expected_mna) < 1e-11);
    assert!(res_mna.residuals.iter().all(|&r| r < 1e-11));
}

#[test]
fn shift_invert_retains_sq_keep_across_restarts_and_handles_tight_subspace() {
    // 1. Larger 10x10 generalized Laplacian (n = 100) with small subspace_dim = 14 forcing
    //    multiple restarts so S*Q_keep retention measurably reduces total sparse triangular solves.
    let (a_lap, b_lap) = build_2d_laplacian_and_mass(10, 10);
    let oracle = GeneralizedHermitianEigen::new(
        sparse_to_dense_f64(a_lap.as_view()).view(),
        sparse_to_dense_f64(b_lap.as_view()).view(),
        Side::Lower,
    )
    .expect("10x10 dense oracle");

    let shift = Complex64::new(2.05, 0.0);
    let mut all_eigs: Vec<Complex64> = oracle
        .eigenvalues()
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    all_eigs.sort_by(|a, b| (a - shift).abs().total_cmp(&(b - shift).abs()));
    let expected = &all_eigs[..5];

    let max_subspace = 14usize;
    let res = shift_invert_eigenvalues(
        a_lap.as_view(),
        Some(b_lap.as_view()),
        shift,
        ShiftInvertOptions::default()
            .with_num_eigenvalues(5)
            .with_subspace_dim(max_subspace)
            .with_max_restarts(40)
            .with_rtol(1e-11),
        Executor::Seq,
    )
    .expect("shift-invert 10x10");

    assert!(res.converged);
    assert_eq!(res.eigenvalues.len(), 5);
    assert!(match_complex_spectra(&res.eigenvalues, expected) < 1e-11);
    assert!(res.residuals.iter().all(|&r| r < 1e-11));

    if res.iterations >= 2 {
        // Without S*Q_keep retention, `iterations` restarts would require `iterations * max_subspace`
        // solves; retaining `block_size = 9` vectors saves `9` solves on every restart after #1.
        let unretained_solves = res.iterations * max_subspace;
        assert!(
            res.total_linear_solves < unretained_solves,
            "expected S*Q_keep retention to reduce solves ({} vs unretained {})",
            res.total_linear_solves,
            unretained_solves
        );
    }

    // 2. Degenerate `subspace_dim == num_eigenvalues` still converges cleanly without stalling.
    let (a6, b6) = build_2d_laplacian_and_mass(6, 6);
    let oracle6 = GeneralizedHermitianEigen::new(
        sparse_to_dense_f64(a6.as_view()).view(),
        sparse_to_dense_f64(b6.as_view()).view(),
        Side::Lower,
    )
    .expect("6x6 oracle");
    let shift6 = Complex64::new(1.85, 0.0);
    let mut all6: Vec<Complex64> = oracle6
        .eigenvalues()
        .iter()
        .map(|&v| Complex64::new(v, 0.0))
        .collect();
    all6.sort_by(|a, b| (a - shift6).abs().total_cmp(&(b - shift6).abs()));
    let expected6 = &all6[..3];

    let res_tight = shift_invert_eigenvalues(
        a6.as_view(),
        Some(b6.as_view()),
        shift6,
        ShiftInvertOptions::default()
            .with_num_eigenvalues(3)
            .with_subspace_dim(3)
            .with_max_restarts(80)
            .with_rtol(1e-10),
        Executor::Seq,
    )
    .expect("tight subspace shift-invert");

    assert!(res_tight.converged);
    assert_eq!(res_tight.eigenvalues.len(), 3);
    assert!(match_complex_spectra(&res_tight.eigenvalues, expected6) < 1e-10);
}
