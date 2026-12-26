//! Comprehensive tests for `gemmstone-lowrank` across `f32`, `f64`, `Complex32`, and `Complex64`.
#![forbid(unsafe_code)]

use crate::{
    AcaOptions, Admissibility, ClusterTree, DeterministicRng, HMatrix, HMatrixLu, HMatrixOptions,
    HssMatrix, LowRankBlock, NystromApprox, NystromOptions, NystromPreconditioner, RandomizedSvd,
    RsvdOptions, aca_plus, aca_plus_matrix, randomized_range_finder, rsvd, rsvd_with_options,
};
use alloc::vec::Vec;
use core::cell::Cell;
use gemmstone_core::{
    Accum, Complex32, Complex64, ConjTrans, Elementary, Executor, Float, KernelScalar, LinOp,
    Magnitude, MemBuffer, MemStack, Preconditioner, SolveError,
};
use gemmstone_dense::{Svd, SvdJob};
use gemmstone_krylov::{Cg, Gmres, IterativeOptions, KrylovMethod};
use gemmstone_matrix::{Col, Mat};

fn apply_op<T: KernelScalar, O: LinOp<T>>(
    op: &O,
    trans: ConjTrans,
    x: &Col<T>,
    alpha: T,
) -> Col<T> {
    let (out_rows, _) = op.shape_for(trans);
    let mut y = Col::zeros(out_rows);
    let req = op.apply_scratch_req(Executor::Seq);
    let mut buf = MemBuffer::new(req);

    op.apply_trans(
        trans,
        x.view(),
        y.view_mut(),
        Accum::Replace,
        alpha,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .expect("LinOp apply_trans");

    y
}

fn rel_diff_mat<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
    let diff = a - b;
    let denom = a.norm_frobenius().to_f64();

    if denom == 0.0 {
        diff.norm_frobenius().to_f64()
    } else {
        diff.norm_frobenius().to_f64() / denom
    }
}

fn rel_diff_vec<T: KernelScalar>(a: &Col<T>, b: &Col<T>) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for i in 0..a.len() {
        let d = (a[i] - b[i]).abs().to_f64();
        let r = a[i].abs().to_f64();
        diff_sq += d * d;
        ref_sq += r * r;
    }

    let diff = Elementary::sqrt(diff_sq);
    let ref_norm = Elementary::sqrt(ref_sq);

    if ref_norm == 0.0 {
        diff
    } else {
        diff / ref_norm
    }
}

fn make_decaying_matrix<T: KernelScalar>(m: usize, n: usize, decay: f64, seed: u64) -> Mat<T> {
    let k = m.min(n);
    let mut rng = DeterministicRng::new(seed);
    let g_u = rng.gaussian_matrix::<T>(m, k).expect("g_u");
    let g_v = rng.gaussian_matrix::<T>(n, k).expect("g_v");

    let q_u = crate::util::thin_qr_q(g_u.view()).expect("q_u");
    let q_v = crate::util::thin_qr_q(g_v.view()).expect("q_v");

    let u_scaled = Mat::from_fn(m, k, |r, c| {
        let s = T::Real::from_f64(Elementary::powf(decay, c as f64));
        q_u[(r, c)].scale(s)
    });

    crate::util::gemm_alloc(
        u_scaled.view(),
        ConjTrans::NoTrans,
        q_v.view(),
        ConjTrans::ConjTrans,
        T::ONE,
    )
    .expect("decaying matrix")
}

fn make_bem_surface_3d(nx: usize, ny: usize) -> Vec<[f64; 3]> {
    // 3D curved conducting BEM ribbon / interconnect surface in R^3 (nx * ny panels).
    let mut pts = Vec::with_capacity(nx * ny);
    let sx = 12.0 / (nx.max(1) as f64);
    let sy = 0.8 / (ny.max(1) as f64);

    for iy in 0..ny {
        for ix in 0..nx {
            let x = (ix as f64) * sx;
            let y = (iy as f64) * sy;
            let z = 0.25 * Elementary::sin(0.5 * x) + 0.1 * Elementary::cos(y);
            pts.push([x, y, z]);
        }
    }

    pts
}

fn verify_linop_all_modes<T: KernelScalar, O: LinOp<T>>(
    op: &O,
    dense_ref: &Mat<T>,
    tol: f64,
    seed: u64,
) {
    let mut rng = DeterministicRng::new(seed);
    let alpha = if T::IS_REAL {
        T::from_real(T::Real::from_f64(-1.75))
    } else {
        T::from_real_imag(T::Real::from_f64(0.6), T::Real::from_f64(-0.8))
    };

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let (out_rows, in_cols) = op.shape_for(trans);
        let x = Col::from_fn(in_cols, |_| rng.next_gaussian::<T>());

        let y_op = apply_op(op, trans, &x, alpha);
        let y_ref = apply_op(&dense_ref.view(), trans, &x, alpha);
        let err = rel_diff_vec(&y_ref, &y_op);

        assert!(
            err < tol,
            "LinOp mismatch for {trans:?}: rel err {err:.3e} >= {tol:.3e} (out={out_rows}, in={in_cols})"
        );

        // Also check Accum::Add preserves existing contents.
        let y_init = Col::from_fn(out_rows, |_| rng.next_gaussian::<T>());
        let mut y_add = y_init.clone();
        let mut y_add_ref = y_init;
        let req = op.apply_scratch_req(Executor::Seq);
        let mut buf = MemBuffer::new(req);

        op.apply_trans(
            trans,
            x.view(),
            y_add.view_mut(),
            Accum::Add,
            alpha,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("Accum::Add op");

        let mut empty_buf = MemBuffer::new(gemmstone_core::StackReq::EMPTY);
        dense_ref
            .view()
            .apply_trans(
                trans,
                x.view(),
                y_add_ref.view_mut(),
                Accum::Add,
                alpha,
                Executor::Seq,
                MemStack::new(&mut empty_buf),
            )
            .expect("Accum::Add ref");

        let err_add = rel_diff_vec(&y_add_ref, &y_add);
        assert!(
            err_add < tol,
            "LinOp Accum::Add mismatch for {trans:?}: rel err {err_add:.3e} >= {tol:.3e}"
        );
    }
}

// ============================================================================
// RNG tests
// ============================================================================

#[test]
fn deterministic_rng_reproducibility_and_statistics() {
    let mut rng_a = DeterministicRng::new(42);
    let mut rng_b = DeterministicRng::new(42);

    for _ in 0..64 {
        assert_eq!(rng_a.next_u64(), rng_b.next_u64());
    }

    let mut rng = DeterministicRng::new(12345);
    let n = 4000usize;
    let mut real_sum = 0.0_f64;
    let mut real_sq = 0.0_f64;
    let mut cpx_sq = 0.0_f64;

    for _ in 0..n {
        let u = rng.next_uniform_open01();
        assert!(u > 0.0 && u <= 1.0);

        let g: f64 = rng.next_gaussian();
        real_sum += g;
        real_sq += g * g;

        let z: Complex64 = rng.next_gaussian();
        cpx_sq += z.abs_sq();
    }

    let real_mean = real_sum / (n as f64);
    let real_var = real_sq / (n as f64);
    let cpx_var = cpx_sq / (n as f64);

    assert!(real_mean.abs() < 0.08, "unexpected mean {real_mean}");
    assert!(
        (real_var - 1.0).abs() < 0.1,
        "unexpected real var {real_var}"
    );
    assert!(
        (cpx_var - 1.0).abs() < 0.1,
        "unexpected complex var {cpx_var}"
    );
}

// ============================================================================
// RSVD tests (f32, f64, Complex32, Complex64)
// ============================================================================

fn check_rsvd_for_scalar<T: KernelScalar>(tol_ratio: f64, linop_tol: f64) {
    let mat = make_decaying_matrix::<T>(200, 60, 0.55, 7);
    let target_rank = 14usize;

    let exact = Svd::new(mat.view(), SvdJob::Thin).expect("exact svd");
    let sv_exact = exact.singular_values();
    let tail_sq: f64 = sv_exact[target_rank..]
        .iter()
        .map(|s| {
            let v = s.to_f64();
            v * v
        })
        .sum();
    let best_err = Elementary::sqrt(tail_sq);

    let approx = rsvd(mat.view(), target_rank).expect("rsvd");
    let recon = approx.reconstruct();
    let rsvd_err = (&mat - &recon).norm_frobenius().to_f64();

    assert_eq!(approx.rank(), target_rank);
    assert_eq!(approx.u().shape(), (200, target_rank));
    assert_eq!(approx.vt().shape(), (target_rank, 60));
    assert!(
        rsvd_err <= best_err * tol_ratio + 1e-5,
        "rsvd error {rsvd_err:.3e} exceeded optimal {best_err:.3e} * {tol_ratio}"
    );

    // Matrix-free LinOp path must produce matching singular values and accuracy.
    let op_view = mat.view();
    let approx_op =
        RandomizedSvd::compute_op(&op_view, RsvdOptions::new(target_rank)).expect("compute_op");
    let recon_op = approx_op.reconstruct();
    let err_op = rel_diff_mat(&recon, &recon_op);
    assert!(
        err_op < linop_tol,
        "dense vs op rsvd mismatch: {err_op:.3e}"
    );

    // Verify LinOp application (NoTrans, Trans, ConjTrans) matches recon.
    verify_linop_all_modes(&approx, &recon, linop_tol, 99);

    // Verify adaptive tolerance truncation drops small singular values.
    let opts_tol = RsvdOptions::new(30).with_tolerance(Some(1e-3));
    let adaptive = rsvd_with_options(mat.view(), opts_tol).expect("adaptive rsvd");
    let sv_ad = adaptive.singular_values();
    assert!(adaptive.rank() >= 1 && adaptive.rank() < 30);
    assert!(sv_ad[adaptive.rank() - 1].to_f64() > 1e-3 * sv_ad[0].to_f64());

    // Verify range finder orthonormality Q^H Q = I.
    let q = randomized_range_finder(mat.view(), RsvdOptions::new(10)).expect("range finder");
    let qtq = crate::util::gemm_alloc(
        q.view(),
        ConjTrans::ConjTrans,
        q.view(),
        ConjTrans::NoTrans,
        T::ONE,
    )
    .expect("q^H q");
    let eye = Mat::<T>::identity(q.ncols());
    assert!(rel_diff_mat(&eye, &qtq) < linop_tol);
}

#[test]
fn rsvd_all_scalars_tall_skinny_and_matrix_free() {
    check_rsvd_for_scalar::<f32>(1.5, 1e-4);
    check_rsvd_for_scalar::<f64>(1.25, 1e-11);
    check_rsvd_for_scalar::<Complex32>(1.5, 1e-4);
    check_rsvd_for_scalar::<Complex64>(1.25, 1e-11);
}

#[test]
fn rsvd_wide_and_edge_cases() {
    let wide = make_decaying_matrix::<Complex64>(40, 120, 0.5, 31);
    let approx = rsvd(wide.view(), 12).expect("wide rsvd");
    let err = rel_diff_mat(&wide, &approx.reconstruct());

    assert_eq!(approx.shape(), (40, 120));
    assert_eq!(approx.rank(), 12);
    assert!(err < 1e-3, "wide rsvd error {err:.3e}");

    let zero = Mat::<f64>::zeros(10, 8);
    let z_rsvd = rsvd_with_options(zero.view(), RsvdOptions::new(4).with_tolerance(Some(1e-6)))
        .expect("zero rsvd");
    assert_eq!(z_rsvd.rank(), 0);
    assert_eq!(z_rsvd.reconstruct(), zero);

    let empty = Mat::<f64>::zeros(0, 5);
    let e_rsvd = rsvd(empty.view(), 3).expect("empty rsvd");
    assert_eq!(e_rsvd.rank(), 0);
    assert_eq!(e_rsvd.shape(), (0, 5));
}

// ============================================================================
// Nyström & NystromPreconditioner tests (f32, f64, Complex32, Complex64)
// ============================================================================

fn make_rbf_psd_matrix<T: KernelScalar>(n: usize, length_scale: f64) -> Mat<T> {
    let inv_2l2 = 0.5 / (length_scale * length_scale);

    Mat::from_fn(n, n, |i, j| {
        let xi = (i as f64) / ((n - 1).max(1) as f64);
        let xj = (j as f64) / ((n - 1).max(1) as f64);
        let diff = xi - xj;
        let k_val = Elementary::exp(-(diff * diff) * inv_2l2);

        if T::IS_REAL {
            T::from_real(T::Real::from_f64(k_val))
        } else {
            // Unitary phase similarity D K D^H preserves exact Hermitian PSD spectrum.
            let phase = 2.0 * diff;
            let (sin_p, cos_p) = Elementary::sin_cos(phase);
            T::from_real_imag(
                T::Real::from_f64(k_val * cos_p),
                T::Real::from_f64(k_val * sin_p),
            )
        }
    })
}

fn check_nystrom_for_scalar<T: KernelScalar>(approx_tol: f64, linop_tol: f64, cg_tol: f64) {
    let n = 96usize;
    let kernel = make_rbf_psd_matrix::<T>(n, 0.25);
    let opts = NystromOptions::new(16).with_oversampling(10);

    let approx = NystromApprox::compute(kernel.view(), opts).expect("nystrom compute");
    let recon = approx.reconstruct();
    let rel_err = rel_diff_mat(&kernel, &recon);

    assert!(approx.rank() > 0 && approx.rank() <= 16);
    assert!(
        rel_err < approx_tol,
        "Nystrom reconstruction err {rel_err:.3e} >= {approx_tol:.3e}"
    );

    // Check matrix-free path matches dense path.
    let k_view = kernel.view();
    let approx_op = NystromApprox::compute_op(&k_view, opts).expect("nystrom compute_op");
    assert!(rel_diff_mat(&recon, &approx_op.reconstruct()) < linop_tol);

    // Verify LinOp on NystromApprox.
    verify_linop_all_modes(&approx, &recon, linop_tol, 105);

    // Build SPD system (K + mu * I) and NystromPreconditioner.
    let mu = T::Real::from_f64(1e-2);
    let mut shifted = kernel.clone();

    for i in 0..n {
        shifted[(i, i)] += T::from_real(mu);
    }

    let precond = NystromPreconditioner::from_approx(approx, mu).expect("nystrom preconditioner");

    // Verify preconditioner is strictly HPD via random quadratic forms x^H P x > 0.
    let mut rng = DeterministicRng::new(77);
    let x = Col::from_fn(n, |_| rng.next_gaussian::<T>());
    let mut px = Col::zeros(n);
    let mut buf = MemBuffer::new(precond.apply_scratch_req(Executor::Seq));

    precond
        .apply(
            x.view(),
            px.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("precond apply");

    let mut quad = T::ZERO;

    for i in 0..n {
        quad += x[i].conj() * px[i];
    }

    assert!(
        quad.real().to_f64() > 0.0,
        "preconditioner not positive: {quad:?}"
    );
    assert!(
        quad.imag().abs().to_f64() < linop_tol * quad.real().to_f64() + 1e-5,
        "preconditioner not Hermitian: {quad:?}"
    );

    // Solve (K + mu I) u = b using preconditioned CG and verify very fast convergence.
    let b = Col::from_fn(n, |_| rng.next_gaussian::<T>());
    let plan = Cg::new()
        .rtol(T::Real::from_f64(cg_tol))
        .max_iterations(30)
        .prepare(&shifted, &precond)
        .expect("prepare cg");
    let sol = plan.solve(b.view()).expect("preconditioned CG converged");

    let ax = &shifted * &sol;
    let res = rel_diff_vec(&b, &ax);
    assert!(res < cg_tol * 5.0, "CG residual {res:.3e}");
}

#[test]
fn nystrom_and_preconditioner_all_scalars() {
    check_nystrom_for_scalar::<f32>(1e-4, 1e-4, 1e-4);
    check_nystrom_for_scalar::<f64>(1e-8, 1e-11, 1e-10);
    check_nystrom_for_scalar::<Complex32>(1e-4, 1e-4, 1e-4);
    check_nystrom_for_scalar::<Complex64>(1e-8, 1e-11, 1e-10);
}

#[test]
fn nystrom_handles_rank_deficient_psd_with_zero_shift() {
    let n = 48usize;
    let r = 6usize;
    let mut rng = DeterministicRng::new(2026);
    let f = rng.gaussian_matrix::<Complex64>(n, r).expect("factor");
    let psd = crate::util::gemm_alloc(
        f.view(),
        ConjTrans::NoTrans,
        f.view(),
        ConjTrans::ConjTrans,
        Complex64::ONE,
    )
    .expect("psd");

    // Request larger rank than true rank with explicit zero shift -> triggers automatic boost!
    let opts = NystromOptions::new(12)
        .with_oversampling(6)
        .with_shift(Some(0.0));
    let approx =
        NystromApprox::compute(psd.view(), opts).expect("stabilized rank-deficient nystrom");
    let err = rel_diff_mat(&psd, &approx.reconstruct());

    assert!(err < 1e-10, "rank-deficient Nystrom err {err:.3e}");
}

// ============================================================================
// ACA+ & LowRankBlock tests (f32, f64, Complex32, Complex64)
// ============================================================================

fn make_separated_clusters_3d(m: usize, n: usize) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let mut xs = Vec::with_capacity(m);
    let mut ys = Vec::with_capacity(n);

    for i in 0..m {
        let t = (i as f64) / (m.max(1) as f64);
        xs.push([(i % 5) as f64 * 0.2, ((i / 5) % 5) as f64 * 0.2, t]);
    }

    for j in 0..n {
        let t = (j as f64) / (n.max(1) as f64);
        ys.push([
            3.5 + (j % 5) as f64 * 0.2,
            0.3 + ((j / 5) % 5) as f64 * 0.2,
            t,
        ]);
    }

    (xs, ys)
}

#[test]
fn aca_plus_laplace_3d_real() {
    let (xs, ys) = make_separated_clusters_3d(64, 56);

    let eval_f64 = |i: usize, j: usize| -> f64 {
        let dx = xs[i][0] - ys[j][0];
        let dy = xs[i][1] - ys[j][1];
        let dz = xs[i][2] - ys[j][2];
        1.0 / Elementary::sqrt(dx * dx + dy * dy + dz * dz)
    };

    let dense64 = Mat::from_fn(xs.len(), ys.len(), eval_f64);
    let lr64 = aca_plus(xs.len(), ys.len(), eval_f64, AcaOptions::new(1e-6, 40)).expect("aca f64");
    let err64 = rel_diff_mat(&dense64, &lr64.to_dense());

    assert!(
        lr64.rank() < 20,
        "expected compressed rank, got {}",
        lr64.rank()
    );
    assert!(err64 < 1e-6, "Laplace f64 ACA+ error {err64:.3e}");
    assert!(
        (lr64.frobenius_norm() - lr64.to_dense().norm_frobenius()).abs()
            / lr64.to_dense().norm_frobenius()
            < 1e-12
    );

    verify_linop_all_modes(&lr64, &lr64.to_dense(), 1e-12, 303);

    // f32 variant
    let dense32 = Mat::from_fn(xs.len(), ys.len(), |i, j| eval_f64(i, j) as f32);
    let lr32 = aca_plus_matrix(dense32.view(), AcaOptions::new(1e-5, 40)).expect("aca f32");
    let err32 = rel_diff_mat(&dense32, &lr32.to_dense());

    assert!(lr32.rank() < 20);
    assert!(err32 < 1e-4, "Laplace f32 ACA+ error {err32:.3e}");
}

#[test]
fn aca_plus_helmholtz_3d_complex() {
    let (xs, ys) = make_separated_clusters_3d(60, 64);
    let wavenumber = 2.5_f64;

    let eval_c64 = |i: usize, j: usize| -> Complex64 {
        let dx = xs[i][0] - ys[j][0];
        let dy = xs[i][1] - ys[j][1];
        let dz = xs[i][2] - ys[j][2];
        let r = Elementary::sqrt(dx * dx + dy * dy + dz * dz);
        let (sin_kr, cos_kr) = Elementary::sin_cos(wavenumber * r);
        Complex64::new(cos_kr / r, sin_kr / r)
    };

    let dense64 = Mat::from_fn(xs.len(), ys.len(), eval_c64);
    let lr64 = aca_plus(xs.len(), ys.len(), eval_c64, AcaOptions::new(1e-6, 48)).expect("aca c64");
    let err64 = rel_diff_mat(&dense64, &lr64.to_dense());

    assert!(
        lr64.rank() < 30,
        "expected compressed rank, got {}",
        lr64.rank()
    );
    assert!(err64 < 1e-6, "Helmholtz c64 ACA+ error {err64:.3e}");
    verify_linop_all_modes(&lr64, &lr64.to_dense(), 1e-12, 404);

    // Complex32 variant
    let dense32 = Mat::from_fn(xs.len(), ys.len(), |i, j| {
        let z = eval_c64(i, j);
        Complex32::new(z.re as f32, z.im as f32)
    });
    let lr32 = aca_plus_matrix(dense32.view(), AcaOptions::new(1e-5, 48)).expect("aca c32");
    let err32 = rel_diff_mat(&dense32, &lr32.to_dense());

    assert!(lr32.rank() < 30);
    assert!(err32 < 1e-4, "Helmholtz c32 ACA+ error {err32:.3e}");
    verify_linop_all_modes(&lr32, &lr32.to_dense(), 1e-4, 405);
}

#[test]
fn aca_plus_reference_cross_avoids_zero_row_col_trap() {
    // Rows 0..10 and cols 0..10 are identically zero; nonzero smooth block sits in [12..40, 14..42].
    let m = 48usize;
    let n = 48usize;
    let eval = |i: usize, j: usize| -> f64 {
        if (12..40).contains(&i) && (14..42).contains(&j) {
            1.0 / (2.0 + ((i - 12) as f64) * 0.1 + ((j - 14) as f64) * 0.15)
        } else {
            0.0
        }
    };

    let dense = Mat::from_fn(m, n, eval);
    let lr = aca_plus(m, n, eval, AcaOptions::new(1e-8, 24)).expect("aca zero-bordered");
    let err = rel_diff_mat(&dense, &lr.to_dense());

    assert!(lr.rank() > 0 && lr.rank() <= 12);
    assert!(err < 1e-7, "ACA+ missed nonzero sub-block: err {err:.3e}");

    // Also test formatted addition and recompression.
    let lr_scaled = lr.scale(2.5);
    let sum = lr
        .add_formatted(&lr_scaled, 1e-10, 24)
        .expect("add_formatted");
    let expected = dense.scale(3.5);
    assert!(rel_diff_mat(&expected, &sum.to_dense()) < 1e-7);
}

// ============================================================================
// HMatrix & HMatrixLu tests (3D BEM Laplace & Complex Helmholtz)
// ============================================================================

#[test]
fn hmatrix_and_hlu_bem_laplace_3d_f64_and_f32() {
    let pts = make_bem_surface_3d(96, 4);
    let n = pts.len();
    let tree = ClusterTree::from_points_3d(&pts, 16).expect("cluster tree");
    let inv_4pi = 1.0 / (4.0 * core::f64::consts::PI);

    // Count kernel evaluations to confirm lazy assembly never materializes N×N densely.
    let eval_count = Cell::new(0usize);
    let kernel_f64 = |i: usize, j: usize| -> f64 {
        eval_count.set(eval_count.get() + 1);

        if i == j {
            2.5
        } else {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            let dz = pts[i][2] - pts[j][2];
            inv_4pi / Elementary::sqrt(dx * dx + dy * dy + dz * dz)
        }
    };

    let opts = HMatrixOptions::default()
        .with_admissibility(Admissibility::Strong { eta: 1.5 })
        .with_aca(AcaOptions::new(1e-6, 48))
        .with_truncate_tol(1e-6)
        .with_max_rank(48);

    let hmat = HMatrix::assemble_symmetric_kernel(tree.clone(), kernel_f64, opts)
        .expect("assemble HMatrix f64");

    assert!(
        hmat.compression_ratio() < 0.5,
        "expected compression_ratio < 0.5, got {:.3} (dense={}, lr={}, max_rank={}, evals={}/{})",
        hmat.compression_ratio(),
        hmat.dense_entries(),
        hmat.low_rank_entries(),
        hmat.max_block_rank(),
        eval_count.get(),
        n * n
    );
    assert!(
        eval_count.get() < (n * n) * 3 / 4,
        "expected lazy kernel evals < 0.75 * N^2, got {} vs {}",
        eval_count.get(),
        n * n
    );

    let exact_dense = Mat::from_fn(n, n, |i, j| {
        if i == j {
            2.5
        } else {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            let dz = pts[i][2] - pts[j][2];
            inv_4pi / Elementary::sqrt(dx * dx + dy * dy + dz * dz)
        }
    });

    verify_linop_all_modes(&hmat, &exact_dense, 1e-5, 501);

    // Check formatted addition and scaling.
    let hmat_sum = hmat
        .add_formatted(&hmat.scale(0.5), 1e-7, 48)
        .expect("HMatrix add_formatted");
    let expected_sum = exact_dense.scale(1.5);
    assert!(rel_diff_mat(&expected_sum, &hmat_sum.to_dense()) < 1e-5);

    // Approximate H-LU direct solve across NoTrans, Trans, ConjTrans.
    let hlu = HMatrixLu::factor(&hmat, 1e-6, 48).expect("HMatrixLu factor f64");
    let mut rng = DeterministicRng::new(502);
    let rhs_mat = rng.gaussian_matrix::<f64>(n, 2).expect("rhs");

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let sol = hlu.solve_trans(trans, rhs_mat.view()).expect("H-LU solve");
        let ax = crate::util::gemm_alloc(
            exact_dense.view(),
            trans,
            sol.view(),
            ConjTrans::NoTrans,
            1.0,
        )
        .expect("A * sol");
        let err = rel_diff_mat(&rhs_mat, &ax);
        assert!(err < 1e-5, "H-LU direct residual ({trans:?}) {err:.3e}");
    }

    // Plug HMatrixLu directly into gemmstone-krylov GMRES to reach < 1e-12 in a few iterations!
    let b = Col::from_fn(n, |_| rng.next_gaussian::<f64>());
    let plan = Gmres::new()
        .restart(20)
        .rtol(1e-12)
        .max_iterations(20)
        .prepare(&exact_dense, &hlu)
        .expect("prepare GMRES");
    let mut x_gmres = Col::zeros(n);
    let mut buf = MemBuffer::new(plan.scratch_req(Executor::Seq));
    let outcome = plan
        .solve_in_place(
            b.view(),
            x_gmres.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("GMRES run");

    assert!(
        outcome.is_converged(),
        "GMRES did not converge: {outcome:?}"
    );
    assert!(
        outcome.iterations() <= 6,
        "expected fast H-LU preconditioned convergence, took {} iters",
        outcome.iterations()
    );
    let res_gmres = rel_diff_vec(&b, &(&exact_dense * &x_gmres));
    assert!(res_gmres < 1e-12, "GMRES residual {res_gmres:.3e}");

    // Also test f32 HMatrix + HMatrixLu via from_dense!
    let dense32 = Mat::from_fn(n, n, |i, j| exact_dense[(i, j)] as f32);
    let opts32 = HMatrixOptions::default()
        .with_admissibility(Admissibility::Strong { eta: 1.5 })
        .with_aca(AcaOptions::new(1e-4, 48))
        .with_truncate_tol(1e-4)
        .with_max_rank(48);
    let hmat32 = HMatrix::from_dense(dense32.view(), tree, opts32).expect("HMatrix f32");
    verify_linop_all_modes(&hmat32, &dense32, 5e-4, 503);

    let hlu32 = HMatrixLu::factor(&hmat32, 1e-4, 48).expect("HMatrixLu f32");
    let rhs32 = rng.gaussian_matrix::<f32>(n, 1).expect("rhs32");
    let sol32 = hlu32.solve(rhs32.view()).expect("H-LU solve f32");
    let ax32 = &dense32 * &sol32;
    assert!(rel_diff_mat(&rhs32, &ax32) < 1e-3);
}

#[test]
fn hmatrix_and_hlu_helmholtz_complex64_and_complex32() {
    let pts = make_bem_surface_3d(128, 4);
    let n = pts.len();
    let tree = ClusterTree::from_points_3d(&pts, 16).expect("cluster tree");
    let inv_4pi = 1.0 / (4.0 * core::f64::consts::PI);
    let k = 1.0_f64;

    // Slightly non-symmetric complex Helmholtz kernel (with asymmetric dipole weighting)
    // so NoTrans, Trans, and ConjTrans are all genuinely distinct!
    let eval_c64 = |i: usize, j: usize| -> Complex64 {
        if i == j {
            Complex64::new(3.0, 0.4)
        } else {
            let dx = pts[i][0] - pts[j][0];
            let dy = pts[i][1] - pts[j][1];
            let dz = pts[i][2] - pts[j][2];
            let r = Elementary::sqrt(dx * dx + dy * dy + dz * dz);
            let (sin_kr, cos_kr) = Elementary::sin_cos(k * r);
            let asym = 1.0 + 0.15 * (pts[i][0] - pts[j][1]);
            let s = (inv_4pi * asym) / r;
            Complex64::new(s * cos_kr, s * sin_kr)
        }
    };

    let opts = HMatrixOptions::default()
        .with_admissibility(Admissibility::Strong { eta: 1.5 })
        .with_aca(AcaOptions::new(1e-6, 48))
        .with_truncate_tol(1e-6)
        .with_max_rank(48);

    let hmat = HMatrix::assemble_symmetric_kernel(tree.clone(), eval_c64, opts)
        .expect("assemble complex HMatrix");
    let exact = Mat::from_fn(n, n, eval_c64);

    assert!(
        hmat.compression_ratio() < 0.5,
        "expected complex compression_ratio < 0.5, got {:.3}",
        hmat.compression_ratio()
    );
    verify_linop_all_modes(&hmat, &exact, 1e-5, 601);

    let hlu = HMatrixLu::factor(&hmat, 1e-6, 48).expect("HMatrixLu c64");
    let mut rng = DeterministicRng::new(602);
    let rhs = rng.gaussian_matrix::<Complex64>(n, 1).expect("rhs c64");

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let sol = hlu.solve_trans(trans, rhs.view()).expect("H-LU c64 solve");
        let ax = crate::util::gemm_alloc(
            exact.view(),
            trans,
            sol.view(),
            ConjTrans::NoTrans,
            Complex64::ONE,
        )
        .expect("A * sol");
        let err = rel_diff_mat(&rhs, &ax);
        assert!(err < 1e-5, "complex H-LU direct err ({trans:?}): {err:.3e}");
    }

    // Complex GMRES with HMatrixLu preconditioner -> < 1e-12 in just a few iterations!
    let b = Col::from_fn(n, |_| rng.next_gaussian::<Complex64>());
    let plan = KrylovMethod::Gmres
        .prepare(
            &exact,
            &hlu,
            IterativeOptions::default()
                .with_rtol(1e-12)
                .with_max_iterations(20)
                .with_restart(20),
        )
        .expect("prepare complex GMRES");
    let sol_gmres = plan.solve(b.view()).expect("complex GMRES converged");
    let res = rel_diff_vec(&b, &(&exact * &sol_gmres));
    assert!(res < 1e-12, "complex GMRES residual {res:.3e}");

    // Complex32 HMatrix + HMatrixLu check.
    let eval_c32 = |i: usize, j: usize| -> Complex32 {
        let z = eval_c64(i, j);
        Complex32::new(z.re as f32, z.im as f32)
    };
    let opts32 = HMatrixOptions::default()
        .with_admissibility(Admissibility::Strong { eta: 1.5 })
        .with_aca(AcaOptions::new(1e-4, 48))
        .with_truncate_tol(1e-4)
        .with_max_rank(48);
    let hmat32 = HMatrix::assemble_symmetric_kernel(tree, eval_c32, opts32).expect("HMatrix c32");
    let exact32 = Mat::from_fn(n, n, eval_c32);
    verify_linop_all_modes(&hmat32, &exact32, 5e-4, 603);

    let hlu32 = HMatrixLu::factor(&hmat32, 1e-4, 48).expect("HMatrixLu c32");
    let rhs32 = rng.gaussian_matrix::<Complex32>(n, 1).expect("rhs c32");
    let sol32 = hlu32.solve(rhs32.view()).expect("H-LU c32 solve");
    assert!(rel_diff_mat(&rhs32, &(&exact32 * &sol32)) < 1e-3);
}

#[test]
fn hmatrix_rectangular_and_weak_admissibility() {
    let row_pts: Vec<[f64; 2]> = (0..64)
        .map(|i| [(i % 8) as f64 * 0.25, (i / 8) as f64 * 0.25])
        .collect();
    let col_pts: Vec<[f64; 2]> = (0..40)
        .map(|j| [3.0 + (j % 8) as f64 * 0.25, (j / 8) as f64 * 0.25])
        .collect();

    let r_tree = ClusterTree::from_points_2d(&row_pts, 8).expect("r_tree");
    let c_tree = ClusterTree::from_points_2d(&col_pts, 10).expect("c_tree");

    let eval = |i: usize, j: usize| -> f64 {
        let dx = row_pts[i][0] - col_pts[j][0];
        let dy = row_pts[i][1] - col_pts[j][1];
        1.0 / (0.2 + Elementary::sqrt(dx * dx + dy * dy))
    };

    let opts = HMatrixOptions::default()
        .with_admissibility(Admissibility::Weak)
        .with_aca(AcaOptions::new(1e-7, 32));
    let hmat = HMatrix::assemble_kernel(r_tree, c_tree, eval, opts).expect("rect HMatrix");
    let exact = Mat::from_fn(64, 40, eval);

    assert_eq!(hmat.shape(), (64, 40));
    verify_linop_all_modes(&hmat, &exact, 1e-6, 701);
}

// ============================================================================
// HSS tests (1D Cauchy / Green's kernel across f32, f64, Complex32, Complex64)
// ============================================================================

fn check_hss_1d_for_scalar<T: KernelScalar>(hss_tol: f64, check_tol: f64) {
    let n = 320usize;
    let pts: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    let tree = ClusterTree::from_points_1d(&pts, 16).expect("1d tree");
    let h = 1.0 / (n as f64);

    // Non-symmetric Cauchy / Green's kernel so NoTrans, Trans, and ConjTrans are all distinct!
    let kernel = |i: usize, j: usize| -> T {
        let xi = pts[i];
        let xj = pts[j];
        let dist = Magnitude::abs(xi - xj);
        let base = (1.0 + 0.3 * xi - 0.2 * xj) / (dist + h);

        if T::IS_REAL {
            T::from_real(T::Real::from_f64(base))
        } else {
            let phase = 1.5 * dist + 0.4 * xi - 0.1 * xj;
            let (s, c) = Elementary::sin_cos(phase);
            T::from_real_imag(T::Real::from_f64(base * c), T::Real::from_f64(base * s))
        }
    };

    let exact = Mat::from_fn(n, n, kernel);
    let hss_kernel =
        HssMatrix::from_kernel(tree.clone(), kernel, hss_tol, 32).expect("hss from_kernel");
    let hss_dense = HssMatrix::from_dense(exact.view(), tree, hss_tol, 32).expect("hss from_dense");

    assert!(
        hss_kernel.compression_ratio() < 0.5,
        "expected HSS compression < 0.5, got {:.3}",
        hss_kernel.compression_ratio()
    );
    assert!(
        hss_kernel.max_rank() <= 24,
        "HSS max_rank {}",
        hss_kernel.max_rank()
    );

    verify_linop_all_modes(&hss_kernel, &exact, check_tol, 801);
    verify_linop_all_modes(&hss_dense, &exact, check_tol, 802);

    let recon = hss_kernel.to_dense();
    let dense_err = rel_diff_mat(&exact, &recon);
    assert!(dense_err < check_tol, "HSS to_dense err {dense_err:.3e}");
}

#[test]
fn hss_cauchy_greens_all_scalars() {
    check_hss_1d_for_scalar::<f32>(1e-5, 1e-4);
    check_hss_1d_for_scalar::<f64>(1e-8, 1e-6);
    check_hss_1d_for_scalar::<Complex32>(1e-5, 1e-4);
    check_hss_1d_for_scalar::<Complex64>(1e-8, 1e-6);
}

#[test]
fn validation_and_error_paths() {
    let rect = Mat::<f64>::zeros(4, 6);

    assert!(matches!(
        NystromApprox::compute(rect.view(), NystromOptions::new(2)),
        Err(SolveError::NonSquare)
    ));
    assert!(matches!(
        NystromPreconditioner::compute(Mat::<f64>::identity(4).view(), 0.0, NystromOptions::new(2)),
        Err(SolveError::InvalidOption { name: "mu", .. })
    ));
    assert!(matches!(
        ClusterTree::from_points_1d(&[0.0, 1.0], 0),
        Err(SolveError::InvalidOption {
            name: "leaf_size",
            ..
        })
    ));
    assert!(matches!(
        rsvd_with_options(rect.view(), RsvdOptions::new(2).with_tolerance(Some(-1.0))),
        Err(SolveError::InvalidOption {
            name: "tolerance",
            ..
        })
    ));
    assert!(matches!(
        aca_plus(4, 4, |_, _| f64::NAN, AcaOptions::default()),
        Err(SolveError::NonFinite)
    ));
    assert!(matches!(
        LowRankBlock::from_factors(Mat::<f64>::zeros(4, 2), Mat::<f64>::zeros(5, 3)),
        Err(SolveError::DimensionMismatch { .. })
    ));
}
