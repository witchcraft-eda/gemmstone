//! Integration tests for Sprint GM08 Track C: passivity-preserving model-order reduction
//! (`PRIMA`, `SPRIM`, and data-driven `LoewnerMor`).
#![forbid(unsafe_code)]

use gemmstone_core::{
    Complex, ConjTrans, Executor, Factorization, Magnitude, MemBuffer, SolveError,
};
use gemmstone_sparse::mor::{PrimaOptions, SprimOptions, prima_reduce, sprim_reduce};
use gemmstone_sparse::{CompressedMat, CompressedView, Coo, LuOptions, Mat, SparseLuWorkspace};

#[cfg(feature = "dense")]
use gemmstone_sparse::mor::{LoewnerOptions, LoewnerSample, loewner_interpolate};

/// Build a 2-port 2D RC interconnect mesh (`rows × cols = 20 × 10 = 200` nodes) with distinct
/// sparsity patterns for `G` and `C` (including off-diagonal coupling capacitances).
fn build_rc_mesh_200() -> (
    CompressedMat<f64, usize>,
    CompressedMat<f64, usize>,
    Mat<f64>,
) {
    let rows = 20usize;
    let cols = 10usize;
    let n = rows * cols;

    let mut g_coo = Coo::<f64, usize>::new(n, n);
    let mut c_coo = Coo::<f64, usize>::new(n, n);

    let idx = |r: usize, c: usize| r * cols + c;

    for r in 0..rows {
        for c in 0..cols {
            let u = idx(r, c);
            // Mild shunt conductance to ground plus slightly varied nodal capacitance.
            let g_leak = if u == 0 || u == n - 1 { 0.5 } else { 0.05 };
            let c_node = 1e-3 * (1.0 + 0.15 * ((u as f64) * 0.37).sin());

            g_coo.push(u, u, g_leak);
            c_coo.push(u, u, c_node);

            // Horizontal resistor to right neighbor.
            if c + 1 < cols {
                let v = idx(r, c + 1);
                let g_h = 2.0;
                g_coo.push(u, u, g_h);
                g_coo.push(v, v, g_h);
                g_coo.push(u, v, -g_h);
                g_coo.push(v, u, -g_h);
            }

            // Vertical resistor to bottom neighbor.
            if r + 1 < rows {
                let v = idx(r + 1, c);
                let g_v = 1.0;
                g_coo.push(u, u, g_v);
                g_coo.push(v, v, g_v);
                g_coo.push(u, v, -g_v);
                g_coo.push(v, u, -g_v);
            }

            // Diagonal coupling capacitor on selected nodes so C has nonzeros absent from G!
            if r + 1 < rows && c + 1 < cols && (r + c) % 3 == 0 {
                let v = idx(r + 1, c + 1);
                let c_coup = 2e-4;
                c_coo.push(u, u, c_coup);
                c_coo.push(v, v, c_coup);
                c_coo.push(u, v, -c_coup);
                c_coo.push(v, u, -c_coup);
            }
        }
    }

    let (g_csc, _) = g_coo.compile_csc().expect("compile G");
    let (c_csc, _) = c_coo.compile_csc().expect("compile C");

    let mut b = Mat::<f64>::zeros(n, 2);
    b[(0, 0)] = 1.0;
    b[(n - 1, 1)] = 1.0;

    (g_csc, c_csc, b)
}

/// Build a 2-port resonant MNA RLC transmission line (`N = 200`: `100` nodal voltages +
/// `100` inductor branch currents) with exact `2×2` block structure:
/// `G = [[G11, G12], [-G12^T, G22]]`, `C = blkdiag(C11, C22)`, `B = [B1; 0]`.
fn build_rlc_line_200(
    r_series: f64,
    l_series: f64,
    c_shunt: f64,
    g_shunt: f64,
) -> (
    CompressedMat<f64, usize>,
    CompressedMat<f64, usize>,
    Mat<f64>,
    usize,
) {
    let n_v = 100usize;
    let n_i = 100usize;
    let n = n_v + n_i;

    let mut g_coo = Coo::<f64, usize>::new(n, n);
    let mut c_coo = Coo::<f64, usize>::new(n, n);

    for k in 0..n_v {
        let g_k = if k == 0 || k == n_v - 1 {
            g_shunt + 0.05
        } else {
            g_shunt
        };
        let c_k = c_shunt * (1.0 + 0.05 * ((k as f64) * 0.23).cos());

        g_coo.push(k, k, g_k);
        c_coo.push(k, k, c_k);
    }

    // Series RL branches 0..99 connecting voltage node k -> k+1.
    for k in 0..(n_i - 1) {
        let br = n_v + k;
        let r_k = r_series * (1.0 + 0.04 * ((k as f64) * 0.19).sin());
        let l_k = l_series * (1.0 + 0.03 * ((k as f64) * 0.31).cos());

        // G12 and G21 = -G12^T.
        g_coo.push(k, br, 1.0);
        g_coo.push(k + 1, br, -1.0);
        g_coo.push(br, k, -1.0);
        g_coo.push(br, k + 1, 1.0);

        // G22 and C22.
        g_coo.push(br, br, r_k);
        c_coo.push(br, br, l_k);
    }

    // Far-end inductive termination branch 99 connecting node 99 to ground.
    {
        let last_v = n_v - 1;
        let last_br = n_v + n_i - 1;

        g_coo.push(last_v, last_br, 1.0);
        g_coo.push(last_br, last_v, -1.0);
        g_coo.push(last_br, last_br, r_series + 0.2);
        c_coo.push(last_br, last_br, l_series);
    }

    let (g_csc, _) = g_coo.compile_csc().expect("compile RLC G");
    let (c_csc, _) = c_coo.compile_csc().expect("compile RLC C");

    let mut b = Mat::<f64>::zeros(n, 2);
    b[(0, 0)] = 1.0;
    b[(n_v - 1, 1)] = 1.0;

    (g_csc, c_csc, b, n_v)
}

/// Evaluate the exact full sparse transfer matrix `H(s) = L^H (G + s C)^{-1} B` at complex `s`.
fn eval_exact_sparse(
    g: CompressedView<'_, f64, usize>,
    c: CompressedView<'_, f64, usize>,
    b: &Mat<f64>,
    l: &Mat<f64>,
    s: Complex<f64>,
) -> Mat<Complex<f64>> {
    let n = g.nrows();
    let p = b.ncols();
    let m = l.ncols();

    let mut coo = Coo::<Complex<f64>, usize>::new(n, n);

    for (r, col, &val) in g.iter() {
        coo.push(r, col, Complex::from_cartesian(val, 0.0));
    }

    for (r, col, &val) in c.iter() {
        coo.push(r, col, s * Complex::from_cartesian(val, 0.0));
    }

    let (pencil, _) = coo.compile_csc().expect("compile complex pencil");
    let mut lu_ws = SparseLuWorkspace::<Complex<f64>, usize>::analyze(pencil.pattern())
        .expect("analyze complex pencil");
    let mut fbuf = MemBuffer::new(lu_ws.factor_scratch_req(Executor::Seq));
    let lu = lu_ws
        .factor(pencil.as_view(), (Executor::Seq, &mut fbuf))
        .expect("factor complex pencil");

    let mut x = Mat::from_fn(n, p, |r, j| Complex::from_cartesian(b[(r, j)], 0.0));
    let mut sbuf = MemBuffer::new(lu.solve_scratch_req(p, Executor::Seq));
    lu.solve_in_place(x.view_mut(), ConjTrans::NoTrans, Executor::Seq, &mut sbuf)
        .expect("solve complex pencil");

    let mut h = Mat::<Complex<f64>>::zeros(m, p);

    for j in 0..p {
        for i in 0..m {
            let mut acc = Complex::ZERO;

            for k in 0..n {
                acc += Complex::from_cartesian(l[(k, i)], 0.0) * x[(k, j)];
            }

            h[(i, j)] = acc;
        }
    }

    h
}

/// Relative Frobenius error `‖A - B‖_F / max(‖B‖_F, 1e-30)`.
fn rel_frob_error(approx: &Mat<Complex<f64>>, exact: &Mat<Complex<f64>>) -> f64 {
    assert_eq!(approx.shape(), exact.shape());
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;

    for c in 0..exact.ncols() {
        for r in 0..exact.nrows() {
            let d = (approx[(r, c)] - exact[(r, c)]).abs();
            let v = exact[(r, c)].abs();
            err_sq += d * d;
            ref_sq += v * v;
        }
    }

    err_sq.sqrt() / ref_sq.sqrt().max(1e-30)
}

/// Maximum entrywise orthonormality error `max | (V^H V - I)_{ij} |`.
fn orthonormality_error(v: gemmstone_core::MatrixView<'_, f64>) -> f64 {
    let (n, q) = v.shape();
    let mut max_err = 0.0_f64;

    for j in 0..q {
        for i in 0..q {
            let mut dot = 0.0;

            for r in 0..n {
                dot += v[(r, i)] * v[(r, j)];
            }

            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - target).abs());
        }
    }

    max_err
}

#[test]
fn prima_rc_mesh_200_accuracy_orthogonality_and_passivity() {
    // Arrange: 200-node 2-port 2D RC interconnect mesh with distinct G and C sparsity patterns.
    let (g, c, b) = build_rc_mesh_200();
    let options = PrimaOptions::default().with_order(16);

    // Act: reduce from N = 200 to q = 16 with PRIMA.
    let model = prima_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        None,
        options,
        Executor::Seq,
    )
    .expect("prima_reduce on 200-node RC mesh");

    // Assert: dimensions, machine-precision basis orthogonality, and congruence passivity.
    assert_eq!(model.order(), 16);
    assert_eq!(model.num_inputs(), 2);
    assert_eq!(model.num_outputs(), 2);
    assert_eq!(model.basis().shape(), (200, 16));

    let ortho_err = orthonormality_error(model.basis());
    assert!(
        ortho_err < 1e-13,
        "PRIMA basis lost orthogonality: ‖V^H V - I‖ = {ortho_err:.3e}"
    );
    assert!(
        model.verify_congruence_passivity(1e-12),
        "PRIMA model must preserve congruence passivity"
    );

    // Sweep 4 decades of frequency across the interconnect passband: ω ∈ [1e-2, 1e2] rad/s
    // (where the mesh dominant cutoff pole is ~50 rad/s).
    let num_pts = 25usize;
    let mut max_rel_err = 0.0_f64;

    for k in 0..num_pts {
        let log_w = -2.0 + 4.0 * (k as f64) / ((num_pts - 1) as f64);
        let omega = 10.0_f64.powf(log_w);
        let s = Complex::from_cartesian(0.0, omega);

        let h_exact = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
        let h_red = model.eval_freq(s).expect("eval_freq");
        let err = rel_frob_error(&h_red, &h_exact);

        if err > max_rel_err {
            max_rel_err = err;
        }
    }

    assert!(
        max_rel_err < 1e-8,
        "PRIMA q=16 max relative error across 4 decades was {max_rel_err:.3e} (expected < 1e-8)"
    );
}

#[test]
fn prima_multipoint_rlc_line_200_wideband_accuracy() {
    // Arrange: 200-state on-chip RLC transmission line (100 voltages + 100 inductors) with
    // realistic interconnect RLC parameters spanning 5 decades of frequency response.
    // Single-point expansion at s_0 = 0 loses accuracy at high frequencies far outside its
    // convergence disk, while multi-point PRIMA with log-spaced real shifts [0, 2e3, 2e4, 2e5]
    // maintains high accuracy across the entire 5-decade wideband sweep.
    let (g, c, b, _n_v) = build_rlc_line_200(0.6, 5e-5, 5e-5, 0.002);
    let shifts = vec![0.0, 8_000.0, 80_000.0];

    // Act: compare single-point PRIMA vs multi-point PRIMA at the same total order q = 54.
    let single_model = prima_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        None,
        PrimaOptions::default()
            .with_order(54)
            .with_expansion_point(0.0),
        Executor::Seq,
    )
    .expect("single-point PRIMA");

    let multi_model = prima_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        None,
        PrimaOptions::default()
            .with_order(54)
            .with_expansion_points(shifts.clone()),
        Executor::Seq,
    )
    .expect("multi-point PRIMA");

    // Assert: orthogonality, passivity, exact interpolation at every expansion shift,
    // and strong wideband improvement across 5+ decades of frequency.
    assert_eq!(multi_model.order(), 54);
    assert!(orthonormality_error(multi_model.basis()) < 1e-13);
    assert!(multi_model.verify_congruence_passivity(1e-11));

    for &s_k in &shifts {
        let s = Complex::from_cartesian(s_k, 0.0);
        let h_exact = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
        let h_multi = multi_model.eval_freq(s).expect("shift eval");
        let shift_err = rel_frob_error(&h_multi, &h_exact);
        assert!(
            shift_err < 1e-13,
            "multi-point PRIMA failed exact interpolation at shift s={s_k}: err={shift_err:.3e}"
        );
    }

    let test_omegas = [1.0, 50.0, 500.0, 2_000.0, 10_000.0, 50_000.0, 200_000.0];
    let mut single_hi_err = 0.0_f64;
    let mut multi_max_err = 0.0_f64;

    for &omega in &test_omegas {
        let s = Complex::from_cartesian(0.0, omega);
        let h_exact = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
        let h_single = single_model.eval_freq(s).expect("single eval");
        let h_multi = multi_model.eval_freq(s).expect("multi eval");

        let e_single = rel_frob_error(&h_single, &h_exact);
        let e_multi = rel_frob_error(&h_multi, &h_exact);

        if omega >= 50_000.0 && e_single > single_hi_err {
            single_hi_err = e_single;
        }

        if e_multi > multi_max_err {
            multi_max_err = e_multi;
        }
    }

    assert!(
        multi_max_err < 1e-4,
        "multi-point PRIMA max wideband error {multi_max_err:.3e} too large"
    );
    assert!(
        multi_max_err < 1e-2 * single_hi_err,
        "expected multi-point PRIMA ({multi_max_err:.3e}) to dramatically beat single-point ({single_hi_err:.3e}) at high frequencies"
    );
}

#[test]
fn sprim_rlc_line_200_preserves_structure_passivity_and_beats_prima() {
    // Arrange: 200-state MNA RLC interconnect (`n_voltage = 100`, `n_current = 100`).
    let (g, c, b, n_v) = build_rlc_line_200(0.1, 1e-3, 1e-3, 0.01);
    let krylov_order = 16usize;

    // Act: reduce with PRIMA and SPRIM at the exact same Krylov order.
    let prima = prima_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        None,
        PrimaOptions::default()
            .with_order(krylov_order)
            .with_expansion_point(0.0),
        Executor::Seq,
    )
    .expect("PRIMA on RLC line");

    let sprim = sprim_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        n_v,
        SprimOptions::default()
            .with_krylov_order(krylov_order)
            .with_expansion_point(0.0),
        Executor::Seq,
    )
    .expect("SPRIM on RLC line");

    // Assert 1: exact 2×2 MNA block structure, separate basis orthonormality, and passivity.
    assert!(sprim.order_voltage() > 0 && sprim.order_voltage() <= krylov_order);
    assert!(sprim.order_current() > 0 && sprim.order_current() <= krylov_order);
    assert_eq!(
        sprim.total_order(),
        sprim.order_voltage() + sprim.order_current()
    );
    assert_eq!(sprim.num_ports(), 2);

    assert!(
        orthonormality_error(sprim.q1()) < 1e-13,
        "Q1 orthonormality error = {:.3e}",
        orthonormality_error(sprim.q1())
    );
    assert!(
        orthonormality_error(sprim.q2()) < 1e-13,
        "Q2 orthonormality error = {:.3e}",
        orthonormality_error(sprim.q2())
    );

    // Verify exact skew-symmetry G21 == -G12^T.
    let g12 = sprim.g12_red();
    let g21 = sprim.g21_red();
    let mut max_skew_err = 0.0_f64;

    for col in 0..sprim.order_voltage() {
        for row in 0..sprim.order_current() {
            let err = (g21[(row, col)] + g12[(col, row)]).abs();
            max_skew_err = max_skew_err.max(err);
        }
    }

    assert!(
        max_skew_err < 1e-13,
        "SPRIM failed G21 == -G12^T: max error = {max_skew_err:.3e}"
    );
    assert!(
        sprim.verify_structure_and_passivity(1e-12),
        "SPRIM must preserve 2×2 MNA structure and passivity"
    );

    // Assert 2: SPRIM matches twice as many moments as PRIMA at the same Krylov order,
    // yielding strictly and dramatically better frequency-response accuracy!
    let sweep_omegas = [10.0, 25.0, 40.0, 60.0, 80.0];
    let mut prima_max = 0.0_f64;
    let mut sprim_max = 0.0_f64;

    for &omega in &sweep_omegas {
        let s = Complex::from_cartesian(0.0, omega);
        let h_exact = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
        let h_prima = prima.eval_freq(s).expect("prima eval");
        let h_sprim = sprim.eval_freq(s).expect("sprim eval");

        let e_prima = rel_frob_error(&h_prima, &h_exact);
        let e_sprim = rel_frob_error(&h_sprim, &h_exact);

        prima_max = prima_max.max(e_prima);
        sprim_max = sprim_max.max(e_sprim);

        assert!(
            e_sprim < e_prima,
            "at ω={omega}: expected SPRIM ({e_sprim:.3e}) < PRIMA ({e_prima:.3e})"
        );
    }

    assert!(
        sprim_max < 1e-2 * prima_max,
        "expected SPRIM ({sprim_max:.3e}) to substantially outperform PRIMA ({prima_max:.3e})"
    );
}

#[test]
fn prima_and_sprim_validate_inputs_and_handle_asymmetric_l_and_csr() {
    // Arrange: small 6-node RC system in CSR format and explicit asymmetric L != B.
    let n = 6usize;
    let mut g_coo = Coo::<f64, u32>::new(n, n);
    let mut c_coo = Coo::<f64, u32>::new(n, n);

    for i in 0..n {
        g_coo.push(i, i, 2.0);
        c_coo.push(i, i, 0.5);

        if i + 1 < n {
            g_coo.push(i, i + 1, -0.5);
            g_coo.push(i + 1, i, -0.5);
        }
    }

    let (g_csr, _) = g_coo.compile_csr().expect("G csr");
    let (c_csc, _) = c_coo.compile_csc().expect("C csc");

    let mut b = Mat::<f64>::zeros(n, 1);
    b[(0, 0)] = 1.0;

    let mut l = Mat::<f64>::zeros(n, 2);
    l[(0, 0)] = 1.0;
    l[(n - 1, 1)] = 1.0;

    // Act: reduce with mixed CSR/CSC, u32 index type, and L != B.
    let model = prima_reduce(
        g_csr.as_view(),
        c_csc.as_view(),
        b.view(),
        Some(l.view()),
        PrimaOptions::default().with_order(6),
        Executor::Seq,
    )
    .expect("prima_reduce with CSR/CSC and L != B");

    // Assert: exact order-6 recovery, asymmetric passivity check returns false.
    assert_eq!(model.order(), 6);
    assert_eq!(model.num_inputs(), 1);
    assert_eq!(model.num_outputs(), 2);
    assert!(!model.verify_congruence_passivity(1e-12));

    let s = Complex::from_cartesian(0.0, 3.5);
    let h_r = model.eval_freq(s).expect("eval");
    assert_eq!(h_r.shape(), (2, 1));

    // Verify SPRIM rejects non-block-diagonal C across the n_voltage boundary.
    let mut bad_c_coo = Coo::<f64, usize>::new(4, 4);

    for i in 0..4 {
        bad_c_coo.push(i, i, 1.0);
    }

    bad_c_coo.push(0, 3, 0.25); // off-diagonal block C12 != 0!
    let (bad_c, _) = bad_c_coo.compile_csc().expect("bad C");

    let mut id_coo = Coo::<f64, usize>::new(4, 4);

    for i in 0..4 {
        id_coo.push(i, i, 1.0);
    }

    let (id_g, _) = id_coo.compile_csc().expect("id G");
    let b4 = Mat::<f64>::ones(4, 1);

    let err = sprim_reduce(
        id_g.as_view(),
        bad_c.as_view(),
        b4.view(),
        2,
        SprimOptions::default().with_lu_options(LuOptions::default()),
        Executor::Seq,
    )
    .expect_err("non-block-diagonal C must fail");
    assert!(matches!(err, SolveError::InvalidOption { .. }));
}

#[cfg(feature = "dense")]
#[test]
fn loewner_1port_and_2port_rational_rlc_recovers_exact_degree_and_passivity() {
    // --- 1-port passive RLC admittance: two parallel RLC branches (exact McMillan degree 4) ---
    // Y(s) = 1 / (R1 + s L1 + 1/(s C1)) + 1 / (R2 + s L2 + 1/(s C2))
    //      = (s C1) / (L1 C1 s^2 + R1 C1 s + 1) + (s C2) / (L2 C2 s^2 + R2 C2 s + 1)
    let eval_1port = |s: Complex<f64>| -> Complex<f64> {
        let one = Complex::from_cartesian(1.0, 0.0);
        let z1 = Complex::from_cartesian(0.5, 0.0)
            + s * Complex::from_cartesian(0.2, 0.0)
            + one / (s * Complex::from_cartesian(0.5, 0.0));
        let z2 = Complex::from_cartesian(0.8, 0.0)
            + s * Complex::from_cartesian(0.05, 0.0)
            + one / (s * Complex::from_cartesian(0.2, 0.0));
        one / z1 + one / z2
    };

    let mut samples_1p = Vec::with_capacity(30);

    for k in 0..30 {
        let log_w = -0.5 + 2.0 * (k as f64) / 29.0;
        let w = 10.0_f64.powf(log_w);
        let s = Complex::from_cartesian(0.0, w);
        samples_1p.push(LoewnerSample::scalar(s, eval_1port(s)));
    }

    let model_1p = loewner_interpolate(&samples_1p, LoewnerOptions::default())
        .expect("1-port Loewner interpolation");

    assert_eq!(
        model_1p.order(),
        4,
        "expected exact McMillan degree 4, got {} (sv = {:?})",
        model_1p.order(),
        &model_1p.singular_values()[..model_1p.singular_values().len().min(8)]
    );

    // Verify interpolation at all 30 sample frequencies (< 1e-11).
    let mut max_in_sample = 0.0_f64;

    for sample in &samples_1p {
        let h_r = model_1p.eval_freq(sample.s).expect("eval 1p sample");
        max_in_sample = max_in_sample.max(rel_frob_error(&h_r, &sample.h));
    }

    assert!(
        max_in_sample < 1e-11,
        "1-port Loewner in-sample error = {max_in_sample:.3e}"
    );

    // Verify out-of-sample generalization (< 1e-9).
    let oos_omegas = [0.2, 0.75, 2.3, 6.1, 14.5, 42.0];
    let mut max_oos = 0.0_f64;

    for &w in &oos_omegas {
        let s = Complex::from_cartesian(0.0, w);
        let mut exact = Mat::zeros(1, 1);
        exact[(0, 0)] = eval_1port(s);
        let h_r = model_1p.eval_freq(s).expect("eval 1p oos");
        max_oos = max_oos.max(rel_frob_error(&h_r, &exact));
    }

    assert!(
        max_oos < 1e-9,
        "1-port Loewner out-of-sample error = {max_oos:.3e}"
    );

    // Verify passivity sweep!
    let passivity_omegas: Vec<f64> = (0..50)
        .map(|k| 10.0_f64.powf(-1.0 + 3.0 * (k as f64) / 49.0))
        .collect();
    assert!(
        model_1p
            .check_frequency_passivity(&passivity_omegas, 1e-10)
            .expect("passivity check"),
        "passive RLC 1-port must pass frequency passivity check"
    );

    // --- 2-port passive rational RLC admittance (symmetric pi/T-network, exact degree 4) ---
    // Y(s) = y_a(s) * [[1, 0], [0, 0]] + y_b(s) * [[0, 0], [0, 1]] + y_c(s) * [[1, -1], [-1, 1]]
    // where:
    //   y_a(s) = 1 / (R_a + s L_a)         (degree 1)
    //   y_b(s) = 1 / (R_b + s L_b)         (degree 1)
    //   y_c(s) = s C_c / (L_c C_c s^2 + R_c C_c s + 1)  (degree 2)
    // Total minimal McMillan degree = 1 + 1 + 2 = 4!
    let eval_2port = |s: Complex<f64>| -> Mat<Complex<f64>> {
        let one = Complex::from_cartesian(1.0, 0.0);
        let ya = one / (Complex::from_cartesian(1.2, 0.0) + s * Complex::from_cartesian(0.3, 0.0));
        let yb = one / (Complex::from_cartesian(0.9, 0.0) + s * Complex::from_cartesian(0.15, 0.0));
        let zc = Complex::from_cartesian(0.4, 0.0)
            + s * Complex::from_cartesian(0.1, 0.0)
            + one / (s * Complex::from_cartesian(0.25, 0.0));
        let yc = one / zc;

        let mut h = Mat::zeros(2, 2);
        h[(0, 0)] = ya + yc;
        h[(0, 1)] = -yc;
        h[(1, 0)] = -yc;
        h[(1, 1)] = yb + yc;
        h
    };

    let mut samples_2p = Vec::with_capacity(30);

    for k in 0..30 {
        let log_w = -0.5 + 2.5 * (k as f64) / 29.0;
        let w = 10.0_f64.powf(log_w);
        let s = Complex::from_cartesian(0.0, w);
        samples_2p.push(LoewnerSample::new(s, eval_2port(s)));
    }

    let model_2p = loewner_interpolate(&samples_2p, LoewnerOptions::default())
        .expect("2-port Loewner interpolation");

    assert_eq!(
        model_2p.order(),
        4,
        "expected exact 2-port McMillan degree 4, got {}",
        model_2p.order()
    );
    assert_eq!(model_2p.num_outputs(), 2);
    assert_eq!(model_2p.num_inputs(), 2);

    for sample in &samples_2p {
        let h_r = model_2p.eval_freq(sample.s).expect("eval 2p sample");
        let err = rel_frob_error(&h_r, &sample.h);
        assert!(
            err < 1e-11,
            "2-port in-sample error {err:.3e} at s={:?}",
            sample.s
        );
    }

    for &w in &[0.15, 1.1, 4.7, 18.0, 75.0] {
        let s = Complex::from_cartesian(0.0, w);
        let exact = eval_2port(s);
        let h_r = model_2p.eval_freq(s).expect("eval 2p oos");
        let err = rel_frob_error(&h_r, &exact);
        assert!(err < 1e-9, "2-port out-of-sample error {err:.3e} at ω={w}");
    }

    assert!(
        model_2p
            .check_frequency_passivity(&passivity_omegas, 1e-10)
            .expect("2-port passivity check"),
        "passive RLC 2-port must pass frequency passivity check"
    );

    // --- Real state-space enforcement via exact unitary J transform on conjugate pairs ---
    let mut conj_samples = Vec::with_capacity(60);

    for sample in &samples_2p {
        conj_samples.push(sample.clone());
        let h_conj = Mat::from_fn(2, 2, |r, c| sample.h[(r, c)].conj());
        conj_samples.push(LoewnerSample::new(sample.s.conj(), h_conj));
    }

    let real_model = loewner_interpolate(
        &conj_samples,
        LoewnerOptions::default().with_enforce_real_state_space(true),
    )
    .expect("real state-space Loewner interpolation");

    assert_eq!(real_model.order(), 4);

    // Every entry of E_r, A_r, B_r, C_r must have exact zero imaginary part!
    for mat in [
        real_model.e_red(),
        real_model.a_red(),
        real_model.b_red(),
        real_model.c_red(),
    ] {
        for c in 0..mat.ncols() {
            for r in 0..mat.nrows() {
                assert_eq!(
                    mat[(r, c)].im,
                    0.0,
                    "expected purely real entry in real state-space model"
                );
            }
        }
    }

    for &w in &[0.2, 1.7, 5.5, 23.0, 80.0] {
        let s = Complex::from_cartesian(0.0, w);
        let exact = eval_2port(s);
        let h_r = real_model.eval_freq(s).expect("real model eval");
        let err = rel_frob_error(&h_r, &exact);
        assert!(err < 1e-11, "real-state-space error {err:.3e} at ω={w}");
    }

    // --- Verify non-passive transfer function fails check_frequency_passivity ---
    // H(s) = -1 / (s + 1) has Re(H(jω)) = -1 / (1 + ω^2) < 0!
    let non_passive_samples: Vec<_> = (0..10)
        .map(|k| {
            let s = Complex::from_cartesian(0.0, 0.5 + (k as f64));
            let val = Complex::from_cartesian(-1.0, 0.0) / (s + Complex::from_cartesian(1.0, 0.0));
            LoewnerSample::scalar(s, val)
        })
        .collect();
    let np_model = loewner_interpolate(&non_passive_samples, LoewnerOptions::default())
        .expect("non-passive Loewner");
    assert!(
        !np_model
            .check_frequency_passivity(&[1.0, 2.0, 5.0], 1e-10)
            .expect("passivity check"),
        "active/negative-real transfer function must fail passivity check"
    );
}

#[cfg(feature = "dense")]
#[test]
fn loewner_end_to_end_sparse_rlc_circuit_pipeline() {
    // Arrange: build a sparse 60-state (30V + 30I) RLC interconnect and sample its exact
    // 2-port frequency response at 28 log-spaced frequencies across 3 decades.
    let n_v = 30usize;
    let n_i = 30usize;
    let n = n_v + n_i;
    let mut g_coo = Coo::<f64, usize>::new(n, n);
    let mut c_coo = Coo::<f64, usize>::new(n, n);

    for k in 0..n_v {
        g_coo.push(k, k, if k == 0 || k == n_v - 1 { 0.1 } else { 0.02 });
        c_coo.push(k, k, 1e-3);
    }

    for k in 0..(n_i - 1) {
        let br = n_v + k;
        g_coo.push(k, br, 1.0);
        g_coo.push(k + 1, br, -1.0);
        g_coo.push(br, k, -1.0);
        g_coo.push(br, k + 1, 1.0);
        g_coo.push(br, br, 0.25);
        c_coo.push(br, br, 1e-3);
    }

    g_coo.push(n_v - 1, n - 1, 1.0);
    g_coo.push(n - 1, n_v - 1, -1.0);
    g_coo.push(n - 1, n - 1, 0.5);
    c_coo.push(n - 1, n - 1, 1e-3);

    let (g, _) = g_coo.compile_csc().expect("G");
    let (c, _) = c_coo.compile_csc().expect("C");
    let mut b = Mat::<f64>::zeros(n, 2);
    b[(0, 0)] = 1.0;
    b[(n_v - 1, 1)] = 1.0;

    let mut samples = Vec::with_capacity(28);

    for k in 0..28 {
        let log_w = 0.0 + 2.5 * (k as f64) / 27.0;
        let w = 10.0_f64.powf(log_w);
        let s = Complex::from_cartesian(0.0, w);
        let h = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
        samples.push(LoewnerSample::new(s, h));
    }

    // Act: fit a compact data-driven real state-space Loewner macromodel directly from samples.
    let model = loewner_interpolate(
        &samples,
        LoewnerOptions::default()
            .with_svd_tol(1e-9)
            .with_enforce_real_state_space(true),
    )
    .expect("end-to-end Loewner fit");

    // Assert: compact order (< full 60 states), tight accuracy on unseen frequencies, and passive!
    assert!(
        model.order() > 0 && model.order() < n / 2,
        "expected compact reduced order < {}, got {}",
        n / 2,
        model.order()
    );

    let unseen_omegas = [1.5, 4.2, 12.0, 35.0, 95.0, 210.0];
    let mut max_err = 0.0_f64;

    for &w in &unseen_omegas {
        let s = Complex::from_cartesian(0.0, w);
        let h_exact = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
        let h_loewner = model.eval_freq(s).expect("eval loewner");
        max_err = max_err.max(rel_frob_error(&h_loewner, &h_exact));
    }

    assert!(
        max_err < 1e-7,
        "end-to-end sparse RLC -> Loewner max unseen error = {max_err:.3e}"
    );
    assert!(
        model
            .check_frequency_passivity(&unseen_omegas, 1e-8)
            .expect("passivity check"),
        "fitted RLC macromodel should be passive across unseen frequencies"
    );
}

#[test]
fn prima_handles_complex_f32_deflation_zero_order_and_non_passive() {
    // 1. Invariant-subspace deflation: block-diagonal 10×10 RC system where B only excites the
    //    first 3 nodes -> Krylov subspace has exact dimension 3 even when order = 8!
    let n = 10usize;
    let mut g_coo = Coo::<f64, usize>::new(n, n);
    let mut c_coo = Coo::<f64, usize>::new(n, n);

    for i in 0..n {
        g_coo.push(i, i, 2.0);
        c_coo.push(i, i, 0.5 + 0.1 * (i as f64));
    }

    for i in 0..2 {
        g_coo.push(i, i + 1, -0.5);
        g_coo.push(i + 1, i, -0.5);
    }

    let (g, _) = g_coo.compile_csc().expect("G");
    let (c, _) = c_coo.compile_csc().expect("C");
    let mut b = Mat::<f64>::zeros(n, 1);
    b[(0, 0)] = 1.0;

    let deflated = prima_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        None,
        PrimaOptions::default().with_order(8),
        Executor::Seq,
    )
    .expect("deflated PRIMA");

    assert_eq!(
        deflated.order(),
        3,
        "reachable invariant subspace has exact dimension 3"
    );
    assert!(orthonormality_error(deflated.basis()) < 1e-13);
    assert!(deflated.verify_congruence_passivity(1e-12));

    let s = Complex::from_cartesian(0.0, 5.0);
    let h_exact = eval_exact_sparse(g.as_view(), c.as_view(), &b, &b, s);
    let h_red = deflated.eval_freq(s).expect("eval deflated");
    assert!(rel_frob_error(&h_red, &h_exact) < 1e-13);

    // 2. Zero-order reduction returns an empty zero-response model.
    let zero_ord = prima_reduce(
        g.as_view(),
        c.as_view(),
        b.view(),
        None,
        PrimaOptions::default().with_order(0),
        Executor::Seq,
    )
    .expect("zero-order PRIMA");
    assert_eq!(zero_ord.order(), 0);
    let h_zero = zero_ord.eval_freq(s).expect("eval zero-order");
    assert_eq!(h_zero[(0, 0)], Complex::from_cartesian(0.0, 0.0));

    // 3. Non-passive system (-G) fails verify_congruence_passivity.
    let mut neg_g = g.clone();

    for v in neg_g.values_mut() {
        *v = -*v;
    }

    let non_passive = prima_reduce(
        neg_g.as_view(),
        c.as_view(),
        b.view(),
        None,
        PrimaOptions::default().with_order(3),
        Executor::Seq,
    )
    .expect("non-passive PRIMA");
    assert!(!non_passive.verify_congruence_passivity(1e-10));

    // 4. f32 scalar path works cleanly.
    let mut g32_coo = Coo::<f32, usize>::new(4, 4);
    let mut c32_coo = Coo::<f32, usize>::new(4, 4);

    for i in 0..4 {
        g32_coo.push(i, i, 2.0);
        c32_coo.push(i, i, 0.5);

        if i + 1 < 4 {
            g32_coo.push(i, i + 1, -0.5);
            g32_coo.push(i + 1, i, -0.5);
        }
    }

    let (g32, _) = g32_coo.compile_csc().expect("G32");
    let (c32, _) = c32_coo.compile_csc().expect("C32");
    let mut b32 = Mat::<f32>::zeros(4, 1);
    b32[(0, 0)] = 1.0;

    let m32 = prima_reduce(
        g32.as_view(),
        c32.as_view(),
        b32.view(),
        None,
        PrimaOptions::default()
            .with_order(4)
            .with_deflation_tol(1e-6),
        Executor::Seq,
    )
    .expect("f32 PRIMA");
    assert_eq!(m32.order(), 4);
    assert!(m32.verify_congruence_passivity(1e-5));
    let h32 = m32
        .eval_freq(Complex::from_cartesian(0.0_f32, 2.0_f32))
        .expect("eval f32");
    assert!(h32[(0, 0)].re > 0.0);

    // 5. Complex<f64> scalar path works cleanly.
    let mut gc_coo = Coo::<Complex<f64>, usize>::new(4, 4);
    let mut cc_coo = Coo::<Complex<f64>, usize>::new(4, 4);

    for i in 0..4 {
        gc_coo.push(i, i, Complex::from_cartesian(3.0, 0.5));
        cc_coo.push(i, i, Complex::from_cartesian(1.0, 0.0));

        if i + 1 < 4 {
            gc_coo.push(i, i + 1, Complex::from_cartesian(-0.5, 0.1));
            gc_coo.push(i + 1, i, Complex::from_cartesian(-0.5, -0.1));
        }
    }

    let (gc, _) = gc_coo.compile_csc().expect("Gc");
    let (cc, _) = cc_coo.compile_csc().expect("Cc");
    let mut bc = Mat::<Complex<f64>>::zeros(4, 1);
    bc[(0, 0)] = Complex::from_cartesian(1.0, 0.0);

    let mc = prima_reduce(
        gc.as_view(),
        cc.as_view(),
        bc.view(),
        None,
        PrimaOptions::default().with_order(4),
        Executor::Seq,
    )
    .expect("complex PRIMA");
    assert_eq!(mc.order(), 4);
    assert!(mc.verify_congruence_passivity(1e-12));
    let hc = mc
        .eval_freq(Complex::from_cartesian(0.0, 2.0))
        .expect("eval complex");
    assert!(hc[(0, 0)].re > 0.0);
}

#[cfg(feature = "dense")]
#[test]
fn loewner_handles_proper_feedthrough_f32_and_validation_errors() {
    // Proper rational admittance with nonzero feedthrough D = 0.25:
    // Y(s) = 0.25 + 1 / (2 + s) + 2 / (s^2 + 0.6 s + 9)  -> descriptor degree = 1 + 2 + 1 = 4.
    let eval_y = |s: Complex<f64>| -> Complex<f64> {
        let d = Complex::from_cartesian(0.25, 0.0);
        let t1 = Complex::from_cartesian(1.0, 0.0) / (s + Complex::from_cartesian(2.0, 0.0));
        let denom2 =
            s * s + s * Complex::from_cartesian(0.6, 0.0) + Complex::from_cartesian(9.0, 0.0);
        let t2 = Complex::from_cartesian(2.0, 0.0) / denom2;
        d + t1 + t2
    };

    let samples: Vec<_> = (0..20)
        .map(|k| {
            let w = 0.2 + 0.5 * (k as f64);
            let s = Complex::from_cartesian(0.0, w);
            LoewnerSample::scalar(s, eval_y(s))
        })
        .collect();

    let model = loewner_interpolate(&samples, LoewnerOptions::default())
        .expect("proper Loewner interpolation");
    assert_eq!(model.order(), 4);

    for &w in &[0.1, 1.35, 3.0, 6.25, 25.0] {
        let s = Complex::from_cartesian(0.0, w);
        let mut exact = Mat::zeros(1, 1);
        exact[(0, 0)] = eval_y(s);
        let approx = model.eval_freq(s).expect("eval proper");
        assert!(rel_frob_error(&approx, &exact) < 1e-10);
    }

    // max_order cap works cleanly.
    let capped = loewner_interpolate(&samples, LoewnerOptions::default().with_max_order(Some(2)))
        .expect("capped Loewner");
    assert_eq!(capped.order(), 2);

    // f32 Loewner interpolation works cleanly.
    let samples32: Vec<LoewnerSample<f32>> = (0..12)
        .map(|k| {
            let s = Complex::from_cartesian(0.0_f32, 0.5_f32 + (k as f32));
            let val = Complex::from_cartesian(1.0_f32, 0.0_f32)
                / (s + Complex::from_cartesian(1.5_f32, 0.0_f32));
            LoewnerSample::scalar(s, val)
        })
        .collect();
    let m32 = loewner_interpolate(&samples32, LoewnerOptions::default().with_svd_tol(1e-5))
        .expect("f32 Loewner");
    assert_eq!(m32.order(), 1);
    let h32 = m32
        .eval_freq(Complex::from_cartesian(0.0_f32, 4.0_f32))
        .expect("eval f32");
    let exact32 =
        Complex::from_cartesian(1.0_f32, 0.0_f32) / Complex::from_cartesian(1.5_f32, 4.0_f32);
    assert!((h32[(0, 0)] - exact32).abs() < 1e-5);

    // Validation errors: too few samples, duplicate frequencies, non-square passivity.
    assert!(matches!(
        loewner_interpolate(&samples[..1], LoewnerOptions::default()),
        Err(SolveError::InvalidOption { .. })
    ));

    let dup = vec![samples[0].clone(), samples[0].clone()];
    assert!(matches!(
        loewner_interpolate(&dup, LoewnerOptions::default()),
        Err(SolveError::InvalidOption { .. })
    ));

    // Rectangular 1×2 transfer matrix must return NonSquare on check_frequency_passivity.
    let rect_samples: Vec<_> = (0..6)
        .map(|k| {
            let s = Complex::from_cartesian(0.0, 1.0 + (k as f64));
            let mut h = Mat::zeros(1, 2);
            h[(0, 0)] = Complex::from_cartesian(1.0, 0.0) / (s + Complex::from_cartesian(1.0, 0.0));
            h[(0, 1)] = Complex::from_cartesian(1.0, 0.0) / (s + Complex::from_cartesian(2.0, 0.0));
            LoewnerSample::new(s, h)
        })
        .collect();
    let rect_model =
        loewner_interpolate(&rect_samples, LoewnerOptions::default()).expect("rect Loewner");
    assert_eq!(rect_model.num_outputs(), 1);
    assert_eq!(rect_model.num_inputs(), 2);
    assert!(matches!(
        rect_model.check_frequency_passivity(&[1.0], 1e-10),
        Err(SolveError::NonSquare)
    ));
}
