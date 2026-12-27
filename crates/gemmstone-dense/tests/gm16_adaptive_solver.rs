//! Comprehensive integration tests for Track B of Sprint GM16:
//! Automatic condition-number-driven adaptive-precision dense solver (`AdaptiveSolver`).

#[cfg(feature = "double-double")]
use gemmstone_dense::Lu;
use gemmstone_dense::{
    AdaptiveMode, AdaptiveOptions, AdaptiveSolver, Col, Complex, Executor, Mat, NumericError,
    SolveError, componentwise_backward_error,
};

fn rel_err_f64(computed: &[f64], exact: &[f64]) -> f64 {
    assert_eq!(computed.len(), exact.len());

    let num = computed
        .iter()
        .zip(exact)
        .map(|(&c, &e)| {
            let d = c - e;
            d * d
        })
        .sum::<f64>()
        .sqrt();
    let den = exact.iter().map(|&e| e * e).sum::<f64>().sqrt();

    if den == 0.0 { num } else { num / den }
}

fn rel_err_complex(computed: &[Complex<f64>], exact: &[Complex<f64>]) -> f64 {
    assert_eq!(computed.len(), exact.len());

    let num = computed
        .iter()
        .zip(exact)
        .map(|(&c, &e)| {
            let dr = c.re - e.re;
            let di = c.im - e.im;
            dr * dr + di * di
        })
        .sum::<f64>()
        .sqrt();
    let den = exact
        .iter()
        .map(|&e| e.re * e.re + e.im * e.im)
        .sum::<f64>()
        .sqrt();

    if den == 0.0 { num } else { num / den }
}

/// Build a real nonsymmetric matrix `Q1 * diag(s_k) * Q2^T` with geometric singular values
/// spanning `[1 / kappa, 1]`.
fn build_real_conditioned(n: usize, kappa: f64) -> (Mat<f64>, Col<f64>, Col<f64>) {
    let mut u: Vec<f64> = (0..n)
        .map(|i| (((i * 13 + 3) % 17) as f64 - 8.0) + 0.15)
        .collect();
    let unorm = u.iter().map(|x| x * x).sum::<f64>().sqrt();

    for x in &mut u {
        *x /= unorm;
    }

    let mut v: Vec<f64> = (0..n)
        .map(|i| (((i * 7 + 9) % 19) as f64 - 9.0) - 0.1)
        .collect();
    let vnorm = v.iter().map(|x| x * x).sum::<f64>().sqrt();

    for x in &mut v {
        *x /= vnorm;
    }

    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0_f64;

            for k in 0..n {
                let s_k = kappa.powf(-(k as f64) / ((n - 1).max(1) as f64));
                let q1_ik = (if i == k { 1.0 } else { 0.0 }) - 2.0 * u[i] * u[k];
                let q2_jk = (if j == k { 1.0 } else { 0.0 }) - 2.0 * v[j] * v[k];
                sum += q1_ik * s_k * q2_jk;
            }

            a[(i, j)] = sum;
        }
    }

    let x_true = Col::from_fn(n, |j| 0.8 + 0.1 * ((j % 9) as f64 - 4.0));
    let mut b = Col::<f64>::zeros(n);

    for i in 0..n {
        let mut s = 0.0_f64;

        for j in 0..n {
            s += a[(i, j)] * x_true[j];
        }

        b[i] = s;
    }

    (a, b, x_true)
}

type ComplexSystem = (Mat<Complex<f64>>, Col<Complex<f64>>, Col<Complex<f64>>);

/// Build a complex conditioned matrix `U1 * diag(s_k) * U2^H` with geometric singular values
/// spanning `[1 / kappa, 1]`.
fn build_complex_conditioned(n: usize, kappa: f64) -> ComplexSystem {
    let mut u: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            Complex::from_cartesian(
                (((i * 7 + 3) % 15) as f64 - 7.0) * 0.25 + 0.1,
                (((i * 11 + 5) % 13) as f64 - 6.0) * 0.25 - 0.05,
            )
        })
        .collect();
    let unorm = u
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt();

    for z in &mut u {
        z.re /= unorm;
        z.im /= unorm;
    }

    let mut v: Vec<Complex<f64>> = (0..n)
        .map(|i| {
            Complex::from_cartesian(
                (((i * 5 + 1) % 17) as f64 - 8.0) * 0.2 - 0.07,
                (((i * 13 + 7) % 11) as f64 - 5.0) * 0.2 + 0.09,
            )
        })
        .collect();
    let vnorm = v
        .iter()
        .map(|z| z.re * z.re + z.im * z.im)
        .sum::<f64>()
        .sqrt();

    for z in &mut v {
        z.re /= vnorm;
        z.im /= vnorm;
    }

    let mut a = Mat::<Complex<f64>>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let mut sum = Complex::from_cartesian(0.0, 0.0);

            for k in 0..n {
                let s_k = kappa.powf(-(k as f64) / ((n - 1).max(1) as f64));
                let u1_ik = Complex::from_cartesian(if i == k { 1.0 } else { 0.0 }, 0.0)
                    - u[i] * u[k].conj() * Complex::from_cartesian(2.0, 0.0);
                let u2_jk = Complex::from_cartesian(if j == k { 1.0 } else { 0.0 }, 0.0)
                    - v[j] * v[k].conj() * Complex::from_cartesian(2.0, 0.0);
                sum += u1_ik * Complex::from_cartesian(s_k, 0.0) * u2_jk.conj();
            }

            a[(i, j)] = sum;
        }
    }

    let x_true = Col::from_fn(n, |j| {
        Complex::from_cartesian(
            0.7 + 0.08 * ((j % 7) as f64 - 3.0),
            -0.4 + 0.06 * ((j % 9) as f64 - 4.0),
        )
    });
    let mut b = Col::<Complex<f64>>::zeros(n);

    for i in 0..n {
        let mut s = Complex::from_cartesian(0.0, 0.0);

        for j in 0..n {
            s += a[(i, j)] * x_true[j];
        }

        b[i] = s;
    }

    (a, b, x_true)
}

#[cfg(feature = "double-double")]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

#[cfg(feature = "double-double")]
fn lcm_1_to(m: usize) -> u128 {
    let mut lcm = 1_u128;

    for k in 2..=(m as u128) {
        lcm = (lcm / gcd_u128(lcm, k)) * k;
    }

    lcm
}

/// Build the `n × n` integer-scaled Hilbert matrix `L * H_n` where `L = lcm(1..=2n-1)` so every
/// entry of `A`, `x_true`, and `b = A * x_true` is an exact integer in `f64` (zero rounding error
/// for `n <= 14`).
#[cfg(feature = "double-double")]
fn build_exact_scaled_hilbert(n: usize) -> (Mat<f64>, Col<f64>, Col<f64>) {
    let lcm = lcm_1_to(2 * n - 1);
    let mut a_int = vec![vec![0_i128; n]; n];
    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let entry = (lcm / ((i + j + 1) as u128)) as i128;
            assert!(
                (entry as u128) < (1_u128 << 53),
                "Hilbert entry exceeds f64 exact integer range"
            );
            a_int[i][j] = entry;
            a[(i, j)] = entry as f64;
        }
    }

    let x_int: Vec<i128> = (0..n)
        .map(|j| {
            let mag = (j as i128 % 5) + 1;
            if j % 2 == 0 { mag } else { -mag }
        })
        .collect();
    let x_true = Col::from_fn(n, |j| x_int[j] as f64);
    let mut b = Col::<f64>::zeros(n);

    for i in 0..n {
        let mut sum = 0_i128;

        for j in 0..n {
            sum += a_int[i][j] * x_int[j];
        }

        assert!(
            sum.unsigned_abs() < (1_u128 << 53),
            "Hilbert RHS entry exceeds f64 exact integer range"
        );
        b[i] = sum as f64;
    }

    (a, b, x_true)
}

/// Build a real stiff Modified Nodal Analysis (MNA) circuit matrix (`n = 10`, `cond ~ 1e14`)
/// combining micro-ohm shunt conductances (`G_hi = 10^14`) with `3 Ω^-1` leakage ground paths
/// and ideal voltage source branch stamps. All entries of `A`, `x_true`, and `b = A * x_true`
/// are exact integers `< 2^52` in `f64`.
#[cfg(feature = "double-double")]
fn build_exact_stiff_mna_real() -> (Mat<f64>, Col<f64>, Col<f64>) {
    let n = 10usize;
    let g_hi: i128 = 100_000_000_000_000; // 10^14 (non-power-of-2 -> FP64 Schur loses ~14 digits)
    let mut a_int = vec![vec![0_i128; n]; n];

    // Four tightly coupled node pairs (0-1, 2-3, 4-5, 6-7) + grounding leakage + inter-stage links.
    for pair in 0..4 {
        let u = 2 * pair;
        let v = u + 1;
        let g_lo = 3 + (pair as i128);

        a_int[u][u] += g_hi + g_lo;
        a_int[v][v] += g_hi + g_lo;
        a_int[u][v] -= g_hi;
        a_int[v][u] -= g_hi;
    }

    // Weak inter-pair couplings (conductance 1..3).
    for pair in 0..3 {
        let u = 2 * pair + 1;
        let v = 2 * (pair + 1);
        let g_link = (pair as i128) + 1;

        a_int[u][u] += g_link;
        a_int[v][v] += g_link;
        a_int[u][v] -= g_link;
        a_int[v][u] -= g_link;
    }

    // Two ideal voltage source branch stamps on rows/cols 8 and 9:
    // V_0 - V_3 = E_1, V_4 - V_7 = E_2.
    a_int[0][8] = 1;
    a_int[3][8] = -1;
    a_int[8][0] = 1;
    a_int[8][3] = -1;

    a_int[4][9] = 1;
    a_int[7][9] = -1;
    a_int[9][4] = 1;
    a_int[9][7] = -1;

    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            assert!(a_int[i][j].unsigned_abs() < (1_u128 << 53));
            a[(i, j)] = a_int[i][j] as f64;
        }
    }

    // Small exact integer node voltages and branch currents so every dot product stays < 2^52.
    let x_int: [i128; 10] = [5, 4, -3, -2, 6, 5, -4, -3, 2, -1];
    let x_true = Col::from_fn(n, |j| x_int[j] as f64);
    let mut b = Col::<f64>::zeros(n);

    for i in 0..n {
        let mut sum = 0_i128;

        for j in 0..n {
            sum += a_int[i][j] * x_int[j];
        }

        assert!(
            sum.unsigned_abs() < (1_u128 << 53),
            "MNA real RHS entry exceeds exact f64 range: {sum}"
        );
        b[i] = sum as f64;
    }

    (a, b, x_true)
}

/// Build a complex RF/AC stiff MNA matrix (`n = 8`, `cond ~ 1e14`) with tightly coupled complex
/// admittances `Y_hi = 10^14 + j * 7e13` and `3 + 2j` leakage + voltage source stamps, where every
/// real and imaginary part of `A`, `x_true`, and `b = A * x_true` is an exact integer `< 2^52`.
#[cfg(feature = "double-double")]
fn build_exact_stiff_mna_complex() -> ComplexSystem {
    let n = 8usize;
    let g_hi: i128 = 100_000_000_000_000;
    let b_hi: i128 = 70_000_000_000_000;
    let mut a_re = vec![vec![0_i128; n]; n];
    let mut a_im = vec![vec![0_i128; n]; n];

    // Three tightly coupled complex admittance pairs (0-1, 2-3, 4-5).
    for pair in 0..3 {
        let u = 2 * pair;
        let v = u + 1;
        let g_lo = 3 + (pair as i128);
        let b_lo = 2 + (pair as i128);

        a_re[u][u] += g_hi + g_lo;
        a_im[u][u] += b_hi + b_lo;
        a_re[v][v] += g_hi + g_lo;
        a_im[v][v] += b_hi + b_lo;

        a_re[u][v] -= g_hi;
        a_im[u][v] -= b_hi;
        a_re[v][u] -= g_hi;
        a_im[v][u] -= b_hi;
    }

    // Reactive inter-stage coupling between pairs.
    for pair in 0..2 {
        let u = 2 * pair + 1;
        let v = 2 * (pair + 1);

        a_re[u][u] += 2;
        a_im[u][u] -= 1;
        a_re[v][v] += 2;
        a_im[v][v] -= 1;

        a_re[u][v] -= 2;
        a_im[u][v] += 1;
        a_re[v][u] -= 2;
        a_im[v][u] += 1;
    }

    // Two ideal complex voltage source branch stamps (rows/cols 6 and 7).
    a_re[0][6] = 1;
    a_re[3][6] = -1;
    a_re[6][0] = 1;
    a_re[6][3] = -1;

    a_re[2][7] = 1;
    a_re[5][7] = -1;
    a_re[7][2] = 1;
    a_re[7][5] = -1;

    let mut a = Mat::<Complex<f64>>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            assert!(a_re[i][j].unsigned_abs() < (1_u128 << 53));
            assert!(a_im[i][j].unsigned_abs() < (1_u128 << 53));
            a[(i, j)] = Complex::from_cartesian(a_re[i][j] as f64, a_im[i][j] as f64);
        }
    }

    let x_re: [i128; 8] = [4, 3, -2, -1, 5, 4, 2, -3];
    let x_im: [i128; 8] = [-3, -2, 4, 3, -1, 0, 1, 2];
    let x_true = Col::from_fn(n, |j| {
        Complex::from_cartesian(x_re[j] as f64, x_im[j] as f64)
    });
    let mut b = Col::<Complex<f64>>::zeros(n);

    for i in 0..n {
        let mut sr = 0_i128;
        let mut si = 0_i128;

        for j in 0..n {
            sr += a_re[i][j] * x_re[j] - a_im[i][j] * x_im[j];
            si += a_re[i][j] * x_im[j] + a_im[i][j] * x_re[j];
        }

        assert!(
            sr.unsigned_abs() < (1_u128 << 53) && si.unsigned_abs() < (1_u128 << 53),
            "MNA complex RHS entry exceeds exact f64 range: ({sr}, {si})"
        );
        b[i] = Complex::from_cartesian(sr as f64, si as f64);
    }

    (a, b, x_true)
}

#[test]
fn well_conditioned_real_and_complex_select_reduced_precision_zero_escalations() {
    let n = 80usize;
    let (a_real, b_real, x_real_true) = build_real_conditioned(n, 10.0);
    let (a_cplx, b_cplx, x_cplx_true) = build_complex_conditioned(n, 10.0);

    let (x_real, rep_real) =
        AdaptiveSolver::solve(a_real.view(), b_real.view()).expect("real cond=10 solve succeeds");
    let (x_cplx, rep_cplx) = AdaptiveSolver::solve(a_cplx.view(), b_cplx.view())
        .expect("complex cond=10 solve succeeds");

    let fwd_real = rel_err_f64(x_real.as_slice(), x_real_true.as_slice());
    let fwd_cplx = rel_err_complex(x_cplx.as_slice(), x_cplx_true.as_slice());

    #[cfg(feature = "mixed-lu")]
    {
        assert!(
            matches!(
                rep_real.mode,
                AdaptiveMode::Fp16GmresIr | AdaptiveMode::Fp32GmresIr
            ),
            "expected Fp16GmresIr or Fp32GmresIr on real cond=10 n=80, got {:?}",
            rep_real.mode
        );
        assert!(
            matches!(
                rep_cplx.mode,
                AdaptiveMode::Fp16GmresIr | AdaptiveMode::Fp32GmresIr
            ),
            "expected Fp16GmresIr or Fp32GmresIr on complex cond=10 n=80, got {:?}",
            rep_cplx.mode
        );
    }

    #[cfg(not(feature = "mixed-lu"))]
    {
        assert!(matches!(
            rep_real.mode,
            AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
        ));
        assert!(matches!(
            rep_cplx.mode,
            AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
        ));
    }

    assert_eq!(
        rep_real.escalations, 0,
        "real cond=10 escalated unexpectedly"
    );
    assert_eq!(
        rep_cplx.escalations, 0,
        "complex cond=10 escalated unexpectedly"
    );
    assert!(
        rep_real.backward_error < 1.0e-14,
        "real berr = {:e}",
        rep_real.backward_error
    );
    assert!(
        rep_cplx.backward_error < 1.0e-14,
        "complex berr = {:e}",
        rep_cplx.backward_error
    );
    assert!(fwd_real < 1.0e-13, "real fwd_err = {fwd_real:e}");
    assert!(fwd_cplx < 1.0e-13, "complex fwd_err = {fwd_cplx:e}");
    assert!(
        rep_real.estimated_forward_error <= 1.0e-13,
        "real est_fwd = {:e}",
        rep_real.estimated_forward_error
    );
    assert!(
        rep_cplx.estimated_forward_error <= 1.0e-13,
        "complex est_fwd = {:e}",
        rep_cplx.estimated_forward_error
    );
    assert!(rep_real.rcond_1 > 0.0 && rep_real.estimated_cond_1 < 1.0e3);
    assert!(rep_cplx.rcond_1 > 0.0 && rep_cplx.estimated_cond_1 < 1.0e3);

    println!(
        "[cond=10 n=80] real: mode={:?} esc={} iters={} cond={:.2e} berr={:.2e} fwd={:.2e} | cplx: mode={:?} esc={} iters={} cond={:.2e} berr={:.2e} fwd={:.2e}",
        rep_real.mode,
        rep_real.escalations,
        rep_real.refinement_iterations,
        rep_real.estimated_cond_1,
        rep_real.backward_error,
        fwd_real,
        rep_cplx.mode,
        rep_cplx.escalations,
        rep_cplx.refinement_iterations,
        rep_cplx.estimated_cond_1,
        rep_cplx.backward_error,
        fwd_cplx,
    );
}

#[cfg(feature = "mixed-lu")]
#[test]
fn reduced_precision_bf16_and_fp32_selection_and_min_dim_override() {
    let n = 80usize;
    let (a_well, b_well, x_well_true) = build_real_conditioned(n, 10.0);

    let (x_bf16, rep_bf16) = AdaptiveSolver::solve_with_options(
        a_well.view(),
        b_well.view(),
        AdaptiveOptions::default().prefer_bf16_over_fp16(true),
        Executor::Seq,
    )
    .expect("BF16 preference solve succeeds");

    assert_eq!(rep_bf16.mode, AdaptiveMode::Bf16GmresIr);
    assert_eq!(rep_bf16.escalations, 0);
    assert!(rep_bf16.backward_error < 1.0e-14);
    assert!(rel_err_f64(x_bf16.as_slice(), x_well_true.as_slice()) < 1.0e-13);

    // Medium conditioning (cond ~ 1e4): automatically escalates from FP16 to Fp32GmresIr.
    let (a_mid, b_mid, _) = build_real_conditioned(n, 1.0e4);
    let (x_fp32_auto, rep_fp32_auto) =
        AdaptiveSolver::solve(a_mid.view(), b_mid.view()).expect("cond=1e4 auto FP32 succeeds");

    assert_eq!(rep_fp32_auto.mode, AdaptiveMode::Fp32GmresIr);
    assert_eq!(rep_fp32_auto.escalations, 1);
    assert!(rep_fp32_auto.backward_error < 1.0e-14);
    assert!(
        componentwise_backward_error(a_mid.view(), b_mid.view(), x_fp32_auto.view()).unwrap()
            < 1.0e-14
    );

    // Explicitly bypassing FP16 (fp16_max_cond = 0.0) hits Fp32GmresIr with 0 escalations.
    let (x_fp32, rep_fp32) = AdaptiveSolver::solve_with_options(
        a_mid.view(),
        b_mid.view(),
        AdaptiveOptions::default().fp16_max_cond(0.0),
        Executor::Seq,
    )
    .expect("FP32 GMRES-IR solve succeeds");

    assert_eq!(rep_fp32.mode, AdaptiveMode::Fp32GmresIr);
    assert_eq!(rep_fp32.escalations, 0);
    assert!(rep_fp32.backward_error < 1.0e-14);
    assert!(
        componentwise_backward_error(a_mid.view(), b_mid.view(), x_fp32.view()).unwrap() < 1.0e-14
    );

    println!(
        "[lowprec] bf16: mode={:?} berr={:.2e} | cond=1e4 auto: mode={:?} esc={} berr={:.2e} est_fwd={:.2e}",
        rep_bf16.mode,
        rep_bf16.backward_error,
        rep_fp32_auto.mode,
        rep_fp32_auto.escalations,
        rep_fp32_auto.backward_error,
        rep_fp32_auto.estimated_forward_error,
    );

    // Small matrix with explicit min_lowprec_dim(1) override triggers reduced precision.
    let (a_small, b_small, x_small_true) = build_real_conditioned(16, 10.0);
    let (x_small, rep_small) = AdaptiveSolver::solve_with_options(
        a_small.view(),
        b_small.view(),
        AdaptiveOptions::default().min_lowprec_dim(1),
        Executor::Seq,
    )
    .expect("small matrix with min_lowprec_dim(1) succeeds");

    assert!(matches!(
        rep_small.mode,
        AdaptiveMode::Fp16GmresIr | AdaptiveMode::Fp32GmresIr
    ));
    assert!(rel_err_f64(x_small.as_slice(), x_small_true.as_slice()) < 1.0e-13);
}

#[test]
fn moderately_conditioned_cond_1e8_selects_fp64_path() {
    let n = 48usize;
    let (a_real, b_real, _) = build_real_conditioned(n, 1.0e8);
    let (a_cplx, b_cplx, _) = build_complex_conditioned(n, 1.0e8);

    let (x_real, rep_real) =
        AdaptiveSolver::solve(a_real.view(), b_real.view()).expect("real cond=1e8 succeeds");
    let (x_cplx, rep_cplx) =
        AdaptiveSolver::solve(a_cplx.view(), b_cplx.view()).expect("complex cond=1e8 succeeds");

    assert!(
        matches!(
            rep_real.mode,
            AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
        ),
        "expected Fp64Lu/Fp64Refined on real cond=1e8 n=48, got {:?}",
        rep_real.mode
    );
    assert!(
        matches!(
            rep_cplx.mode,
            AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
        ),
        "expected Fp64Lu/Fp64Refined on complex cond=1e8 n=48, got {:?}",
        rep_cplx.mode
    );
    assert_eq!(rep_real.escalations, 0);
    assert_eq!(rep_cplx.escalations, 0);
    assert!(
        rep_real.backward_error < 1.0e-14,
        "real cond=1e8 berr = {:e}",
        rep_real.backward_error
    );
    assert!(
        rep_cplx.backward_error < 1.0e-14,
        "complex cond=1e8 berr = {:e}",
        rep_cplx.backward_error
    );
    assert!(
        componentwise_backward_error(a_real.view(), b_real.view(), x_real.view()).unwrap()
            < 1.0e-14
    );
    assert!(
        componentwise_backward_error(a_cplx.view(), b_cplx.view(), x_cplx.view()).unwrap()
            < 1.0e-14
    );
    assert!(
        rep_real.estimated_cond_1 > 1.0e7 && rep_real.estimated_cond_1 < 1.0e11,
        "unexpected cond estimate: {:e}",
        rep_real.estimated_cond_1
    );
    assert!(
        rep_cplx.estimated_cond_1 > 1.0e7 && rep_cplx.estimated_cond_1 < 1.0e11,
        "unexpected complex cond estimate: {:e}",
        rep_cplx.estimated_cond_1
    );

    println!(
        "[cond=1e8 n=48] real: mode={:?} esc={} iters={} cond={:.2e} berr={:.2e} est_fwd={:.2e} | cplx: mode={:?} esc={} iters={} cond={:.2e} berr={:.2e} est_fwd={:.2e}",
        rep_real.mode,
        rep_real.escalations,
        rep_real.refinement_iterations,
        rep_real.estimated_cond_1,
        rep_real.backward_error,
        rep_real.estimated_forward_error,
        rep_cplx.mode,
        rep_cplx.escalations,
        rep_cplx.refinement_iterations,
        rep_cplx.estimated_cond_1,
        rep_cplx.backward_error,
        rep_cplx.estimated_forward_error,
    );
}

#[cfg(feature = "double-double")]
#[test]
fn ill_conditioned_hilbert_h11_h12_h14_silently_escalate_to_double_double() {
    for (n, max_fwd_err) in [(11usize, 1.0e-14), (12usize, 1.0e-14), (14usize, 1.0e-10)] {
        let (a, b, x_true) = build_exact_scaled_hilbert(n);

        // Demonstrate plain FP64 Lu::new loses ~12-16 digits (or hits Singular on H_14).
        let fp64_fwd_err = match Lu::new(a.view()).and_then(|lu| lu.solve_vec(b.view())) {
            Ok(x_fp64) => rel_err_f64(x_fp64.as_slice(), x_true.as_slice()),
            Err(_) => f64::INFINITY,
        };

        assert!(
            fp64_fwd_err > 1.0e-3,
            "expected plain FP64 Lu to lose digits on H_{n}, got {fp64_fwd_err:e}"
        );

        let (x_adapt, rep) =
            AdaptiveSolver::solve(a.view(), b.view()).expect("AdaptiveSolver succeeds on Hilbert");
        let adapt_fwd_err = rel_err_f64(x_adapt.as_slice(), x_true.as_slice());

        assert_eq!(
            rep.mode,
            AdaptiveMode::DoubleDoubleLu,
            "H_{n} must silently escalate to DoubleDoubleLu, got {:?}",
            rep.mode
        );
        assert!(
            rep.escalations >= 1,
            "H_{n} must record at least one escalation"
        );
        assert!(
            adapt_fwd_err < max_fwd_err,
            "H_{n} AdaptiveSolver true forward error = {adapt_fwd_err:e} (plain FP64 = {fp64_fwd_err:e})"
        );
        assert!(
            rep.backward_error < 1.0e-14,
            "H_{n} backward error = {:e}",
            rep.backward_error
        );
        assert!(
            rep.rcond_1 > 0.0 && rep.estimated_cond_1 > 1.0e13,
            "H_{n} cond estimate = {:e}, rcond = {:e}",
            rep.estimated_cond_1,
            rep.rcond_1
        );

        println!(
            "[Hilbert H_{n}] plain_fp64_err={fp64_fwd_err:.2e} -> adaptive: mode={:?} esc={} cond={:.2e} berr={:.2e} true_fwd={adapt_fwd_err:.2e}",
            rep.mode, rep.escalations, rep.estimated_cond_1, rep.backward_error,
        );
    }
}

#[cfg(feature = "double-double")]
#[test]
fn stiff_mna_cond_1e14_real_and_complex_escalate_to_double_double() {
    // 1. Real stiff MNA (cond ~ 1.4e14).
    let (a_real, b_real, x_real_true) = build_exact_stiff_mna_real();
    let lu_real = Lu::new(a_real.view()).expect("plain FP64 Lu factors real MNA");
    let x_real_fp64 = lu_real
        .solve_vec(b_real.view())
        .expect("plain FP64 Lu solves real MNA");
    let fp64_real_err = rel_err_f64(x_real_fp64.as_slice(), x_real_true.as_slice());

    assert!(
        fp64_real_err > 1.0e-3,
        "expected plain FP64 Lu to lose digits on stiff real MNA, got {fp64_real_err:e}"
    );

    let (x_real_adapt, rep_real) = AdaptiveSolver::solve(a_real.view(), b_real.view())
        .expect("AdaptiveSolver solves stiff real MNA");
    let adapt_real_err = rel_err_f64(x_real_adapt.as_slice(), x_real_true.as_slice());

    assert_eq!(rep_real.mode, AdaptiveMode::DoubleDoubleLu);
    assert!(rep_real.escalations >= 1);
    assert!(
        adapt_real_err < 1.0e-14,
        "stiff real MNA AdaptiveSolver forward error = {adapt_real_err:e} (FP64 = {fp64_real_err:e})"
    );
    assert!(rep_real.estimated_cond_1 > 1.0e13);
    assert!(rep_real.estimated_forward_error < 1.0e-14);

    // 2. Complex RF/AC stiff MNA (cond ~ 1.5e14).
    let (a_cplx, b_cplx, x_cplx_true) = build_exact_stiff_mna_complex();
    let lu_cplx = Lu::new(a_cplx.view()).expect("plain FP64 Lu factors complex MNA");
    let x_cplx_fp64 = lu_cplx
        .solve_vec(b_cplx.view())
        .expect("plain FP64 Lu solves complex MNA");
    let fp64_cplx_err = rel_err_complex(x_cplx_fp64.as_slice(), x_cplx_true.as_slice());

    assert!(
        fp64_cplx_err > 1.0e-3,
        "expected plain FP64 Lu to lose digits on stiff complex MNA, got {fp64_cplx_err:e}"
    );

    let (x_cplx_adapt, rep_cplx) = AdaptiveSolver::solve(a_cplx.view(), b_cplx.view())
        .expect("AdaptiveSolver solves stiff complex MNA");
    let adapt_cplx_err = rel_err_complex(x_cplx_adapt.as_slice(), x_cplx_true.as_slice());

    assert_eq!(rep_cplx.mode, AdaptiveMode::DoubleDoubleLu);
    assert!(rep_cplx.escalations >= 1);
    assert!(
        adapt_cplx_err < 1.0e-14,
        "stiff complex MNA AdaptiveSolver forward error = {adapt_cplx_err:e} (FP64 = {fp64_cplx_err:e})"
    );
    assert!(rep_cplx.estimated_cond_1 > 1.0e13);
    assert!(rep_cplx.estimated_forward_error < 1.0e-14);

    println!(
        "[Stiff MNA 1e14] real: fp64={fp64_real_err:.2e} -> {:?} (esc={}, cond={:.2e}, true_fwd={adapt_real_err:.2e}) | cplx: fp64={fp64_cplx_err:.2e} -> {:?} (esc={}, cond={:.2e}, true_fwd={adapt_cplx_err:.2e})",
        rep_real.mode,
        rep_real.escalations,
        rep_real.estimated_cond_1,
        rep_cplx.mode,
        rep_cplx.escalations,
        rep_cplx.estimated_cond_1,
    );
}

#[cfg(feature = "double-double")]
#[test]
fn multi_rhs_cond_1e14_all_columns_hit_full_f64_accuracy() {
    // Real multi-RHS on exact scaled Hilbert H_11 (cond ~ 5e14).
    let n = 11usize;
    let nrhs = 4usize;
    let (a, _, _) = build_exact_scaled_hilbert(n);
    let mut x_true_mat = Mat::<f64>::zeros(n, nrhs);
    let mut rhs_mat = Mat::<f64>::zeros(n, nrhs);

    for col in 0..nrhs {
        for i in 0..n {
            let val = ((i + col * 3) as i64 % 7) - 3;
            x_true_mat[(i, col)] = val as f64;
        }

        for i in 0..n {
            let mut acc = 0_i128;

            for j in 0..n {
                acc += (a[(i, j)] as i128) * (x_true_mat[(j, col)] as i128);
            }

            assert!(acc.unsigned_abs() < (1_u128 << 53));
            rhs_mat[(i, col)] = acc as f64;
        }
    }

    let (x_sol, rep) = AdaptiveSolver::solve_mat_with_options(
        a.view(),
        rhs_mat.view(),
        AdaptiveOptions::default(),
        Executor::Seq,
    )
    .expect("multi-RHS real cond=1e14 succeeds");

    assert_eq!(rep.mode, AdaptiveMode::DoubleDoubleLu);
    assert!(rep.escalations >= 1);

    for col in 0..nrhs {
        let got: Vec<f64> = (0..n).map(|i| x_sol[(i, col)]).collect();
        let exact: Vec<f64> = (0..n).map(|i| x_true_mat[(i, col)]).collect();
        let err = rel_err_f64(&got, &exact);

        assert!(
            err < 1.0e-14,
            "real multi-RHS col {col} forward error = {err:e}"
        );
    }

    // Complex multi-RHS on stiff RF/AC MNA (cond ~ 1.5e14).
    let (ac, _, _) = build_exact_stiff_mna_complex();
    let nc = ac.nrows();
    let nrhs_c = 3usize;
    let mut xc_true = Mat::<Complex<f64>>::zeros(nc, nrhs_c);
    let mut bc_mat = Mat::<Complex<f64>>::zeros(nc, nrhs_c);

    for col in 0..nrhs_c {
        for i in 0..nc {
            let re = ((i as i64 + 2 * col as i64) % 5) - 2;
            let im = (((i + col) as i64) % 5) - 2;
            xc_true[(i, col)] = Complex::from_cartesian(re as f64, im as f64);
        }

        for i in 0..nc {
            let mut sr = 0_i128;
            let mut si = 0_i128;

            for j in 0..nc {
                let ar = ac[(i, j)].re as i128;
                let ai = ac[(i, j)].im as i128;
                let xr = xc_true[(j, col)].re as i128;
                let xi = xc_true[(j, col)].im as i128;
                sr += ar * xr - ai * xi;
                si += ar * xi + ai * xr;
            }

            assert!(sr.unsigned_abs() < (1_u128 << 53) && si.unsigned_abs() < (1_u128 << 53));
            bc_mat[(i, col)] = Complex::from_cartesian(sr as f64, si as f64);
        }
    }

    let (xc_sol, rep_c) = AdaptiveSolver::solve_mat(ac.view(), bc_mat.view())
        .expect("multi-RHS complex cond=1e14 succeeds");

    assert_eq!(rep_c.mode, AdaptiveMode::DoubleDoubleLu);
    assert!(rep_c.escalations >= 1);

    for col in 0..nrhs_c {
        let got: Vec<Complex<f64>> = (0..nc).map(|i| xc_sol[(i, col)]).collect();
        let exact: Vec<Complex<f64>> = (0..nc).map(|i| xc_true[(i, col)]).collect();
        let err = rel_err_complex(&got, &exact);

        assert!(
            err < 1.0e-14,
            "complex multi-RHS col {col} forward error = {err:e}"
        );
    }
}

#[test]
fn genuinely_singular_matrices_return_singular_error() {
    // 1. Structurally zero row.
    let zero_row = Mat::from_rows([[1.0_f64, 2.0, 3.0], [0.0, 0.0, 0.0], [4.0, 5.0, 6.0]]);
    let b3 = Col::from_slice(&[1.0_f64, 2.0, 3.0]);

    assert!(matches!(
        AdaptiveSolver::solve(zero_row.view(), b3.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // 2. Linearly dependent integer matrix where non-power-of-2 pivots (10) create ~1e-32 noise in
    //    DoubleDouble elimination: must still be cleanly rejected as Singular.
    let dep = Mat::from_rows([[7.0_f64, 1.0, 8.0], [3.0, 2.0, 5.0], [10.0, 3.0, 13.0]]);

    assert!(matches!(
        AdaptiveSolver::solve(dep.view(), b3.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // 3. Exact rank-1 matrix of order 8.
    let rank1 = Mat::from_fn(8, 8, |i, j| ((i + 1) * (j + 1)) as f64);
    let b8 = Col::from_fn(8, |i| (i + 1) as f64);

    assert!(matches!(
        AdaptiveSolver::solve(rank1.view(), b8.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));

    // 4. Complex singular matrix (rank 1 over C).
    let c_sing = Mat::from_rows([
        [
            Complex::from_cartesian(1.0_f64, 1.0),
            Complex::from_cartesian(2.0, 2.0),
        ],
        [
            Complex::from_cartesian(3.0, -1.0),
            Complex::from_cartesian(6.0, -2.0),
        ],
    ]);
    let bc2 = Col::from_slice(&[
        Complex::from_cartesian(1.0_f64, 0.0),
        Complex::from_cartesian(0.0, 1.0),
    ]);

    assert!(matches!(
        AdaptiveSolver::solve(c_sing.view(), bc2.view()),
        Err(SolveError::Numeric(NumericError::Singular { .. }))
    ));
}

#[test]
fn edge_cases_and_option_validation() {
    // Empty 0x0 system.
    let a0 = Mat::<f64>::zeros(0, 0);
    let b0 = Col::<f64>::zeros(0);
    let (x0, rep0) = AdaptiveSolver::solve(a0.view(), b0.view()).expect("0x0 succeeds");

    assert_eq!(x0.len(), 0);
    assert_eq!(rep0.mode, AdaptiveMode::Fp64Lu);
    assert_eq!(rep0.rcond_1, 1.0);
    assert_eq!(rep0.estimated_cond_1, 1.0);
    assert_eq!(rep0.backward_error, 0.0);

    // Non-square matrix.
    let rect = Mat::<f64>::zeros(3, 2);
    let b3 = Col::<f64>::zeros(3);

    assert_eq!(
        AdaptiveSolver::solve(rect.view(), b3.view()),
        Err(SolveError::NonSquare)
    );

    // RHS dimension mismatch.
    let eye3 = Mat::<f64>::identity(3);
    let b2 = Col::<f64>::zeros(2);

    assert!(matches!(
        AdaptiveSolver::solve(eye3.view(), b2.view()),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // Non-finite input.
    let mut bad = Mat::<f64>::identity(2);
    bad[(0, 1)] = f64::NAN;

    assert_eq!(
        AdaptiveSolver::solve(bad.view(), b2.view()),
        Err(SolveError::NonFinite)
    );

    // Invalid options.
    assert!(matches!(
        AdaptiveOptions::default()
            .target_forward_error(-1.0)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "target_forward_error",
            ..
        })
    ));
    assert!(matches!(
        AdaptiveOptions::default()
            .target_backward_error(f64::NAN)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "target_backward_error",
            ..
        })
    ));
    assert!(matches!(
        AdaptiveOptions::default().fp16_max_cond(-5.0).validate(),
        Err(SolveError::InvalidOption {
            name: "fp16_max_cond",
            ..
        })
    ));
    assert!(matches!(
        AdaptiveOptions::default()
            .fp32_max_cond(f64::INFINITY)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "fp32_max_cond",
            ..
        })
    ));
    assert!(matches!(
        AdaptiveOptions::default().fp64_max_cond(-1.0).validate(),
        Err(SolveError::InvalidOption {
            name: "fp64_max_cond",
            ..
        })
    ));

    // Disabling reduced precision forces FP64 even on large well-conditioned systems.
    let (a80, b80, x80_true) = build_real_conditioned(80, 10.0);
    let (x80, rep80) = AdaptiveSolver::solve_with_options(
        a80.view(),
        b80.view(),
        AdaptiveOptions::default().allow_reduced_precision(false),
        Executor::Seq,
    )
    .expect("disabled reduced precision succeeds");

    assert!(matches!(
        rep80.mode,
        AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
    ));
    assert_eq!(rep80.escalations, 0);
    assert!(rel_err_f64(x80.as_slice(), x80_true.as_slice()) < 1.0e-13);

    // Disabling DoubleDouble escalation keeps ill-conditioned solvable systems on FP64.
    let (a_mod, b_mod, _) = build_real_conditioned(16, 1.0e8);
    let (_, rep_nodd) = AdaptiveSolver::solve_with_options(
        a_mod.view(),
        b_mod.view(),
        AdaptiveOptions::default()
            .fp64_max_cond(1.0e5)
            .allow_double_double_escalation(false),
        Executor::Seq,
    )
    .expect("disabled DD escalation still solves via FP64");

    assert!(matches!(
        rep_nodd.mode,
        AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
    ));
}

#[cfg(feature = "serde")]
#[test]
fn adaptive_types_serde_roundtrip() {
    let opts = AdaptiveOptions::default()
        .target_backward_error(1.0e-13)
        .target_forward_error(1.0e-12)
        .prefer_bf16_over_fp16(true);
    let json = serde_json::to_string(&opts).expect("serialize AdaptiveOptions");
    let decoded: AdaptiveOptions =
        serde_json::from_str(&json).expect("deserialize AdaptiveOptions");

    assert_eq!(decoded, opts);

    let (a, b, _) = build_real_conditioned(8, 10.0);
    let (_, rep) = AdaptiveSolver::solve(a.view(), b.view()).expect("solve succeeds");
    let rep_json = serde_json::to_string(&rep).expect("serialize AdaptiveReport");
    let rep_decoded: gemmstone_dense::AdaptiveReport =
        serde_json::from_str(&rep_json).expect("deserialize AdaptiveReport");

    assert_eq!(rep_decoded, rep);
}

#[cfg(feature = "mixed-lu")]
#[test]
fn bf16_gmres_ir_certifies_moderately_conditioned_systems_above_cond_64() {
    // Regression test for the BF16 certification gate (`u_bf16 = 2^-8 ~ 3.9e-3`):
    // previously `cond_est * u_bf16 < 0.25` rejected every matrix with `cond_est >= 64`
    // whenever `cond_est * omega > target_forward_error`. Verify BF16 GMRES-IR certifies
    // real and complex systems with `64 < cond_est <= 500` directly with 0 escalations.
    let n = 80usize;

    for &kappa in &[20.0_f64, 50.0] {
        let (a_real, b_real, x_real_true) = build_real_conditioned(n, kappa);
        let (x_real, rep_real) = AdaptiveSolver::solve_with_options(
            a_real.view(),
            b_real.view(),
            AdaptiveOptions::default()
                .prefer_bf16_over_fp16(true)
                .target_forward_error(1.0e-14),
            Executor::Seq,
        )
        .expect("BF16 GMRES-IR must certify real system with cond_est in 64..500");

        let fwd_real = rel_err_f64(x_real.as_slice(), x_real_true.as_slice());

        assert!(
            rep_real.estimated_cond_1 > 64.0 && rep_real.estimated_cond_1 <= 500.0,
            "expected 64 < cond_est <= 500 on kappa={kappa}, got {:.2e}",
            rep_real.estimated_cond_1
        );
        assert_eq!(
            rep_real.mode,
            AdaptiveMode::Bf16GmresIr,
            "kappa={kappa} (cond_1={:.2e}) escalated instead of certifying in BF16",
            rep_real.estimated_cond_1
        );
        assert_eq!(rep_real.escalations, 0);
        assert!(rep_real.backward_error < 1.0e-14);
        assert!(rep_real.estimated_forward_error <= 1.0e-14);
        assert!(fwd_real < 1.0e-13, "real BF16 fwd_err = {fwd_real:e}");
    }

    let (a_cplx, b_cplx, x_cplx_true) = build_complex_conditioned(n, 40.0);
    let (x_cplx, rep_cplx) = AdaptiveSolver::solve_with_options(
        a_cplx.view(),
        b_cplx.view(),
        AdaptiveOptions::default()
            .prefer_bf16_over_fp16(true)
            .target_forward_error(1.0e-14),
        Executor::Seq,
    )
    .expect("BF16 GMRES-IR must certify complex system with cond_est in 64..500");

    let fwd_cplx = rel_err_complex(x_cplx.as_slice(), x_cplx_true.as_slice());

    assert!(
        rep_cplx.estimated_cond_1 > 64.0 && rep_cplx.estimated_cond_1 <= 500.0,
        "expected complex 64 < cond_est <= 500, got {:.2e}",
        rep_cplx.estimated_cond_1
    );
    assert_eq!(rep_cplx.mode, AdaptiveMode::Bf16GmresIr);
    assert_eq!(rep_cplx.escalations, 0);
    assert!(rep_cplx.backward_error < 1.0e-14);
    assert!(rep_cplx.estimated_forward_error <= 1.0e-14);
    assert!(fwd_cplx < 1.0e-13, "complex BF16 fwd_err = {fwd_cplx:e}");

    // Higher condition number (`kappa = 1e4`) must still cleanly escalate from BF16 to FP32.
    let (a_hi, b_hi, _) = build_real_conditioned(n, 1.0e4);
    let (_, rep_hi) = AdaptiveSolver::solve_with_options(
        a_hi.view(),
        b_hi.view(),
        AdaptiveOptions::default().prefer_bf16_over_fp16(true),
        Executor::Seq,
    )
    .expect("BF16 must cleanly escalate on kappa=1e4");

    assert_eq!(rep_hi.mode, AdaptiveMode::Fp32GmresIr);
    assert_eq!(rep_hi.escalations, 1);
    assert!(rep_hi.backward_error < 1.0e-14);
}

/// Build an exact orthogonal SVD matrix `A = Q_1 * diag(s_k) * Q_2^T` with geometric singular
/// values spanning `[1 / kappa, 1]` (exact `κ₂(A) = kappa`) using dense Givens chains whose
/// 1-norm overhead stays below `~1.09x`, so both `κ₂(A) = kappa` and `κ₁(A) <= 500` hold
/// simultaneously for `kappa ∈ {100, 300, 450}`.
#[cfg(feature = "mixed-lu")]
fn build_orthogonal_svd_conditioned(n: usize, kappa: f64) -> (Mat<f64>, Col<f64>, Col<f64>) {
    let apply_givens_chain = |mat: &mut Mat<f64>, angle: f64, reverse: bool| {
        let (s, c) = angle.sin_cos();

        if reverse {
            for k in (0..n.saturating_sub(1)).rev() {
                for j in 0..n {
                    let a0 = mat[(k, j)];
                    let a1 = mat[(k + 1, j)];
                    mat[(k, j)] = c * a0 - s * a1;
                    mat[(k + 1, j)] = s * a0 + c * a1;
                }
            }
        } else {
            for k in 0..n.saturating_sub(1) {
                for j in 0..n {
                    let a0 = mat[(k, j)];
                    let a1 = mat[(k + 1, j)];
                    mat[(k, j)] = c * a0 - s * a1;
                    mat[(k + 1, j)] = s * a0 + c * a1;
                }
            }
        }
    };

    let mut q1 = Mat::<f64>::identity(n);
    let mut q2 = Mat::<f64>::identity(n);
    apply_givens_chain(&mut q1, 0.024, false);
    apply_givens_chain(&mut q2, -0.022, true);

    // Sanity check exact orthogonality of Q_1 and Q_2 so exact κ₂(A) == kappa.
    for q in [&q1, &q2] {
        let mut max_orth_err = 0.0_f64;

        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0_f64;

                for k in 0..n {
                    dot += q[(k, i)] * q[(k, j)];
                }

                let expected = if i == j { 1.0 } else { 0.0 };
                max_orth_err = max_orth_err.max((dot - expected).abs());
            }
        }

        assert!(
            max_orth_err < 1.0e-13,
            "SVD factor orthogonality error {max_orth_err:.3e}"
        );
    }

    let mut a = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            let mut sum = 0.0_f64;

            for k in 0..n {
                let s_k = kappa.powf(-(k as f64) / ((n - 1).max(1) as f64));
                sum += q1[(i, k)] * s_k * q2[(j, k)];
            }

            a[(i, j)] = sum;
        }
    }

    let x_true = Col::from_fn(n, |j| 0.75 + 0.12 * ((j % 9) as f64 - 4.0));
    let mut b = Col::<f64>::zeros(n);

    for i in 0..n {
        let mut s = 0.0_f64;

        for j in 0..n {
            s += a[(i, j)] * x_true[j];
        }

        b[i] = s;
    }

    (a, b, x_true)
}

#[cfg(feature = "mixed-lu")]
#[test]
fn bf16_zero_escalation_exit_gate_at_kappa_100_300_450() {
    let n = 80usize;

    for &target_fwd in &[1.0e-13_f64, 1.0e-14] {
        let opts = AdaptiveOptions::default()
            .prefer_bf16_over_fp16(true)
            .target_forward_error(target_fwd);

        for &kappa in &[100.0_f64, 300.0, 450.0] {
            let (a, b, x_true) = build_orthogonal_svd_conditioned(n, kappa);
            let (x, rep) =
                AdaptiveSolver::solve_with_options(a.view(), b.view(), opts, Executor::Seq).expect(
                    "BF16 GMRES-IR must certify kappa in {100, 300, 450} with 0 escalations",
                );

            let true_fwd = rel_err_f64(x.as_slice(), x_true.as_slice());

            println!(
                "[BF16 gate kappa={kappa:.0} tol={target_fwd:.0e}] mode={:?} esc={} iters={} cond_1={:.2e} berr={:.2e} est_fwd={:.2e} true_fwd={true_fwd:.2e}",
                rep.mode,
                rep.escalations,
                rep.refinement_iterations,
                rep.estimated_cond_1,
                rep.backward_error,
                rep.estimated_forward_error,
            );

            assert_eq!(
                rep.mode,
                AdaptiveMode::Bf16GmresIr,
                "kappa={kappa} tol={target_fwd:.0e} (cond_1={:.2e}) must remain in Bf16GmresIr",
                rep.estimated_cond_1
            );
            assert_eq!(
                rep.escalations, 0,
                "kappa={kappa} tol={target_fwd:.0e} escalated {} times (expected 0)",
                rep.escalations
            );
            assert!(
                rep.estimated_cond_1 >= kappa * 0.9 && rep.estimated_cond_1 <= 500.0,
                "expected cond_1 in [{:.1}, 500], got {:.2e}",
                kappa * 0.9,
                rep.estimated_cond_1
            );
            assert!(
                rep.estimated_forward_error <= target_fwd,
                "kappa={kappa} est_fwd={:.2e} > {target_fwd:.2e}",
                rep.estimated_forward_error
            );
            assert!(
                true_fwd <= target_fwd,
                "kappa={kappa} true_fwd={true_fwd:.2e} > {target_fwd:.2e}"
            );
        }
    }

    // Complex orthogonal SVD systems with exact κ₂(A) ∈ {100, 300, 450} (rotated by unit-modulus
    // complex phases so entries are genuinely complex while preserving exact singular values).
    let target_fwd = 1.0e-13;
    let opts = AdaptiveOptions::default()
        .prefer_bf16_over_fp16(true)
        .target_forward_error(target_fwd);

    for &kappa in &[100.0_f64, 300.0, 450.0] {
        let (a_real, _, _) = build_orthogonal_svd_conditioned(n, kappa);
        let mut a_c = Mat::<Complex<f64>>::zeros(n, n);

        for i in 0..n {
            let (si, ci) = (0.17 * (i as f64) + 0.3).sin_cos();
            let phase_l = Complex::from_cartesian(ci, si);

            for j in 0..n {
                let (sj, cj) = (-0.23 * (j as f64) + 0.1).sin_cos();
                let phase_r = Complex::from_cartesian(cj, sj);
                a_c[(i, j)] = phase_l * Complex::from_cartesian(a_real[(i, j)], 0.0) * phase_r;
            }
        }

        let x_c_true = Col::from_fn(n, |j| {
            Complex::from_cartesian(
                0.7 + 0.08 * ((j % 7) as f64 - 3.0),
                -0.4 + 0.06 * ((j % 9) as f64 - 4.0),
            )
        });
        let mut b_c = Col::<Complex<f64>>::zeros(n);

        for i in 0..n {
            let mut s = Complex::from_cartesian(0.0, 0.0);

            for j in 0..n {
                s += a_c[(i, j)] * x_c_true[j];
            }

            b_c[i] = s;
        }

        let (x_c, rep_c) =
            AdaptiveSolver::solve_with_options(a_c.view(), b_c.view(), opts, Executor::Seq)
                .expect("complex BF16 GMRES-IR must certify kappa in {100, 300, 450}");
        let true_fwd_c = rel_err_complex(x_c.as_slice(), x_c_true.as_slice());

        println!(
            "[BF16 gate complex kappa={kappa:.0}] mode={:?} esc={} iters={} cond_1={:.2e} berr={:.2e} est_fwd={:.2e} true_fwd={true_fwd_c:.2e}",
            rep_c.mode,
            rep_c.escalations,
            rep_c.refinement_iterations,
            rep_c.estimated_cond_1,
            rep_c.backward_error,
            rep_c.estimated_forward_error,
        );

        assert_eq!(rep_c.mode, AdaptiveMode::Bf16GmresIr);
        assert_eq!(rep_c.escalations, 0);
        assert!(rep_c.estimated_cond_1 >= kappa * 0.9 && rep_c.estimated_cond_1 <= 500.0);
        assert!(rep_c.estimated_forward_error <= target_fwd);
        assert!(true_fwd_c <= target_fwd);
    }

    // Also probe dense Householder `build_real_conditioned` where `cond_1` spans ~115..405
    // (confirming zero escalations on dense orthogonal SVD systems across the full BF16 band).
    for &kappa_householder in &[10.0_f64, 25.0, 45.0] {
        let (a, b, x_true) = build_real_conditioned(n, kappa_householder);
        let (x, rep) = AdaptiveSolver::solve_with_options(a.view(), b.view(), opts, Executor::Seq)
            .expect("dense Householder BF16 certify succeeds");
        let true_fwd = rel_err_f64(x.as_slice(), x_true.as_slice());

        println!(
            "[BF16 dense Householder kappa_2={kappa_householder:.0}] mode={:?} esc={} iters={} cond_1={:.2e} berr={:.2e} est_fwd={:.2e} true_fwd={true_fwd:.2e}",
            rep.mode,
            rep.escalations,
            rep.refinement_iterations,
            rep.estimated_cond_1,
            rep.backward_error,
            rep.estimated_forward_error,
        );

        assert_eq!(rep.mode, AdaptiveMode::Bf16GmresIr);
        assert_eq!(rep.escalations, 0);
        assert!(rep.estimated_forward_error <= target_fwd);
        assert!(true_fwd <= target_fwd);
    }

    // Verify cheap O(n) U-diagonal pre-rcond guard escalates manifestly ill-conditioned
    // systems cleanly out of BF16 -> FP32 -> FP64 without spurious failure.
    let (a_1e8, b_1e8, _) = build_real_conditioned(n, 1.0e8);
    let (x_1e8, rep_1e8) =
        AdaptiveSolver::solve_with_options(a_1e8.view(), b_1e8.view(), opts, Executor::Seq)
            .expect("ill-conditioned n=80 kappa=1e8 escalates cleanly to FP64");

    assert!(matches!(
        rep_1e8.mode,
        AdaptiveMode::Fp64Lu | AdaptiveMode::Fp64Refined
    ));
    assert!(rep_1e8.escalations >= 2);
    assert!(
        componentwise_backward_error(a_1e8.view(), b_1e8.view(), x_1e8.view()).unwrap() < 1.0e-14
    );
}
