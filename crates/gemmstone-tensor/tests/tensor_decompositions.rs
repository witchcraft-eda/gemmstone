//! Integration tests for `gemmstone-tensor` covering Tucker/HOSVD/ST-HOSVD/HOOI, CP-ALS,
//! Tensor-Train (TT-SVD, eval, dot, norm, add, round), and dense mode operations.
#![forbid(unsafe_code)]

use gemmstone_core::{
    Complex32, Complex64, Float, KernelReal, KernelScalar, Magnitude, MatrixView, One, SolveError,
    Zero,
};
use gemmstone_matrix::Mat;
use gemmstone_tensor::{
    CpAlsOptions, CpDecomp, Tensor, TensorTrain, TtOptions, TuckerDecomp, TuckerOptions, cp_als,
    hooi, hosvd, khatri_rao, st_hosvd, tt_svd,
};

struct TestRng(u64);

impl TestRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_signed(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64);
        2.0 * u - 1.0
    }

    fn next_scalar<T: KernelScalar>(&mut self) -> T {
        let re = T::Real::from_f64(self.next_signed());

        if T::IS_REAL {
            T::from_real(re)
        } else {
            let im = T::Real::from_f64(self.next_signed());
            T::from_real_imag(re, im)
        }
    }

    fn matrix<T: KernelScalar>(&mut self, rows: usize, cols: usize) -> Mat<T> {
        Mat::from_fn(rows, cols, |_, _| self.next_scalar::<T>())
    }
}

fn assert_orthonormal_columns<T: KernelScalar>(u: MatrixView<'_, T>, tol: f64) {
    let (m, n) = u.shape();

    for col_a in 0..n {
        for col_b in 0..n {
            let mut dot = T::ZERO;

            for row in 0..m {
                dot += u[(row, col_a)].conj() * u[(row, col_b)];
            }

            let expected = if col_a == col_b { T::ONE } else { T::ZERO };
            let err = (dot - expected).abs().to_f64();

            assert!(
                err < tol,
                "columns not orthonormal at ({col_a}, {col_b}): err={err}"
            );
        }
    }
}

fn make_synthetic_tucker<T: KernelScalar>(
    shape: &[usize],
    ranks: &[usize],
    seed: u64,
) -> Tensor<T> {
    let mut rng = TestRng::new(seed);
    let core = Tensor::from_fn(ranks, |_| rng.next_scalar::<T>());
    let factors: Vec<Mat<T>> = shape
        .iter()
        .zip(ranks)
        .map(|(&nk, &rk)| rng.matrix::<T>(nk, rk))
        .collect();
    let views: Vec<MatrixView<'_, T>> = factors.iter().map(Mat::view).collect();

    core.multi_mode_product(&views).unwrap()
}

fn make_synthetic_cp<T: KernelScalar>(shape: &[usize], rank: usize, seed: u64) -> Tensor<T> {
    let mut rng = TestRng::new(seed);
    let weights: Vec<T::Real> = (0..rank)
        .map(|r| T::Real::from_f64(1.0 + 0.5 * (r as f64)))
        .collect();
    let factors: Vec<Mat<T>> = shape
        .iter()
        .map(|&nk| {
            // Bias slightly toward well-conditioned independent columns by adding a diagonal shift
            // on top of random entries so synthetic rank-R tensors are genuinely full rank.
            Mat::from_fn(nk, rank, |i, r| {
                let base = rng.next_scalar::<T>();

                if i == r {
                    base + T::from_real(T::Real::from_f64(1.2))
                } else {
                    base
                }
            })
        })
        .collect();

    CpDecomp::from_parts(weights, factors)
        .unwrap()
        .reconstruct()
        .unwrap()
}

fn make_synthetic_tt<T: KernelScalar>(
    shape: &[usize],
    internal_ranks: &[usize],
    seed: u64,
) -> (TensorTrain<T>, Tensor<T>) {
    assert_eq!(internal_ranks.len() + 1, shape.len());

    let mut rng = TestRng::new(seed);
    let d = shape.len();
    let mut cores = Vec::with_capacity(d);

    for k in 0..d {
        let r_left = if k == 0 { 1 } else { internal_ranks[k - 1] };
        let r_right = if k + 1 == d { 1 } else { internal_ranks[k] };
        let core = Tensor::from_fn(&[r_left, shape[k], r_right], |_| rng.next_scalar::<T>());
        cores.push(core);
    }

    let tt = TensorTrain::from_cores(cores).unwrap();
    let dense = tt.to_tensor().unwrap();

    (tt, dense)
}

fn check_unfold_fold_and_mode_ops<T: KernelScalar>(tol: f64) {
    let mut rng = TestRng::new(0x1001);

    for shape in [&[3usize, 4, 2][..], &[2, 3, 4, 3][..]] {
        let tensor = Tensor::from_fn(shape, |_| rng.next_scalar::<T>());

        for mode in 0..shape.len() {
            let unfolded = tensor.unfold(mode).unwrap();
            let folded = Tensor::fold(unfolded.view(), mode, shape).unwrap();

            assert_eq!(tensor, folded);
        }

        // Verify mode-product commutativity on distinct modes: (X ×_0 A) ×_2 B == (X ×_2 B) ×_0 A.
        let a = rng.matrix::<T>(5, shape[0]);
        let b = rng.matrix::<T>(3, shape[2]);

        let lhs = tensor
            .mode_product(0, a.view())
            .unwrap()
            .mode_product(2, b.view())
            .unwrap();
        let rhs = tensor
            .mode_product(2, b.view())
            .unwrap()
            .mode_product(0, a.view())
            .unwrap();

        assert!(lhs.relative_error(&rhs).unwrap().to_f64() < tol);

        // Verify associativity along the same mode: (X ×_1 U) ×_1 V == X ×_1 (V * U).
        let u = rng.matrix::<T>(4, shape[1]);
        let v = rng.matrix::<T>(2, 4);
        let vu = Mat::from_fn(2, shape[1], |i, j| {
            let mut sum = T::ZERO;

            for k in 0..4 {
                sum += v[(i, k)] * u[(k, j)];
            }

            sum
        });

        let chained = tensor
            .mode_product(1, u.view())
            .unwrap()
            .mode_product(1, v.view())
            .unwrap();
        let fused = tensor.mode_product(1, vu.view()).unwrap();

        assert!(chained.relative_error(&fused).unwrap().to_f64() < tol);

        // Verify MTTKRP and MTTKRP_CONJ against explicit `unfold(mode) * khatri_rao`.
        let rank = 3usize;
        let factors: Vec<Mat<T>> = shape.iter().map(|&nk| rng.matrix::<T>(nk, rank)).collect();
        let views: Vec<MatrixView<'_, T>> = factors.iter().map(Mat::view).collect();

        for mode in 0..shape.len() {
            let fast = tensor.mttkrp(mode, &views).unwrap();
            let fast_conj = tensor.mttkrp_conj(mode, &views).unwrap();

            // Explicit Kolda–Bader Khatri–Rao product in reverse mode order.
            let other_modes: Vec<usize> = (0..shape.len()).filter(|&k| k != mode).rev().collect();
            let mut kr = factors[other_modes[0]].clone();

            for &m in &other_modes[1..] {
                kr = khatri_rao(kr.view(), factors[m].view()).unwrap();
            }

            let x_mat = tensor.unfold(mode).unwrap();
            let (rows, cols) = x_mat.shape();

            for r in 0..rank {
                for i in 0..rows {
                    let mut ref_plain = T::ZERO;
                    let mut ref_conj = T::ZERO;

                    for j in 0..cols {
                        ref_plain += x_mat[(i, j)] * kr[(j, r)];
                        ref_conj += x_mat[(i, j)] * kr[(j, r)].conj();
                    }

                    let err_plain = (fast[(i, r)] - ref_plain).abs().to_f64();
                    let err_conj = (fast_conj[(i, r)] - ref_conj).abs().to_f64();

                    assert!(err_plain < tol, "mttkrp mismatch mode={mode}: {err_plain}");
                    assert!(
                        err_conj < tol,
                        "mttkrp_conj mismatch mode={mode}: {err_conj}"
                    );
                }
            }
        }
    }

    // Verify Hermitian inner product properties: <a, a> == ‖a‖_F^2 and <a, b> == conj(<b, a>).
    let a = Tensor::from_fn(&[3, 2, 4], |_| rng.next_scalar::<T>());
    let b = Tensor::from_fn(&[3, 2, 4], |_| rng.next_scalar::<T>());
    let aa = a.inner_product(&a).unwrap();
    let ab = a.inner_product(&b).unwrap();
    let ba = b.inner_product(&a).unwrap();
    let norm_sq = a.frobenius_norm() * a.frobenius_norm();

    assert!((aa.real() - norm_sq).abs().to_f64() < tol * norm_sq.to_f64());
    assert!(aa.imag().abs().to_f64() < tol * norm_sq.to_f64());
    assert!((ab - ba.conj()).abs().to_f64() < tol * norm_sq.to_f64());
}

#[test]
fn unfold_fold_mode_product_and_mttkrp_all_scalars() {
    check_unfold_fold_and_mode_ops::<f32>(1e-4);
    check_unfold_fold_and_mode_ops::<f64>(1e-12);
    check_unfold_fold_and_mode_ops::<Complex32>(1e-4);
    check_unfold_fold_and_mode_ops::<Complex64>(1e-12);
}

#[test]
fn kolda_bader_3d_unfolding_exact_layout() {
    // Classic 3 × 4 × 2 Kolda–Bader ordering check:
    // frontal slice 0 has entries 1..=12 (col-major within slice), slice 1 has 13..=24.
    let tensor = Tensor::from_fn(&[3, 4, 2], |idx| {
        let (i0, i1, i2) = (idx[0], idx[1], idx[2]);
        (1 + i0 + 3 * i1 + 12 * i2) as f64
    });

    let x0 = tensor.unfold(0).unwrap();
    assert_eq!(x0.shape(), (3, 8));
    // Column j = i1 + 4 * i2.
    assert_eq!(x0[(0, 0)], 1.0);
    assert_eq!(x0[(2, 0)], 3.0);
    assert_eq!(x0[(0, 1)], 4.0);
    assert_eq!(x0[(0, 4)], 13.0);
    assert_eq!(x0[(2, 7)], 24.0);

    let x1 = tensor.unfold(1).unwrap();
    assert_eq!(x1.shape(), (4, 6));
    // Column j = i0 + 3 * i2.
    assert_eq!(x1[(0, 0)], 1.0);
    assert_eq!(x1[(1, 0)], 4.0);
    assert_eq!(x1[(0, 1)], 2.0);
    assert_eq!(x1[(0, 3)], 13.0);

    let x2 = tensor.unfold(2).unwrap();
    assert_eq!(x2.shape(), (2, 12));
    // Column j = i0 + 3 * i1.
    assert_eq!(x2[(0, 0)], 1.0);
    assert_eq!(x2[(0, 11)], 12.0);
    assert_eq!(x2[(1, 0)], 13.0);
    assert_eq!(x2[(1, 11)], 24.0);
}

fn check_tucker_exact_low_rank<T: KernelScalar>(tol: f64) {
    for (shape, ranks, seed) in [
        (&[6usize, 7, 5][..], &[2usize, 3, 2][..], 0x2001_u64),
        (&[5, 6, 4, 5], &[2, 2, 3, 2], 0x2002_u64),
    ] {
        let tensor = make_synthetic_tucker::<T>(shape, ranks, seed);

        let dec_hosvd =
            hosvd(&tensor, TuckerOptions::default().with_ranks(ranks.to_vec())).unwrap();
        let dec_st =
            st_hosvd(&tensor, TuckerOptions::default().with_ranks(ranks.to_vec())).unwrap();
        let dec_hooi = hooi(&tensor, ranks, 10, 1e-12).unwrap();

        for dec in [&dec_hosvd, &dec_st, &dec_hooi] {
            assert_eq!(dec.ranks(), ranks);
            assert_eq!(dec.shape(), shape);
            assert!(dec.compression_ratio() < 1.0);

            for fac in dec.factors() {
                assert_orthonormal_columns(fac.view(), tol);
            }

            let recon = dec.reconstruct().unwrap();
            let err = tensor.relative_error(&recon).unwrap().to_f64();

            assert!(err < tol, "Tucker exact recovery failed: err={err}");
        }
    }
}

#[test]
fn tucker_exact_low_multilinear_rank_all_scalars() {
    check_tucker_exact_low_rank::<f32>(1e-5);
    check_tucker_exact_low_rank::<f64>(1e-13);
    check_tucker_exact_low_rank::<Complex32>(1e-5);
    check_tucker_exact_low_rank::<Complex64>(1e-13);
}

#[test]
fn tucker_tolerance_bound_on_smooth_4d_kernel() {
    // Smooth 4D parametric kernel 1 / (1 + x + y + z + w) on an 8^4 grid (4096 entries).
    let n = 8usize;
    let tensor = Tensor::from_fn(&[n, n, n, n], |idx| {
        let x = idx[0] as f64 / (n as f64);
        let y = idx[1] as f64 / (n as f64);
        let z = idx[2] as f64 / (n as f64);
        let w = idx[3] as f64 / (n as f64);
        1.0 / (1.0 + x + y + z + w)
    });

    for (tol, max_ratio) in [(1e-3, 0.10), (1e-6, 0.30), (1e-10, 0.70)] {
        let dec_st = st_hosvd(&tensor, TuckerOptions::default().with_tolerance(tol)).unwrap();
        let dec_classic = hosvd(&tensor, TuckerOptions::default().with_tolerance(tol)).unwrap();

        let err_st = tensor
            .relative_error(&dec_st.reconstruct().unwrap())
            .unwrap();
        let err_classic = tensor
            .relative_error(&dec_classic.reconstruct().unwrap())
            .unwrap();

        assert!(
            err_st <= tol * (1.0 + 1e-12),
            "ST-HOSVD exceeded tol={tol}: got {err_st}"
        );
        assert!(
            err_classic <= tol * (1.0 + 1e-12),
            "HOSVD exceeded tol={tol}: got {err_classic}"
        );
        assert!(
            dec_st.compression_ratio() < max_ratio,
            "ST-HOSVD ratio {} >= {max_ratio} at tol={tol}",
            dec_st.compression_ratio()
        );
        assert!(dec_st.compression_ratio() <= dec_classic.compression_ratio() + 1e-12);
    }

    // Complex smooth 4D kernel check as well.
    let ctensor = Tensor::from_fn(&[7, 7, 7, 7], |idx| {
        let s = (idx[0] + idx[1] + idx[2] + idx[3]) as f64 / 7.0;
        Complex64::new(1.0 / (1.0 + s), 0.5 / (1.5 + s))
    });
    let tol = 1e-7;
    let cdec = st_hosvd(&ctensor, TuckerOptions::default().with_tolerance(tol)).unwrap();
    let cerr = ctensor
        .relative_error(&cdec.reconstruct().unwrap())
        .unwrap();

    assert!(cerr <= tol * (1.0 + 1e-12), "complex ST-HOSVD err={cerr}");
    assert!(cdec.compression_ratio() < 0.45);
}

#[test]
fn hooi_improves_or_matches_truncated_hosvd() {
    let mut rng = TestRng::new(0x3003);
    let tensor_real = Tensor::from_fn(&[6, 6, 6], |_| rng.next_scalar::<f64>());
    let tensor_complex = Tensor::from_fn(&[5, 5, 5], |_| rng.next_scalar::<Complex64>());

    let ranks_real = [3, 3, 3];
    let h_real = hosvd(
        &tensor_real,
        TuckerOptions::default().with_ranks(ranks_real.to_vec()),
    )
    .unwrap();
    let hooi_real = hooi(&tensor_real, &ranks_real, 50, 1e-12).unwrap();

    let err_h = tensor_real
        .relative_error(&h_real.reconstruct().unwrap())
        .unwrap();
    let err_hooi = tensor_real
        .relative_error(&hooi_real.reconstruct().unwrap())
        .unwrap();

    assert!(
        err_hooi < err_h,
        "expected HOOI to strictly beat HOSVD on random 3D tensor: hooi={err_hooi} vs hosvd={err_h}"
    );

    let ranks_c = [2, 3, 2];
    let h_c = hosvd(
        &tensor_complex,
        TuckerOptions::default().with_ranks(ranks_c.to_vec()),
    )
    .unwrap();
    let hooi_c = TuckerDecomp::compute(
        &tensor_complex,
        TuckerOptions::default()
            .with_ranks(ranks_c.to_vec())
            .with_sequential(false)
            .with_hooi_iters(50),
    )
    .unwrap();

    let err_hc = tensor_complex
        .relative_error(&h_c.reconstruct().unwrap())
        .unwrap();
    let err_hooic = tensor_complex
        .relative_error(&hooi_c.reconstruct().unwrap())
        .unwrap();

    assert!(
        err_hooic < err_hc,
        "expected complex HOOI to strictly beat HOSVD: hooi={err_hooic} vs hosvd={err_hc}"
    );
}

fn check_cp_exact_recovery<T: KernelScalar>(shape: &[usize], rank: usize, seed: u64, tol: f64) {
    let tensor = make_synthetic_cp::<T>(shape, rank, seed);
    let opts = CpAlsOptions::new(rank)
        .with_max_iters(500)
        .with_rtol(tol * 0.05)
        .with_regularization(if T::Real::IS_F32 { 1e-9 } else { 1e-14 });

    let (decomp, report) = cp_als(&tensor, opts).unwrap();
    let recon = decomp.reconstruct().unwrap();
    let err = tensor.relative_error(&recon).unwrap().to_f64();

    assert_eq!(decomp.rank(), rank);
    assert_eq!(decomp.shape(), shape);
    assert!(report.converged, "CP-ALS did not converge: {report:?}");
    assert!(
        err < tol,
        "CP-ALS recovery failed for shape={shape:?} rank={rank}: err={err} report={report:?}"
    );
    assert!((report.relative_error - err).abs() < 1e-12 + 1e-5 * err);

    // Every factor column must have unit norm when its weight is positive.
    for (r, &w) in decomp.weights().iter().enumerate() {
        assert!(w >= T::Real::ZERO);

        if w > T::Real::ZERO {
            for fac in decomp.factors() {
                let mut norm_sq = 0.0_f64;

                for row in 0..fac.nrows() {
                    let v = fac[(row, r)].abs().to_f64();
                    norm_sq += v * v;
                }

                assert!(
                    (norm_sq.sqrt() - 1.0).abs() < 1e-5,
                    "factor column not unit norm: {norm_sq}"
                );
            }
        }
    }
}

#[test]
fn cp_als_exact_recovery_f64_and_complex64() {
    for &rank in &[3usize, 4, 5] {
        check_cp_exact_recovery::<f64>(&[7, 8, 6], rank, 0x4000 + rank as u64, 1e-10);
        check_cp_exact_recovery::<Complex64>(&[7, 8, 6], rank, 0x4100 + rank as u64, 1e-10);
    }

    for &rank in &[3usize, 4, 5] {
        check_cp_exact_recovery::<f64>(&[5, 6, 5, 6], rank, 0x4200 + rank as u64, 1e-10);
        check_cp_exact_recovery::<Complex64>(&[5, 6, 5, 6], rank, 0x4300 + rank as u64, 1e-10);
    }
}

#[test]
fn cp_als_exact_recovery_f32_and_complex32() {
    check_cp_exact_recovery::<f32>(&[6, 7, 5], 3, 0x4401, 1e-4);
    check_cp_exact_recovery::<Complex32>(&[6, 7, 5], 3, 0x4402, 1e-4);
    check_cp_exact_recovery::<f32>(&[5, 5, 4, 5], 3, 0x4403, 1e-4);
    check_cp_exact_recovery::<Complex32>(&[5, 5, 4, 5], 3, 0x4404, 1e-4);
}

#[test]
fn cp_als_overcomplete_rank_exceeding_mode_dimension() {
    // 3 × 4 × 4 tensor with CP rank 4 > n_0 = 3 exercises PRNG column padding in initialization.
    let tensor = make_synthetic_cp::<f64>(&[3, 4, 4], 4, 0x4501);
    let (decomp, report) = cp_als(
        &tensor,
        CpAlsOptions::new(4)
            .with_max_iters(800)
            .with_rtol(1e-10)
            .with_regularization(1e-14),
    )
    .unwrap();

    assert!(report.relative_error < 1e-7, "report={report:?}");
    assert_eq!(decomp.rank(), 4);
}

fn check_tt_exact_low_rank<T: KernelScalar>(tol: f64) {
    let cases = [
        (&[4usize, 5, 4, 5][..], &[2usize, 3, 2][..], 0x5001_u64),
        (&[3, 4, 3, 4, 3], &[2, 3, 3, 2], 0x5002_u64),
    ];

    for (shape, expected_internal_ranks, seed) in cases {
        let (true_tt, dense) = make_synthetic_tt::<T>(shape, expected_internal_ranks, seed);
        let tt = tt_svd(&dense, TtOptions::default().with_tolerance(tol * 0.1)).unwrap();

        assert_eq!(tt.order(), shape.len());
        assert_eq!(tt.shape(), shape);
        assert_eq!(tt.internal_ranks(), expected_internal_ranks);
        assert_eq!(tt.ranks().first().copied(), Some(1));
        assert_eq!(tt.ranks().last().copied(), Some(1));

        let recon = tt.to_tensor().unwrap();
        let err = dense.relative_error(&recon).unwrap().to_f64();

        assert!(err < tol, "TT-SVD exact recovery failed: err={err}");

        // Exact entrywise evaluation matches dense entries.
        let mut idx = vec![0usize; shape.len()];

        for step in 0..25 {
            for (k, &nk) in shape.iter().enumerate() {
                idx[k] = (step * (k + 3) + k) % nk;
            }

            let val = tt.eval(&idx).unwrap();
            let exact = dense[idx.as_slice()];
            let entry_err = (val - exact).abs().to_f64();

            assert!(
                entry_err < tol * (1.0 + dense.frobenius_norm().to_f64()),
                "TT eval mismatch at {idx:?}: err={entry_err}"
            );
        }

        // Exact Frobenius norm & Hermitian dot product match dense tensor.
        let tt_norm = tt.frobenius_norm().unwrap().to_f64();
        let dense_norm = dense.frobenius_norm().to_f64();

        assert!(
            (tt_norm - dense_norm).abs() <= tol * dense_norm,
            "TT norm mismatch: {tt_norm} vs {dense_norm}"
        );

        let tt_dot = tt.dot(&true_tt).unwrap();
        let dense_dot = recon.inner_product(&dense).unwrap();

        assert!(
            (tt_dot - dense_dot).abs().to_f64() <= tol * dense_norm * dense_norm,
            "TT dot mismatch"
        );
    }
}

#[test]
fn tt_svd_exact_low_rank_4d_and_5d_all_scalars() {
    check_tt_exact_low_rank::<f32>(1e-5);
    check_tt_exact_low_rank::<f64>(1e-13);
    check_tt_exact_low_rank::<Complex32>(1e-5);
    check_tt_exact_low_rank::<Complex64>(1e-13);
}

#[test]
fn tt_svd_smooth_5d_surrogate_compression() {
    // 6^5 = 7776 entries smooth 5D surrogate kernel 1 / (1 + x0 + x1 + x2 + x3 + x4).
    let n = 6usize;
    let tensor = Tensor::from_fn(&[n, n, n, n, n], |idx| {
        let sum: f64 = idx.iter().map(|&i| (i as f64) / (n as f64)).sum();
        1.0 / (1.0 + sum)
    });

    assert_eq!(tensor.len(), 7776);

    for (tol, max_expected_rank, max_ratio) in [(1e-4, 5, 0.05), (1e-8, 7, 0.10), (1e-12, 10, 0.20)]
    {
        let tt = tt_svd(&tensor, TtOptions::default().with_tolerance(tol)).unwrap();
        let recon = tt.to_tensor().unwrap();
        let rel_err = tensor.relative_error(&recon).unwrap();
        let max_r = tt.internal_ranks().into_iter().max().unwrap_or(0);

        assert!(
            rel_err <= tol * (1.0 + 1e-12),
            "TT-SVD exceeded tol={tol}: got {rel_err}"
        );
        assert!(
            max_r <= max_expected_rank,
            "expected tiny TT ranks for smooth 5D kernel at tol={tol}, got max_r={max_r}"
        );
        assert!(
            tt.compression_ratio() < max_ratio,
            "expected strong compression at tol={tol}, got ratio={}",
            tt.compression_ratio()
        );

        // Spot-check O(d r^2) eval against reconstructed dense tensor.
        for sample in [[0, 0, 0, 0, 0], [5, 3, 2, 1, 4], [2, 4, 5, 0, 3]] {
            let val = tt.eval(&sample).unwrap();
            let exact = recon[&sample[..]];

            assert!((val - exact).abs() < 1e-14);
        }
    }
}

fn check_tt_add_scale_dot_and_round<T: KernelScalar>(tol: f64) {
    let shape = [4, 5, 4, 5];
    let ranks = [2, 3, 2];
    let (a, dense_a) = make_synthetic_tt::<T>(&shape, &ranks, 0x6001);
    let (b, dense_b) = make_synthetic_tt::<T>(&shape, &ranks, 0x6002);

    // Check Hermitian dot product between two distinct TTs (crucial for complex conjugation).
    let ab_tt = a.dot(&b).unwrap();
    let ba_tt = b.dot(&a).unwrap();
    let ab_dense = dense_a.inner_product(&dense_b).unwrap();
    let scale_norm = dense_a.frobenius_norm().to_f64() * dense_b.frobenius_norm().to_f64();

    assert!((ab_tt - ab_dense).abs().to_f64() < tol * scale_norm);
    assert!((ab_tt - ba_tt.conj()).abs().to_f64() < tol * scale_norm);

    // Add `a + alpha * a` -> internal ranks double to `[4, 6, 4]`, then `round` collapses them
    // straight back to `[2, 3, 2]` with `< tol` relative error!
    let alpha = if T::IS_REAL {
        T::from_real(T::Real::from_f64(2.5))
    } else {
        T::from_real_imag(T::Real::from_f64(1.5), T::Real::from_f64(-0.75))
    };

    let scaled = a.scale(alpha);
    let doubled = a.add(&scaled).unwrap();

    assert_eq!(doubled.internal_ranks(), vec![4, 6, 4]);

    let rounded = doubled
        .round(TtOptions::default().with_tolerance(tol * 0.1))
        .unwrap();

    assert_eq!(rounded.internal_ranks(), vec![2, 3, 2]);

    let expected_dense = Tensor::from_fn(&shape, |idx| (T::ONE + alpha) * dense_a[idx]);
    let rounded_dense = rounded.to_tensor().unwrap();
    let err = expected_dense
        .relative_error(&rounded_dense)
        .unwrap()
        .to_f64();

    assert!(err < tol, "TT add+round error too large: {err}");

    // Also verify `a + b` roundtrip preserves exact sum without dropping true rank.
    let sum_ab = a.add(&b).unwrap();
    let sum_ab_rounded = sum_ab
        .round(TtOptions::default().with_tolerance(tol * 0.1))
        .unwrap();
    let expected_sum = Tensor::from_fn(&shape, |idx| dense_a[idx] + dense_b[idx]);
    let err_sum = expected_sum
        .relative_error(&sum_ab_rounded.to_tensor().unwrap())
        .unwrap()
        .to_f64();

    assert!(err_sum < tol, "TT (a+b) round error: {err_sum}");

    // Verify QR-based `frobenius_norm` keeps high accuracy even on near-cancelling `a - (1 - eps) a`.
    let eps = T::Real::from_f64(if T::Real::IS_F32 { 1e-3 } else { 1e-9 });
    let neg_almost = a.scale(T::from_real(-(T::Real::ONE - eps)));
    let tiny = a.add(&neg_almost).unwrap();
    let tiny_norm = tiny.frobenius_norm().unwrap().to_f64();
    let expected_tiny = eps.to_f64() * dense_a.frobenius_norm().to_f64();

    let cancel_tol = if T::Real::IS_F32 { 5e-3 } else { 1e-5 };

    assert!(
        (tiny_norm - expected_tiny).abs() <= cancel_tol * expected_tiny,
        "QR norm lost accuracy on near-cancellation: {tiny_norm} vs {expected_tiny}"
    );
}

#[test]
fn tt_add_scale_dot_and_round_all_scalars() {
    check_tt_add_scale_dot_and_round::<f32>(1e-4);
    check_tt_add_scale_dot_and_round::<f64>(1e-12);
    check_tt_add_scale_dot_and_round::<Complex32>(1e-4);
    check_tt_add_scale_dot_and_round::<Complex64>(1e-12);
}

#[test]
fn error_handling_and_edge_cases() {
    // Shape / data length mismatch.
    assert!(matches!(
        Tensor::<f64>::from_vec([2, 3], vec![0.0; 5]),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // Invalid mode index.
    let t = Tensor::<f64>::zeros(&[2, 3]);
    assert!(matches!(
        t.unfold(2),
        Err(SolveError::InvalidOption { name: "mode", .. })
    ));

    // Non-finite rejection.
    let bad = Tensor::from_vec([2, 2], vec![1.0_f64, f64::NAN, 0.0, 1.0]).unwrap();
    assert!(matches!(
        st_hosvd(&bad, TuckerOptions::default()),
        Err(SolveError::NonFinite)
    ));
    assert!(matches!(
        cp_als(&bad, CpAlsOptions::new(2)),
        Err(SolveError::NonFinite)
    ));
    assert!(matches!(
        tt_svd(&bad, TtOptions::default()),
        Err(SolveError::NonFinite)
    ));

    // Rank > mode dimension rejected in Tucker.
    let t3 = Tensor::<f64>::zeros(&[3, 4, 5]);
    assert!(matches!(
        hosvd(&t3, TuckerOptions::default().with_ranks(vec![4, 2, 2])),
        Err(SolveError::InvalidOption { name: "ranks", .. })
    ));

    // Zero tensor handled cleanly across all decompositions.
    let zero_t = Tensor::<f64>::zeros(&[3, 4, 3]);
    let z_tucker = st_hosvd(&zero_t, TuckerOptions::default().with_tolerance(1e-6)).unwrap();
    assert_eq!(z_tucker.reconstruct().unwrap(), zero_t);

    let (z_cp, z_rep) = cp_als(&zero_t, CpAlsOptions::new(2)).unwrap();
    assert!(z_rep.converged);
    assert_eq!(z_rep.relative_error, 0.0);
    assert_eq!(z_cp.reconstruct().unwrap(), zero_t);

    let z_tt = tt_svd(&zero_t, TtOptions::default().with_tolerance(1e-6)).unwrap();
    assert_eq!(z_tt.frobenius_norm().unwrap(), 0.0);
    assert_eq!(z_tt.to_tensor().unwrap(), zero_t);

    // 1D tensor handled cleanly across all decompositions.
    let v = Tensor::from_vec([4], vec![1.0_f64, -2.0, 3.0, -4.0]).unwrap();
    let v_tucker = st_hosvd(&v, TuckerOptions::default().with_tolerance(1e-12)).unwrap();
    assert!(v.relative_error(&v_tucker.reconstruct().unwrap()).unwrap() < 1e-14);

    let (v_cp, v_rep) = cp_als(&v, CpAlsOptions::new(2)).unwrap();
    assert!(v_rep.converged);
    assert!(v.relative_error(&v_cp.reconstruct().unwrap()).unwrap() < 1e-14);

    let v_tt = tt_svd(&v, TtOptions::default()).unwrap();
    assert_eq!(v_tt.ranks(), vec![1, 1]);
    assert_eq!(v_tt.internal_ranks(), Vec::<usize>::new());
    assert_eq!(v_tt.to_tensor().unwrap(), v);

    // TT max_ranks validation and explicit rank cap.
    let dense4 = Tensor::from_fn(&[4, 4, 4, 4], |idx| {
        1.0_f64 / (1.0 + (idx[0] + 2 * idx[1] + 3 * idx[2] + 4 * idx[3]) as f64)
    });
    assert!(matches!(
        tt_svd(&dense4, TtOptions::default().with_max_ranks(vec![2, 2])),
        Err(SolveError::DimensionMismatch { .. })
    ));
    let capped = tt_svd(&dense4, TtOptions::default().with_max_rank(2)).unwrap();
    assert!(capped.internal_ranks().iter().all(|&r| r <= 2));
}
