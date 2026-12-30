//! Wave 2 (`GM23` + `GM25`) release benchmark suite covering:
//! - `GM23`: Apple M6 SME2 `SMOPA` & Metal `simdgroup_half8x8 -> i32` Ozaki-II `DGEMM` / `ZGEMM`
//!   (`n = 512, 1024, 2048`) vs native `FP64` `DGEMM` / `ZGEMM`.
//! - `GM25`: Level-3 `BDCSVD` vs Golub–Kahan SVD, `dsyevd` / `MRRR` (full + partial 10%) vs `Qr`,
//!   `dlaqr0` AED Schur vs unblocked Schur, `HQRRP` vs `ColPivQr`, `BlockedLdlt` vs `PivotedLdlt`,
//!   `SE99` Modified Cholesky, and `JacobiSvd` (`dgejsv`) at `n = 256, 512, 1024`.

use gemmstone::dense::{
    BlockedLdlt, ColPivQr, EigenRange, HermitianEigen, HermitianEigenAlgorithm, Hqrrp,
    HqrrpOptions, JacobiSvd, Mat, ModifiedCholesky, ModifiedCholeskyOptions, MrrrOptions,
    PivotedLdlt, Schur, SchurAlgorithm, Side, Svd, SvdAlgorithm, SvdJob,
};
use gemmstone::kernels::{gemm, gemm_i8_to_i32, gemm_scratch_req, sme2_i8_smopa_available};
use gemmstone::metal::{MetalOzakiGemm, MetalOzakiWorkspace};
use gemmstone::{
    Accum, Complex, Conj, Executor, MatrixView, MatrixViewMut, MemBuffer, MemStack, OzakiMode,
    OzakiOptions, OzakiWorkspace, ozaki_dgemm_with_workspace, ozaki_zgemm_with_workspace,
};
use std::time::Instant;

fn median_ms(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let u = ((*state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    2.0 * u - 1.0
}

fn bench_gm23() {
    println!("=== GM23 Benchmarks (Apple M6 SME2 SMOPA & Metal Ozaki-II vs Native FP64) ===");
    println!(
        "SME2 SMOPA available: {}, Metal Ozaki available: {}",
        sme2_i8_smopa_available(),
        MetalOzakiGemm::is_available()
    );

    let mut rng = 0x2026_1230_0023_0025u64;
    let mut oz_ws = OzakiWorkspace::new();
    let mut mtl_ws = MetalOzakiWorkspace::new();

    for &n in &[512usize, 1024, 2048] {
        let a: Vec<f64> = (0..n * n).map(|_| lcg(&mut rng)).collect();
        let b: Vec<f64> = (0..n * n).map(|_| lcg(&mut rng)).collect();
        let mut c_ref = vec![0.0_f64; n * n];
        let mut c_oz = vec![0.0_f64; n * n];
        let mut c_mtl = vec![0.0_f64; n * n];

        let av = MatrixView::from_row_major(&a, n, n).unwrap();
        let bv = MatrixView::from_row_major(&b, n, n).unwrap();
        let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(n, n, n, Executor::Seq));

        let opts = OzakiOptions {
            mode: OzakiMode::OzakiII,
            ..OzakiOptions::default()
        };

        // Raw SME2 SMOPA INT8 throughput sanity check.
        let a_i8: Vec<i8> = (0..n * n).map(|i| ((i % 251) as i32 - 125) as i8).collect();
        let b_i8: Vec<i8> = (0..n * n).map(|i| ((i % 241) as i32 - 120) as i8).collect();
        let mut c_i32 = vec![0i32; n * n];
        gemm_i8_to_i32(
            MatrixView::from_row_major(&a_i8, n, n).unwrap(),
            MatrixView::from_col_major(&b_i8, n, n).unwrap(),
            MatrixViewMut::from_row_major(&mut c_i32, n, n).unwrap(),
            Accum::Replace,
            Executor::Seq,
        )
        .unwrap();

        let reps = if n <= 512 {
            7
        } else if n <= 1024 {
            5
        } else {
            3
        };

        let mut i8_times = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            gemm_i8_to_i32(
                MatrixView::from_row_major(&a_i8, n, n).unwrap(),
                MatrixView::from_col_major(&b_i8, n, n).unwrap(),
                MatrixViewMut::from_row_major(&mut c_i32, n, n).unwrap(),
                Accum::Replace,
                Executor::Seq,
            )
            .unwrap();
            i8_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        let i8_ms = median_ms(i8_times);

        // Warm up native FP64, CPU SME2 Ozaki-II, and Metal Ozaki-II.
        gemm(
            av,
            bv,
            MatrixViewMut::from_row_major(&mut c_ref, n, n).unwrap(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        let rep_oz = ozaki_dgemm_with_workspace(
            av,
            bv,
            MatrixViewMut::from_row_major(&mut c_oz, n, n).unwrap(),
            Accum::Replace,
            1.0,
            opts,
            Executor::Seq,
            &mut oz_ws,
        )
        .unwrap();

        let rep_mtl = MetalOzakiGemm::dgemm_with_workspace(
            av,
            bv,
            MatrixViewMut::from_row_major(&mut c_mtl, n, n).unwrap(),
            Accum::Replace,
            1.0,
            opts,
            Executor::Seq,
            &mut mtl_ws,
        )
        .unwrap();

        let mut fp64_times = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            gemm(
                av,
                bv,
                MatrixViewMut::from_row_major(&mut c_ref, n, n).unwrap(),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
            fp64_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut oz_times = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            ozaki_dgemm_with_workspace(
                av,
                bv,
                MatrixViewMut::from_row_major(&mut c_oz, n, n).unwrap(),
                Accum::Replace,
                1.0,
                opts,
                Executor::Seq,
                &mut oz_ws,
            )
            .unwrap();
            oz_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut mtl_times = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            MetalOzakiGemm::dgemm_with_workspace(
                av,
                bv,
                MatrixViewMut::from_row_major(&mut c_mtl, n, n).unwrap(),
                Accum::Replace,
                1.0,
                opts,
                Executor::Seq,
                &mut mtl_ws,
            )
            .unwrap();
            mtl_times.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let flops = 2.0 * (n as f64).powi(3);
        let fp64_ms = median_ms(fp64_times);
        let oz_ms = median_ms(oz_times);
        let mtl_ms = median_ms(mtl_times);

        let err_oz = c_oz
            .iter()
            .zip(&c_ref)
            .map(|(g, r)| (g - r) * (g - r))
            .sum::<f64>()
            .sqrt()
            / c_ref.iter().map(|r| r * r).sum::<f64>().sqrt().max(1.0);
        let err_mtl = c_mtl
            .iter()
            .zip(&c_ref)
            .map(|(g, r)| (g - r) * (g - r))
            .sum::<f64>()
            .sqrt()
            / c_ref.iter().map(|r| r * r).sum::<f64>().sqrt().max(1.0);

        println!(
            "DGEMM n={n:4} (S={:2}): raw_SMOPA={i8_ms:6.2}ms ({:6.1} GIOP/s) | native_FP64={fp64_ms:6.2}ms ({:5.1} GF/s) | CPU_OzakiII={oz_ms:6.2}ms ({:5.1} GF/s, rel={err_oz:.1e}) | Metal_OzakiII={mtl_ms:6.2}ms ({:5.1} GF/s, gpu={}, rel={err_mtl:.1e})",
            rep_oz.num_moduli_used,
            flops / (i8_ms * 1e6),
            flops / (fp64_ms * 1e6),
            flops / (oz_ms * 1e6),
            flops / (mtl_ms * 1e6),
            rep_mtl.used_metal_gpu,
        );
    }

    // ZGEMM benchmark at n = 512, 1024.
    for &n in &[512usize, 1024] {
        let za: Vec<Complex<f64>> = (0..n * n)
            .map(|_| Complex::from_cartesian(lcg(&mut rng), lcg(&mut rng)))
            .collect();
        let zb: Vec<Complex<f64>> = (0..n * n)
            .map(|_| Complex::from_cartesian(lcg(&mut rng), lcg(&mut rng)))
            .collect();
        let mut zc_ref = vec![Complex::from_cartesian(0.0, 0.0); n * n];
        let mut zc_oz = vec![Complex::from_cartesian(0.0, 0.0); n * n];

        let zav = MatrixView::from_row_major(&za, n, n).unwrap();
        let zbv = MatrixView::from_row_major(&zb, n, n).unwrap();
        let alpha = Complex::from_cartesian(1.0, 0.0);
        let mut zbuf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(n, n, n, Executor::Seq));

        let opts = OzakiOptions {
            mode: OzakiMode::OzakiII,
            ..OzakiOptions::default()
        };

        gemm(
            zav,
            zbv,
            MatrixViewMut::from_row_major(&mut zc_ref, n, n).unwrap(),
            Accum::Replace,
            alpha,
            Executor::Seq,
            MemStack::new(&mut zbuf),
        )
        .unwrap();
        ozaki_zgemm_with_workspace(
            zav,
            Conj::No,
            zbv,
            Conj::No,
            MatrixViewMut::from_row_major(&mut zc_oz, n, n).unwrap(),
            Accum::Replace,
            alpha,
            opts,
            Executor::Seq,
            &mut oz_ws,
        )
        .unwrap();

        let reps = if n <= 512 { 5 } else { 3 };
        let mut zfp64_t = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            gemm(
                zav,
                zbv,
                MatrixViewMut::from_row_major(&mut zc_ref, n, n).unwrap(),
                Accum::Replace,
                alpha,
                Executor::Seq,
                MemStack::new(&mut zbuf),
            )
            .unwrap();
            zfp64_t.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut zoz_t = Vec::with_capacity(reps);
        for _ in 0..reps {
            let t0 = Instant::now();
            ozaki_zgemm_with_workspace(
                zav,
                Conj::No,
                zbv,
                Conj::No,
                MatrixViewMut::from_row_major(&mut zc_oz, n, n).unwrap(),
                Accum::Replace,
                alpha,
                opts,
                Executor::Seq,
                &mut oz_ws,
            )
            .unwrap();
            zoz_t.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let zflops = 8.0 * (n as f64).powi(3);
        let zfp64_ms = median_ms(zfp64_t);
        let zoz_ms = median_ms(zoz_t);
        let zerr = zc_oz
            .iter()
            .zip(&zc_ref)
            .map(|(g, r)| (g.re - r.re).powi(2) + (g.im - r.im).powi(2))
            .sum::<f64>()
            .sqrt()
            / zc_ref
                .iter()
                .map(|r| r.re * r.re + r.im * r.im)
                .sum::<f64>()
                .sqrt()
                .max(1.0);

        println!(
            "ZGEMM n={n:4}: native_FP64={zfp64_ms:6.2}ms ({:5.1} GF/s) | CPU_OzakiII={zoz_ms:6.2}ms ({:5.1} GF/s, rel={zerr:.1e})",
            zflops / (zfp64_ms * 1e6),
            zflops / (zoz_ms * 1e6),
        );
    }
}

fn rand_mat(n: usize, seed: &mut u64) -> Mat<f64> {
    Mat::from_fn(n, n, |_, _| lcg(seed))
}

fn rand_sym(n: usize, seed: &mut u64) -> Mat<f64> {
    let mut a = rand_mat(n, seed);

    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }

    a
}

fn bench_gm25() {
    println!(
        "\n=== GM25 Benchmarks (Level-3 Spectral, SVD, Rank-Revealing & Indefinite Solvers) ==="
    );
    let mut rng = 0x2026_1230_0025_9999u64;

    for &n in &[256usize, 512, 1024] {
        let reps = if n <= 256 { 3 } else { 1 };
        let a_gen = rand_mat(n, &mut rng);
        let a_sym = rand_sym(n, &mut rng);

        // 1. BDCSVD vs Golub–Kahan SVD.
        let mut buf_dc = MemBuffer::new(Svd::<f64>::compute_scratch_req_with_algorithm(
            n,
            n,
            SvdJob::Thin,
            SvdAlgorithm::DivideAndConquer,
            Executor::Seq,
        ));
        let mut buf_gk = MemBuffer::new(Svd::<f64>::compute_scratch_req_with_algorithm(
            n,
            n,
            SvdJob::Thin,
            SvdAlgorithm::GolubKahan,
            Executor::Seq,
        ));

        let mut t_dc = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = Svd::compute_with_algorithm(
                a_gen.view(),
                SvdJob::Thin,
                SvdAlgorithm::DivideAndConquer,
                Executor::Seq,
                MemStack::new(&mut buf_dc),
            )
            .unwrap();
            t_dc.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_gk = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = Svd::compute_with_algorithm(
                a_gen.view(),
                SvdJob::Thin,
                SvdAlgorithm::GolubKahan,
                Executor::Seq,
                MemStack::new(&mut buf_gk),
            )
            .unwrap();
            t_gk.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let dc_ms = median_ms(t_dc);
        let gk_ms = median_ms(t_gk);

        // 2. dsyevd & MRRR (full + partial 10%) vs Qr tridiagonal.
        let mut buf_evd =
            MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req_with_algorithm(
                n,
                HermitianEigenAlgorithm::DivideAndConquer,
                Executor::Seq,
            ));
        let mut buf_evq =
            MemBuffer::new(HermitianEigen::<f64>::compute_scratch_req_with_algorithm(
                n,
                HermitianEigenAlgorithm::Qr,
                Executor::Seq,
            ));

        let mut t_evd = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = HermitianEigen::compute_with_algorithm(
                a_sym.view(),
                Side::Lower,
                HermitianEigenAlgorithm::DivideAndConquer,
                Executor::Seq,
                MemStack::new(&mut buf_evd),
            )
            .unwrap();
            t_evd.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_evq = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = HermitianEigen::compute_with_algorithm(
                a_sym.view(),
                Side::Lower,
                HermitianEigenAlgorithm::Qr,
                Executor::Seq,
                MemStack::new(&mut buf_evq),
            )
            .unwrap();
            t_evq.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_mrrr_full = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = HermitianEigen::compute_range(
                a_sym.view(),
                Side::Lower,
                EigenRange::All,
                MrrrOptions::default(),
                Executor::Seq,
                MemStack::new(&mut buf_evq),
            )
            .unwrap();
            t_mrrr_full.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let k_part = (n / 10).max(1);
        let mut t_mrrr_part = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = HermitianEigen::compute_range(
                a_sym.view(),
                Side::Lower,
                EigenRange::Index {
                    first: 0,
                    last: k_part - 1,
                },
                MrrrOptions::default(),
                Executor::Seq,
                MemStack::new(&mut buf_evq),
            )
            .unwrap();
            t_mrrr_part.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let evd_ms = median_ms(t_evd);
        let evq_ms = median_ms(t_evq);
        let mrrr_all_ms = median_ms(t_mrrr_full);
        let mrrr_part_ms = median_ms(t_mrrr_part);

        // 3. dlaqr0 AED Schur vs Unblocked Schur.
        let mut buf_aed = MemBuffer::new(Schur::<f64>::compute_scratch_req_with_algorithm(
            n,
            SchurAlgorithm::BlockedAed,
            Executor::Seq,
        ));
        let mut buf_unb = MemBuffer::new(Schur::<f64>::compute_scratch_req_with_algorithm(
            n,
            SchurAlgorithm::Unblocked,
            Executor::Seq,
        ));

        let mut t_aed = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = Schur::compute_with_algorithm(
                a_gen.view(),
                SchurAlgorithm::BlockedAed,
                Executor::Seq,
                MemStack::new(&mut buf_aed),
            )
            .unwrap();
            t_aed.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_unb = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = Schur::compute_with_algorithm(
                a_gen.view(),
                SchurAlgorithm::Unblocked,
                Executor::Seq,
                MemStack::new(&mut buf_unb),
            )
            .unwrap();
            t_unb.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let aed_ms = median_ms(t_aed);
        let unb_ms = median_ms(t_unb);

        // 4. HQRRP vs ColPivQr.
        let hq_opts = HqrrpOptions::default();
        let mut buf_hq = MemBuffer::new(Hqrrp::<f64>::factor_scratch_req(
            n,
            n,
            hq_opts,
            Executor::Seq,
        ));
        let mut buf_cpqr = MemBuffer::new(ColPivQr::<f64>::factor_scratch_req(n, n, Executor::Seq));

        let mut t_hq = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = Hqrrp::factor_with_options(
                a_gen.view(),
                hq_opts,
                Executor::Seq,
                MemStack::new(&mut buf_hq),
            )
            .unwrap();
            t_hq.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_cpqr = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = ColPivQr::factor(a_gen.view(), Executor::Seq, MemStack::new(&mut buf_cpqr))
                .unwrap();
            t_cpqr.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let hq_ms = median_ms(t_hq);
        let cpqr_ms = median_ms(t_cpqr);

        // 5. Blocked Rook LDL^H vs Unblocked PivotedLdlt + SE99 Modified Cholesky.
        let mut buf_bldlt =
            MemBuffer::new(BlockedLdlt::<f64>::factor_scratch_req(n, Executor::Seq));
        let se_opts = ModifiedCholeskyOptions::default();
        let mut buf_se = MemBuffer::new(ModifiedCholesky::<f64>::factor_scratch_req(
            n,
            se_opts,
            Executor::Seq,
        ));

        let mut t_bldlt = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = BlockedLdlt::factor(
                a_sym.view(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut buf_bldlt),
            )
            .unwrap();
            t_bldlt.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_pldlt = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = PivotedLdlt::new(a_sym.view(), Side::Lower).unwrap();
            t_pldlt.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let mut t_se = Vec::with_capacity(reps);

        for _ in 0..reps {
            let t0 = Instant::now();
            let _ = ModifiedCholesky::factor_with_options(
                a_sym.view(),
                Side::Lower,
                se_opts,
                Executor::Seq,
                MemStack::new(&mut buf_se),
            )
            .unwrap();
            t_se.push(t0.elapsed().as_secs_f64() * 1e3);
        }

        let bldlt_ms = median_ms(t_bldlt);
        let pldlt_ms = median_ms(t_pldlt);
        let se_ms = median_ms(t_se);

        println!("--- n = {n} ---");
        println!(
            "  SVD:       BDCSVD={dc_ms:7.2}ms | GolubKahan={gk_ms:7.2}ms | speedup={:5.2}x",
            gk_ms / dc_ms
        );
        println!(
            "  HermEig:   dsyevd={evd_ms:7.2}ms | MRRR_all={mrrr_all_ms:7.2}ms | MRRR_10%={mrrr_part_ms:7.2}ms | Qr={evq_ms:7.2}ms | evd_speedup={:5.2}x | mrrr10_speedup={:5.2}x",
            evq_ms / evd_ms,
            evq_ms / mrrr_part_ms
        );
        println!(
            "  Schur:     AED={aed_ms:7.2}ms    | Unblocked={unb_ms:7.2}ms  | speedup={:5.2}x",
            unb_ms / aed_ms
        );
        println!(
            "  RRQR:      HQRRP={hq_ms:7.2}ms  | ColPivQr={cpqr_ms:7.2}ms  | speedup={:5.2}x",
            cpqr_ms / hq_ms
        );
        println!(
            "  Indef:     BlockedLdlt={bldlt_ms:6.2}ms | PivotedLdlt={pldlt_ms:7.2}ms | speedup={:5.2}x | SE99={se_ms:6.2}ms",
            pldlt_ms / bldlt_ms
        );
    }

    // JacobiSvd (`dgejsv`) graded high-relative-accuracy timing at n = 64, 128.
    for &n in &[64usize, 128] {
        let a_g = Mat::from_fn(n, n, |r, _c| {
            let scale = 10.0_f64.powf(-12.0 * (r as f64) / ((n - 1) as f64));
            scale * lcg(&mut rng)
        });
        let t0 = Instant::now();
        let jsvd = JacobiSvd::new(a_g.view()).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "  JacobiSvd: n={n:3} graded (kappa=1e12): {ms:6.2}ms (sweeps={}, s_min={:.3e})",
            jsvd.sweeps(),
            jsvd.singular_values()[n - 1]
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let gm25_only = args.iter().any(|a| a == "--gm25-only");

    if !gm25_only {
        bench_gm23();
    }

    bench_gm25();
}
