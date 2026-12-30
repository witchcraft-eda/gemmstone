//! Wave 2 (`GM23` + `GM25`) release benchmark suite covering:
//! - `GM23`: Apple M6 SME2 `SMOPA` & Metal `simdgroup_half8x8 -> i32` Ozaki-II `DGEMM` / `ZGEMM`
//!   (`n = 512, 1024, 2048`) vs native `FP64` `DGEMM` / `ZGEMM`.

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

fn main() {
    bench_gm23();
}
