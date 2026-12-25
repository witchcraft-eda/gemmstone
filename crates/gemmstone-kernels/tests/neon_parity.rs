//! Cross-backend parity tests verifying ARM64 NEON microkernels (`f64` 8x4, `f32` 8x8,
//! `Complex<f64>` 4x4, `Complex<f32>` 8x4) against `ForceScalar` and `Auto` across odd tails,
//! `Accum::Add`, non-unit `alpha`, and direct-portable complex dimensions.

use gemmstone_core::{
    Complex, Executor, Magnitude, MatrixView, MatrixViewMut, MemBuffer, MemStack,
};
use gemmstone_kernels::{
    Accum, GemmBackendPolicy, GemmDispatchOptions, gemm_scratch_req, gemm_with_options,
};

fn check_real_parity_f64(m: usize, k: usize, n: usize, accum: Accum, alpha: f64) {
    let a: Vec<f64> = (0..m * k)
        .map(|i| ((i * 7 + 3) % 19) as f64 - 9.0)
        .collect();
    let b: Vec<f64> = (0..k * n)
        .map(|i| ((i * 11 + 5) % 17) as f64 - 8.0)
        .collect();
    let c_init: Vec<f64> = (0..m * n).map(|i| (i % 13) as f64 * 0.25).collect();

    let av = MatrixView::from_row_major(&a, m, k).unwrap();
    let bv = MatrixView::from_row_major(&b, k, n).unwrap();

    let mut c_scalar = c_init.clone();
    let mut c_neon = c_init.clone();
    let mut c_auto = c_init;

    let mut buf = MemBuffer::new(gemm_scratch_req::<f64>(m, k, n, Executor::Seq));

    for (dst, policy) in [
        (&mut c_scalar, GemmBackendPolicy::ForceScalar),
        (&mut c_neon, GemmBackendPolicy::ForceVector),
        (&mut c_auto, GemmBackendPolicy::Auto),
    ] {
        gemm_with_options(
            av,
            bv,
            MatrixViewMut::from_row_major(dst, m, n).unwrap(),
            accum,
            alpha,
            Executor::Seq,
            GemmDispatchOptions {
                backend: policy,
                ..GemmDispatchOptions::default()
            },
            MemStack::new(&mut buf),
        )
        .unwrap();
    }

    for i in 0..m * n {
        let scale = c_scalar[i].abs().max(1.0);
        assert!(
            (c_neon[i] - c_scalar[i]).abs() <= 1e-11 * scale,
            "f64 NEON vs Scalar drift at {i}: {} vs {}",
            c_neon[i],
            c_scalar[i]
        );
        assert!(
            (c_auto[i] - c_scalar[i]).abs() <= 1e-11 * scale,
            "f64 Auto vs Scalar drift at {i}: {} vs {}",
            c_auto[i],
            c_scalar[i]
        );
    }
}

fn check_real_parity_f32(m: usize, k: usize, n: usize, accum: Accum, alpha: f32) {
    let a: Vec<f32> = (0..m * k)
        .map(|i| (((i * 5 + 1) % 15) as f32 - 7.0) * 0.25)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| (((i * 13 + 2) % 13) as f32 - 6.0) * 0.25)
        .collect();
    let c_init: Vec<f32> = (0..m * n).map(|i| (i % 7) as f32 * 0.5).collect();

    let av = MatrixView::from_row_major(&a, m, k).unwrap();
    let bv = MatrixView::from_row_major(&b, k, n).unwrap();

    let mut c_scalar = c_init.clone();
    let mut c_neon = c_init.clone();
    let mut c_auto = c_init;

    let mut buf = MemBuffer::new(gemm_scratch_req::<f32>(m, k, n, Executor::Seq));

    for (dst, policy) in [
        (&mut c_scalar, GemmBackendPolicy::ForceScalar),
        (&mut c_neon, GemmBackendPolicy::ForceVector),
        (&mut c_auto, GemmBackendPolicy::Auto),
    ] {
        gemm_with_options(
            av,
            bv,
            MatrixViewMut::from_row_major(dst, m, n).unwrap(),
            accum,
            alpha,
            Executor::Seq,
            GemmDispatchOptions {
                backend: policy,
                ..GemmDispatchOptions::default()
            },
            MemStack::new(&mut buf),
        )
        .unwrap();
    }

    for i in 0..m * n {
        let scale = c_scalar[i].abs().max(1.0);
        assert!(
            (c_neon[i] - c_scalar[i]).abs() <= 1e-4 * scale,
            "f32 NEON vs Scalar drift at {i}: {} vs {}",
            c_neon[i],
            c_scalar[i]
        );
        assert!(
            (c_auto[i] - c_scalar[i]).abs() <= 1e-4 * scale,
            "f32 Auto vs Scalar drift at {i}: {} vs {}",
            c_auto[i],
            c_scalar[i]
        );
    }
}

fn check_complex_parity_c64(m: usize, k: usize, n: usize, accum: Accum, alpha: Complex<f64>) {
    let a: Vec<Complex<f64>> = (0..m * k)
        .map(|i| {
            Complex::new(
                ((i * 7 + 1) % 11) as f64 - 5.0,
                ((i * 3 + 2) % 9) as f64 - 4.0,
            )
        })
        .collect();
    let b: Vec<Complex<f64>> = (0..k * n)
        .map(|i| {
            Complex::new(
                ((i * 5 + 3) % 13) as f64 - 6.0,
                ((i * 11 + 1) % 7) as f64 - 3.0,
            )
        })
        .collect();
    let c_init: Vec<Complex<f64>> = (0..m * n)
        .map(|i| Complex::new((i % 5) as f64 * 0.5, -((i % 7) as f64 * 0.25)))
        .collect();

    let av = MatrixView::from_row_major(&a, m, k).unwrap();
    let bv = MatrixView::from_row_major(&b, k, n).unwrap();

    let mut c_scalar = c_init.clone();
    let mut c_neon = c_init.clone();
    let mut c_auto = c_init;

    let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f64>>(m, k, n, Executor::Seq));

    for (dst, policy) in [
        (&mut c_scalar, GemmBackendPolicy::ForceScalar),
        (&mut c_neon, GemmBackendPolicy::ForceVector),
        (&mut c_auto, GemmBackendPolicy::Auto),
    ] {
        gemm_with_options(
            av,
            bv,
            MatrixViewMut::from_row_major(dst, m, n).unwrap(),
            accum,
            alpha,
            Executor::Seq,
            GemmDispatchOptions {
                backend: policy,
                ..GemmDispatchOptions::default()
            },
            MemStack::new(&mut buf),
        )
        .unwrap();
    }

    for i in 0..m * n {
        let scale = c_scalar[i].abs().max(1.0);
        assert!(
            (c_neon[i] - c_scalar[i]).abs() <= 1e-10 * scale,
            "c64 NEON vs Scalar drift at {i}: {:?} vs {:?}",
            c_neon[i],
            c_scalar[i]
        );
        assert!(
            (c_auto[i] - c_scalar[i]).abs() <= 1e-10 * scale,
            "c64 Auto vs Scalar drift at {i}: {:?} vs {:?}",
            c_auto[i],
            c_scalar[i]
        );
    }
}

fn check_complex_parity_c32(m: usize, k: usize, n: usize, accum: Accum, alpha: Complex<f32>) {
    let a: Vec<Complex<f32>> = (0..m * k)
        .map(|i| {
            Complex::new(
                (((i * 7 + 1) % 9) as f32 - 4.0) * 0.25,
                (((i * 3 + 2) % 7) as f32 - 3.0) * 0.25,
            )
        })
        .collect();
    let b: Vec<Complex<f32>> = (0..k * n)
        .map(|i| {
            Complex::new(
                (((i * 5 + 3) % 11) as f32 - 5.0) * 0.25,
                (((i * 11 + 1) % 7) as f32 - 3.0) * 0.25,
            )
        })
        .collect();
    let c_init: Vec<Complex<f32>> = (0..m * n)
        .map(|i| Complex::new((i % 5) as f32 * 0.25, -((i % 7) as f32 * 0.125)))
        .collect();

    let av = MatrixView::from_row_major(&a, m, k).unwrap();
    let bv = MatrixView::from_row_major(&b, k, n).unwrap();

    let mut c_scalar = c_init.clone();
    let mut c_neon = c_init.clone();
    let mut c_auto = c_init;

    let mut buf = MemBuffer::new(gemm_scratch_req::<Complex<f32>>(m, k, n, Executor::Seq));

    for (dst, policy) in [
        (&mut c_scalar, GemmBackendPolicy::ForceScalar),
        (&mut c_neon, GemmBackendPolicy::ForceVector),
        (&mut c_auto, GemmBackendPolicy::Auto),
    ] {
        gemm_with_options(
            av,
            bv,
            MatrixViewMut::from_row_major(dst, m, n).unwrap(),
            accum,
            alpha,
            Executor::Seq,
            GemmDispatchOptions {
                backend: policy,
                ..GemmDispatchOptions::default()
            },
            MemStack::new(&mut buf),
        )
        .unwrap();
    }

    for i in 0..m * n {
        let scale = c_scalar[i].abs().max(1.0);
        assert!(
            (c_neon[i] - c_scalar[i]).abs() <= 1e-4 * scale,
            "c32 NEON vs Scalar drift at {i}: {:?} vs {:?}",
            c_neon[i],
            c_scalar[i]
        );
        assert!(
            (c_auto[i] - c_scalar[i]).abs() <= 1e-4 * scale,
            "c32 Auto vs Scalar drift at {i}: {:?} vs {:?}",
            c_auto[i],
            c_scalar[i]
        );
    }
}

#[test]
fn neon_microkernels_match_scalar_and_auto_across_all_types_and_tails() {
    let real_shapes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(9, 11, 7)]
    } else {
        &[(11, 13, 9), (16, 17, 16), (33, 65, 29), (48, 131, 40)]
    };
    let cplx_shapes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(9, 11, 7)]
    } else {
        &[(11, 13, 9), (15, 19, 13), (24, 33, 20)]
    };

    // Odd and aligned shapes hitting 2x K-unrolling, odd K tails, and partial M/N tiles.
    for &(m, k, n) in real_shapes {
        check_real_parity_f64(m, k, n, Accum::Replace, 1.0);
        check_real_parity_f64(m, k, n, Accum::Add, -1.25);
        check_real_parity_f32(m, k, n, Accum::Replace, 1.0);
        check_real_parity_f32(m, k, n, Accum::Add, 0.75);
    }

    // Small (< 16) complex shapes hit direct NEON complex microkernels (`4x4 c64`, `8x4 c32`);
    // larger shapes hit 4M planar dispatch backed by NEON `8x4 f64` and `8x8 f32`.
    for &(m, k, n) in cplx_shapes {
        check_complex_parity_c64(m, k, n, Accum::Replace, Complex::new(1.0, 0.0));
        check_complex_parity_c64(m, k, n, Accum::Add, Complex::new(0.5, -0.75));
        check_complex_parity_c32(m, k, n, Accum::Replace, Complex::new(1.0, 0.0));
        check_complex_parity_c32(m, k, n, Accum::Add, Complex::new(-0.5, 0.25));
    }
}
