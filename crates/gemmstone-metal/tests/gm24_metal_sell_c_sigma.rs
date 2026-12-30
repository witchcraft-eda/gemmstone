//! GM24 Metal GPU tests for `MetalSellCSigmaMatrix` (`f32`) and `MetalDsSellCSigmaMatrix`
//! (`ds_float2` / `f64`), verifying `<= 1e-12` parity against CPU CSR and GPU-resident `DeviceCg`
//! solves under both `MTL_DEBUG_LAYER=1` and `CAULDRUN_DISABLE_METAL=1`.
#![cfg(feature = "sparse")]

use cauldrun_metal::MetalError;
use gemmstone_core::{
    Accum, ConjTrans, DeviceIdentityPreconditioner, DeviceLinOp, DeviceVectorSpace, VectorView,
    VectorViewMut,
};
use gemmstone_krylov::{DeviceCg, IterativeOptions};
use gemmstone_metal::{
    MetalDsSellCSigmaMatrix, MetalDsVectorSpace, MetalSellCSigmaMatrix, MetalVectorSpace,
};
use gemmstone_sparse::{Coo, SellCSigmaMat, spmv};

fn build_2d_poisson_f64(side: usize) -> gemmstone_sparse::CompressedMat<f64, usize> {
    let n = side * side;
    let mut coo = Coo::<f64, usize>::new(n, n);

    for gy in 0..side {
        for gx in 0..side {
            let u = gy * side + gx;
            coo.push(u, u, 4.15);

            if gx > 0 {
                coo.push(u, u - 1, -1.0);
            }

            if gx + 1 < side {
                coo.push(u, u + 1, -1.0);
            }

            if gy > 0 {
                coo.push(u, u - side, -1.0);
            }

            if gy + 1 < side {
                coo.push(u, u + side, -1.0);
            }
        }
    }

    coo.compile_csr().unwrap().0
}

#[test]
fn metal_sell_c_sigma_f32_and_ds_f64_parity_and_device_cg() {
    let side = 32usize;
    let n = side * side;
    let csr_f64 = build_2d_poisson_f64(side);

    // Build f32 CSR copy for MetalSellCSigmaMatrix.
    let mut coo_f32 = Coo::<f32, usize>::new(n, n);

    for r in 0..n {
        let (cols, vals) = csr_f64.as_view().lane(r);

        for (&c, &v) in cols.iter().zip(vals) {
            coo_f32.push(r, c, v as f32);
        }
    }

    let csr_f32 = coo_f32.compile_csr().unwrap().0;
    let sell_f32: SellCSigmaMat<f32, u32> =
        SellCSigmaMat::from_compressed(csr_f32.as_view(), 32, 64).unwrap();
    let sell_f64: SellCSigmaMat<f64, u32> =
        SellCSigmaMat::from_compressed(csr_f64.as_view(), 32, 64).unwrap();

    // Check CPU fallback path cleanly when CAULDRUN_DISABLE_METAL=1 or Metal unavailable.
    let m_f32 = match MetalSellCSigmaMatrix::from_sell_c_sigma(&sell_f32) {
        Ok(m) => m,
        Err(MetalError::Unavailable) => {
            let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.07).sin()).collect();
            let mut y_ref = vec![0.0_f64; n];
            let mut y_sell = vec![0.0_f64; n];
            spmv(
                csr_f64.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x),
                VectorViewMut::from_slice(&mut y_ref),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            sell_f64
                .spmv(
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x),
                    VectorViewMut::from_slice(&mut y_sell),
                    Accum::Replace,
                    1.0,
                )
                .unwrap();
            let max_err = y_ref
                .iter()
                .zip(&y_sell)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_err <= 1e-12);
            return;
        }
        Err(e) => panic!("unexpected MetalSellCSigmaMatrix error: {e}"),
    };

    let m_ds = MetalDsSellCSigmaMatrix::from_sell_c_sigma(&sell_f64).unwrap();

    // 1. Verify f32 GPU SELL-C-sigma SpMV vs CPU CSR via DeviceLinOp.
    let x32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin()).collect();
    let mut y32_ref = vec![0.0_f32; n];
    spmv(
        csr_f32.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x32),
        VectorViewMut::from_slice(&mut y32_ref),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let sp32 = MetalVectorSpace::new(n).unwrap();
    let mut scratch32 = sp32.alloc_scratch().unwrap();
    let mut dx32 = sp32.alloc_zero().unwrap();
    let mut dy32 = sp32.alloc_zero().unwrap();
    sp32.upload(&x32, &mut dx32).unwrap();
    m_f32
        .apply_device(&sp32, &dx32, &mut dy32, Accum::Replace, 1.0, &mut scratch32)
        .unwrap();
    let mut y32_gpu = vec![0.0_f32; n];
    sp32.download(&dy32, &mut y32_gpu).unwrap();

    let err32 = y32_ref
        .iter()
        .zip(&y32_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(err32 <= 1e-5, "Metal f32 SELL-C-sigma max error = {err32}");

    // 2. Verify ds_float2 (f64) GPU SELL-C-sigma SpMV <= 1e-12 vs CPU CSR.
    let x64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.05).sin()).collect();
    let mut y64_ref = vec![0.0_f64; n];
    spmv(
        csr_f64.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x64),
        VectorViewMut::from_slice(&mut y64_ref),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let mut y64_gpu = vec![0.0_f64; n];
    m_ds.spmv_slices(&x64, &mut y64_gpu, 1.0, 0.0).unwrap();
    let err64 = y64_ref
        .iter()
        .zip(&y64_gpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        err64 <= 1e-12,
        "Metal ds_float2 SELL-C-sigma max error = {err64:.3e}"
    );

    // 3. Full GPU-resident DeviceCg solve directly over MetalDsSellCSigmaMatrix (<= 1e-12).
    let sp64 = MetalDsVectorSpace::new(n).unwrap();
    let b64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.09).cos() + 0.5).collect();
    let mut db = sp64.alloc_zero().unwrap();
    let mut dx = sp64.alloc_zero().unwrap();
    sp64.upload(&b64, &mut db).unwrap();

    let id_precond = DeviceIdentityPreconditioner::new(n);
    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(400)
        .with_rtol(1e-12);
    let report = DeviceCg::solve_in_place(&sp64, &m_ds, &id_precond, &db, &mut dx, opts).unwrap();
    assert!(
        report.is_converged(),
        "Metal SELL-C-sigma DeviceCg failed: {report:?}"
    );

    let mut x_sol = vec![0.0_f64; n];
    sp64.download(&dx, &mut x_sol).unwrap();
    let mut ax = vec![0.0_f64; n];
    spmv(
        csr_f64.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_sol),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let r_norm: f64 = ax
        .iter()
        .zip(&b64)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let b_norm: f64 = b64.iter().map(|b| b * b).sum::<f64>().sqrt();
    assert!(
        r_norm / b_norm <= 1e-12,
        "Metal SELL-C-sigma CG residual = {:.3e}",
        r_norm / b_norm
    );
}
