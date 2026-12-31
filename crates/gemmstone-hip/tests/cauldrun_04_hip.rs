//! Integration tests for `cauldrun 0.4.0` AMD HIP primitives wired into `gemmstone-hip`:
//! - `HipComputeGraph::launch_repeat` (`HipCsrMatrix::spmv_repeat_timed`),
//! - `ComputeDispatchReceipt::hardware_gpu_elapsed_ns()` and `receipt_from_hip_ms`,
//! - `RooflineRecorder::record_gpu_receipt` on `HipBatchedSparseLu` and `HipCsrMatrix`.

use cauldrun_scheduler::{HardwareUnit, RooflineConfig, RooflineRecorder};
use gemmstone_hip::{HipComputeGraph, HipError, receipt_from_hip_ms};

#[cfg(feature = "sparse")]
use std::sync::Arc;

#[cfg(feature = "sparse")]
use gemmstone_core::Executor;
#[cfg(feature = "sparse")]
use gemmstone_hip::{
    HipBatchedSparseLu, HipBatchedSparseLuOptions, HipContext, HipCsrMatrix, hip_disabled_by_env,
};
#[cfg(feature = "sparse")]
use gemmstone_sparse::{CompressedMat, Coo};

#[test]
fn hip_compute_graph_empty_and_receipt_roofline_conversion() {
    let empty = HipComputeGraph::empty();
    assert!(!empty.is_live());
    assert_eq!(empty.pass_count(), 0);
    assert_eq!(empty.launch_repeat(8), Err(HipError::Unavailable));

    let r_pos = receipt_from_hip_ms(0.25, 400);
    assert_eq!(r_pos.hardware_gpu_elapsed_ns(), Some(250_000));
    assert_eq!(r_pos.gpu_elapsed_us(), Some(250));

    let r_zero = receipt_from_hip_ms(0.0, 120);
    assert_eq!(r_zero.hardware_gpu_elapsed_ns(), None);

    let r_nan = receipt_from_hip_ms(f32::NAN, 120);
    assert_eq!(r_nan.hardware_gpu_elapsed_ns(), None);

    let rec = RooflineRecorder::new(RooflineConfig::for_host_defaults());
    rec.record_gpu_receipt("hip_synthetic_spmv", 1_000_000, 500_000, &r_pos, 0);

    let report = rec.report();
    assert_eq!(report.sample_count, 1);
    assert_eq!(report.total_flops, 1_000_000);
    assert_eq!(report.total_bytes_moved, 500_000);
    assert_eq!(report.total_elapsed_ns, 250_000);
    assert_eq!(report.samples[0].sample.hardware_unit, HardwareUnit::Gpu);
    assert_eq!(report.samples[0].sample.kernel_name, "hip_synthetic_spmv");
}

#[cfg(feature = "sparse")]
fn build_2d_poisson_csr_f64(grid: usize) -> CompressedMat<f64, u32> {
    let n = grid * grid;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for gy in 0..grid {
        for gx in 0..grid {
            let idx = gy * grid + gx;
            coo.push(idx, idx, 4.0);

            if gx > 0 {
                coo.push(idx, idx - 1, -1.0);
            }

            if gx + 1 < grid {
                coo.push(idx, idx + 1, -1.0);
            }

            if gy > 0 {
                coo.push(idx, idx - grid, -1.0);
            }

            if gy + 1 < grid {
                coo.push(idx, idx + grid, -1.0);
            }
        }
    }

    coo.compile_csr().expect("2D Poisson CSR").0
}

#[cfg(feature = "sparse")]
#[test]
fn hip_batched_sparse_lu_and_csr_repeat_roofline_telemetry() {
    let hip_active = !hip_disabled_by_env() && HipContext::is_available();
    let sample = build_2d_poisson_csr_f64(6);
    let n = sample.nrows();
    let nnz = sample.nnz();
    let batch = 16usize;

    let rec = Arc::new(RooflineRecorder::new(RooflineConfig::for_host_defaults()));
    let opts = HipBatchedSparseLuOptions::default_real()
        .with_chunk_size(8)
        .with_max_batch_size(batch);
    let mut engine = HipBatchedSparseLu::prepare_from_sample_f64(sample.as_view(), opts)
        .expect("prepare HipBatchedSparseLu")
        .with_roofline_recorder(Arc::clone(&rec));

    assert_eq!(engine.is_gpu_active(), hip_active);
    assert!(engine.roofline_recorder().is_some());

    let mut values_batch = Vec::with_capacity(batch * nnz);
    let mut rhs_batch = Vec::with_capacity(batch * n);

    for lane in 0..batch {
        let scale = 1.0 + 0.01 * (lane as f64);

        for &v in sample.values() {
            values_batch.push(v * scale);
        }

        for r in 0..n {
            rhs_batch.push(((lane * 7 + r * 5) as f64 * 0.09).sin() + 0.5);
        }
    }

    let mut x_out = vec![0.0_f64; batch * n];
    let rep = engine
        .solve_batch_f64(
            &values_batch,
            &rhs_batch,
            &mut x_out,
            batch,
            1,
            Executor::Seq,
        )
        .expect("solve_batch_f64");

    assert_eq!(rep.used_gpu, hip_active);
    assert_eq!(rep.singular_lanes, 0);
    assert!(rep.max_berr <= 1e-12);

    if hip_active {
        let report = rec.report();
        assert!(report.sample_count >= 1);
        assert!(report.total_flops > 0);
        assert!(
            report
                .samples
                .iter()
                .all(|m| m.sample.hardware_unit == HardwareUnit::Gpu)
        );

        // Live HIP graph `launch_repeat` verification on `HipCsrMatrix::spmv_repeat_timed`.
        let ctx = HipContext::global().expect("live HipContext");
        let mut coo32 = Coo::<f32, u32>::new(n, n);
        let rp = sample.pattern().ptrs();
        let ci = sample.pattern().indices();
        let vv = sample.values();

        for r in 0..n {
            for k in rp[r] as usize..rp[r + 1] as usize {
                coo32.push(r, ci[k] as usize, vv[k] as f32);
            }
        }

        let csr32 = coo32.compile_csr().expect("f32 CSR").0;
        let hip_csr = HipCsrMatrix::from_csr(csr32.as_view()).expect("HipCsrMatrix");
        let x_h: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.1).sin()).collect();
        let d_x = ctx.upload_device(&x_h).expect("upload x");
        let mut d_y = ctx.alloc_device::<f32>(n).expect("alloc y");
        let spmv_rec = RooflineRecorder::new(RooflineConfig::for_host_defaults());

        let receipt = hip_csr
            .spmv_repeat_timed(&d_x, &mut d_y, 1.0, 0.0, 8, Some(&spmv_rec))
            .expect("spmv_repeat_timed");

        let mut y_h = vec![0.0_f32; n];
        d_y.copy_to_host(&mut y_h).expect("download y");

        for r in 0..n {
            let mut want = 0.0_f32;

            for k in rp[r] as usize..rp[r + 1] as usize {
                want = (vv[k] as f32).mul_add(x_h[ci[k] as usize], want);
            }

            assert!((y_h[r] - want).abs() < 1e-4);
        }

        let spmv_report = spmv_rec.report();
        assert_eq!(spmv_report.sample_count, 1);
        assert_eq!(
            spmv_report.samples[0].sample.kernel_name,
            "hip_csr_spmv_repeat_f32"
        );
        let _ = receipt.hardware_gpu_elapsed_ns();
    } else {
        assert_eq!(rep.total_gpu_hardware_ns, 0);
    }
}
