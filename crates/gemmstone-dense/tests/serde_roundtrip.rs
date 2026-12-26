//! Round-trip and adversarial structural-invariant serde tests for `gemmstone-dense`.
#![cfg(feature = "serde")]
use gemmstone_dense::{
    Col, Complex, Mat, MixedCholeskyMode, MixedCholeskyOptions, MixedFactorPrecision,
    MixedLuOptions, MixedSolveMode, SvdJob, col, mat,
};

#[test]
fn dense_serde_roundtrip_real_complex_empty_padded_resized_and_options() {
    // 1. Col<T> across f32, f64, Complex<f32>, Complex<f64> + empty
    let c32 = col![1.25_f32, -2.5, 0.0];
    let c64 = col![1.25_f64, -2.5, 3.75];
    let z32 = col![
        Complex::from_cartesian(1.0_f32, -0.5),
        Complex::from_cartesian(-2.0, 3.25)
    ];
    let z64 = col![
        Complex::from_cartesian(1.0_f64, -0.5),
        Complex::from_cartesian(-2.0, 3.25)
    ];
    let c_empty: Col<f64> = Col::empty();

    for col_val in [&c64, &c_empty] {
        let json = serde_json::to_string(col_val).unwrap();
        let decoded: Col<f64> = serde_json::from_str(&json).unwrap();
        assert_eq!(&decoded, col_val);
    }
    assert_eq!(
        serde_json::from_str::<Col<f32>>(&serde_json::to_string(&c32).unwrap()).unwrap(),
        c32
    );
    assert_eq!(
        serde_json::from_str::<Col<Complex<f32>>>(&serde_json::to_string(&z32).unwrap()).unwrap(),
        z32
    );
    assert_eq!(
        serde_json::from_str::<Col<Complex<f64>>>(&serde_json::to_string(&z64).unwrap()).unwrap(),
        z64
    );

    // 2. Mat<T> across all 4 scalar types + 0x0, 0x3, 3x0
    let m32 = mat![[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let m64 = mat![[1.0_f64, -2.0], [3.5, 4.25], [-5.0, 6.0]];
    let mz32 = mat![[
        Complex::from_cartesian(1.0_f32, 2.0),
        Complex::from_cartesian(-3.0, 0.5)
    ]];
    let mz64 = mat![
        [
            Complex::from_cartesian(1.0_f64, -2.0),
            Complex::from_cartesian(3.0, 4.0)
        ],
        [
            Complex::from_cartesian(-5.0, 0.0),
            Complex::from_cartesian(0.25, -1.5)
        ],
    ];
    assert_eq!(
        serde_json::from_str::<Mat<f32>>(&serde_json::to_string(&m32).unwrap()).unwrap(),
        m32
    );
    assert_eq!(
        serde_json::from_str::<Mat<f64>>(&serde_json::to_string(&m64).unwrap()).unwrap(),
        m64
    );
    assert_eq!(
        serde_json::from_str::<Mat<Complex<f32>>>(&serde_json::to_string(&mz32).unwrap()).unwrap(),
        mz32
    );
    assert_eq!(
        serde_json::from_str::<Mat<Complex<f64>>>(&serde_json::to_string(&mz64).unwrap()).unwrap(),
        mz64
    );

    for (r, c) in [(0, 0), (0, 3), (3, 0)] {
        let empty = Mat::<f64>::zeros(r, c);
        let val = serde_json::to_value(&empty).unwrap();
        assert_eq!(val["nrows"], r);
        assert_eq!(val["ncols"], c);
        assert_eq!(val["data"].as_array().unwrap().len(), 0);
        let decoded: Mat<f64> = serde_json::from_value(val).unwrap();
        assert_eq!(decoded.shape(), (r, c));
        assert_eq!(decoded, empty);
    }

    // 3. Padded & column-major & resized-down Mat<T>: confirm serialized `data.len() == nrows * ncols`
    //    and padding / retained capacity is NEVER leaked!
    let mut padded = Mat::<f64>::zeros_padded(2, 3, 8).unwrap();
    // Poison padding cells in the underlying physical buffer with NaN to prove they are never read!
    padded.as_buffer_mut().fill(f64::NAN);
    for r in 0..2 {
        for c in 0..3 {
            padded[(r, c)] = (r * 10 + c + 1) as f64;
        }
    }
    let padded_val = serde_json::to_value(&padded).unwrap();
    assert_eq!(padded_val["nrows"], 2);
    assert_eq!(padded_val["ncols"], 3);
    assert_eq!(padded_val["data"].as_array().unwrap().len(), 6);
    let padded_rt: Mat<f64> = serde_json::from_value(padded_val).unwrap();
    assert_eq!(padded_rt, padded);

    let col_maj = Mat::from_fn_col_major(2, 3, |r, c| (r * 10 + c + 1) as f64);
    let col_maj_rt: Mat<f64> =
        serde_json::from_str(&serde_json::to_string(&col_maj).unwrap()).unwrap();
    assert_eq!(col_maj_rt, col_maj);

    let mut shrunk = Mat::<f64>::zeros(10, 10);
    assert!(shrunk.capacity() >= 100);
    shrunk.resize_zeros(2, 2);
    shrunk[(0, 1)] = 7.5;
    shrunk[(1, 0)] = -3.25;
    let shrunk_val = serde_json::to_value(&shrunk).unwrap();
    assert_eq!(shrunk_val["data"].as_array().unwrap().len(), 4);
    assert_eq!(
        serde_json::from_value::<Mat<f64>>(shrunk_val).unwrap(),
        shrunk
    );

    // 4. Options & enums
    let opts = MixedLuOptions {
        factor_precision: MixedFactorPrecision::Fp16,
        ruiz_sweeps: 6,
        max_ir_steps: 3,
        max_fgmres_steps: 24,
        force_mixed: true,
        backward_tol: Some(0.0009765625),
    };
    assert_eq!(
        serde_json::from_str::<MixedLuOptions>(&serde_json::to_string(&opts).unwrap()).unwrap(),
        opts
    );

    let chol_opts = MixedCholeskyOptions {
        factor_precision: MixedFactorPrecision::Bf16,
        max_ir_steps: 4,
        max_fgmres_steps: 24,
        force_mixed: true,
        backward_tol: Some(0.0009765625),
    };
    assert_eq!(
        serde_json::from_str::<MixedCholeskyOptions>(&serde_json::to_string(&chol_opts).unwrap())
            .unwrap(),
        chol_opts
    );

    for prec in [
        MixedFactorPrecision::Fp32,
        MixedFactorPrecision::Fp16,
        MixedFactorPrecision::Bf16,
    ] {
        assert_eq!(
            serde_json::from_str::<MixedFactorPrecision>(&serde_json::to_string(&prec).unwrap())
                .unwrap(),
            prec
        );
    }

    for mode in [
        MixedSolveMode::Fp32IterativeRefinement,
        MixedSolveMode::Fp32FgmresIr,
        MixedSolveMode::Fp16IterativeRefinement,
        MixedSolveMode::Fp16FgmresIr,
        MixedSolveMode::Bf16IterativeRefinement,
        MixedSolveMode::Bf16FgmresIr,
        MixedSolveMode::Fp64Direct,
    ] {
        assert_eq!(
            serde_json::from_str::<MixedSolveMode>(&serde_json::to_string(&mode).unwrap()).unwrap(),
            mode
        );
    }

    for mode in [
        MixedCholeskyMode::Fp32IterativeRefinement,
        MixedCholeskyMode::Fp32FgmresIr,
        MixedCholeskyMode::Fp16IterativeRefinement,
        MixedCholeskyMode::Fp16FgmresIr,
        MixedCholeskyMode::Bf16IterativeRefinement,
        MixedCholeskyMode::Bf16FgmresIr,
        MixedCholeskyMode::Fp64Direct,
    ] {
        assert_eq!(
            serde_json::from_str::<MixedCholeskyMode>(&serde_json::to_string(&mode).unwrap())
                .unwrap(),
            mode
        );
    }
    for job in [SvdJob::Thin, SvdJob::Full] {
        assert_eq!(
            serde_json::from_str::<SvdJob>(&serde_json::to_string(&job).unwrap()).unwrap(),
            job
        );
    }
}

#[test]
fn dense_serde_rejects_adversarial_malformed_payloads() {
    // Col length != data.len()
    for bad_col in [
        r#"{"len": 3, "data": [1.0, 2.0]}"#,
        r#"{"len": 1, "data": [1.0, 2.0]}"#,
        r#"{"len": 18446744073709551615, "data": []}"#,
    ] {
        assert!(
            serde_json::from_str::<Col<f64>>(bad_col).is_err(),
            "expected error for malformed Col payload: {bad_col}"
        );
    }

    // Mat nrows * ncols != data.len() and usize::MAX overflow dimensions
    let max_u = usize::MAX;
    let overflow_dim = format!(r#"{{"nrows": {max_u}, "ncols": 2, "data": []}}"#);
    let stride_overflow = format!(r#"{{"nrows": 1, "ncols": {max_u}, "data": []}}"#);
    for bad_mat in [
        r#"{"nrows": 2, "ncols": 2, "data": [1.0, 2.0, 3.0]}"#,
        r#"{"nrows": 2, "ncols": 2, "data": [1.0, 2.0, 3.0, 4.0, 5.0]}"#,
        r#"{"nrows": 0, "ncols": 3, "data": [1.0]}"#,
        overflow_dim.as_str(),
        stride_overflow.as_str(),
    ] {
        assert!(
            serde_json::from_str::<Mat<f64>>(bad_mat).is_err(),
            "expected error for malformed Mat payload: {bad_mat}"
        );
    }
}
