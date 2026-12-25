//! Round-trip and adversarial structural-invariant serde tests for `gemmstone-sparse`.
#![cfg(feature = "serde")]
use gemmstone_krylov::IterativeOptions;
use gemmstone_sparse::{
    CholeskyOptions, Complex, CompressedMat, CompressedPattern, Coo, IlutOptions, LuOptions, Major,
    Ordering,
};

#[test]
fn sparse_serde_roundtrip_coo_pattern_compressed_mat_and_options() {
    // 1. Coo<T, I> across f32, f64, Complex<f32>, Complex<f64> and empty dimensions
    let mut coo_r = Coo::<f64, u32>::new(3, 4);
    coo_r.push(0, 1, 2.5);
    coo_r.push(2, 3, -1.25);
    coo_r.push(0, 1, 0.5);
    let coo_r_rt: Coo<f64, u32> =
        serde_json::from_str(&serde_json::to_string(&coo_r).unwrap()).unwrap();
    assert_eq!(coo_r_rt, coo_r);

    let mut coo_c = Coo::<Complex<f64>, usize>::new(2, 2);
    coo_c.push(0, 0, Complex::from_cartesian(4.0, -0.5));
    coo_c.push(1, 0, Complex::from_cartesian(-1.0, 0.25));
    let coo_c_rt: Coo<Complex<f64>, usize> =
        serde_json::from_str(&serde_json::to_string(&coo_c).unwrap()).unwrap();
    assert_eq!(coo_c_rt, coo_c);

    let mut coo_f32 = Coo::<f32, u32>::new(2, 2);
    coo_f32.push(1, 1, 3.0_f32);
    assert_eq!(
        serde_json::from_str::<Coo<f32, u32>>(&serde_json::to_string(&coo_f32).unwrap()).unwrap(),
        coo_f32
    );
    let mut coo_c32 = Coo::<Complex<f32>, u32>::new(2, 2);
    coo_c32.push(0, 1, Complex::from_cartesian(1.5_f32, -2.0));
    assert_eq!(
        serde_json::from_str::<Coo<Complex<f32>, u32>>(&serde_json::to_string(&coo_c32).unwrap())
            .unwrap(),
        coo_c32
    );

    for (r, c) in [(0, 0), (0, 3), (3, 0)] {
        let empty_coo = Coo::<f64, u32>::new(r, c);
        assert_eq!(
            serde_json::from_str::<Coo<f64, u32>>(&serde_json::to_string(&empty_coo).unwrap())
                .unwrap(),
            empty_coo
        );
    }

    // 2. CompressedPattern & CompressedMat (CSC & CSR)
    let (csc, _) = coo_r.clone().compile_csc().unwrap();
    let pat_json = serde_json::to_string(csc.pattern()).unwrap();
    let pat_rt: CompressedPattern<u32> = serde_json::from_str(&pat_json).unwrap();
    assert_eq!(&pat_rt, csc.pattern());

    let csc_rt: CompressedMat<f64, u32> =
        serde_json::from_str(&serde_json::to_string(&csc).unwrap()).unwrap();
    assert_eq!(csc_rt, csc);

    let (csr_c, _) = coo_c.compile_csr().unwrap();
    let csr_c_rt: CompressedMat<Complex<f64>, usize> =
        serde_json::from_str(&serde_json::to_string(&csr_c).unwrap()).unwrap();
    assert_eq!(csr_c_rt, csr_c);

    let empty_csc =
        CompressedMat::<f64, u32>::new(Major::Col, 0, 3, vec![0, 0, 0, 0], vec![], vec![]).unwrap();
    assert_eq!(
        serde_json::from_str::<CompressedMat<f64, u32>>(
            &serde_json::to_string(&empty_csc).unwrap()
        )
        .unwrap(),
        empty_csc
    );

    // 3. Options & enums
    for major in [Major::Col, Major::Row] {
        assert_eq!(
            serde_json::from_str::<Major>(&serde_json::to_string(&major).unwrap()).unwrap(),
            major
        );
    }
    for ord in [Ordering::Natural, Ordering::Amd, Ordering::Colamd] {
        assert_eq!(
            serde_json::from_str::<Ordering>(&serde_json::to_string(&ord).unwrap()).unwrap(),
            ord
        );
    }
    let lu_opts = LuOptions {
        symbolic: gemmstone_sparse::SymbolicLuOptions {
            ordering: Ordering::Colamd,
            use_btf: false,
        },
        numeric: gemmstone_sparse::NumericLuOptions {
            pivot_tolerance: 0.125,
            refactor_pivot_tolerance: 0.0009765625,
            min_pivot_abs: 0.00048828125,
        },
    };
    assert_eq!(
        serde_json::from_str::<LuOptions>(&serde_json::to_string(&lu_opts).unwrap()).unwrap(),
        lu_opts
    );
    let chol_opts = CholeskyOptions {
        ordering: Ordering::Amd,
    };
    assert_eq!(
        serde_json::from_str::<CholeskyOptions>(&serde_json::to_string(&chol_opts).unwrap())
            .unwrap(),
        chol_opts
    );
    let iter_opts = IterativeOptions::<f64> {
        max_iterations: 250,
        rtol: 0.0009765625,
        atol: 0.000244140625,
        restart: 20,
        norm: gemmstone_krylov::StoppingNorm::LInf,
    };
    assert_eq!(
        serde_json::from_str::<IterativeOptions<f64>>(&serde_json::to_string(&iter_opts).unwrap())
            .unwrap(),
        iter_opts
    );
    // Legacy serialized IterativeOptions without `"norm"` defaults to `StoppingNorm::L2`.
    let legacy_iter: IterativeOptions<f64> = serde_json::from_str(
        r#"{"max_iterations": 250, "rtol": 0.0009765625, "atol": 0.000244140625, "restart": 20}"#,
    )
    .unwrap();
    assert_eq!(legacy_iter.norm, gemmstone_krylov::StoppingNorm::L2);
    let ilut_opts = IlutOptions {
        drop_tol: 0.00390625,
        max_fill_per_row: 15,
        diag_shift: 0.0009765625,
        diagonal_matching: true,
    };
    assert_eq!(
        serde_json::from_str::<IlutOptions>(&serde_json::to_string(&ilut_opts).unwrap()).unwrap(),
        ilut_opts
    );
    // Legacy serialized IlutOptions without `"diagonal_matching"` defaults to `false`.
    let legacy_ilut: IlutOptions = serde_json::from_str(
        r#"{"drop_tol": 0.00390625, "max_fill_per_row": 15, "diag_shift": 0.0009765625}"#,
    )
    .unwrap();
    assert!(!legacy_ilut.diagonal_matching);
}

#[test]
fn sparse_serde_rejects_adversarial_malformed_payloads() {
    // 1. Coo malformed payloads: array length mismatches, out-of-bounds coordinates, u32 dim overflow
    let too_big_u32 = (u32::MAX as usize) + 1;
    let coo_overflow =
        format!(r#"{{"nrows": {too_big_u32}, "ncols": 1, "rows": [], "cols": [], "vals": []}}"#);
    for bad_coo in [
        // rows.len() != cols.len()
        r#"{"nrows": 2, "ncols": 2, "rows": [0, 1], "cols": [0], "vals": [1.0, 2.0]}"#,
        // vals.len() != rows.len()
        r#"{"nrows": 2, "ncols": 2, "rows": [0], "cols": [0], "vals": [1.0, 2.0]}"#,
        // row out of bounds
        r#"{"nrows": 2, "ncols": 2, "rows": [2], "cols": [0], "vals": [1.0]}"#,
        // col out of bounds
        r#"{"nrows": 2, "ncols": 2, "rows": [0], "cols": [2], "vals": [1.0]}"#,
        // coordinate inside 0x2 matrix
        r#"{"nrows": 0, "ncols": 2, "rows": [0], "cols": [0], "vals": [1.0]}"#,
        coo_overflow.as_str(),
    ] {
        assert!(
            serde_json::from_str::<Coo<f64, u32>>(bad_coo).is_err(),
            "expected error for malformed Coo payload: {bad_coo}"
        );
    }

    // 2. CompressedPattern & CompressedMat malformed payloads:
    //    unsorted CSC row indices, duplicate minor indices, ptrs[0] != 0,
    //    non-monotonic ptrs, wrong ptrs length, out-of-bounds minor index, values.len() != nnz
    for bad_mat in [
        // unsorted CSC row indices in column 0: [1, 0]
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 2, 2], "indices": [1, 0], "values": [1.0, 2.0]}"#,
        // duplicate minor indices in column 0: [1, 1]
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 2, 2], "indices": [1, 1], "values": [1.0, 2.0]}"#,
        // ptrs[0] != 0
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [1, 1, 2], "indices": [0, 1], "values": [1.0, 2.0]}"#,
        // non-monotonic ptrs: [0, 2, 1]
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 2, 1], "indices": [0], "values": [1.0]}"#,
        // ptrs.len() != major_dim + 1
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 1], "indices": [0], "values": [1.0]}"#,
        // out-of-bounds minor index (row 2 >= nrows 2)
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 1, 1], "indices": [2], "values": [1.0]}"#,
        // ptrs[major_dim] != indices.len()
        r#"{"major": "Row", "nrows": 2, "ncols": 2, "ptrs": [0, 1, 1], "indices": [0, 1], "values": [1.0, 2.0]}"#,
        // values.len() != nnz
        r#"{"major": "Row", "nrows": 2, "ncols": 2, "ptrs": [0, 1, 2], "indices": [0, 1], "values": [1.0]}"#,
    ] {
        assert!(
            serde_json::from_str::<CompressedMat<f64, u32>>(bad_mat).is_err(),
            "expected error for malformed CompressedMat payload: {bad_mat}"
        );
    }

    for bad_pat in [
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 2, 2], "indices": [1, 0]}"#,
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 2, 2], "indices": [0, 0]}"#,
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [1, 2, 2], "indices": [0, 1]}"#,
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 2, 1], "indices": [0]}"#,
        r#"{"major": "Col", "nrows": 2, "ncols": 2, "ptrs": [0, 1, 1], "indices": [2]}"#,
    ] {
        assert!(
            serde_json::from_str::<CompressedPattern<u32>>(bad_pat).is_err(),
            "expected error for malformed CompressedPattern payload: {bad_pat}"
        );
    }
}
