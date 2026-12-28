//! Suite 5: Metal batched dense LU (`MetalBatchedDenseLu`) and batched taped sparse LU
//! (`BatchedTapedLu`), with automatic CPU fallback reporting.

use std::hint::black_box;

use gemmstone::kernels::Accum;
use gemmstone::metal::{
    BatchedDenseComplexPrecision, BatchedDensePrecision, BatchedTapedComplexPrecision,
    BatchedTapedLu, BatchedTapedPrecision, MetalBatchedDenseLu,
};
use gemmstone::sparse::{BatchRefactorTape, CompressedMat, Coo, DEFAULT_TAPE_MIN_PIVOT, spmv};
use gemmstone::{
    Arithmetic, Complex64, ConjTrans, KernelScalar, Magnitude, VectorView, VectorViewMut,
};

use crate::measure_median_ms;
use crate::report::{MetalDenseLuRow, MetalTapedLuRow};

#[derive(Clone, Copy)]
struct BatchDenseShape {
    batch: usize,
    n: usize,
    nrhs: usize,
}

fn format_mode(used_metal: bool) -> &'static str {
    if used_metal {
        "Metal GPU"
    } else {
        "CPU fallback"
    }
}

fn build_batched_dense_real(shape: BatchDenseShape) -> (Vec<f64>, Vec<f64>) {
    let BatchDenseShape { batch, n, nrhs } = shape;
    let nn = n * n;
    let nr = n * nrhs;
    let mut mats = vec![0.0_f64; batch * nn];
    let mut rhs = vec![0.0_f64; batch * nr];

    for lane in 0..batch {
        let pert = 0.02 * ((lane % 17) as f64 - 8.0) / 8.0;
        let a_lane = &mut mats[lane * nn..(lane + 1) * nn];

        for r in 0..n {
            for c in 0..n {
                a_lane[r * n + c] = if r == c {
                    6.0 + (r % 7) as f64 * 0.25 + pert * (1.0 + 0.03 * r as f64)
                } else {
                    (((r * 13 + c * 19 + lane) % 17) as f64 - 8.0) * 0.025
                };
            }
        }

        let b_lane = &mut rhs[lane * nr..(lane + 1) * nr];

        for col in 0..nrhs {
            let x_col: Vec<f64> = (0..n)
                .map(|r| 0.5 + (((r + col * 3 + lane) % 11) as f64 - 5.0) * 0.1)
                .collect();

            for r in 0..n {
                let mut sum = 0.0_f64;
                for (c, &xv) in x_col.iter().enumerate() {
                    sum = a_lane[r * n + c].mul_add(xv, sum);
                }

                b_lane[col * n + r] = sum;
            }
        }
    }

    (mats, rhs)
}

fn build_batched_dense_complex(shape: BatchDenseShape) -> (Vec<Complex64>, Vec<Complex64>) {
    let BatchDenseShape { batch, n, nrhs } = shape;
    let nn = n * n;
    let nr = n * nrhs;
    let mut mats = vec![Complex64::new(0.0, 0.0); batch * nn];
    let mut rhs = vec![Complex64::new(0.0, 0.0); batch * nr];

    for lane in 0..batch {
        let pert = 0.02 * ((lane % 17) as f64 - 8.0) / 8.0;
        let a_lane = &mut mats[lane * nn..(lane + 1) * nn];

        for r in 0..n {
            for c in 0..n {
                a_lane[r * n + c] = if r == c {
                    Complex64::new(
                        6.0 + (r % 7) as f64 * 0.25 + pert,
                        0.4 + 0.03 * (lane % 13) as f64,
                    )
                } else {
                    let re = (((r * 13 + c * 19 + lane) % 17) as f64 - 8.0) * 0.02;
                    let im = (((r * 7 + c * 11 + lane) % 13) as f64 - 6.0) * 0.015;
                    Complex64::new(re, im)
                };
            }
        }

        let b_lane = &mut rhs[lane * nr..(lane + 1) * nr];

        for col in 0..nrhs {
            let x_col: Vec<Complex64> = (0..n)
                .map(|r| {
                    Complex64::new(
                        0.6 + (((r + col * 3 + lane) % 11) as f64 - 5.0) * 0.08,
                        -0.2 + (((r * 5 + col + lane) % 9) as f64 - 4.0) * 0.07,
                    )
                })
                .collect();

            for r in 0..n {
                let mut sum = Complex64::new(0.0, 0.0);
                for (c, &xv) in x_col.iter().enumerate() {
                    sum = Arithmetic::mul_add(a_lane[r * n + c], xv, sum);
                }

                b_lane[col * n + r] = sum;
            }
        }
    }

    (mats, rhs)
}

fn max_batch_dense_rel_residual<T: KernelScalar<Real = f64>>(
    shape: BatchDenseShape,
    mats: &[T],
    rhs: &[T],
    sol: &[T],
) -> f64 {
    let BatchDenseShape { batch, n, nrhs } = shape;
    let nn = n * n;
    let nr = n * nrhs;
    let mut worst = 0.0_f64;

    for lane in 0..batch {
        let a_lane = &mats[lane * nn..(lane + 1) * nn];
        let b_lane = &rhs[lane * nr..(lane + 1) * nr];
        let x_lane = &sol[lane * nr..(lane + 1) * nr];

        let mut a_inf = 0.0_f64;
        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for c in 0..n {
                row_sum += a_lane[r * n + c].abs();
            }

            if row_sum > a_inf {
                a_inf = row_sum;
            }
        }

        for col in 0..nrhs {
            let mut r_inf = 0.0_f64;
            let mut x_inf = 0.0_f64;
            let mut b_inf = 0.0_f64;

            for r in 0..n {
                let mut ax = T::ZERO;
                for c in 0..n {
                    ax = Arithmetic::mul_add(a_lane[r * n + c], x_lane[col * n + c], ax);
                }

                let bv = b_lane[col * n + r];
                let xv = x_lane[col * n + r];
                r_inf = r_inf.max((ax - bv).abs());
                x_inf = x_inf.max(xv.abs());
                b_inf = b_inf.max(bv.abs());
            }

            let denom = (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE);
            let rel = r_inf / denom;
            if rel > worst {
                worst = rel;
            }
        }
    }

    worst
}

fn build_taped_sparse_real(n: usize, pert: f64) -> Result<CompressedMat<f64, u32>, String> {
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 4 + 8);

    for i in 0..n {
        coo.push(
            i,
            i,
            4.5 + 0.08 * (i as f64) + pert * (1.0 + 0.15 * (i as f64)),
        );
        if i + 1 < n {
            coo.push(i, i + 1, -1.05 + 0.03 * pert);
            coo.push(i + 1, i, -0.85 - 0.02 * pert);
        }
    }

    if n >= 8 {
        coo.push(0, n - 1, 0.30);
        coo.push(n - 1, 0, -0.35);
        coo.push(1, n - 2, -0.22 + 0.02 * pert);
        coo.push(n - 2, 1, 0.18 - 0.02 * pert);
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile taped sparse CSC: {e}"))?;

    Ok(mat)
}

fn max_batch_sparse_rel_residual<T: KernelScalar<Real = f64>>(
    mats: &[CompressedMat<T, u32>],
    nrhs: usize,
    rhs_orig: &[T],
    sol_batch: &[T],
) -> Result<f64, String> {
    let batch = mats.len();
    let n = mats[0].nrows();
    let nr = n * nrhs;
    let mut ax = vec![T::ZERO; n];
    let mut worst = 0.0_f64;

    for (lane, mat) in mats.iter().enumerate().take(batch) {
        let mut a_inf = 0.0_f64;
        for c in 0..n {
            let (_rows, vals) = mat.as_view().lane(c);
            let col_sum: f64 = vals.iter().copied().map(Magnitude::abs).sum();
            if col_sum > a_inf {
                a_inf = col_sum;
            }
        }

        for col in 0..nrhs {
            let offset = lane * nr + col * n;
            let x_slice = &sol_batch[offset..offset + n];
            let b_slice = &rhs_orig[offset..offset + n];

            spmv(
                mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x_slice),
                VectorViewMut::from_slice(&mut ax),
                Accum::Replace,
                T::ONE,
            )
            .map_err(|e| format!("batched sparse residual spmv: {e}"))?;

            let mut r_inf = 0.0_f64;
            let mut x_inf = 0.0_f64;
            let mut b_inf = 0.0_f64;

            for i in 0..n {
                r_inf = r_inf.max((ax[i] - b_slice[i]).abs());
                x_inf = x_inf.max(x_slice[i].abs());
                b_inf = b_inf.max(b_slice[i].abs());
            }

            let denom = (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE);
            let rel = r_inf / denom;
            if rel > worst {
                worst = rel;
            }
        }
    }

    Ok(worst)
}

fn run_metal_dense_lu(shape: BatchDenseShape, reps: usize) -> Result<Vec<MetalDenseLuRow>, String> {
    let BatchDenseShape { batch, n, nrhs } = shape;
    let mut dense_rows = Vec::new();
    let dense_engine = MetalBatchedDenseLu::new();
    let (mats_f64, rhs_f64) = build_batched_dense_real(shape);
    let (mats_c64, rhs_c64) = build_batched_dense_complex(shape);
    let mut ok_lanes = vec![false; batch];

    for (prec_name, prec, tol) in [
        ("Fp32", BatchedDensePrecision::Fp32, 1e-4),
        ("DoubleSingle", BatchedDensePrecision::DoubleSingle, 1e-11),
    ] {
        let mut rhs_work = vec![0.0_f64; rhs_f64.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_f64);

            let rep = dense_engine
                .factor_and_solve_f64(
                    n,
                    nrhs,
                    batch,
                    &mats_f64,
                    &mut rhs_work,
                    prec,
                    1e-12,
                    &mut ok_lanes,
                )
                .map_err(|e| format!("MetalBatchedDenseLu f64 {prec_name}: {e}"))?;

            black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep = last_report.ok_or_else(|| "missing MetalBatchedDenseLu report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "MetalBatchedDenseLu f64 {prec_name}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual = max_batch_dense_rel_residual(shape, &mats_f64, &rhs_f64, &rhs_work);
        if !max_rel_residual.is_finite() || max_rel_residual > tol {
            return Err(format!(
                "MetalBatchedDenseLu f64 {prec_name} residual {max_rel_residual:.3e} > {tol:.1e}"
            ));
        }

        dense_rows.push(MetalDenseLuRow {
            scalar: "f64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    for (prec_name, prec) in [
        ("Complex32", BatchedDenseComplexPrecision::Complex32),
        (
            "DoubleSingleComplex",
            BatchedDenseComplexPrecision::DoubleSingleComplex,
        ),
    ] {
        let mut rhs_work = vec![Complex64::new(0.0, 0.0); rhs_c64.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_c64);

            let rep = dense_engine
                .solve_batch_complex_with_precision(
                    n,
                    nrhs,
                    batch,
                    &mats_c64,
                    &mut rhs_work,
                    prec,
                    1e-12,
                    &mut ok_lanes,
                )
                .map_err(|e| format!("MetalBatchedDenseLu Complex64 {prec_name}: {e}"))?;

            let _ = black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep =
            last_report.ok_or_else(|| "missing MetalBatchedDenseLu complex report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "MetalBatchedDenseLu Complex64 {prec_name}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual = max_batch_dense_rel_residual(shape, &mats_c64, &rhs_c64, &rhs_work);
        if !max_rel_residual.is_finite() || max_rel_residual > 1e-11 {
            return Err(format!(
                "MetalBatchedDenseLu Complex64 {prec_name} residual {max_rel_residual:.3e} > 1e-11"
            ));
        }

        dense_rows.push(MetalDenseLuRow {
            scalar: "Complex64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    Ok(dense_rows)
}

fn run_metal_taped_lu(batch: usize, n: usize, reps: usize) -> Result<Vec<MetalTapedLuRow>, String> {
    let mut taped_rows = Vec::new();
    let mut ok_lanes = vec![false; batch];

    let nominal = build_taped_sparse_real(n, 0.0)?;
    let tape = BatchRefactorTape::compile_from_sparse(nominal.as_view())
        .map_err(|e| format!("BatchRefactorTape::compile_from_sparse: {e}"))?;
    let pattern_slots = tape
        .map_pattern_slots(nominal.pattern())
        .map_err(|e| format!("BatchRefactorTape::map_pattern_slots: {e}"))?;
    let tape_slots = tape.num_slots();
    let stride = batch;

    let mut real_mats = Vec::with_capacity(batch);
    let mut complex_mats = Vec::with_capacity(batch);

    for lane in 0..batch {
        let pert = 0.015 * ((lane % 23) as f64 - 11.0) / 11.0;
        let rmat = build_taped_sparse_real(n, pert)?;
        let omega = 0.12 + 0.015 * (lane as f64);
        let mut cvals = Vec::with_capacity(rmat.nnz());

        for col in 0..n {
            let (row_idxs, col_vals) = rmat.as_view().lane(col);
            for (&r_u32, &g) in row_idxs.iter().zip(col_vals) {
                let im = if (r_u32 as usize) == col {
                    omega
                } else {
                    0.04 * g
                };
                cvals.push(Complex64::new(g, im));
            }
        }

        let cmat = CompressedMat::from_pattern_and_values(rmat.pattern().clone(), cvals)
            .map_err(|e| format!("build complex taped sparse matrix: {e}"))?;
        real_mats.push(rmat);
        complex_mats.push(cmat);
    }

    let mut slots_real = vec![0.0_f64; tape_slots * stride];
    let real_val_refs: Vec<&[f64]> = real_mats.iter().map(CompressedMat::values).collect();
    tape.scatter_compressed_batch(&pattern_slots, &real_val_refs, &mut slots_real, stride)
        .map_err(|e| format!("scatter real taped batch: {e}"))?;

    let mut slots_re = vec![0.0_f64; tape_slots * stride];
    let mut slots_im = vec![0.0_f64; tape_slots * stride];
    let complex_val_refs: Vec<&[Complex64]> =
        complex_mats.iter().map(CompressedMat::values).collect();
    tape.scatter_compressed_batch_complex(
        &pattern_slots,
        &complex_val_refs,
        &mut slots_re,
        &mut slots_im,
        stride,
    )
    .map_err(|e| format!("scatter complex taped batch: {e}"))?;

    let taped_lu = BatchedTapedLu::new(tape);

    for (nrhs, prec_name, prec) in [
        (1usize, "Fp32", BatchedTapedPrecision::Fp32),
        (1usize, "DoubleSingle", BatchedTapedPrecision::DoubleSingle),
        (4usize, "DoubleSingle", BatchedTapedPrecision::DoubleSingle),
    ] {
        let mut rhs_orig = vec![0.0_f64; batch * nrhs * n];
        let mut b_tmp = vec![0.0_f64; n];

        for (lane, mat) in real_mats.iter().enumerate() {
            for col in 0..nrhs {
                let x_true: Vec<f64> = (0..n)
                    .map(|i| 0.7 + (((i + col * 5 + lane) % 13) as f64 - 6.0) * 0.08)
                    .collect();

                spmv(
                    mat.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b_tmp),
                    Accum::Replace,
                    1.0,
                )
                .map_err(|e| format!("taped real RHS spmv: {e}"))?;

                let off = (lane * nrhs + col) * n;
                rhs_orig[off..off + n].copy_from_slice(&b_tmp);
            }
        }

        let mut rhs_work = vec![0.0_f64; rhs_orig.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_orig);

            let rep = taped_lu
                .solve_batch_multi_rhs(
                    &slots_real,
                    &mut rhs_work,
                    batch,
                    stride,
                    nrhs,
                    prec,
                    DEFAULT_TAPE_MIN_PIVOT,
                    &mut ok_lanes,
                )
                .map_err(|e| format!("BatchedTapedLu f64 {prec_name} nrhs={nrhs}: {e}"))?;

            black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep = last_report.ok_or_else(|| "missing BatchedTapedLu real report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "BatchedTapedLu f64 {prec_name} nrhs={nrhs}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual =
            max_batch_sparse_rel_residual(&real_mats, nrhs, &rhs_orig, &rhs_work)?;
        if !max_rel_residual.is_finite() || max_rel_residual > 1e-11 {
            return Err(format!(
                "BatchedTapedLu f64 {prec_name} nrhs={nrhs} residual {max_rel_residual:.3e} > 1e-11"
            ));
        }

        taped_rows.push(MetalTapedLuRow {
            scalar: "f64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs,
            tape_slots,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            refined_lanes: rep.refined_lanes,
            fallback_lanes: rep.fallback_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    for (nrhs, prec_name, prec) in [
        (1usize, "Complex32", BatchedTapedComplexPrecision::Complex32),
        (
            1usize,
            "DoubleSingleComplex",
            BatchedTapedComplexPrecision::DoubleSingleComplex,
        ),
        (
            4usize,
            "DoubleSingleComplex",
            BatchedTapedComplexPrecision::DoubleSingleComplex,
        ),
    ] {
        let mut rhs_orig = vec![Complex64::new(0.0, 0.0); batch * nrhs * n];
        let mut b_tmp = vec![Complex64::new(0.0, 0.0); n];

        for (lane, mat) in complex_mats.iter().enumerate() {
            for col in 0..nrhs {
                let x_true: Vec<Complex64> = (0..n)
                    .map(|i| {
                        Complex64::new(
                            0.7 + (((i + col * 5 + lane) % 13) as f64 - 6.0) * 0.08,
                            -0.25 + (((i * 3 + col + lane) % 11) as f64 - 5.0) * 0.06,
                        )
                    })
                    .collect();

                spmv(
                    mat.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&x_true),
                    VectorViewMut::from_slice(&mut b_tmp),
                    Accum::Replace,
                    Complex64::new(1.0, 0.0),
                )
                .map_err(|e| format!("taped complex RHS spmv: {e}"))?;

                let off = (lane * nrhs + col) * n;
                rhs_orig[off..off + n].copy_from_slice(&b_tmp);
            }
        }

        let mut rhs_work = vec![Complex64::new(0.0, 0.0); rhs_orig.len()];
        let mut last_report = None;

        let median_ms = measure_median_ms(1, reps, || {
            rhs_work.copy_from_slice(&rhs_orig);

            let rep = if nrhs == 1 {
                taped_lu.solve_batch_complex(
                    &slots_re,
                    &slots_im,
                    &mut rhs_work,
                    batch,
                    stride,
                    prec,
                    DEFAULT_TAPE_MIN_PIVOT,
                    &mut ok_lanes,
                )
            } else {
                taped_lu.solve_batch_complex_multi_rhs(
                    &slots_re,
                    &slots_im,
                    &mut rhs_work,
                    batch,
                    stride,
                    nrhs,
                    prec,
                    DEFAULT_TAPE_MIN_PIVOT,
                    &mut ok_lanes,
                )
            }
            .map_err(|e| format!("BatchedTapedLu Complex64 {prec_name} nrhs={nrhs}: {e}"))?;

            let _ = black_box(rhs_work[0]);
            last_report = Some(rep);
            Ok(())
        })?;

        let rep = last_report.ok_or_else(|| "missing BatchedTapedLu complex report".to_string())?;
        if rep.stable_lanes != batch {
            return Err(format!(
                "BatchedTapedLu Complex64 {prec_name} nrhs={nrhs}: only {}/{batch} stable lanes",
                rep.stable_lanes
            ));
        }

        let max_rel_residual =
            max_batch_sparse_rel_residual(&complex_mats, nrhs, &rhs_orig, &rhs_work)?;
        if !max_rel_residual.is_finite() || max_rel_residual > 1e-11 {
            return Err(format!(
                "BatchedTapedLu Complex64 {prec_name} nrhs={nrhs} residual {max_rel_residual:.3e} > 1e-11"
            ));
        }

        taped_rows.push(MetalTapedLuRow {
            scalar: "Complex64".to_string(),
            precision: prec_name.to_string(),
            batch_size: batch,
            n,
            nrhs,
            tape_slots,
            mode: format_mode(rep.used_metal).to_string(),
            used_metal: rep.used_metal,
            stable_lanes: rep.stable_lanes,
            refined_lanes: rep.refined_lanes,
            fallback_lanes: rep.fallback_lanes,
            median_ms,
            max_rel_residual,
        });
    }

    Ok(taped_rows)
}

pub(crate) fn run_metal_suite(
    quick: bool,
) -> Result<(Vec<MetalDenseLuRow>, Vec<MetalTapedLuRow>), String> {
    let shape = BatchDenseShape {
        batch: 64,
        n: 32,
        nrhs: 4,
    };
    let reps = if quick { 3 } else { 7 };

    let dense_rows = run_metal_dense_lu(shape, reps)?;
    let taped_rows = run_metal_taped_lu(shape.batch, shape.n, reps)?;

    Ok((dense_rows, taped_rows))
}
