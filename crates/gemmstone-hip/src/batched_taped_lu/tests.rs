use gemmstone_core::Complex64;
use gemmstone_sparse::{BatchRefactorTape, CompressedMat, Coo};

use crate::kernels::HipGpuPrecision;

use super::polish::{
    LuLaneMut, RealLaneScratch, StridedLaneRef, polish_taped_real_lane_strided,
    restore_real_diag_pivots_lane,
};
use super::polish_complex::{
    ComplexLaneScratch, cabs_fast, cpu_taped_complex, polish_taped_complex_lane_strided,
    restore_complex_diag_pivots_lane,
};
use super::schedule::{build_doolittle_dots, build_fwd_grouped};
use super::shaders::taped_lds_bytes_if_eligible;

fn build_poisson(nx: usize, ny: usize) -> CompressedMat<f64, u32> {
    let n = nx * ny;
    let mut coo = Coo::<f64, u32>::new(n, n);

    for iy in 0..ny {
        for ix in 0..nx {
            let row = iy * nx + ix;
            coo.push(row, row, 4.0);

            if ix > 0 {
                coo.push(row, row - 1, -1.0);
            }

            if ix + 1 < nx {
                coo.push(row, row + 1, -1.0);
            }

            if iy > 0 {
                coo.push(row, row - nx, -1.0);
            }

            if iy + 1 < ny {
                coo.push(row, row + nx, -1.0);
            }
        }
    }

    coo.compile_csr().expect("poisson csr").0
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (((*state >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
}

/// CPU mirror of the left-looking Doolittle `taped_lu_real_*_lds` kernel storing `inv_piv`
/// in `diag_slots` and executing division-free backward substitution.
fn cpu_left_looking_inv_piv_real(
    tape: &BatchRefactorTape,
    dot_ptr: &[u32],
    dot_ops: &[[u32; 2]],
    slots: &mut [f64],
    rhs: &mut [f64],
    min_pivot: f64,
) -> bool {
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();

    for r in 0..n {
        let row_start = row_ptr[r] as usize;
        let diag_s = diag[r] as usize;
        let row_end = row_ptr[r + 1] as usize;

        for s in row_start..diag_s {
            let mut acc = slots[s];

            for op in &dot_ops[dot_ptr[s] as usize..dot_ptr[s + 1] as usize] {
                acc = (-slots[op[0] as usize]).mul_add(slots[op[1] as usize], acc);
            }

            let inv_d = slots[diag[col_idx[s] as usize] as usize];
            slots[s] = acc * inv_d;
        }

        let mut piv = slots[diag_s];

        for op in &dot_ops[dot_ptr[diag_s] as usize..dot_ptr[diag_s + 1] as usize] {
            piv = (-slots[op[0] as usize]).mul_add(slots[op[1] as usize], piv);
        }

        if !piv.is_finite() || piv == 0.0 || piv.abs() < min_pivot {
            slots[diag_s] = 0.0;
            return false;
        }

        let inv_piv = 1.0 / piv;

        if !inv_piv.is_finite() || inv_piv == 0.0 {
            slots[diag_s] = 0.0;
            return false;
        }

        slots[diag_s] = inv_piv;

        for s in (diag_s + 1)..row_end {
            let mut acc = slots[s];

            for op in &dot_ops[dot_ptr[s] as usize..dot_ptr[s + 1] as usize] {
                acc = (-slots[op[0] as usize]).mul_add(slots[op[1] as usize], acc);
            }

            slots[s] = acc;
        }
    }

    for op in tape.fwd_ops() {
        let lv = slots[op.slot as usize];
        rhs[op.dst_row as usize] =
            (-lv).mul_add(rhs[op.src_row as usize], rhs[op.dst_row as usize]);
    }

    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for step in 0..n {
        let k = n - 1 - step;
        let mut sum = rhs[k];

        for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
            sum = (-slots[op.slot as usize]).mul_add(rhs[op.src_row as usize], sum);
        }

        let inv_d = slots[diag[k] as usize];

        if !inv_d.is_finite() || inv_d == 0.0 {
            return false;
        }

        rhs[k] = sum * inv_d;
    }

    true
}

#[test]
fn left_looking_doolittle_inv_piv_solve_polish_and_diag_restore_parity() {
    let csr = build_poisson(5, 5);
    let tape = BatchRefactorTape::compile_from_sparse(csr.as_view()).expect("compile tape");
    let n = tape.nrows();
    let num_slots = tape.num_slots();
    let (dot_ptr, dot_ops) = build_doolittle_dots(num_slots, tape.fma_ops()).expect("dots");
    let mut seed = 0x1020_3040_5060_7080_u64;

    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let mut orig_slots = vec![0.0_f64; num_slots];
    let mut orig_rhs = vec![0.0_f64; n];

    for r in 0..n {
        for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
            let c = col_idx[s] as usize;
            orig_slots[s] = if r == c { 5.5 } else { -0.4 } + 0.05 * lcg(&mut seed);
        }

        orig_rhs[r] = lcg(&mut seed);
    }

    // Reference via CPU BatchRefactorTape.
    let mut ref_slots = orig_slots.clone();
    let mut ref_rhs = orig_rhs.clone();
    assert!(
        tape.factor_and_solve_pivoted_single(&mut ref_slots, &mut ref_rhs, 1e-18)
            .expect("ref solve")
    );

    // Left-looking Doolittle with `inv_piv` stored in `diag_slots` + division-free back-sub.
    let mut lds_slots = orig_slots.clone();
    let mut lds_rhs = orig_rhs.clone();
    assert!(cpu_left_looking_inv_piv_real(
        &tape,
        &dot_ptr,
        &dot_ops,
        &mut lds_slots,
        &mut lds_rhs,
        1e-18
    ));

    let max_diff = lds_rhs
        .iter()
        .zip(&ref_rhs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-13,
        "left-looking inv_piv solve mismatch: max_diff={max_diff:.3e}"
    );

    // Perturb `lds_rhs` and `lds_slots` to simulate FP32 GPU output (keeping `inv_piv` on
    // diagonals) and verify division-free `polish_taped_real_lane_strided` reaches FP64!
    let fp32_slots: Vec<f64> = lds_slots.iter().map(|&v| f64::from(v as f32)).collect();
    let mut fp32_rhs: Vec<f64> = lds_rhs.iter().map(|&v| f64::from(v as f32)).collect();
    let mut x_s = vec![0.0_f64; n];
    let mut dx_s = vec![0.0_f64; n];
    let mut xc_s = vec![0.0_f64; n];

    let berr = polish_taped_real_lane_strided(
        &tape,
        StridedLaneRef {
            slots: &orig_slots,
            rhs: &orig_rhs,
            stride: 1,
            base: 0,
        },
        LuLaneMut {
            lu_slots: &fp32_slots,
            x_slots: &mut fp32_rhs,
            stride: 1,
            lane: 0,
        },
        4,
        RealLaneScratch {
            x: &mut x_s,
            dx: &mut dx_s,
            x_cand: &mut xc_s,
        },
    );
    assert!(berr < 1e-14, "real inv_piv polish berr={berr:.3e}");

    // Verify `build_fwd_grouped` matches ungrouped forward substitution exactly.
    let (fwd_ptr, fwd_ops_grp) = build_fwd_grouped(n, tape.fwd_ops()).expect("fwd_grouped");
    let mut y_ref: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
    let mut y_grp = y_ref.clone();
    for op in tape.fwd_ops() {
        let lv = lds_slots[op.slot as usize];
        y_ref[op.dst_row as usize] =
            (-lv).mul_add(y_ref[op.src_row as usize], y_ref[op.dst_row as usize]);
    }
    for r in 1..n {
        let mut sum = y_grp[r];
        for op in &fwd_ops_grp[fwd_ptr[r] as usize..fwd_ptr[r + 1] as usize] {
            sum = (-lds_slots[op[1] as usize]).mul_add(y_grp[op[0] as usize], sum);
        }
        y_grp[r] = sum;
    }
    let fwd_diff = y_ref
        .iter()
        .zip(&y_grp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(fwd_diff < 1e-13, "fwd_grouped diff={fwd_diff:.3e}");

    // Restore `U[k, k]` in `lds_slots` and verify `BatchRefactorTape::solve_pivoted_single`
    // works directly on a second RHS!
    restore_real_diag_pivots_lane(&tape, &mut lds_slots, 0, 1);
    let mut rhs2: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
    let mut rhs2_ref = rhs2.clone();
    assert!(
        tape.solve_pivoted_single(&lds_slots, &mut rhs2, 1e-18)
            .expect("restored solve")
    );
    assert!(
        tape.solve_pivoted_single(&ref_slots, &mut rhs2_ref, 1e-18)
            .expect("ref solve 2")
    );
    let diff2 = rhs2
        .iter()
        .zip(&rhs2_ref)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(diff2 < 1e-13, "restored diag solve diff={diff2:.3e}");

    // Complex `inv_piv` polish + diag restore parity.
    let orig_c_slots: Vec<Complex64> = orig_slots
        .iter()
        .map(|&v| Complex64::new(v, 0.1 * lcg(&mut seed)))
        .collect();
    let orig_c_rhs: Vec<Complex64> = orig_rhs
        .iter()
        .map(|&v| Complex64::new(v, lcg(&mut seed)))
        .collect();
    let mut c_slots = orig_c_slots.clone();
    let mut c_rhs = orig_c_rhs.clone();
    let mut ok_c = [false];
    assert_eq!(
        cpu_taped_complex(&tape, &mut c_slots, &mut c_rhs, 1, 1, 1e-18, &mut ok_c),
        1
    );

    // Invert diagonal slots & quantize to Complex32 to mirror GPU D2H state.
    let mut c32_slots: Vec<Complex64> = c_slots
        .iter()
        .map(|z| Complex64::new(f64::from(z.re as f32), f64::from(z.im as f32)))
        .collect();

    for &d in tape.diag_slots() {
        let z = c32_slots[d as usize];
        c32_slots[d as usize] = Complex64::ONE / z;
    }

    let mut c32_rhs: Vec<Complex64> = c_rhs
        .iter()
        .map(|z| Complex64::new(f64::from(z.re as f32), f64::from(z.im as f32)))
        .collect();
    let mut cx_s = vec![Complex64::ZERO; n];
    let mut cdx_s = vec![Complex64::ZERO; n];
    let mut cxc_s = vec![Complex64::ZERO; n];
    let mut cabs_s = vec![0.0_f64; n];

    let c_berr = polish_taped_complex_lane_strided(
        &tape,
        StridedLaneRef {
            slots: &orig_c_slots,
            rhs: &orig_c_rhs,
            stride: 1,
            base: 0,
        },
        LuLaneMut {
            lu_slots: &c32_slots,
            x_slots: &mut c32_rhs,
            stride: 1,
            lane: 0,
        },
        4,
        ComplexLaneScratch {
            x: &mut cx_s,
            dx: &mut cdx_s,
            x_cand: &mut cxc_s,
            x_abs: &mut cabs_s,
        },
    );
    assert!(c_berr < 1e-14, "complex inv_piv polish berr={c_berr:.3e}");

    restore_complex_diag_pivots_lane(&tape, &mut c32_slots, 0, 1);

    for &d in tape.diag_slots() {
        let restored = c32_slots[d as usize];
        let orig_u = c_slots[d as usize];
        let rel = cabs_fast(restored - orig_u) / cabs_fast(orig_u).max(1.0);
        assert!(rel < 1e-6, "restored complex diag rel err={rel:.3e}");
    }
}

#[test]
fn cooperative_lds_budget_selection_respects_64kib_limit() {
    // Real FP32 (`elem = 4`, 128 B/slot): num_slots + n <= 512 fits in 64 KiB.
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 400, 112, 0),
        Some(65_536)
    );
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 401, 112, 0),
        None
    );
    // Mode 1 (factor-only) does not stage `rhs`, so 512 slots fits exactly!
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 512, 64, 1),
        Some(65_536)
    );
    // Mode 2 (single-RHS solve-only) uses full-VRAM streaming kernel.
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, false, 100, 20, 2),
        None
    );

    // Real DoubleSingle & Complex32 (`elem = 8`, 256 B/slot): num_slots + n <= 256 fits.
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, false, 200, 56, 0),
        Some(65_536)
    );
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, false, 201, 56, 0),
        None
    );
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp32, true, 200, 56, 0),
        Some(65_536)
    );

    // Complex DoubleSingle (`elem = 16`, 512 B/slot): num_slots + n <= 128 fits.
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, true, 100, 28, 0),
        Some(65_536)
    );
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::DoubleSingle, true, 101, 28, 0),
        None
    );

    // Native FP64 always selects full-VRAM kernel.
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp64, false, 64, 16, 0),
        None
    );
    assert_eq!(
        taped_lds_bytes_if_eligible(HipGpuPrecision::Fp64, true, 64, 16, 0),
        None
    );
}
