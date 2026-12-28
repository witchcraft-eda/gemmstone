//! CPU `f64`/`Complex<f64>` iterative refinement polish, residual evaluation, and per-lane
//! fallback solvers for [`super::BatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{Complex, ProductAccumulator};

use crate::batched_harness::{FALLBACK_BERR_TOL, IR_MAX_ITERS, IR_TARGET_BERR, IR_TARGET_REL};

use super::{
    BatchedTapedLu, TapedBatchShape, TapedComplexHostBatch, TapedComplexPivotedBatch,
    TapedPivotedPolish, TapedPolishRange, TapedRealHostBatch,
};

#[derive(Clone, Copy)]
struct TapedRealLane<'a> {
    slots: &'a [f64],
    stride: usize,
    lane: usize,
}

#[derive(Clone, Copy)]
struct TapedComplexLane<'a> {
    slots_re: &'a [f64],
    slots_im: &'a [f64],
    stride: usize,
    lane: usize,
}

struct TapedRealScratch {
    lu_lane: Vec<f64>,
    z_lane: Vec<f64>,
    b_piv: Vec<f64>,
    r_vec: Vec<f64>,
    dx_vec: Vec<f64>,
    z_cand: Vec<f64>,
    r_cand: Vec<f64>,
}

impl TapedRealScratch {
    fn new(n: usize, num_slots: usize, nrhs: usize) -> Self {
        Self {
            lu_lane: vec![0.0_f64; num_slots],
            z_lane: vec![0.0_f64; n * nrhs],
            b_piv: vec![0.0_f64; n],
            r_vec: vec![0.0_f64; n],
            dx_vec: vec![0.0_f64; n],
            z_cand: vec![0.0_f64; n],
            r_cand: vec![0.0_f64; n],
        }
    }
}

struct TapedComplexScratch {
    lu_re: Vec<f64>,
    lu_im: Vec<f64>,
    z_lane: Vec<Complex<f64>>,
    b_piv: Vec<Complex<f64>>,
    r_vec: Vec<Complex<f64>>,
    dx_re: Vec<f64>,
    dx_im: Vec<f64>,
    z_cand: Vec<Complex<f64>>,
    r_cand: Vec<Complex<f64>>,
}

impl TapedComplexScratch {
    fn new(n: usize, num_slots: usize, nrhs: usize) -> Self {
        Self {
            lu_re: vec![0.0_f64; num_slots],
            lu_im: vec![0.0_f64; num_slots],
            z_lane: vec![Complex::<f64>::ZERO; n * nrhs],
            b_piv: vec![Complex::<f64>::ZERO; n],
            r_vec: vec![Complex::<f64>::ZERO; n],
            dx_re: vec![0.0_f64; n],
            dx_im: vec![0.0_f64; n],
            z_cand: vec![Complex::<f64>::ZERO; n],
            r_cand: vec![Complex::<f64>::ZERO; n],
        }
    }
}

impl BatchedTapedLu {
    pub(super) fn polish_and_finalize_multi_rhs_real_range(
        &self,
        batch: TapedRealHostBatch<'_>,
        range: TapedPolishRange,
        status: &[u32],
        read_rhs: impl Fn(usize, usize, &mut [f64]),
        read_lu: impl Fn(usize, &mut [f64]),
    ) -> (usize, usize, usize, f64) {
        let TapedRealHostBatch {
            slots: slots_orig,
            rhs_batch,
            ok_lanes,
        } = batch;
        let TapedPolishRange {
            lane_offset,
            chunk_len,
            stride,
            nrhs,
            min_pivot,
        } = range;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        let mut scratch = TapedRealScratch::new(n, num_slots, nrhs);

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = lane_offset + local;
            let src = TapedRealLane {
                slots: slots_orig,
                stride,
                lane,
            };
            let ok_slot = &mut ok_lanes[lane];

            if st == 1 {
                if nrhs == 0 {
                    *ok_slot = true;
                    stable_lanes += 1;
                    continue;
                }

                let m_inf = self.taped_real_norm_inf(src);
                let mut lu_loaded = false;
                let mut lane_refined = false;
                let mut lane_ok = true;
                let mut lane_berr = 0.0_f64;

                for col in 0..nrhs {
                    let col_b = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        scratch.b_piv[piv_r] = col_b[orig_r as usize];
                    }

                    let z = &mut scratch.z_lane[col * n..(col + 1) * n];
                    read_rhs(local, col, z);

                    if !z.iter().all(|v| v.is_finite()) {
                        lane_ok = false;
                        break;
                    }

                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_real_residual(
                        src,
                        m_inf,
                        &scratch.b_piv,
                        z,
                        &mut scratch.r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                        break;
                    }

                    if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                        if !lu_loaded {
                            read_lu(local, &mut scratch.lu_lane);
                            lu_loaded = true;
                        }

                        for iter in 0..IR_MAX_ITERS {
                            scratch.dx_vec.copy_from_slice(&scratch.r_vec);
                            if !self
                                .tape
                                .solve_pivoted_single(
                                    &scratch.lu_lane,
                                    &mut scratch.dx_vec,
                                    min_pivot,
                                )
                                .unwrap_or(false)
                            {
                                break;
                            }

                            let mut finite = true;
                            for i in 0..n {
                                let v = z[i] + scratch.dx_vec[i];
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                scratch.z_cand[i] = v;
                            }
                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new, rel_res_new) = self
                                .compute_taped_real_residual(
                                    src,
                                    m_inf,
                                    &scratch.b_piv,
                                    &scratch.z_cand,
                                    &mut scratch.r_cand,
                                );
                            if r_inf_new < r_inf && berr_new.is_finite() {
                                let prev_r_inf = r_inf;
                                z.copy_from_slice(&scratch.z_cand);
                                scratch.r_vec.copy_from_slice(&scratch.r_cand);
                                r_inf = r_inf_new;
                                berr = berr_new;
                                rel_res = rel_res_new;
                                lane_refined = true;

                                if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                                    break;
                                }
                                if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }

                    if berr > FALLBACK_BERR_TOL {
                        lane_ok = false;
                        break;
                    }

                    if berr > lane_berr {
                        lane_berr = berr;
                    }
                }

                if lane_ok {
                    *ok_slot = true;
                    stable_lanes += 1;
                    if lane_refined {
                        refined_lanes += 1;
                    }
                    if lane_berr > max_berr {
                        max_berr = lane_berr;
                    }
                    let dst_lane = &mut rhs_batch[lane * nr..(lane + 1) * nr];
                    for col in 0..nrhs {
                        let z = &scratch.z_lane[col * n..(col + 1) * n];
                        let dst_col = &mut dst_lane[col * n..(col + 1) * n];
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            dst_col[orig_c as usize] = z[piv_c];
                        }
                    }
                    continue;
                }
            }

            let (cpu_ok, cpu_refined, cpu_berr) = self.cpu_solve_lane_multi_rhs_real(
                src,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut scratch,
            );

            *ok_slot = cpu_ok;
            if cpu_ok {
                stable_lanes += 1;
                fallback_lanes += 1;
                if cpu_refined {
                    refined_lanes += 1;
                }
                if cpu_berr > max_berr {
                    max_berr = cpu_berr;
                }
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes, max_berr)
    }

    fn cpu_solve_lane_multi_rhs_real(
        &self,
        src: TapedRealLane<'_>,
        nrhs: usize,
        lane_rhs: &mut [f64],
        min_pivot: f64,
        scratch: &mut TapedRealScratch,
    ) -> (bool, bool, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        for (s, dst) in scratch.lu_lane.iter_mut().enumerate().take(num_slots) {
            *dst = src.slots[s * src.stride + src.lane];
        }

        if !self
            .tape
            .factor_single(&mut scratch.lu_lane, min_pivot)
            .unwrap_or(false)
        {
            return (false, false, 0.0);
        }

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let m_inf = self.taped_real_norm_inf(src);
        let mut refined = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let col_b = &lane_rhs[col * n..(col + 1) * n];
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                scratch.b_piv[piv_r] = col_b[orig_r as usize];
            }

            let z = &mut scratch.z_lane[col * n..(col + 1) * n];
            z.copy_from_slice(&scratch.b_piv);

            if !self
                .tape
                .solve_pivoted_single(&scratch.lu_lane, z, min_pivot)
                .unwrap_or(false)
            {
                return (false, false, 0.0);
            }

            let (mut r_inf, mut berr, mut rel_res) =
                self.compute_taped_real_residual(src, m_inf, &scratch.b_piv, z, &mut scratch.r_vec);
            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, 0.0);
            }

            if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                for iter in 0..IR_MAX_ITERS {
                    scratch.dx_vec.copy_from_slice(&scratch.r_vec);
                    if !self
                        .tape
                        .solve_pivoted_single(&scratch.lu_lane, &mut scratch.dx_vec, min_pivot)
                        .unwrap_or(false)
                    {
                        break;
                    }

                    let mut finite = true;
                    for i in 0..n {
                        let v = z[i] + scratch.dx_vec[i];
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        scratch.z_cand[i] = v;
                    }
                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new, rel_res_new) = self.compute_taped_real_residual(
                        src,
                        m_inf,
                        &scratch.b_piv,
                        &scratch.z_cand,
                        &mut scratch.r_cand,
                    );
                    if r_inf_new < r_inf && berr_new.is_finite() {
                        let prev_r_inf = r_inf;
                        z.copy_from_slice(&scratch.z_cand);
                        scratch.r_vec.copy_from_slice(&scratch.r_cand);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        rel_res = rel_res_new;
                        refined = true;

                        if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                            break;
                        }
                        if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        for col in 0..nrhs {
            let z = &scratch.z_lane[col * n..(col + 1) * n];
            let dst_col = &mut lane_rhs[col * n..(col + 1) * n];
            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                dst_col[orig_c as usize] = z[piv_c];
            }
        }

        (true, refined, lane_max_berr)
    }

    pub(super) fn cpu_solve_batch_multi_rhs_real(
        &self,
        batch: TapedRealHostBatch<'_>,
        shape: TapedBatchShape,
        min_pivot: f64,
    ) -> (usize, usize, f64) {
        let TapedRealHostBatch {
            slots: slots_orig,
            rhs_batch,
            ok_lanes,
        } = batch;
        let TapedBatchShape {
            batch_size,
            stride,
            nrhs,
        } = shape;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;

        let mut scratch = TapedRealScratch::new(n, num_slots, nrhs);

        let mut stable = 0usize;
        let mut refined = 0usize;
        let mut max_berr = 0.0_f64;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let src = TapedRealLane {
                slots: slots_orig,
                stride,
                lane,
            };
            let (ok, lane_refined, lane_berr) = self.cpu_solve_lane_multi_rhs_real(
                src,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut scratch,
            );

            *ok_slot = ok;
            if ok {
                stable += 1;
                if lane_refined {
                    refined += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            }
        }

        (stable, refined, max_berr)
    }

    pub(super) fn polish_and_finalize_multi_rhs_complex_range(
        &self,
        batch: TapedComplexHostBatch<'_>,
        range: TapedPolishRange,
        status: &[u32],
        read_rhs: impl Fn(usize, usize, &mut [Complex<f64>]),
        read_lu: impl Fn(usize, &mut [f64], &mut [f64]),
    ) -> (usize, usize, usize, f64) {
        let TapedComplexHostBatch {
            slots_re: slots_re_orig,
            slots_im: slots_im_orig,
            rhs_batch,
            ok_lanes,
        } = batch;
        let TapedPolishRange {
            lane_offset,
            chunk_len,
            stride,
            nrhs,
            min_pivot,
        } = range;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        let mut scratch = TapedComplexScratch::new(n, num_slots, nrhs);

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = lane_offset + local;
            let src = TapedComplexLane {
                slots_re: slots_re_orig,
                slots_im: slots_im_orig,
                stride,
                lane,
            };
            let ok_slot = &mut ok_lanes[lane];

            if st == 1 {
                if nrhs == 0 {
                    *ok_slot = true;
                    stable_lanes += 1;
                    continue;
                }

                let m_inf = self.taped_complex_norm_inf(src);
                let mut lu_loaded = false;
                let mut lane_refined = false;
                let mut lane_ok = true;
                let mut lane_berr = 0.0_f64;

                for col in 0..nrhs {
                    let col_b = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        scratch.b_piv[piv_r] = col_b[orig_r as usize];
                    }

                    let z = &mut scratch.z_lane[col * n..(col + 1) * n];
                    read_rhs(local, col, z);

                    if !z.iter().all(Complex::is_finite) {
                        lane_ok = false;
                        break;
                    }

                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                        src,
                        m_inf,
                        &scratch.b_piv,
                        z,
                        &mut scratch.r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                        break;
                    }

                    if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                        if !lu_loaded {
                            read_lu(local, &mut scratch.lu_re, &mut scratch.lu_im);
                            lu_loaded = true;
                        }

                        for iter in 0..IR_MAX_ITERS {
                            for i in 0..n {
                                scratch.dx_re[i] = scratch.r_vec[i].re;
                                scratch.dx_im[i] = scratch.r_vec[i].im;
                            }
                            let mut solve_ok = [false; 1];
                            let ok_cnt = self
                                .tape
                                .solve_pivoted_soa_complex(
                                    &scratch.lu_re,
                                    &scratch.lu_im,
                                    &mut scratch.dx_re,
                                    &mut scratch.dx_im,
                                    1,
                                    1,
                                    min_pivot,
                                    &mut solve_ok,
                                )
                                .unwrap_or(0);
                            if ok_cnt != 1 || !solve_ok[0] {
                                break;
                            }

                            let mut finite = true;
                            for i in 0..n {
                                let v = Complex::new(
                                    z[i].re + scratch.dx_re[i],
                                    z[i].im + scratch.dx_im[i],
                                );
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                scratch.z_cand[i] = v;
                            }
                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new, rel_res_new) = self
                                .compute_taped_complex_residual(
                                    src,
                                    m_inf,
                                    &scratch.b_piv,
                                    &scratch.z_cand,
                                    &mut scratch.r_cand,
                                );
                            if r_inf_new < r_inf && berr_new.is_finite() {
                                let prev_r_inf = r_inf;
                                z.copy_from_slice(&scratch.z_cand);
                                scratch.r_vec.copy_from_slice(&scratch.r_cand);
                                r_inf = r_inf_new;
                                berr = berr_new;
                                rel_res = rel_res_new;
                                lane_refined = true;

                                if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                                    break;
                                }
                                if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }

                    if berr > FALLBACK_BERR_TOL {
                        lane_ok = false;
                        break;
                    }

                    if berr > lane_berr {
                        lane_berr = berr;
                    }
                }

                if lane_ok {
                    *ok_slot = true;
                    stable_lanes += 1;
                    if lane_refined {
                        refined_lanes += 1;
                    }
                    if lane_berr > max_berr {
                        max_berr = lane_berr;
                    }
                    let dst_lane = &mut rhs_batch[lane * nr..(lane + 1) * nr];
                    for col in 0..nrhs {
                        let z = &scratch.z_lane[col * n..(col + 1) * n];
                        let dst_col = &mut dst_lane[col * n..(col + 1) * n];
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            dst_col[orig_c as usize] = z[piv_c];
                        }
                    }
                    continue;
                }
            }

            let (cpu_ok, cpu_refined, cpu_berr) = self.cpu_solve_lane_multi_rhs_complex(
                src,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut scratch,
            );

            *ok_slot = cpu_ok;
            if cpu_ok {
                stable_lanes += 1;
                fallback_lanes += 1;
                if cpu_refined {
                    refined_lanes += 1;
                }
                if cpu_berr > max_berr {
                    max_berr = cpu_berr;
                }
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes, max_berr)
    }

    fn cpu_solve_lane_multi_rhs_complex(
        &self,
        src: TapedComplexLane<'_>,
        nrhs: usize,
        lane_rhs: &mut [Complex<f64>],
        min_pivot: f64,
        scratch: &mut TapedComplexScratch,
    ) -> (bool, bool, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        for s in 0..num_slots {
            let idx = s * src.stride + src.lane;
            scratch.lu_re[s] = src.slots_re[idx];
            scratch.lu_im[s] = src.slots_im[idx];
        }

        let mut fac_ok = [false; 1];
        let fac_cnt = self
            .tape
            .factor_soa_complex(
                &mut scratch.lu_re,
                &mut scratch.lu_im,
                1,
                1,
                min_pivot,
                &mut fac_ok,
            )
            .unwrap_or(0);
        if fac_cnt != 1 || !fac_ok[0] {
            return (false, false, 0.0);
        }

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let m_inf = self.taped_complex_norm_inf(src);
        let mut refined = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let col_b = &lane_rhs[col * n..(col + 1) * n];
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                let v = col_b[orig_r as usize];
                scratch.b_piv[piv_r] = v;
                scratch.dx_re[piv_r] = v.re;
                scratch.dx_im[piv_r] = v.im;
            }

            let mut solve_ok = [false; 1];
            let solve_cnt = self
                .tape
                .solve_pivoted_soa_complex(
                    &scratch.lu_re,
                    &scratch.lu_im,
                    &mut scratch.dx_re,
                    &mut scratch.dx_im,
                    1,
                    1,
                    min_pivot,
                    &mut solve_ok,
                )
                .unwrap_or(0);
            if solve_cnt != 1 || !solve_ok[0] {
                return (false, false, 0.0);
            }

            let z = &mut scratch.z_lane[col * n..(col + 1) * n];
            for i in 0..n {
                z[i] = Complex::new(scratch.dx_re[i], scratch.dx_im[i]);
            }

            let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                src,
                m_inf,
                &scratch.b_piv,
                z,
                &mut scratch.r_vec,
            );
            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, 0.0);
            }

            if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                for iter in 0..IR_MAX_ITERS {
                    for i in 0..n {
                        scratch.dx_re[i] = scratch.r_vec[i].re;
                        scratch.dx_im[i] = scratch.r_vec[i].im;
                    }
                    let mut ir_ok = [false; 1];
                    let ir_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            &scratch.lu_re,
                            &scratch.lu_im,
                            &mut scratch.dx_re,
                            &mut scratch.dx_im,
                            1,
                            1,
                            min_pivot,
                            &mut ir_ok,
                        )
                        .unwrap_or(0);
                    if ir_cnt != 1 || !ir_ok[0] {
                        break;
                    }

                    let mut finite = true;
                    for i in 0..n {
                        let v =
                            Complex::new(z[i].re + scratch.dx_re[i], z[i].im + scratch.dx_im[i]);
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        scratch.z_cand[i] = v;
                    }
                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new, rel_res_new) = self.compute_taped_complex_residual(
                        src,
                        m_inf,
                        &scratch.b_piv,
                        &scratch.z_cand,
                        &mut scratch.r_cand,
                    );
                    if r_inf_new < r_inf && berr_new.is_finite() {
                        let prev_r_inf = r_inf;
                        z.copy_from_slice(&scratch.z_cand);
                        scratch.r_vec.copy_from_slice(&scratch.r_cand);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        rel_res = rel_res_new;
                        refined = true;

                        if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                            break;
                        }
                        if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            if berr > lane_max_berr {
                lane_max_berr = berr;
            }
        }

        for col in 0..nrhs {
            let z = &scratch.z_lane[col * n..(col + 1) * n];
            let dst_col = &mut lane_rhs[col * n..(col + 1) * n];
            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                dst_col[orig_c as usize] = z[piv_c];
            }
        }

        (true, refined, lane_max_berr)
    }

    pub(super) fn cpu_solve_batch_multi_rhs_complex(
        &self,
        batch: TapedComplexHostBatch<'_>,
        shape: TapedBatchShape,
        min_pivot: f64,
    ) -> (usize, usize, f64) {
        let TapedComplexHostBatch {
            slots_re: slots_re_orig,
            slots_im: slots_im_orig,
            rhs_batch,
            ok_lanes,
        } = batch;
        let TapedBatchShape {
            batch_size,
            stride,
            nrhs,
        } = shape;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;

        let mut scratch = TapedComplexScratch::new(n, num_slots, nrhs);

        let mut stable = 0usize;
        let mut refined = 0usize;
        let mut max_berr = 0.0_f64;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let src = TapedComplexLane {
                slots_re: slots_re_orig,
                slots_im: slots_im_orig,
                stride,
                lane,
            };
            let (ok, lane_refined, lane_berr) = self.cpu_solve_lane_multi_rhs_complex(
                src,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut scratch,
            );

            *ok_slot = ok;
            if ok {
                stable += 1;
                if lane_refined {
                    refined += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
            }
        }

        (stable, refined, max_berr)
    }

    pub(super) fn polish_and_finalize_pivoted_complex(
        &self,
        batch: TapedComplexPivotedBatch<'_>,
        cfg: TapedPivotedPolish,
        status: &[u32],
        read_rhs: impl Fn(usize, &mut [Complex<f64>]),
        read_lu: impl Fn(usize, &mut [f64], &mut [f64]),
    ) -> (usize, usize, usize) {
        let TapedComplexPivotedBatch {
            slots_re,
            slots_im,
            rhs_re,
            rhs_im,
            ok_lanes,
        } = batch;
        let TapedPivotedPolish {
            batch_size,
            stride,
            min_pivot,
        } = cfg;
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        let mut scratch = TapedComplexScratch::new(n, num_slots, 1);

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            for (r, b_entry) in scratch.b_piv.iter_mut().enumerate().take(n) {
                let idx = r * stride + lane;
                *b_entry = Complex::new(rhs_re[idx], rhs_im[idx]);
            }

            if status[lane] == 1 {
                read_rhs(lane, &mut scratch.z_lane);
                read_lu(lane, &mut scratch.lu_re, &mut scratch.lu_im);

                let src = TapedComplexLane {
                    slots_re,
                    slots_im,
                    stride,
                    lane,
                };
                let m_inf = self.taped_complex_norm_inf(src);
                let mut lane_refined = false;
                let mut lane_ok = scratch.z_lane.iter().all(Complex::is_finite);

                if lane_ok {
                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                        src,
                        m_inf,
                        &scratch.b_piv,
                        &scratch.z_lane,
                        &mut scratch.r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                    } else {
                        if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                            for iter in 0..IR_MAX_ITERS {
                                for i in 0..n {
                                    scratch.dx_re[i] = scratch.r_vec[i].re;
                                    scratch.dx_im[i] = scratch.r_vec[i].im;
                                }
                                let mut solve_ok = [false; 1];
                                let cnt = self
                                    .tape
                                    .solve_pivoted_soa_complex(
                                        &scratch.lu_re,
                                        &scratch.lu_im,
                                        &mut scratch.dx_re,
                                        &mut scratch.dx_im,
                                        1,
                                        1,
                                        min_pivot,
                                        &mut solve_ok,
                                    )
                                    .unwrap_or(0);
                                if cnt != 1 || !solve_ok[0] {
                                    break;
                                }

                                let mut finite = true;
                                for i in 0..n {
                                    let v = Complex::new(
                                        scratch.z_lane[i].re + scratch.dx_re[i],
                                        scratch.z_lane[i].im + scratch.dx_im[i],
                                    );
                                    if !v.is_finite() {
                                        finite = false;
                                        break;
                                    }
                                    scratch.z_cand[i] = v;
                                }
                                if !finite {
                                    break;
                                }

                                let (r_inf_new, berr_new, rel_res_new) = self
                                    .compute_taped_complex_residual(
                                        src,
                                        m_inf,
                                        &scratch.b_piv,
                                        &scratch.z_cand,
                                        &mut scratch.r_cand,
                                    );
                                if r_inf_new < r_inf && berr_new.is_finite() {
                                    let prev_r_inf = r_inf;
                                    scratch.z_lane.copy_from_slice(&scratch.z_cand);
                                    scratch.r_vec.copy_from_slice(&scratch.r_cand);
                                    r_inf = r_inf_new;
                                    berr = berr_new;
                                    rel_res = rel_res_new;
                                    lane_refined = true;

                                    if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                                        break;
                                    }
                                    if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                        }

                        if berr > FALLBACK_BERR_TOL {
                            lane_ok = false;
                        }
                    }
                }

                if lane_ok {
                    for s in 0..num_slots {
                        let idx = s * stride + lane;
                        slots_re[idx] = scratch.lu_re[s];
                        slots_im[idx] = scratch.lu_im[s];
                    }
                    for (r, &zr) in scratch.z_lane.iter().enumerate().take(n) {
                        let idx = r * stride + lane;
                        rhs_re[idx] = zr.re;
                        rhs_im[idx] = zr.im;
                    }
                    *ok_slot = true;
                    stable_lanes += 1;
                    if lane_refined {
                        refined_lanes += 1;
                    }
                    continue;
                }
            }

            // CPU Complex<f64> fallback for failed or ill-conditioned lane.
            for s in 0..num_slots {
                let idx = s * stride + lane;
                scratch.lu_re[s] = slots_re[idx];
                scratch.lu_im[s] = slots_im[idx];
            }
            for r in 0..n {
                scratch.dx_re[r] = scratch.b_piv[r].re;
                scratch.dx_im[r] = scratch.b_piv[r].im;
            }
            let mut cpu_ok = [false; 1];
            let cnt = self
                .tape
                .factor_and_solve_pivoted_soa_complex(
                    &mut scratch.lu_re,
                    &mut scratch.lu_im,
                    &mut scratch.dx_re,
                    &mut scratch.dx_im,
                    1,
                    1,
                    min_pivot,
                    &mut cpu_ok,
                )
                .unwrap_or(0);

            let ok = cnt == 1 && cpu_ok[0];
            *ok_slot = ok;
            if ok {
                for s in 0..num_slots {
                    let idx = s * stride + lane;
                    slots_re[idx] = scratch.lu_re[s];
                    slots_im[idx] = scratch.lu_im[s];
                }
                for r in 0..n {
                    let idx = r * stride + lane;
                    rhs_re[idx] = scratch.dx_re[r];
                    rhs_im[idx] = scratch.dx_im[r];
                }
                stable_lanes += 1;
                fallback_lanes += 1;
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes)
    }

    fn taped_real_norm_inf(&self, src: TapedRealLane<'_>) -> f64 {
        let n = self.tape.nrows();
        let mut norm = 0.0_f64;

        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for &slot in &self.piv_slot_idx[self.piv_row_ptr[r]..self.piv_row_ptr[r + 1]] {
                let s = slot as usize;
                row_sum += src.slots[s * src.stride + src.lane].abs();
            }
            if row_sum > norm {
                norm = row_sum;
            }
        }

        norm
    }

    fn compute_taped_real_residual(
        &self,
        src: TapedRealLane<'_>,
        m_inf: f64,
        b_piv: &[f64],
        z: &[f64],
        r_out: &mut [f64],
    ) -> (f64, f64, f64) {
        let n = self.tape.nrows();
        let mut r_inf = 0.0_f64;
        let mut b_inf = 0.0_f64;
        let mut z_inf = 0.0_f64;

        for &zv in z {
            let m = zv.abs();
            if m > z_inf {
                z_inf = m;
            }
        }

        for r in 0..n {
            let bi = b_piv[r];
            let bm = bi.abs();
            if bm > b_inf {
                b_inf = bm;
            }

            let mut acc = ProductAccumulator::<f64>::new();
            acc.add_term(bi);

            for pos in self.piv_row_ptr[r]..self.piv_row_ptr[r + 1] {
                let c = self.piv_col_idx[pos] as usize;
                let s = self.piv_slot_idx[pos] as usize;
                acc.sub_product(src.slots[s * src.stride + src.lane], z[c]);
            }

            let ri = acc.rounded();
            r_out[r] = ri;

            let rm = ri.abs();
            if !rm.is_finite() {
                return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            }
            if rm > r_inf {
                r_inf = rm;
            }
        }

        if r_inf == 0.0 {
            return (0.0, 0.0, 0.0);
        }

        let denom = m_inf.mul_add(z_inf, b_inf);
        let berr = if denom > 0.0 && denom.is_finite() {
            r_inf / denom
        } else {
            f64::INFINITY
        };
        let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

        (r_inf, berr, rel_res)
    }

    fn taped_complex_norm_inf(&self, src: TapedComplexLane<'_>) -> f64 {
        let n = self.tape.nrows();
        let mut norm = 0.0_f64;

        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for &slot in &self.piv_slot_idx[self.piv_row_ptr[r]..self.piv_row_ptr[r + 1]] {
                let s = slot as usize;
                let idx = s * src.stride + src.lane;
                row_sum += src.slots_re[idx].hypot(src.slots_im[idx]);
            }
            if row_sum > norm {
                norm = row_sum;
            }
        }

        norm
    }

    fn compute_taped_complex_residual(
        &self,
        src: TapedComplexLane<'_>,
        m_inf: f64,
        b_piv: &[Complex<f64>],
        z: &[Complex<f64>],
        r_out: &mut [Complex<f64>],
    ) -> (f64, f64, f64) {
        let n = self.tape.nrows();
        let mut r_inf = 0.0_f64;
        let mut b_inf = 0.0_f64;
        let mut z_inf = 0.0_f64;

        for &zv in z {
            let m = zv.norm();
            if m > z_inf {
                z_inf = m;
            }
        }

        for r in 0..n {
            let bi = b_piv[r];
            let bm = bi.norm();
            if bm > b_inf {
                b_inf = bm;
            }

            let mut acc = ProductAccumulator::<Complex<f64>>::new();
            acc.add_term(bi);

            for pos in self.piv_row_ptr[r]..self.piv_row_ptr[r + 1] {
                let c = self.piv_col_idx[pos] as usize;
                let s = self.piv_slot_idx[pos] as usize;
                let idx = s * src.stride + src.lane;
                acc.sub_product(Complex::new(src.slots_re[idx], src.slots_im[idx]), z[c]);
            }

            let ri = acc.rounded();
            r_out[r] = ri;

            let rm = ri.norm();
            if !rm.is_finite() {
                return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            }
            if rm > r_inf {
                r_inf = rm;
            }
        }

        if r_inf == 0.0 {
            return (0.0, 0.0, 0.0);
        }

        let denom = m_inf.mul_add(z_inf, b_inf);
        let berr = if denom > 0.0 && denom.is_finite() {
            r_inf / denom
        } else {
            f64::INFINITY
        };
        let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

        (r_inf, berr, rel_res)
    }
}
