//! CPU `f64`/`Complex<f64>` iterative refinement polish, residual evaluation, and per-lane
//! fallback solvers for [`super::BatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{Complex, ProductAccumulator};

use crate::batched_harness::{FALLBACK_BERR_TOL, IR_MAX_ITERS, IR_TARGET_BERR, IR_TARGET_REL};

use super::BatchedTapedLu;

impl BatchedTapedLu {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn polish_and_finalize_multi_rhs_real_range(
        &self,
        slots_orig: &[f64],
        rhs_batch: &mut [f64],
        lane_offset: usize,
        chunk_len: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        status: &[u32],
        read_rhs: impl Fn(usize, usize, &mut [f64]),
        read_lu: impl Fn(usize, &mut [f64]),
        ok_lanes: &mut [bool],
    ) -> (usize, usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        let mut lu_lane = vec![0.0_f64; num_slots];
        let mut z_lane = vec![0.0_f64; nr];
        let mut b_piv = vec![0.0_f64; n];
        let mut r_vec = vec![0.0_f64; n];
        let mut dx_vec = vec![0.0_f64; n];
        let mut z_cand = vec![0.0_f64; n];
        let mut r_cand = vec![0.0_f64; n];

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = lane_offset + local;
            let ok_slot = &mut ok_lanes[lane];

            if st == 1 {
                if nrhs == 0 {
                    *ok_slot = true;
                    stable_lanes += 1;
                    continue;
                }

                let m_inf = self.taped_real_norm_inf(slots_orig, stride, lane);
                let mut lu_loaded = false;
                let mut lane_refined = false;
                let mut lane_ok = true;
                let mut lane_berr = 0.0_f64;

                for col in 0..nrhs {
                    let col_b = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        b_piv[piv_r] = col_b[orig_r as usize];
                    }

                    let z = &mut z_lane[col * n..(col + 1) * n];
                    read_rhs(local, col, z);

                    if !z.iter().all(|v| v.is_finite()) {
                        lane_ok = false;
                        break;
                    }

                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_real_residual(
                        slots_orig, stride, lane, m_inf, &b_piv, z, &mut r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                        break;
                    }

                    if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                        if !lu_loaded {
                            read_lu(local, &mut lu_lane);
                            lu_loaded = true;
                        }

                        for iter in 0..IR_MAX_ITERS {
                            dx_vec.copy_from_slice(&r_vec);
                            if !self
                                .tape
                                .solve_pivoted_single(&lu_lane, &mut dx_vec, min_pivot)
                                .unwrap_or(false)
                            {
                                break;
                            }

                            let mut finite = true;
                            for i in 0..n {
                                let v = z[i] + dx_vec[i];
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                z_cand[i] = v;
                            }
                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new, rel_res_new) = self
                                .compute_taped_real_residual(
                                    slots_orig,
                                    stride,
                                    lane,
                                    m_inf,
                                    &b_piv,
                                    &z_cand,
                                    &mut r_cand,
                                );
                            if r_inf_new < r_inf && berr_new.is_finite() {
                                let prev_r_inf = r_inf;
                                z.copy_from_slice(&z_cand);
                                r_vec.copy_from_slice(&r_cand);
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
                        let z = &z_lane[col * n..(col + 1) * n];
                        let dst_col = &mut dst_lane[col * n..(col + 1) * n];
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            dst_col[orig_c as usize] = z[piv_c];
                        }
                    }
                    continue;
                }
            }

            let (cpu_ok, cpu_refined, cpu_berr) = self.cpu_solve_lane_multi_rhs_real(
                slots_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_lane,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_vec,
                &mut z_cand,
                &mut r_cand,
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

    #[allow(clippy::too_many_arguments)]
    fn cpu_solve_lane_multi_rhs_real(
        &self,
        slots_orig: &[f64],
        stride: usize,
        lane: usize,
        nrhs: usize,
        lane_rhs: &mut [f64],
        min_pivot: f64,
        lu_lane: &mut [f64],
        z_lane: &mut [f64],
        b_piv: &mut [f64],
        r_vec: &mut [f64],
        dx_vec: &mut [f64],
        z_cand: &mut [f64],
        r_cand: &mut [f64],
    ) -> (bool, bool, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        for (s, dst) in lu_lane.iter_mut().enumerate().take(num_slots) {
            *dst = slots_orig[s * stride + lane];
        }

        if !self.tape.factor_single(lu_lane, min_pivot).unwrap_or(false) {
            return (false, false, 0.0);
        }

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let m_inf = self.taped_real_norm_inf(slots_orig, stride, lane);
        let mut refined = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let col_b = &lane_rhs[col * n..(col + 1) * n];
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                b_piv[piv_r] = col_b[orig_r as usize];
            }

            let z = &mut z_lane[col * n..(col + 1) * n];
            z.copy_from_slice(b_piv);

            if !self
                .tape
                .solve_pivoted_single(lu_lane, z, min_pivot)
                .unwrap_or(false)
            {
                return (false, false, 0.0);
            }

            let (mut r_inf, mut berr, mut rel_res) =
                self.compute_taped_real_residual(slots_orig, stride, lane, m_inf, b_piv, z, r_vec);
            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, 0.0);
            }

            if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                for iter in 0..IR_MAX_ITERS {
                    dx_vec.copy_from_slice(r_vec);
                    if !self
                        .tape
                        .solve_pivoted_single(lu_lane, dx_vec, min_pivot)
                        .unwrap_or(false)
                    {
                        break;
                    }

                    let mut finite = true;
                    for i in 0..n {
                        let v = z[i] + dx_vec[i];
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        z_cand[i] = v;
                    }
                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new, rel_res_new) = self.compute_taped_real_residual(
                        slots_orig, stride, lane, m_inf, b_piv, z_cand, r_cand,
                    );
                    if r_inf_new < r_inf && berr_new.is_finite() {
                        let prev_r_inf = r_inf;
                        z.copy_from_slice(z_cand);
                        r_vec.copy_from_slice(r_cand);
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
            let z = &z_lane[col * n..(col + 1) * n];
            let dst_col = &mut lane_rhs[col * n..(col + 1) * n];
            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                dst_col[orig_c as usize] = z[piv_c];
            }
        }

        (true, refined, lane_max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cpu_solve_batch_multi_rhs_real(
        &self,
        slots_orig: &[f64],
        rhs_batch: &mut [f64],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> (usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;

        let mut lu_lane = vec![0.0_f64; num_slots];
        let mut z_lane = vec![0.0_f64; nr];
        let mut b_piv = vec![0.0_f64; n];
        let mut r_vec = vec![0.0_f64; n];
        let mut dx_vec = vec![0.0_f64; n];
        let mut z_cand = vec![0.0_f64; n];
        let mut r_cand = vec![0.0_f64; n];

        let mut stable = 0usize;
        let mut refined = 0usize;
        let mut max_berr = 0.0_f64;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let (ok, lane_refined, lane_berr) = self.cpu_solve_lane_multi_rhs_real(
                slots_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_lane,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_vec,
                &mut z_cand,
                &mut r_cand,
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn polish_and_finalize_multi_rhs_complex_range(
        &self,
        slots_re_orig: &[f64],
        slots_im_orig: &[f64],
        rhs_batch: &mut [Complex<f64>],
        lane_offset: usize,
        chunk_len: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        status: &[u32],
        read_rhs: impl Fn(usize, usize, &mut [Complex<f64>]),
        read_lu: impl Fn(usize, &mut [f64], &mut [f64]),
        ok_lanes: &mut [bool],
    ) -> (usize, usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        let mut lu_re = vec![0.0_f64; num_slots];
        let mut lu_im = vec![0.0_f64; num_slots];
        let mut z_lane = vec![Complex::<f64>::ZERO; nr];
        let mut b_piv = vec![Complex::<f64>::ZERO; n];
        let mut r_vec = vec![Complex::<f64>::ZERO; n];
        let mut dx_re = vec![0.0_f64; n];
        let mut dx_im = vec![0.0_f64; n];
        let mut z_cand = vec![Complex::<f64>::ZERO; n];
        let mut r_cand = vec![Complex::<f64>::ZERO; n];

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for (local, &st) in status.iter().enumerate().take(chunk_len) {
            let lane = lane_offset + local;
            let ok_slot = &mut ok_lanes[lane];

            if st == 1 {
                if nrhs == 0 {
                    *ok_slot = true;
                    stable_lanes += 1;
                    continue;
                }

                let m_inf = self.taped_complex_norm_inf(slots_re_orig, slots_im_orig, stride, lane);
                let mut lu_loaded = false;
                let mut lane_refined = false;
                let mut lane_ok = true;
                let mut lane_berr = 0.0_f64;

                for col in 0..nrhs {
                    let col_b = &rhs_batch[lane * nr + col * n..lane * nr + (col + 1) * n];
                    for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                        b_piv[piv_r] = col_b[orig_r as usize];
                    }

                    let z = &mut z_lane[col * n..(col + 1) * n];
                    read_rhs(local, col, z);

                    if !z.iter().all(Complex::is_finite) {
                        lane_ok = false;
                        break;
                    }

                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                        slots_re_orig,
                        slots_im_orig,
                        stride,
                        lane,
                        m_inf,
                        &b_piv,
                        z,
                        &mut r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                        break;
                    }

                    if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                        if !lu_loaded {
                            read_lu(local, &mut lu_re, &mut lu_im);
                            lu_loaded = true;
                        }

                        for iter in 0..IR_MAX_ITERS {
                            for i in 0..n {
                                dx_re[i] = r_vec[i].re;
                                dx_im[i] = r_vec[i].im;
                            }
                            let mut solve_ok = [false; 1];
                            let ok_cnt = self
                                .tape
                                .solve_pivoted_soa_complex(
                                    &lu_re,
                                    &lu_im,
                                    &mut dx_re,
                                    &mut dx_im,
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
                                let v = Complex::new(z[i].re + dx_re[i], z[i].im + dx_im[i]);
                                if !v.is_finite() {
                                    finite = false;
                                    break;
                                }
                                z_cand[i] = v;
                            }
                            if !finite {
                                break;
                            }

                            let (r_inf_new, berr_new, rel_res_new) = self
                                .compute_taped_complex_residual(
                                    slots_re_orig,
                                    slots_im_orig,
                                    stride,
                                    lane,
                                    m_inf,
                                    &b_piv,
                                    &z_cand,
                                    &mut r_cand,
                                );
                            if r_inf_new < r_inf && berr_new.is_finite() {
                                let prev_r_inf = r_inf;
                                z.copy_from_slice(&z_cand);
                                r_vec.copy_from_slice(&r_cand);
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
                        let z = &z_lane[col * n..(col + 1) * n];
                        let dst_col = &mut dst_lane[col * n..(col + 1) * n];
                        for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                            dst_col[orig_c as usize] = z[piv_c];
                        }
                    }
                    continue;
                }
            }

            let (cpu_ok, cpu_refined, cpu_berr) = self.cpu_solve_lane_multi_rhs_complex(
                slots_re_orig,
                slots_im_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_re,
                &mut lu_im,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_re,
                &mut dx_im,
                &mut z_cand,
                &mut r_cand,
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

    #[allow(clippy::too_many_arguments)]
    fn cpu_solve_lane_multi_rhs_complex(
        &self,
        slots_re_orig: &[f64],
        slots_im_orig: &[f64],
        stride: usize,
        lane: usize,
        nrhs: usize,
        lane_rhs: &mut [Complex<f64>],
        min_pivot: f64,
        lu_re: &mut [f64],
        lu_im: &mut [f64],
        z_lane: &mut [Complex<f64>],
        b_piv: &mut [Complex<f64>],
        r_vec: &mut [Complex<f64>],
        dx_re: &mut [f64],
        dx_im: &mut [f64],
        z_cand: &mut [Complex<f64>],
        r_cand: &mut [Complex<f64>],
    ) -> (bool, bool, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();

        for s in 0..num_slots {
            lu_re[s] = slots_re_orig[s * stride + lane];
            lu_im[s] = slots_im_orig[s * stride + lane];
        }

        let mut fac_ok = [false; 1];
        let fac_cnt = self
            .tape
            .factor_soa_complex(lu_re, lu_im, 1, 1, min_pivot, &mut fac_ok)
            .unwrap_or(0);
        if fac_cnt != 1 || !fac_ok[0] {
            return (false, false, 0.0);
        }

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        let m_inf = self.taped_complex_norm_inf(slots_re_orig, slots_im_orig, stride, lane);
        let mut refined = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let col_b = &lane_rhs[col * n..(col + 1) * n];
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                let v = col_b[orig_r as usize];
                b_piv[piv_r] = v;
                dx_re[piv_r] = v.re;
                dx_im[piv_r] = v.im;
            }

            let mut solve_ok = [false; 1];
            let solve_cnt = self
                .tape
                .solve_pivoted_soa_complex(
                    lu_re,
                    lu_im,
                    dx_re,
                    dx_im,
                    1,
                    1,
                    min_pivot,
                    &mut solve_ok,
                )
                .unwrap_or(0);
            if solve_cnt != 1 || !solve_ok[0] {
                return (false, false, 0.0);
            }

            let z = &mut z_lane[col * n..(col + 1) * n];
            for i in 0..n {
                z[i] = Complex::new(dx_re[i], dx_im[i]);
            }

            let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                slots_re_orig,
                slots_im_orig,
                stride,
                lane,
                m_inf,
                b_piv,
                z,
                r_vec,
            );
            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, 0.0);
            }

            if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                for iter in 0..IR_MAX_ITERS {
                    for i in 0..n {
                        dx_re[i] = r_vec[i].re;
                        dx_im[i] = r_vec[i].im;
                    }
                    let mut ir_ok = [false; 1];
                    let ir_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            lu_re, lu_im, dx_re, dx_im, 1, 1, min_pivot, &mut ir_ok,
                        )
                        .unwrap_or(0);
                    if ir_cnt != 1 || !ir_ok[0] {
                        break;
                    }

                    let mut finite = true;
                    for i in 0..n {
                        let v = Complex::new(z[i].re + dx_re[i], z[i].im + dx_im[i]);
                        if !v.is_finite() {
                            finite = false;
                            break;
                        }
                        z_cand[i] = v;
                    }
                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new, rel_res_new) = self.compute_taped_complex_residual(
                        slots_re_orig,
                        slots_im_orig,
                        stride,
                        lane,
                        m_inf,
                        b_piv,
                        z_cand,
                        r_cand,
                    );
                    if r_inf_new < r_inf && berr_new.is_finite() {
                        let prev_r_inf = r_inf;
                        z.copy_from_slice(z_cand);
                        r_vec.copy_from_slice(r_cand);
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
            let z = &z_lane[col * n..(col + 1) * n];
            let dst_col = &mut lane_rhs[col * n..(col + 1) * n];
            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                dst_col[orig_c as usize] = z[piv_c];
            }
        }

        (true, refined, lane_max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn cpu_solve_batch_multi_rhs_complex(
        &self,
        slots_re_orig: &[f64],
        slots_im_orig: &[f64],
        rhs_batch: &mut [Complex<f64>],
        batch_size: usize,
        stride: usize,
        nrhs: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> (usize, usize, f64) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();
        let nr = n * nrhs;

        let mut lu_re = vec![0.0_f64; num_slots];
        let mut lu_im = vec![0.0_f64; num_slots];
        let mut z_lane = vec![Complex::<f64>::ZERO; nr];
        let mut b_piv = vec![Complex::<f64>::ZERO; n];
        let mut r_vec = vec![Complex::<f64>::ZERO; n];
        let mut dx_re = vec![0.0_f64; n];
        let mut dx_im = vec![0.0_f64; n];
        let mut z_cand = vec![Complex::<f64>::ZERO; n];
        let mut r_cand = vec![Complex::<f64>::ZERO; n];

        let mut stable = 0usize;
        let mut refined = 0usize;
        let mut max_berr = 0.0_f64;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            let (ok, lane_refined, lane_berr) = self.cpu_solve_lane_multi_rhs_complex(
                slots_re_orig,
                slots_im_orig,
                stride,
                lane,
                nrhs,
                &mut rhs_batch[lane * nr..(lane + 1) * nr],
                min_pivot,
                &mut lu_re,
                &mut lu_im,
                &mut z_lane,
                &mut b_piv,
                &mut r_vec,
                &mut dx_re,
                &mut dx_im,
                &mut z_cand,
                &mut r_cand,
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

    #[allow(clippy::too_many_arguments)]
    pub(super) fn polish_and_finalize_pivoted_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        status: &[u32],
        read_rhs: impl Fn(usize, &mut [Complex<f64>]),
        read_lu: impl Fn(usize, &mut [f64], &mut [f64]),
        ok_lanes: &mut [bool],
    ) -> (usize, usize, usize) {
        let n = self.tape.nrows();
        let num_slots = self.tape.num_slots();

        let mut lu_re = vec![0.0_f64; num_slots];
        let mut lu_im = vec![0.0_f64; num_slots];
        let mut z = vec![Complex::<f64>::ZERO; n];
        let mut b_piv = vec![Complex::<f64>::ZERO; n];
        let mut r_vec = vec![Complex::<f64>::ZERO; n];
        let mut dx_re = vec![0.0_f64; n];
        let mut dx_im = vec![0.0_f64; n];
        let mut z_cand = vec![Complex::<f64>::ZERO; n];
        let mut r_cand = vec![Complex::<f64>::ZERO; n];

        let mut stable_lanes = 0usize;
        let mut refined_lanes = 0usize;
        let mut fallback_lanes = 0usize;

        for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
            for (r, b_entry) in b_piv.iter_mut().enumerate().take(n) {
                let idx = r * stride + lane;
                *b_entry = Complex::new(rhs_re[idx], rhs_im[idx]);
            }

            if status[lane] == 1 {
                read_rhs(lane, &mut z);
                read_lu(lane, &mut lu_re, &mut lu_im);

                let m_inf = self.taped_complex_norm_inf(slots_re, slots_im, stride, lane);
                let mut lane_refined = false;
                let mut lane_ok = z.iter().all(Complex::is_finite);

                if lane_ok {
                    let (mut r_inf, mut berr, mut rel_res) = self.compute_taped_complex_residual(
                        slots_re, slots_im, stride, lane, m_inf, &b_piv, &z, &mut r_vec,
                    );
                    if !r_inf.is_finite() || !berr.is_finite() {
                        lane_ok = false;
                    } else {
                        if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                            for iter in 0..IR_MAX_ITERS {
                                for i in 0..n {
                                    dx_re[i] = r_vec[i].re;
                                    dx_im[i] = r_vec[i].im;
                                }
                                let mut solve_ok = [false; 1];
                                let cnt = self
                                    .tape
                                    .solve_pivoted_soa_complex(
                                        &lu_re,
                                        &lu_im,
                                        &mut dx_re,
                                        &mut dx_im,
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
                                    let v = Complex::new(z[i].re + dx_re[i], z[i].im + dx_im[i]);
                                    if !v.is_finite() {
                                        finite = false;
                                        break;
                                    }
                                    z_cand[i] = v;
                                }
                                if !finite {
                                    break;
                                }

                                let (r_inf_new, berr_new, rel_res_new) = self
                                    .compute_taped_complex_residual(
                                        slots_re,
                                        slots_im,
                                        stride,
                                        lane,
                                        m_inf,
                                        &b_piv,
                                        &z_cand,
                                        &mut r_cand,
                                    );
                                if r_inf_new < r_inf && berr_new.is_finite() {
                                    let prev_r_inf = r_inf;
                                    z.copy_from_slice(&z_cand);
                                    r_vec.copy_from_slice(&r_cand);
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
                        slots_re[idx] = lu_re[s];
                        slots_im[idx] = lu_im[s];
                    }
                    for (r, &zr) in z.iter().enumerate().take(n) {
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
                lu_re[s] = slots_re[idx];
                lu_im[s] = slots_im[idx];
            }
            for r in 0..n {
                dx_re[r] = b_piv[r].re;
                dx_im[r] = b_piv[r].im;
            }
            let mut cpu_ok = [false; 1];
            let cnt = self
                .tape
                .factor_and_solve_pivoted_soa_complex(
                    &mut lu_re,
                    &mut lu_im,
                    &mut dx_re,
                    &mut dx_im,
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
                    slots_re[idx] = lu_re[s];
                    slots_im[idx] = lu_im[s];
                }
                for r in 0..n {
                    let idx = r * stride + lane;
                    rhs_re[idx] = dx_re[r];
                    rhs_im[idx] = dx_im[r];
                }
                stable_lanes += 1;
                fallback_lanes += 1;
            }
        }

        (stable_lanes, refined_lanes, fallback_lanes)
    }

    fn taped_real_norm_inf(&self, slots: &[f64], stride: usize, lane: usize) -> f64 {
        let n = self.tape.nrows();
        let mut norm = 0.0_f64;

        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for &slot in &self.piv_slot_idx[self.piv_row_ptr[r]..self.piv_row_ptr[r + 1]] {
                let s = slot as usize;
                row_sum += slots[s * stride + lane].abs();
            }
            if row_sum > norm {
                norm = row_sum;
            }
        }

        norm
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_taped_real_residual(
        &self,
        slots: &[f64],
        stride: usize,
        lane: usize,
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
                acc.sub_product(slots[s * stride + lane], z[c]);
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

    fn taped_complex_norm_inf(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        stride: usize,
        lane: usize,
    ) -> f64 {
        let n = self.tape.nrows();
        let mut norm = 0.0_f64;

        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for &slot in &self.piv_slot_idx[self.piv_row_ptr[r]..self.piv_row_ptr[r + 1]] {
                let s = slot as usize;
                let idx = s * stride + lane;
                row_sum += slots_re[idx].hypot(slots_im[idx]);
            }
            if row_sum > norm {
                norm = row_sum;
            }
        }

        norm
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_taped_complex_residual(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        stride: usize,
        lane: usize,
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
                let idx = s * stride + lane;
                acc.sub_product(Complex::new(slots_re[idx], slots_im[idx]), z[c]);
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
