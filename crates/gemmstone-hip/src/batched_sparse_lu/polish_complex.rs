//! Complex (`Complex64`) host componentwise backward-error verification, iterative refinement
//! polish, singular-lane isolation, and CPU `BatchRefactorTape` / `SparseLu` rescue routines for
//! [`super::HipBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::PinnedHostBuffer;
use gemmstone_core::{Complex64, ConjTrans, Executor, VectorViewMut};
use gemmstone_sparse::{CompressedView, NumericLuOptions, SparseLu};

use super::pack::read_lu_lane_complex_pinned;
use super::polish::{CsrResidualMap, IR_MAX_ITERS, SparseHostState, VramLaneState};
use super::types::{
    BatchSliceInput, BatchSliceOutput, HipBatchedSparseLuReport, HipBatchedSparsePrecision,
};

#[inline]
fn cabs_fast(z: Complex64) -> f64 {
    let m = z.re.abs().max(z.im.abs());

    if (1e-150..1e150).contains(&m) {
        (z.re * z.re + z.im * z.im).sqrt()
    } else {
        z.re.hypot(z.im)
    }
}

pub(super) fn compute_complex_residual_and_cberr(
    csr: &CsrResidualMap,
    vals_lane: &[Complex64],
    b: &[Complex64],
    x: &[Complex64],
    r_out: &mut [Complex64],
) -> (f64, f64) {
    let n = b.len();
    let mut r_inf = 0.0_f64;
    let mut max_berr = 0.0_f64;

    if csr.val_pos.is_empty() {
        for r in 0..n {
            let start = csr.row_ptr[r];
            let end = csr.row_ptr[r + 1];
            let br = b[r];
            let mut ax_re = 0.0_f64;
            let mut ax_im = 0.0_f64;
            let mut denom = cabs_fast(br);

            for k in start..end {
                let a = vals_lane[k];
                let xc = x[csr.col_idx[k]];
                ax_re = a.re.mul_add(xc.re, (-a.im).mul_add(xc.im, ax_re));
                ax_im = a.re.mul_add(xc.im, a.im.mul_add(xc.re, ax_im));
                denom = cabs_fast(a).mul_add(cabs_fast(xc), denom);
            }

            let res = Complex64::new(br.re - ax_re, br.im - ax_im);
            r_out[r] = res;
            let abs_res = cabs_fast(res);

            if !abs_res.is_finite() || !denom.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }

            r_inf = r_inf.max(abs_res);

            if denom > 0.0 {
                max_berr = max_berr.max(abs_res / denom);
            } else if abs_res > 0.0 {
                return (r_inf, f64::INFINITY);
            }
        }
    } else {
        for r in 0..n {
            let start = csr.row_ptr[r];
            let end = csr.row_ptr[r + 1];
            let br = b[r];
            let mut ax_re = 0.0_f64;
            let mut ax_im = 0.0_f64;
            let mut denom = cabs_fast(br);

            for k in start..end {
                let a = vals_lane[csr.val_pos[k]];
                let xc = x[csr.col_idx[k]];
                ax_re = a.re.mul_add(xc.re, (-a.im).mul_add(xc.im, ax_re));
                ax_im = a.re.mul_add(xc.im, a.im.mul_add(xc.re, ax_im));
                denom = cabs_fast(a).mul_add(cabs_fast(xc), denom);
            }

            let res = Complex64::new(br.re - ax_re, br.im - ax_im);
            r_out[r] = res;
            let abs_res = cabs_fast(res);

            if !abs_res.is_finite() || !denom.is_finite() {
                return (f64::INFINITY, f64::INFINITY);
            }

            r_inf = r_inf.max(abs_res);

            if denom > 0.0 {
                max_berr = max_berr.max(abs_res / denom);
            } else if abs_res > 0.0 {
                return (r_inf, f64::INFINITY);
            }
        }
    }

    (r_inf, max_berr)
}

impl SparseHostState {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn verify_and_polish_gpu_lane_complex(
        &mut self,
        precision: HipBatchedSparsePrecision,
        vals_lane: &[Complex64],
        rhs_lane: &[Complex64],
        x_lane: &mut [Complex64],
        nrhs: usize,
        slots_pin: Option<&PinnedHostBuffer>,
        slot_stride: usize,
        slot_lane: usize,
    ) -> (bool, bool, f64) {
        let n = self.dim;
        let num_slots = self.tape.num_slots();
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;
        let min_pivot = self.options.min_pivot_abs;

        let mut lu_loaded = false;
        let mut lane_polished = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let b_col = &rhs_lane[col * n..(col + 1) * n];
            let x_col = &mut x_lane[col * n..(col + 1) * n];

            if !x_col.iter().all(Complex64::is_finite) {
                return (false, false, f64::INFINITY);
            }

            let (r_inf, mut berr) = compute_complex_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_cplx,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                let Some(sp) = slots_pin else {
                    return (false, false, berr);
                };

                if !lu_loaded {
                    read_lu_lane_complex_pinned(
                        precision,
                        sp,
                        num_slots,
                        slot_stride,
                        slot_lane,
                        self.tape.diag_slots(),
                        &mut self.scratch.lu_re,
                        &mut self.scratch.lu_im,
                    );
                    lu_loaded = true;
                }

                let (pol, final_berr) = self.ir_polish_complex_tape_col(
                    vals_lane,
                    b_col,
                    x_col,
                    r_inf,
                    berr,
                    min_pivot,
                    target_berr,
                );
                lane_polished |= pol;
                berr = final_berr;

                if berr > target_berr {
                    return (false, lane_polished, berr);
                }
            }

            lane_max_berr = lane_max_berr.max(berr);
        }

        (true, lane_polished, lane_max_berr)
    }

    #[allow(clippy::too_many_arguments)]
    fn ir_polish_complex_tape_col(
        &mut self,
        vals_lane: &[Complex64],
        b_col: &[Complex64],
        x_col: &mut [Complex64],
        mut r_inf: f64,
        mut berr: f64,
        min_pivot: f64,
        target_berr: f64,
    ) -> (bool, f64) {
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();
        let mut polished = false;

        for iter in 0..IR_MAX_ITERS {
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                let rv = self.scratch.r_cplx[orig_r as usize];
                self.scratch.dx_re[piv_r] = rv.re;
                self.scratch.dx_im[piv_r] = rv.im;
            }

            let mut ok_flag = [false; 1];
            let ok_cnt = self
                .tape
                .solve_pivoted_soa_complex(
                    &self.scratch.lu_re,
                    &self.scratch.lu_im,
                    &mut self.scratch.dx_re,
                    &mut self.scratch.dx_im,
                    1,
                    1,
                    min_pivot,
                    &mut ok_flag,
                )
                .unwrap_or(0);

            if ok_cnt != 1 || !ok_flag[0] {
                break;
            }

            let mut finite = true;

            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                let oc = orig_c as usize;
                let v = Complex64::new(
                    x_col[oc].re + self.scratch.dx_re[piv_c],
                    x_col[oc].im + self.scratch.dx_im[piv_c],
                );

                if !v.is_finite() {
                    finite = false;
                    break;
                }

                self.scratch.x_cand_cplx[oc] = v;
            }

            if !finite {
                break;
            }

            let (r_inf_new, berr_new) = compute_complex_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                &self.scratch.x_cand_cplx,
                &mut self.scratch.r_cand_cplx,
            );

            if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                let prev_r_inf = r_inf;
                x_col.copy_from_slice(&self.scratch.x_cand_cplx);
                self.scratch
                    .r_cplx
                    .copy_from_slice(&self.scratch.r_cand_cplx);
                r_inf = r_inf_new;
                berr = berr_new;
                polished = true;

                if berr <= target_berr || (iter >= 2 && r_inf > 0.5 * prev_r_inf) {
                    break;
                }
            } else {
                break;
            }
        }

        (polished, berr)
    }

    pub(super) fn cpu_solve_lane_complex(
        &mut self,
        vals_lane: &[Complex64],
        nrhs: usize,
        rhs_lane: &[Complex64],
        x_lane: &mut [Complex64],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        if vals_lane.iter().any(|v| !v.is_finite()) || rhs_lane.iter().any(|v| !v.is_finite()) {
            return (false, false, f64::INFINITY);
        }

        let n = self.dim;
        let min_pivot = self.options.min_pivot_abs;
        let target_berr = self.options.target_berr;
        let polish = self.options.polish_fp64;

        self.scratch.lu_re.fill(0.0);
        self.scratch.lu_im.fill(0.0);

        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            let su = slot_idx as usize;
            self.scratch.lu_re[su] = val.re;
            self.scratch.lu_im[su] = val.im;
        }

        let mut fac_ok = [false; 1];
        let fac_cnt = self
            .tape
            .factor_soa_complex(
                &mut self.scratch.lu_re,
                &mut self.scratch.lu_im,
                1,
                1,
                min_pivot,
                &mut fac_ok,
            )
            .unwrap_or(0);

        if fac_cnt == 1 && fac_ok[0] {
            if nrhs == 0 {
                return (true, false, 0.0);
            }

            let mut lane_polished = false;
            let mut lane_max_berr = 0.0_f64;
            let mut tape_ok = true;

            for col in 0..nrhs {
                let b_col = &rhs_lane[col * n..(col + 1) * n];
                let x_col = &mut x_lane[col * n..(col + 1) * n];

                for (piv_r, &orig_r) in self.tape.row_perm().iter().enumerate() {
                    let bv = b_col[orig_r as usize];
                    self.scratch.dx_re[piv_r] = bv.re;
                    self.scratch.dx_im[piv_r] = bv.im;
                }

                let mut s_ok = [false; 1];
                let s_cnt = self
                    .tape
                    .solve_pivoted_soa_complex(
                        &self.scratch.lu_re,
                        &self.scratch.lu_im,
                        &mut self.scratch.dx_re,
                        &mut self.scratch.dx_im,
                        1,
                        1,
                        min_pivot,
                        &mut s_ok,
                    )
                    .unwrap_or(0);

                if s_cnt != 1 || !s_ok[0] {
                    tape_ok = false;
                    break;
                }

                for (piv_c, &orig_c) in self.tape.col_perm().iter().enumerate() {
                    x_col[orig_c as usize] =
                        Complex64::new(self.scratch.dx_re[piv_c], self.scratch.dx_im[piv_c]);
                }

                let (r_inf, mut berr) = compute_complex_residual_and_cberr(
                    &self.csr_map,
                    vals_lane,
                    b_col,
                    x_col,
                    &mut self.scratch.r_cplx,
                );

                if !r_inf.is_finite() || !berr.is_finite() {
                    tape_ok = false;
                    break;
                }

                if polish && berr > target_berr {
                    let (pol, final_berr) = self.ir_polish_complex_tape_col(
                        vals_lane,
                        b_col,
                        x_col,
                        r_inf,
                        berr,
                        min_pivot,
                        target_berr,
                    );
                    lane_polished |= pol;
                    berr = final_berr;

                    if berr > target_berr {
                        tape_ok = false;
                        break;
                    }
                }

                lane_max_berr = lane_max_berr.max(berr);
            }

            if tape_ok {
                return (true, lane_polished, lane_max_berr);
            }
        }

        let Ok(view) = CompressedView::from_parts(self.symbolic.pattern(), vals_lane) else {
            return (false, false, f64::INFINITY);
        };
        let num_opts = NumericLuOptions {
            min_pivot_abs: min_pivot,
            ..NumericLuOptions::default()
        };
        let Ok(lu) = SparseLu::factor(
            view,
            &self.symbolic,
            num_opts,
            exec,
            &mut self.scratch.sparse_lu_scratch,
        ) else {
            return (false, false, f64::INFINITY);
        };

        if nrhs == 0 {
            return (true, false, 0.0);
        }

        self.solve_columns_with_sparse_lu_complex(&lu, vals_lane, nrhs, rhs_lane, x_lane, exec)
    }

    fn solve_columns_with_sparse_lu_complex(
        &mut self,
        lu: &SparseLu<Complex64, u32>,
        vals_lane: &[Complex64],
        nrhs: usize,
        rhs_lane: &[Complex64],
        x_lane: &mut [Complex64],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        let n = self.dim;
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;
        let mut lane_polished = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let b_col = &rhs_lane[col * n..(col + 1) * n];
            let x_col = &mut x_lane[col * n..(col + 1) * n];
            x_col.copy_from_slice(b_col);

            if lu
                .solve_vec_in_place(
                    VectorViewMut::from_slice(x_col),
                    ConjTrans::NoTrans,
                    exec,
                    &mut self.scratch.sparse_lu_scratch,
                )
                .is_err()
            {
                return (false, false, f64::INFINITY);
            }

            let (mut r_inf, mut berr) = compute_complex_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_cplx,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                for iter in 0..IR_MAX_ITERS {
                    self.scratch
                        .x_cand_cplx
                        .copy_from_slice(&self.scratch.r_cplx);

                    if lu
                        .solve_vec_in_place(
                            VectorViewMut::from_slice(&mut self.scratch.x_cand_cplx),
                            ConjTrans::NoTrans,
                            exec,
                            &mut self.scratch.sparse_lu_scratch,
                        )
                        .is_err()
                    {
                        break;
                    }

                    let mut finite = true;

                    for i in 0..n {
                        let v = x_col[i] + self.scratch.x_cand_cplx[i];

                        if !v.is_finite() {
                            finite = false;
                            break;
                        }

                        self.scratch.x_cand_cplx[i] = v;
                    }

                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new) = compute_complex_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        &self.scratch.x_cand_cplx,
                        &mut self.scratch.r_cand_cplx,
                    );

                    if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                        let prev_r_inf = r_inf;
                        x_col.copy_from_slice(&self.scratch.x_cand_cplx);
                        self.scratch
                            .r_cplx
                            .copy_from_slice(&self.scratch.r_cand_cplx);
                        r_inf = r_inf_new;
                        berr = berr_new;
                        lane_polished = true;

                        if berr <= target_berr || (iter >= 2 && r_inf > 0.5 * prev_r_inf) {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }

            lane_max_berr = lane_max_berr.max(berr);
        }

        (true, lane_polished, lane_max_berr)
    }

    pub(super) fn factor_cpu_fallback_lane_complex(
        &mut self,
        lane: usize,
        vals_lane: &[Complex64],
        exec: Executor<'_>,
    ) -> VramLaneState {
        if vals_lane.iter().any(|v| !v.is_finite()) {
            return VramLaneState::Singular;
        }

        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;
        let need = self.vram_factored_batch * num_slots;

        if self.vram_cpu_slots_re.len() < need {
            self.vram_cpu_slots_re.resize(need, 0.0);
        }

        if self.vram_cpu_slots_im.len() < need {
            self.vram_cpu_slots_im.resize(need, 0.0);
        }

        let re_slice = &mut self.vram_cpu_slots_re[lane * num_slots..(lane + 1) * num_slots];
        let im_slice = &mut self.vram_cpu_slots_im[lane * num_slots..(lane + 1) * num_slots];
        re_slice.fill(0.0);
        im_slice.fill(0.0);

        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            let su = slot_idx as usize;
            re_slice[su] = val.re;
            im_slice[su] = val.im;
        }

        let mut ok_flag = [false; 1];
        let ok_cnt = self
            .tape
            .factor_soa_complex(re_slice, im_slice, 1, 1, min_pivot, &mut ok_flag)
            .unwrap_or(0);

        if ok_cnt == 1 && ok_flag[0] {
            return VramLaneState::CpuTapeFactored;
        }

        let Ok(view) = CompressedView::from_parts(self.symbolic.pattern(), vals_lane) else {
            return VramLaneState::Singular;
        };
        let num_opts = NumericLuOptions {
            min_pivot_abs: min_pivot,
            ..NumericLuOptions::default()
        };

        match SparseLu::factor(
            view,
            &self.symbolic,
            num_opts,
            exec,
            &mut self.scratch.sparse_lu_scratch,
        ) {
            Ok(lu) => {
                self.vram_cpu_lus_c64.push((lane, lu));
                VramLaneState::CpuSparseLuFactored
            }
            Err(_) => VramLaneState::Singular,
        }
    }

    pub(super) fn solve_vram_cpu_lane_complex(
        &mut self,
        lane: usize,
        nrhs: usize,
        rhs_lane: &[Complex64],
        x_lane: &mut [Complex64],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        if rhs_lane.iter().any(|v| !v.is_finite()) {
            return (false, false, f64::INFINITY);
        }

        let n = self.dim;
        let nnz = self.nnz_pattern;
        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;
        let vals_start = lane * nnz;
        let vals_end = vals_start + nnz;

        match self.vram_lane_state[lane] {
            VramLaneState::CpuTapeFactored => {
                let slot_base = lane * num_slots;
                self.scratch
                    .lu_re
                    .copy_from_slice(&self.vram_cpu_slots_re[slot_base..slot_base + num_slots]);
                self.scratch
                    .lu_im
                    .copy_from_slice(&self.vram_cpu_slots_im[slot_base..slot_base + num_slots]);

                let vals_copy = self.vram_values_c64[vals_start..vals_end].to_vec();
                let mut lane_polished = false;
                let mut lane_max_berr = 0.0_f64;

                for col in 0..nrhs {
                    let b_col = &rhs_lane[col * n..(col + 1) * n];
                    let x_col = &mut x_lane[col * n..(col + 1) * n];

                    for (piv_r, &orig_r) in self.tape.row_perm().iter().enumerate() {
                        let bv = b_col[orig_r as usize];
                        self.scratch.dx_re[piv_r] = bv.re;
                        self.scratch.dx_im[piv_r] = bv.im;
                    }

                    let mut ok_flag = [false; 1];
                    let ok_cnt = self
                        .tape
                        .solve_pivoted_soa_complex(
                            &self.scratch.lu_re,
                            &self.scratch.lu_im,
                            &mut self.scratch.dx_re,
                            &mut self.scratch.dx_im,
                            1,
                            1,
                            min_pivot,
                            &mut ok_flag,
                        )
                        .unwrap_or(0);

                    if ok_cnt != 1 || !ok_flag[0] {
                        return self
                            .cpu_solve_lane_complex(&vals_copy, nrhs, rhs_lane, x_lane, exec);
                    }

                    for (piv_c, &orig_c) in self.tape.col_perm().iter().enumerate() {
                        x_col[orig_c as usize] =
                            Complex64::new(self.scratch.dx_re[piv_c], self.scratch.dx_im[piv_c]);
                    }

                    let (r_inf, mut berr) = compute_complex_residual_and_cberr(
                        &self.csr_map,
                        &vals_copy,
                        b_col,
                        x_col,
                        &mut self.scratch.r_cplx,
                    );

                    if !r_inf.is_finite() || !berr.is_finite() {
                        return self
                            .cpu_solve_lane_complex(&vals_copy, nrhs, rhs_lane, x_lane, exec);
                    }

                    if polish && berr > target_berr {
                        let (pol, final_berr) = self.ir_polish_complex_tape_col(
                            &vals_copy,
                            b_col,
                            x_col,
                            r_inf,
                            berr,
                            min_pivot,
                            target_berr,
                        );
                        lane_polished |= pol;
                        berr = final_berr;

                        if berr > target_berr {
                            return self
                                .cpu_solve_lane_complex(&vals_copy, nrhs, rhs_lane, x_lane, exec);
                        }
                    }

                    lane_max_berr = lane_max_berr.max(berr);
                }

                (true, lane_polished, lane_max_berr)
            }
            VramLaneState::CpuSparseLuFactored => {
                let Some(pos) = self.vram_cpu_lus_c64.iter().position(|(l, _)| *l == lane) else {
                    let vals_copy = self.vram_values_c64[vals_start..vals_end].to_vec();
                    return self.cpu_solve_lane_complex(&vals_copy, nrhs, rhs_lane, x_lane, exec);
                };
                let (_, lu) = self.vram_cpu_lus_c64.swap_remove(pos);
                let vals_copy = self.vram_values_c64[vals_start..vals_end].to_vec();
                let res = self.solve_columns_with_sparse_lu_complex(
                    &lu, &vals_copy, nrhs, rhs_lane, x_lane, exec,
                );
                self.vram_cpu_lus_c64.push((lane, lu));
                res
            }
            VramLaneState::Singular | VramLaneState::GpuFactored => (false, false, f64::INFINITY),
        }
    }

    pub(super) fn execute_cpu_batch_complex<I, O>(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        input: &I,
        output: &mut O,
        exec: Executor<'_>,
    ) -> HipBatchedSparseLuReport
    where
        I: BatchSliceInput<Complex64>,
        O: BatchSliceOutput<Complex64>,
    {
        self.last_singular_lanes.clear();
        let chunk_size = self.options.chunk_size.min(batch_size).max(1);
        let chunks = batch_size.div_ceil(chunk_size);
        let mut fallback_lanes = 0usize;
        let mut polished_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for lane in 0..batch_size {
            let vals_lane = input.vals_lane(lane);
            let rhs_lane = input.rhs_lane(lane);
            let x_lane = output.lane_mut(lane);
            let (ok, pol, berr) =
                self.cpu_solve_lane_complex(vals_lane, nrhs, rhs_lane, x_lane, exec);

            if ok {
                fallback_lanes += 1;

                if pol {
                    polished_lanes += 1;
                }

                max_berr = max_berr.max(berr);
            } else {
                x_lane.fill(Complex64::ZERO);
                self.last_singular_lanes.push(lane);
            }
        }

        HipBatchedSparseLuReport {
            batch_size,
            nrhs,
            chunks,
            gpu_lanes: 0,
            cpu_fallback_lanes: fallback_lanes,
            singular_lanes: self.last_singular_lanes.len(),
            polished_lanes,
            max_berr,
            vram_reallocs: 0,
            graph_replays: 0,
            used_gpu: false,
            used_precision: HipBatchedSparsePrecision::Complex64,
        }
    }

    pub(super) fn execute_cpu_factor_vram_complex(
        &mut self,
        batch_values: &[Complex64],
        batch_size: usize,
        exec: Executor<'_>,
    ) -> HipBatchedSparseLuReport {
        self.last_singular_lanes.clear();
        let nnz = self.nnz_pattern;
        let mut fallback_lanes = 0usize;

        for lane in 0..batch_size {
            let vals_lane = &batch_values[lane * nnz..(lane + 1) * nnz];
            let state = self.factor_cpu_fallback_lane_complex(lane, vals_lane, exec);
            self.vram_lane_state[lane] = state;

            if state == VramLaneState::Singular {
                self.last_singular_lanes.push(lane);
            } else {
                fallback_lanes += 1;
            }
        }

        HipBatchedSparseLuReport {
            batch_size,
            nrhs: 0,
            chunks: usize::from(batch_size > 0),
            gpu_lanes: 0,
            cpu_fallback_lanes: fallback_lanes,
            singular_lanes: self.last_singular_lanes.len(),
            polished_lanes: 0,
            max_berr: 0.0,
            vram_reallocs: 0,
            graph_replays: 0,
            used_gpu: false,
            used_precision: HipBatchedSparsePrecision::Complex64,
        }
    }

    pub(super) fn execute_cpu_solve_vram_complex(
        &mut self,
        batch_rhs: &[Complex64],
        batch_x: &mut [Complex64],
        nrhs: usize,
        exec: Executor<'_>,
    ) -> HipBatchedSparseLuReport {
        self.last_singular_lanes.clear();
        let batch_size = self.vram_factored_batch;
        let nr = self.dim * nrhs;
        let chunk_size = self.options.chunk_size.min(batch_size).max(1);
        let chunks = batch_size.div_ceil(chunk_size);
        let mut fallback_lanes = 0usize;
        let mut polished_lanes = 0usize;
        let mut max_berr = 0.0_f64;

        for lane in 0..batch_size {
            let rhs_lane = &batch_rhs[lane * nr..(lane + 1) * nr];
            let x_lane = &mut batch_x[lane * nr..(lane + 1) * nr];

            if self.vram_lane_state[lane] == VramLaneState::Singular {
                x_lane.fill(Complex64::ZERO);
                self.last_singular_lanes.push(lane);
                continue;
            }

            let (ok, pol, berr) =
                self.solve_vram_cpu_lane_complex(lane, nrhs, rhs_lane, x_lane, exec);

            if ok {
                fallback_lanes += 1;

                if pol {
                    polished_lanes += 1;
                }

                max_berr = max_berr.max(berr);
            } else {
                x_lane.fill(Complex64::ZERO);
                self.last_singular_lanes.push(lane);
            }
        }

        HipBatchedSparseLuReport {
            batch_size,
            nrhs,
            chunks,
            gpu_lanes: 0,
            cpu_fallback_lanes: fallback_lanes,
            singular_lanes: self.last_singular_lanes.len(),
            polished_lanes,
            max_berr,
            vram_reallocs: 0,
            graph_replays: 0,
            used_gpu: false,
            used_precision: HipBatchedSparsePrecision::Complex64,
        }
    }
}
