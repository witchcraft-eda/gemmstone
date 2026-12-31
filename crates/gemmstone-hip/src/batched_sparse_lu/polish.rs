//! Shared host state ([`CsrResidualMap`], [`HostPolishScratch`], [`SparseHostState`]) and real
//! (`f64`) componentwise backward-error verification, iterative refinement polish, singular-lane
//! isolation, and CPU `BatchRefactorTape` / `SparseLu` rescue routines for
//! [`super::HipBatchedSparseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{Complex64, ConjTrans, Executor, MemBuffer, StackReq, VectorViewMut};
use gemmstone_sparse::{
    BatchRefactorTape, CompressedPattern, CompressedView, Major, NumericLuOptions, SparseLu,
    SymbolicLu,
};

use super::pack::{GpuLaneSlots, read_lu_lane_real_pinned};
use super::types::{
    BatchSliceInput, BatchSliceOutput, HipBatchedSparseLuOptions, HipBatchedSparseLuReport,
    HipBatchedSparsePrecision,
};

pub(super) const IR_MAX_ITERS: usize = 10;

/// Precomputed CSR row lookup map built once from either a CSC or CSR sparsity pattern so host
/// `FP64`/`Complex64` residual evaluation `r = b - A x` runs in `O(nnz)` with zero allocations.
pub(super) struct CsrResidualMap {
    pub(super) row_ptr: Vec<usize>,
    pub(super) col_idx: Vec<usize>,
    /// Empty for row-major patterns; maps CSR offset -> original CSC value offset otherwise.
    pub(super) val_pos: Vec<usize>,
}

impl CsrResidualMap {
    pub(super) fn from_pattern(pattern: &CompressedPattern<u32>) -> Self {
        let n = pattern.nrows();
        let nnz = pattern.nnz();

        match pattern.major() {
            Major::Row => Self {
                row_ptr: pattern.ptrs().iter().map(|&p| p as usize).collect(),
                col_idx: pattern.indices().iter().map(|&c| c as usize).collect(),
                val_pos: Vec::new(),
            },
            Major::Col => {
                let ptrs = pattern.ptrs();
                let indices = pattern.indices();
                let mut counts = vec![0usize; n];

                for &r in indices {
                    counts[r as usize] += 1;
                }

                let mut row_ptr = Vec::with_capacity(n + 1);
                let mut total = 0usize;
                row_ptr.push(0);

                for &cnt in &counts {
                    total += cnt;
                    row_ptr.push(total);
                }

                let mut cursor = row_ptr[..n].to_vec();
                let mut col_idx = vec![0usize; nnz];
                let mut val_pos = vec![0usize; nnz];

                for c in 0..n {
                    let start = ptrs[c] as usize;
                    let end = ptrs[c + 1] as usize;

                    for (off, &r) in indices[start..end].iter().enumerate() {
                        let dst = cursor[r as usize];
                        col_idx[dst] = c;
                        val_pos[dst] = start + off;
                        cursor[r as usize] = dst + 1;
                    }
                }

                Self {
                    row_ptr,
                    col_idx,
                    val_pos,
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VramFactorDomain {
    None,
    Real,
    Complex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VramLaneState {
    GpuFactored,
    CpuTapeFactored,
    CpuSparseLuFactored,
    Singular,
}

pub(super) struct ChunkPolishStats {
    pub(super) gpu_lanes: usize,
    pub(super) cpu_fallback_lanes: usize,
    pub(super) singular_lanes: usize,
    pub(super) polished_lanes: usize,
    pub(super) max_berr: f64,
}

pub(super) struct HostPolishScratch {
    pub(super) lu_re: Vec<f64>,
    pub(super) lu_im: Vec<f64>,
    pub(super) r_real: Vec<f64>,
    pub(super) dx_real: Vec<f64>,
    pub(super) x_cand_real: Vec<f64>,
    pub(super) r_cand_real: Vec<f64>,
    pub(super) r_cplx: Vec<Complex64>,
    pub(super) dx_re: Vec<f64>,
    pub(super) dx_im: Vec<f64>,
    pub(super) x_cand_cplx: Vec<Complex64>,
    pub(super) r_cand_cplx: Vec<Complex64>,
    pub(super) sparse_lu_scratch: MemBuffer,
}

impl HostPolishScratch {
    pub(super) fn new(n: usize, num_slots: usize) -> Self {
        Self {
            lu_re: vec![0.0_f64; num_slots],
            lu_im: vec![0.0_f64; num_slots],
            r_real: vec![0.0_f64; n],
            dx_real: vec![0.0_f64; n],
            x_cand_real: vec![0.0_f64; n],
            r_cand_real: vec![0.0_f64; n],
            r_cplx: vec![Complex64::ZERO; n],
            dx_re: vec![0.0_f64; n],
            dx_im: vec![0.0_f64; n],
            x_cand_cplx: vec![Complex64::ZERO; n],
            r_cand_cplx: vec![Complex64::ZERO; n],
            sparse_lu_scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }
}

pub(super) struct SparseHostState {
    pub(super) symbolic: SymbolicLu<u32>,
    pub(super) csr_map: CsrResidualMap,
    pub(super) dim: usize,
    pub(super) nnz_pattern: usize,
    pub(super) num_btf_blocks: usize,
    pub(super) tape: BatchRefactorTape,
    pub(super) pattern_slots: Vec<u32>,
    pub(super) options: HipBatchedSparseLuOptions,
    pub(super) scratch: HostPolishScratch,
    pub(super) vram_domain: VramFactorDomain,
    pub(super) vram_factored_batch: usize,
    pub(super) vram_factored_stride: usize,
    pub(super) vram_precision: HipBatchedSparsePrecision,
    pub(super) vram_gpu_status: Vec<u32>,
    pub(super) vram_lane_state: Vec<VramLaneState>,
    pub(super) vram_values_f64: Vec<f64>,
    pub(super) vram_values_c64: Vec<Complex64>,
    pub(super) vram_cpu_slots_re: Vec<f64>,
    pub(super) vram_cpu_slots_im: Vec<f64>,
    pub(super) vram_cpu_lus_f64: Vec<(usize, SparseLu<f64, u32>)>,
    pub(super) vram_cpu_lus_c64: Vec<(usize, SparseLu<Complex64, u32>)>,
    pub(super) last_singular_lanes: Vec<usize>,
}

pub(super) fn compute_real_residual_and_cberr(
    csr: &CsrResidualMap,
    vals_lane: &[f64],
    b: &[f64],
    x: &[f64],
    r_out: &mut [f64],
) -> (f64, f64) {
    let n = b.len();
    let mut r_inf = 0.0_f64;
    let mut max_berr = 0.0_f64;

    if csr.val_pos.is_empty() {
        for r in 0..n {
            let start = csr.row_ptr[r];
            let end = csr.row_ptr[r + 1];
            let br = b[r];
            let mut ax = 0.0_f64;
            let mut denom = br.abs();

            for k in start..end {
                let a = vals_lane[k];
                let xc = x[csr.col_idx[k]];
                ax += a * xc;
                denom += a.abs() * xc.abs();
            }

            let res = br - ax;
            r_out[r] = res;
            let abs_res = res.abs();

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
            let mut ax = 0.0_f64;
            let mut denom = br.abs();

            for k in start..end {
                let a = vals_lane[csr.val_pos[k]];
                let xc = x[csr.col_idx[k]];
                ax += a * xc;
                denom += a.abs() * xc.abs();
            }

            let res = br - ax;
            r_out[r] = res;
            let abs_res = res.abs();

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
    pub(super) fn estimate_batch_flops_bytes(
        &self,
        lanes: usize,
        nrhs: usize,
        precision: HipBatchedSparsePrecision,
        include_factor: bool,
    ) -> (u64, u64) {
        let domain_mult = if precision.is_complex() { 4u64 } else { 1u64 };
        let factor_per_lane = if include_factor {
            (self.tape.div_ops().len() + 2 * self.tape.fma_ops().len()) as u64
        } else {
            0
        };
        let solve_per_lane = (nrhs as u64).saturating_mul(
            (2 * (self.tape.fwd_ops().len() + self.tape.back_ops().len()) + self.dim) as u64,
        );
        let flops = (lanes as u64)
            .saturating_mul(factor_per_lane.saturating_add(solve_per_lane))
            .saturating_mul(domain_mult);

        let elem_bytes = precision.elem_bytes() as u64;
        let elems_per_lane = if include_factor {
            (self.nnz_pattern + self.tape.num_slots() + 2 * nrhs * self.dim) as u64
        } else {
            (self.tape.num_slots() + 2 * nrhs * self.dim) as u64
        };
        let bytes = (lanes as u64)
            .saturating_mul(elems_per_lane)
            .saturating_mul(elem_bytes);

        (flops, bytes)
    }

    pub(super) fn verify_and_polish_gpu_lane_real(
        &mut self,
        precision: HipBatchedSparsePrecision,
        vals_lane: &[f64],
        rhs_lane: &[f64],
        x_lane: &mut [f64],
        nrhs: usize,
        gpu_slots: GpuLaneSlots<'_>,
    ) -> (bool, bool, f64) {
        let GpuLaneSlots {
            slots_pin,
            slot_stride,
            slot_lane,
        } = gpu_slots;
        let n = self.dim;
        let num_slots = self.tape.num_slots();
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;

        let mut lu_loaded = false;
        let mut lane_polished = false;
        let mut lane_max_berr = 0.0_f64;

        for col in 0..nrhs {
            let b_col = &rhs_lane[col * n..(col + 1) * n];
            let x_col = &mut x_lane[col * n..(col + 1) * n];

            if !x_col.iter().all(|v| v.is_finite()) {
                return (false, false, f64::INFINITY);
            }

            let (r_inf, mut berr) = compute_real_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_real,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                let Some(sp) = slots_pin else {
                    return (false, false, berr);
                };

                if !lu_loaded {
                    read_lu_lane_real_pinned(
                        precision,
                        sp,
                        num_slots,
                        slot_stride,
                        slot_lane,
                        self.tape.diag_slots(),
                        &mut self.scratch.lu_re,
                    );
                    lu_loaded = true;
                }

                let (pol, final_berr) =
                    self.ir_polish_real_tape_col(vals_lane, b_col, x_col, r_inf, berr);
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

    fn ir_polish_real_tape_col(
        &mut self,
        vals_lane: &[f64],
        b_col: &[f64],
        x_col: &mut [f64],
        mut r_inf: f64,
        mut berr: f64,
    ) -> (bool, f64) {
        let min_pivot = self.options.min_pivot_abs;
        let target_berr = self.options.target_berr;
        let row_perm = self.tape.row_perm();
        let col_perm = self.tape.col_perm();
        let mut polished = false;

        for iter in 0..IR_MAX_ITERS {
            for (piv_r, &orig_r) in row_perm.iter().enumerate() {
                self.scratch.dx_real[piv_r] = self.scratch.r_real[orig_r as usize];
            }

            if !self
                .tape
                .solve_pivoted_single(&self.scratch.lu_re, &mut self.scratch.dx_real, min_pivot)
                .unwrap_or(false)
            {
                break;
            }

            let mut finite = true;

            for (piv_c, &orig_c) in col_perm.iter().enumerate() {
                let oc = orig_c as usize;
                let v = x_col[oc] + self.scratch.dx_real[piv_c];

                if !v.is_finite() {
                    finite = false;
                    break;
                }

                self.scratch.x_cand_real[oc] = v;
            }

            if !finite {
                break;
            }

            let (r_inf_new, berr_new) = compute_real_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                &self.scratch.x_cand_real,
                &mut self.scratch.r_cand_real,
            );

            if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                let prev_r_inf = r_inf;
                x_col.copy_from_slice(&self.scratch.x_cand_real);
                self.scratch
                    .r_real
                    .copy_from_slice(&self.scratch.r_cand_real);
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

    pub(super) fn cpu_solve_lane_real(
        &mut self,
        vals_lane: &[f64],
        nrhs: usize,
        rhs_lane: &[f64],
        x_lane: &mut [f64],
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

        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            self.scratch.lu_re[slot_idx as usize] = val;
        }

        if self
            .tape
            .factor_single(&mut self.scratch.lu_re, min_pivot)
            .unwrap_or(false)
        {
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
                    self.scratch.dx_real[piv_r] = b_col[orig_r as usize];
                }

                if !self
                    .tape
                    .solve_pivoted_single(&self.scratch.lu_re, &mut self.scratch.dx_real, min_pivot)
                    .unwrap_or(false)
                {
                    tape_ok = false;
                    break;
                }

                for (piv_c, &orig_c) in self.tape.col_perm().iter().enumerate() {
                    x_col[orig_c as usize] = self.scratch.dx_real[piv_c];
                }

                let (r_inf, mut berr) = compute_real_residual_and_cberr(
                    &self.csr_map,
                    vals_lane,
                    b_col,
                    x_col,
                    &mut self.scratch.r_real,
                );

                if !r_inf.is_finite() || !berr.is_finite() {
                    tape_ok = false;
                    break;
                }

                if polish && berr > target_berr {
                    let (pol, final_berr) =
                        self.ir_polish_real_tape_col(vals_lane, b_col, x_col, r_inf, berr);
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

        self.solve_columns_with_sparse_lu_real(&lu, vals_lane, nrhs, rhs_lane, x_lane, exec)
    }

    fn solve_columns_with_sparse_lu_real(
        &mut self,
        lu: &SparseLu<f64, u32>,
        vals_lane: &[f64],
        nrhs: usize,
        rhs_lane: &[f64],
        x_lane: &mut [f64],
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

            let (mut r_inf, mut berr) = compute_real_residual_and_cberr(
                &self.csr_map,
                vals_lane,
                b_col,
                x_col,
                &mut self.scratch.r_real,
            );

            if !r_inf.is_finite() || !berr.is_finite() {
                return (false, false, f64::INFINITY);
            }

            if polish && berr > target_berr {
                for iter in 0..IR_MAX_ITERS {
                    self.scratch.dx_real.copy_from_slice(&self.scratch.r_real);

                    if lu
                        .solve_vec_in_place(
                            VectorViewMut::from_slice(&mut self.scratch.dx_real),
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
                        let v = x_col[i] + self.scratch.dx_real[i];

                        if !v.is_finite() {
                            finite = false;
                            break;
                        }

                        self.scratch.x_cand_real[i] = v;
                    }

                    if !finite {
                        break;
                    }

                    let (r_inf_new, berr_new) = compute_real_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        &self.scratch.x_cand_real,
                        &mut self.scratch.r_cand_real,
                    );

                    if berr_new.is_finite() && (berr_new < berr || r_inf_new < r_inf) {
                        let prev_r_inf = r_inf;
                        x_col.copy_from_slice(&self.scratch.x_cand_real);
                        self.scratch
                            .r_real
                            .copy_from_slice(&self.scratch.r_cand_real);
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

    pub(super) fn factor_cpu_fallback_lane_real(
        &mut self,
        lane: usize,
        vals_lane: &[f64],
        exec: Executor<'_>,
    ) -> VramLaneState {
        if vals_lane.iter().any(|v| !v.is_finite()) {
            return VramLaneState::Singular;
        }

        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;

        if self.vram_cpu_slots_re.len() < self.vram_factored_batch * num_slots {
            self.vram_cpu_slots_re
                .resize(self.vram_factored_batch * num_slots, 0.0);
        }

        let slot_slice = &mut self.vram_cpu_slots_re[lane * num_slots..(lane + 1) * num_slots];
        slot_slice.fill(0.0);

        for (&slot_idx, &val) in self.pattern_slots.iter().zip(vals_lane.iter()) {
            slot_slice[slot_idx as usize] = val;
        }

        if self
            .tape
            .factor_single(slot_slice, min_pivot)
            .unwrap_or(false)
        {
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
                self.vram_cpu_lus_f64.push((lane, lu));
                VramLaneState::CpuSparseLuFactored
            }
            Err(_) => VramLaneState::Singular,
        }
    }

    pub(super) fn solve_vram_cpu_lane_real(
        &mut self,
        lane: usize,
        vals_lane: &[f64],
        nrhs: usize,
        rhs_lane: &[f64],
        x_lane: &mut [f64],
        exec: Executor<'_>,
    ) -> (bool, bool, f64) {
        if rhs_lane.iter().any(|v| !v.is_finite()) {
            return (false, false, f64::INFINITY);
        }

        let n = self.dim;
        let num_slots = self.tape.num_slots();
        let min_pivot = self.options.min_pivot_abs;
        let polish = self.options.polish_fp64;
        let target_berr = self.options.target_berr;

        match self.vram_lane_state[lane] {
            VramLaneState::CpuTapeFactored => {
                let slot_base = lane * num_slots;
                self.scratch
                    .lu_re
                    .copy_from_slice(&self.vram_cpu_slots_re[slot_base..slot_base + num_slots]);

                let mut lane_polished = false;
                let mut lane_max_berr = 0.0_f64;
                let mut fallback_needed = false;

                for col in 0..nrhs {
                    let b_col = &rhs_lane[col * n..(col + 1) * n];
                    let x_col = &mut x_lane[col * n..(col + 1) * n];

                    for (piv_r, &orig_r) in self.tape.row_perm().iter().enumerate() {
                        self.scratch.dx_real[piv_r] = b_col[orig_r as usize];
                    }

                    if !self
                        .tape
                        .solve_pivoted_single(
                            &self.scratch.lu_re,
                            &mut self.scratch.dx_real,
                            min_pivot,
                        )
                        .unwrap_or(false)
                    {
                        fallback_needed = true;
                        break;
                    }

                    for (piv_c, &orig_c) in self.tape.col_perm().iter().enumerate() {
                        x_col[orig_c as usize] = self.scratch.dx_real[piv_c];
                    }

                    let (r_inf, mut berr) = compute_real_residual_and_cberr(
                        &self.csr_map,
                        vals_lane,
                        b_col,
                        x_col,
                        &mut self.scratch.r_real,
                    );

                    if !r_inf.is_finite() || !berr.is_finite() {
                        fallback_needed = true;
                        break;
                    }

                    if polish && berr > target_berr {
                        let (pol, final_berr) =
                            self.ir_polish_real_tape_col(vals_lane, b_col, x_col, r_inf, berr);
                        lane_polished |= pol;
                        berr = final_berr;

                        if berr > target_berr {
                            fallback_needed = true;
                            break;
                        }
                    }

                    lane_max_berr = lane_max_berr.max(berr);
                }

                if fallback_needed {
                    self.cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane, exec)
                } else {
                    (true, lane_polished, lane_max_berr)
                }
            }
            VramLaneState::CpuSparseLuFactored => {
                if let Some(pos) = self.vram_cpu_lus_f64.iter().position(|(l, _)| *l == lane) {
                    let (_, lu) = self.vram_cpu_lus_f64.swap_remove(pos);
                    let r = self.solve_columns_with_sparse_lu_real(
                        &lu, vals_lane, nrhs, rhs_lane, x_lane, exec,
                    );
                    self.vram_cpu_lus_f64.push((lane, lu));
                    r
                } else {
                    self.cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane, exec)
                }
            }
            VramLaneState::Singular | VramLaneState::GpuFactored => (false, false, f64::INFINITY),
        }
    }

    pub(super) fn execute_cpu_batch_real<I, O>(
        &mut self,
        batch_size: usize,
        nrhs: usize,
        input: &I,
        output: &mut O,
        exec: Executor<'_>,
    ) -> HipBatchedSparseLuReport
    where
        I: BatchSliceInput<f64>,
        O: BatchSliceOutput<f64>,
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
            let (ok, pol, berr) = self.cpu_solve_lane_real(vals_lane, nrhs, rhs_lane, x_lane, exec);

            if ok {
                fallback_lanes += 1;

                if pol {
                    polished_lanes += 1;
                }

                max_berr = max_berr.max(berr);
            } else {
                x_lane.fill(0.0);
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
            used_precision: HipBatchedSparsePrecision::Fp64,
            total_gpu_hardware_ns: 0,
        }
    }

    pub(super) fn execute_cpu_factor_vram_real(
        &mut self,
        batch_values: &[f64],
        batch_size: usize,
        exec: Executor<'_>,
    ) -> HipBatchedSparseLuReport {
        self.last_singular_lanes.clear();
        let nnz = self.nnz_pattern;
        let mut fallback_lanes = 0usize;

        for lane in 0..batch_size {
            let vals_lane = &batch_values[lane * nnz..(lane + 1) * nnz];
            let state = self.factor_cpu_fallback_lane_real(lane, vals_lane, exec);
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
            used_precision: HipBatchedSparsePrecision::Fp64,
            total_gpu_hardware_ns: 0,
        }
    }

    pub(super) fn execute_cpu_solve_vram_real(
        &mut self,
        batch_rhs: &[f64],
        batch_x: &mut [f64],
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

        let nnz = self.nnz_pattern;
        let vram_vals_all = std::mem::take(&mut self.vram_values_f64);

        for lane in 0..batch_size {
            let rhs_lane = &batch_rhs[lane * nr..(lane + 1) * nr];
            let x_lane = &mut batch_x[lane * nr..(lane + 1) * nr];

            if self.vram_lane_state[lane] == VramLaneState::Singular {
                x_lane.fill(0.0);
                self.last_singular_lanes.push(lane);
                continue;
            }

            let vals_lane = &vram_vals_all[lane * nnz..(lane + 1) * nnz];
            let (ok, pol, berr) =
                self.solve_vram_cpu_lane_real(lane, vals_lane, nrhs, rhs_lane, x_lane, exec);

            if ok {
                fallback_lanes += 1;

                if pol {
                    polished_lanes += 1;
                }

                max_berr = max_berr.max(berr);
            } else {
                x_lane.fill(0.0);
                self.last_singular_lanes.push(lane);
            }
        }

        self.vram_values_f64 = vram_vals_all;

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
            used_precision: HipBatchedSparsePrecision::Fp64,
            total_gpu_hardware_ns: 0,
        }
    }
}
