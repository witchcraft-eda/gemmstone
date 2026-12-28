//! Parallel `Executor::join` flat-SoA and zero-copy L1-slab real (`f64`) taped LU
//! factorization, triangular solve, and scratch-requirement helpers.

use gemmstone_core::{Executor, LANE_ALIGN, MemStack, Scratch, SolveError, StackReq};

use super::helpers::{
    ScatterSpec, SlabRange, SoaSrc, gather_soa_to_slab, par_scatter_slabs_to_soa, pivot_ok,
    validate_min_pivot, validate_single_vec_soa, validate_slots_soa,
};
use super::{BatchRefactorTape, SOA_SLAB_WIDTH};

/// Read-only flat-SoA real `(slots, rhs)` slices sharing one row stride.
#[derive(Clone, Copy)]
struct RealSoaPair<'a> {
    slots: &'a [f64],
    rhs: &'a [f64],
    stride: usize,
}

/// Mutable L1-slab output buffers and lane status mask for fused real factor + solve.
struct RealFusedOut<'a> {
    slabs: &'a mut [f64],
    rhs_slabs: &'a mut [f64],
    ok: &'a mut [bool],
}

impl RealFusedOut<'_> {
    #[inline]
    fn split_at_slabs(
        self,
        left_slabs: usize,
        slab_elems: usize,
        rhs_elems: usize,
    ) -> (Self, Self) {
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(self.ok.len());
        let (slabs_l, slabs_r) = self.slabs.split_at_mut(left_slabs * slab_elems);
        let (rhs_l, rhs_r) = self.rhs_slabs.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = self.ok.split_at_mut(left_lanes);

        (
            Self {
                slabs: slabs_l,
                rhs_slabs: rhs_l,
                ok: ok_l,
            },
            Self {
                slabs: slabs_r,
                rhs_slabs: rhs_r,
                ok: ok_r,
            },
        )
    }
}

impl BatchRefactorTape {
    /// Scratch required for [`Self::factor_soa_with_executor`].
    pub fn factor_soa_scratch_req(&self, batch_size: usize, exec: Executor<'_>) -> StackReq {
        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN)
    }

    /// Scratch required for [`Self::solve_pivoted_soa_with_executor`].
    pub fn solve_soa_scratch_req(&self, batch_size: usize, exec: Executor<'_>) -> StackReq {
        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN)
    }

    /// Scratch required for [`Self::factor_and_solve_pivoted_soa_with_executor`].
    pub fn factor_and_solve_soa_scratch_req(
        &self,
        batch_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return StackReq::EMPTY;
        }

        StackReq::new_aligned::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN).and(
            StackReq::new_aligned::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN),
        )
    }

    /// Parallel `Executor::join` flat-SoA factorization producing bit-identical results to
    /// [`Self::factor_soa`] with zero heap allocations when `scratch` is pre-sized via
    /// [`Self::factor_soa_scratch_req`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size overflow, or
    /// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_soa_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_soa_with_executor<'s>(
        &self,
        slots: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.factor_soa(slots, batch_size, stride, min_pivot, ok_lanes);
        }

        let mut scratch = scratch.into();
        let req = self.factor_soa_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let (mut slab_buf, sub_stack) =
            stack.make_aligned_with::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_factor_real(
            SoaSrc {
                data: slots,
                stride,
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            &mut slab_buf,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_buf,
            slots,
            0,
            self.num_slots,
            ScatterSpec {
                total_rows: self.num_slots,
                batch_size,
                stride,
                num_slabs,
            },
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` flat-SoA pivoted triangular solve producing bit-identical results
    /// to [`Self::solve_pivoted_soa`] with zero heap allocations when `scratch` is pre-sized via
    /// [`Self::solve_soa_scratch_req`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots`, `rhs_piv`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size
    /// overflow, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_soa_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_with_executor<'s>(
        &self,
        slots: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.solve_pivoted_soa(slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes);
        }

        let mut scratch = scratch.into();
        let req = self.solve_soa_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let (mut rhs_slabs, sub_stack) =
            stack.make_aligned_with::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_solve_real(
            RealSoaPair {
                slots,
                rhs: rhs_piv,
                stride,
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            &mut rhs_slabs,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &rhs_slabs,
            rhs_piv,
            0,
            self.n,
            ScatterSpec {
                total_rows: self.n,
                batch_size,
                stride,
                num_slabs,
            },
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` fused flat-SoA factorization + pivoted triangular solve
    /// producing bit-identical results to [`Self::factor_and_solve_pivoted_soa`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots`, `rhs_piv`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size
    /// overflow, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_and_solve_soa_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_soa_with_executor<'s>(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.factor_and_solve_pivoted_soa(
                slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes,
            );
        }

        let mut scratch = scratch.into();
        let req = self.factor_and_solve_soa_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let (mut slab_buf, stack) =
            stack.make_aligned_with::<f64>(self.slab_slots_len(batch_size), LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs, sub_stack) =
            stack.make_aligned_with::<f64>(self.slab_rhs_len(batch_size), LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_factor_and_solve_real(
            RealSoaPair {
                slots,
                rhs: rhs_piv,
                stride,
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            RealFusedOut {
                slabs: &mut slab_buf,
                rhs_slabs: &mut rhs_slabs,
                ok: &mut ok_lanes[..batch_size],
            },
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_buf,
            slots,
            0,
            self.num_slots,
            ScatterSpec {
                total_rows: self.num_slots,
                batch_size,
                stride,
                num_slabs,
            },
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs,
            rhs_piv,
            0,
            self.n,
            ScatterSpec {
                total_rows: self.n,
                batch_size,
                stride,
                num_slabs,
            },
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Zero-copy, zero-scratch parallel factorization on contiguous `SOA_SLAB_WIDTH`-wide
    /// L1-resident slabs (`slab_idx * num_slots * 16 + slot * 16 + local_lane`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, or [`SolveError::DimensionMismatch`] if
    /// `ok_lanes.len() < batch_size` or `slabs_slots.len() < self.slab_slots_len(batch_size)`.
    pub fn factor_slabs_with_executor(
        &self,
        slabs_slots: &mut [f64],
        batch_size: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;

        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }

        let need_slots = self.slab_slots_len(batch_size);

        if slabs_slots.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slabs_slots.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        Ok(self.par_factor_slabs_in_place_real(
            &mut slabs_slots[..need_slots],
            &mut ok_lanes[..batch_size],
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            exec,
            MemStack::new(&mut []),
        ))
    }

    /// Zero-copy, zero-scratch parallel fused factorization + pivoted solve on contiguous
    /// `SOA_SLAB_WIDTH`-wide L1-resident slabs.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, or [`SolveError::DimensionMismatch`] if `ok_lanes`,
    /// `slabs_slots`, or `slabs_rhs` is shorter than required for `batch_size`.
    pub fn factor_and_solve_slabs_with_executor(
        &self,
        slabs_slots: &mut [f64],
        slabs_rhs: &mut [f64],
        batch_size: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
        exec: Executor<'_>,
    ) -> Result<usize, SolveError> {
        exec.check_cancelled()?;
        validate_min_pivot(min_pivot)?;

        if ok_lanes.len() < batch_size {
            return Err(SolveError::DimensionMismatch {
                expected: (batch_size, 1),
                actual: (ok_lanes.len(), 1),
            });
        }

        let need_slots = self.slab_slots_len(batch_size);
        let need_rhs = self.slab_rhs_len(batch_size);

        if slabs_slots.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slabs_slots.len(), 1),
            });
        }

        if slabs_rhs.len() < need_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (need_rhs, 1),
                actual: (slabs_rhs.len(), 1),
            });
        }

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        Ok(self.par_factor_and_solve_slabs_in_place_real(
            RealFusedOut {
                slabs: &mut slabs_slots[..need_slots],
                rhs_slabs: &mut slabs_rhs[..need_rhs],
                ok: &mut ok_lanes[..batch_size],
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            exec,
            MemStack::new(&mut []),
        ))
    }

    fn par_gather_and_factor_real(
        &self,
        src: SoaSrc<'_>,
        range: SlabRange,
        slabs_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || range.count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..range.count {
                let s = range.start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (range.batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut slabs_out[local_s * slab_elems..(local_s + 1) * slab_elems];

                gather_soa_to_slab(src.data, slab, self.num_slots, src.stride, base, active);

                let chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    range.min_pivot,
                );
                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let (range_l, range_r, left_slabs) = range.split();
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (slabs_l, slabs_r) = slabs_out.split_at_mut(left_slabs * slab_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| self.par_gather_and_factor_real(src, range_l, slabs_l, ok_l, le, ls),
            |re, rs| self.par_gather_and_factor_real(src, range_r, slabs_r, ok_r, re, rs),
        );

        c_l + c_r
    }

    fn par_gather_and_solve_real(
        &self,
        src: RealSoaPair<'_>,
        range: SlabRange,
        rhs_slabs_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || range.count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..range.count {
                let s = range.start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (range.batch_size - base).min(SOA_SLAB_WIDTH);
                let rhs_slab = &mut rhs_slabs_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(src.rhs, rhs_slab, self.n, src.stride, base, active);

                let ok_off = local_s * SOA_SLAB_WIDTH;

                if active == SOA_SLAB_WIDTH {
                    let mut chunk_ok = [true; SOA_SLAB_WIDTH];
                    self.solve_tile_from_soa::<SOA_SLAB_WIDTH>(
                        src.slots,
                        rhs_slab,
                        src.stride,
                        base,
                        range.min_pivot,
                        &mut chunk_ok,
                    );

                    for j in 0..SOA_SLAB_WIDTH {
                        ok_out[ok_off + j] = chunk_ok[j];
                        ok_count += usize::from(chunk_ok[j]);
                    }
                } else {
                    for j in 0..active {
                        let ok = self.solve_lane_from_soa_into_slab(
                            src.slots,
                            rhs_slab,
                            src.stride,
                            base + j,
                            j,
                            range.min_pivot,
                        );
                        ok_out[ok_off + j] = ok;
                        ok_count += usize::from(ok);
                    }
                }
            }

            return ok_count;
        }

        let (range_l, range_r, left_slabs) = range.split();
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (rhs_l, rhs_r) = rhs_slabs_out.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| self.par_gather_and_solve_real(src, range_l, rhs_l, ok_l, le, ls),
            |re, rs| self.par_gather_and_solve_real(src, range_r, rhs_r, ok_r, re, rs),
        );

        c_l + c_r
    }

    fn solve_tile_from_soa<const TILE: usize>(
        &self,
        slots: &[f64],
        rhs_slab: &mut [f64],
        slots_stride: usize,
        slots_base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * TILE;
            let mut sum: [f64; TILE] = rhs_slab[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                gemmstone_kernels::panel::fnma_slice_f64(
                    &slots[s_off..s_off + TILE],
                    &rhs_slab[src_off..src_off + TILE],
                    &mut sum,
                );
            }

            rhs_slab[r_off..r_off + TILE].copy_from_slice(&sum);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * TILE;
            let mut sum: [f64; TILE] = rhs_slab[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                gemmstone_kernels::panel::fnma_slice_f64(
                    &slots[s_off..s_off + TILE],
                    &rhs_slab[src_off..src_off + TILE],
                    &mut sum,
                );
            }

            let d_off = self.diag_slots[k] as usize * slots_stride + slots_base;
            let diag: &[f64; TILE] = slots[d_off..d_off + TILE].try_into().expect("checked tile");
            let dst: &mut [f64; TILE] = (&mut rhs_slab[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    let d = diag[j];
                    let xk = sum[j] / d;

                    if pivot_ok(d, min_pivot) && xk.is_finite() {
                        dst[j] = xk;
                    } else {
                        ok[j] = false;
                        dst[j] = 0.0;
                    }
                }
            }
        }
    }

    #[inline]
    fn solve_lane_from_soa_into_slab(
        &self,
        slots: &[f64],
        rhs_slab: &mut [f64],
        slots_stride: usize,
        slot_lane: usize,
        local_lane: usize,
        min_pivot: f64,
    ) -> bool {
        for op in &self.fwd_ops {
            let lv = slots[op.slot as usize * slots_stride + slot_lane];
            let src = rhs_slab[op.src_row as usize * SOA_SLAB_WIDTH + local_lane];
            let dst = &mut rhs_slab[op.dst_row as usize * SOA_SLAB_WIDTH + local_lane];
            *dst = (-lv).mul_add(src, *dst);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let mut sum = rhs_slab[k * SOA_SLAB_WIDTH + local_lane];

            for op in &self.back_ops[bs..be] {
                let uv = slots[op.slot as usize * slots_stride + slot_lane];
                let xv = rhs_slab[op.src_row as usize * SOA_SLAB_WIDTH + local_lane];
                sum = (-uv).mul_add(xv, sum);
            }

            let diag = slots[self.diag_slots[k] as usize * slots_stride + slot_lane];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let xk = sum / diag;

            if !xk.is_finite() {
                return false;
            }

            rhs_slab[k * SOA_SLAB_WIDTH + local_lane] = xk;
        }

        true
    }

    fn par_gather_factor_and_solve_real(
        &self,
        src: RealSoaPair<'_>,
        range: SlabRange,
        out: RealFusedOut<'_>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || range.count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..range.count {
                let s = range.start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (range.batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut out.slabs[local_s * slab_elems..(local_s + 1) * slab_elems];
                let rhs_slab = &mut out.rhs_slabs[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(src.slots, slab, self.num_slots, src.stride, base, active);
                gather_soa_to_slab(src.rhs, rhs_slab, self.n, src.stride, base, active);

                let mut chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    range.min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile::<SOA_SLAB_WIDTH>(
                        slab,
                        rhs_slab,
                        SOA_SLAB_WIDTH,
                        0,
                        range.min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    out.ok[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let (range_l, range_r, left_slabs) = range.split();
        let (out_l, out_r) = out.split_at_slabs(left_slabs, slab_elems, rhs_elems);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| self.par_gather_factor_and_solve_real(src, range_l, out_l, le, ls),
            |re, rs| self.par_gather_factor_and_solve_real(src, range_r, out_r, re, rs),
        );

        c_l + c_r
    }

    fn par_factor_slabs_in_place_real(
        &self,
        slabs: &mut [f64],
        ok_out: &mut [bool],
        range: SlabRange,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || range.count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..range.count {
                let s = range.start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (range.batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut slabs[local_s * slab_elems..(local_s + 1) * slab_elems];
                let chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    range.min_pivot,
                );
                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let (range_l, range_r, left_slabs) = range.split();
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (slabs_l, slabs_r) = slabs.split_at_mut(left_slabs * slab_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| self.par_factor_slabs_in_place_real(slabs_l, ok_l, range_l, le, ls),
            |re, rs| self.par_factor_slabs_in_place_real(slabs_r, ok_r, range_r, re, rs),
        );

        c_l + c_r
    }

    fn par_factor_and_solve_slabs_in_place_real(
        &self,
        out: RealFusedOut<'_>,
        range: SlabRange,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || range.count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..range.count {
                let s = range.start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (range.batch_size - base).min(SOA_SLAB_WIDTH);
                let slab = &mut out.slabs[local_s * slab_elems..(local_s + 1) * slab_elems];
                let rhs_slab = &mut out.rhs_slabs[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let mut chunk_ok = self.factor_tile_masked::<SOA_SLAB_WIDTH>(
                    slab,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    range.min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile::<SOA_SLAB_WIDTH>(
                        slab,
                        rhs_slab,
                        SOA_SLAB_WIDTH,
                        0,
                        range.min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    out.ok[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let (range_l, range_r, left_slabs) = range.split();
        let (out_l, out_r) = out.split_at_slabs(left_slabs, slab_elems, rhs_elems);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| self.par_factor_and_solve_slabs_in_place_real(out_l, range_l, le, ls),
            |re, rs| self.par_factor_and_solve_slabs_in_place_real(out_r, range_r, re, rs),
        );

        c_l + c_r
    }
}
