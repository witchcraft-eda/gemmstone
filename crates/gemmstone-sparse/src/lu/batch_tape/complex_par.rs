//! Parallel `Executor::join` planar-SoA and zero-copy L1-slab complex (`Complex<f64>`)
//! taped LU factorization, triangular solve, and scratch-requirement helpers.

use gemmstone_core::{Executor, LANE_ALIGN, MemStack, Scratch, SolveError, StackReq};

use super::helpers::{
    PlanarSlice, PlanarSliceMut, ScatterSpec, SlabRange, SoaTileCursor, complex_div_checked,
    gather_soa_to_slab, par_scatter_slabs_to_soa, validate_min_pivot, validate_single_vec_soa,
    validate_slots_soa,
};
use super::{BatchRefactorTape, SOA_SLAB_WIDTH};

/// Read-only planar-SoA complex slot slices paired with their row stride.
#[derive(Clone, Copy)]
struct ComplexSoaSlots<'a> {
    slots: PlanarSlice<'a>,
    stride: usize,
}

/// Read-only planar-SoA complex `(slots, rhs)` slices sharing one row stride.
#[derive(Clone, Copy)]
struct ComplexSoaPair<'a> {
    slots: PlanarSlice<'a>,
    rhs: PlanarSlice<'a>,
    stride: usize,
}

/// Mutable planar L1-slab outputs and lane status mask for fused complex factor + solve.
struct ComplexFusedOut<'a> {
    slabs: PlanarSliceMut<'a>,
    rhs_slabs: PlanarSliceMut<'a>,
    ok: &'a mut [bool],
}

impl ComplexFusedOut<'_> {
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
    /// Scratch required for [`Self::factor_soa_complex_with_executor`].
    pub fn factor_soa_complex_scratch_req(
        &self,
        batch_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let one = self.factor_soa_scratch_req(batch_size, exec);
        one.and(one)
    }

    /// Scratch required for [`Self::solve_pivoted_soa_complex_with_executor`].
    pub fn solve_soa_complex_scratch_req(&self, batch_size: usize, exec: Executor<'_>) -> StackReq {
        let one = self.solve_soa_scratch_req(batch_size, exec);
        one.and(one)
    }

    /// Scratch required for [`Self::factor_and_solve_pivoted_soa_complex_with_executor`].
    pub fn factor_and_solve_soa_complex_scratch_req(
        &self,
        batch_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let one = self.factor_and_solve_soa_scratch_req(batch_size, exec);
        one.and(one)
    }

    /// Parallel `Executor::join` planar-SoA complex factorization producing bit-identical results
    /// to [`Self::factor_soa_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride`,
    /// `slots_re`/`slots_im`, or `ok_lanes` is too small, [`SolveError::OutOfRange`] on size
    /// overflow, or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_soa_complex_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_soa_complex_with_executor<'s>(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self
                .factor_soa_complex(slots_re, slots_im, batch_size, stride, min_pivot, ok_lanes);
        }

        let mut scratch = scratch.into();
        let req = self.factor_soa_complex_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let len = self.slab_slots_len(batch_size);
        let (mut slab_re, stack) = stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);
        let (mut slab_im, sub_stack) = stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_factor_complex(
            ComplexSoaSlots {
                slots: PlanarSlice {
                    re: slots_re,
                    im: slots_im,
                },
                stride,
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            PlanarSliceMut {
                re: &mut slab_re,
                im: &mut slab_im,
            },
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        let scatter_slots = ScatterSpec {
            total_rows: self.num_slots,
            batch_size,
            stride,
            num_slabs,
        };
        par_scatter_slabs_to_soa(
            &slab_re,
            slots_re,
            0,
            self.num_slots,
            scatter_slots,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &slab_im,
            slots_im,
            0,
            self.num_slots,
            scatter_slots,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` planar-SoA complex pivoted solve producing bit-identical results
    /// to [`Self::solve_pivoted_soa_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride` or
    /// any slot, RHS, or status slice is too small, [`SolveError::OutOfRange`] on size overflow,
    /// or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::solve_soa_complex_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_complex_with_executor<'s>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.solve_pivoted_soa_complex(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            );
        }

        let mut scratch = scratch.into();
        let req = self.solve_soa_complex_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let len = self.slab_rhs_len(batch_size);
        let (mut rhs_slabs_re, stack) = stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs_im, sub_stack) =
            stack.make_aligned_with::<f64>(len, LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_and_solve_complex(
            ComplexSoaPair {
                slots: PlanarSlice {
                    re: slots_re,
                    im: slots_im,
                },
                rhs: PlanarSlice {
                    re: rhs_re,
                    im: rhs_im,
                },
                stride,
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            PlanarSliceMut {
                re: &mut rhs_slabs_re,
                im: &mut rhs_slabs_im,
            },
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        let scatter_rhs = ScatterSpec {
            total_rows: self.n,
            batch_size,
            stride,
            num_slabs,
        };
        par_scatter_slabs_to_soa(
            &rhs_slabs_re,
            rhs_re,
            0,
            self.n,
            scatter_rhs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_im,
            rhs_im,
            0,
            self.n,
            scatter_rhs,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Parallel `Executor::join` fused planar-SoA complex factorization + pivoted solve producing
    /// bit-identical results to [`Self::factor_and_solve_pivoted_soa_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, [`SolveError::DimensionMismatch`] if `stride` or
    /// any slot, RHS, or status slice is too small, [`SolveError::OutOfRange`] on size overflow,
    /// or [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::factor_and_solve_soa_complex_scratch_req`].
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_soa_complex_with_executor<'s>(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if exec.lanes() <= 1 || batch_size < SOA_SLAB_WIDTH * 2 || self.n == 0 {
            return self.factor_and_solve_pivoted_soa_complex(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            );
        }

        let mut scratch = scratch.into();
        let req = self.factor_and_solve_soa_complex_scratch_req(batch_size, exec);
        let stack = scratch.try_as_stack(req)?;
        let s_len = self.slab_slots_len(batch_size);
        let r_len = self.slab_rhs_len(batch_size);
        let (mut slab_re, stack) = stack.make_aligned_with::<f64>(s_len, LANE_ALIGN, |_| 0.0);
        let (mut slab_im, stack) = stack.make_aligned_with::<f64>(s_len, LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs_re, stack) = stack.make_aligned_with::<f64>(r_len, LANE_ALIGN, |_| 0.0);
        let (mut rhs_slabs_im, sub_stack) =
            stack.make_aligned_with::<f64>(r_len, LANE_ALIGN, |_| 0.0);

        let num_slabs = batch_size.div_ceil(SOA_SLAB_WIDTH);
        let ok_count = self.par_gather_factor_and_solve_complex(
            ComplexSoaPair {
                slots: PlanarSlice {
                    re: slots_re,
                    im: slots_im,
                },
                rhs: PlanarSlice {
                    re: rhs_re,
                    im: rhs_im,
                },
                stride,
            },
            SlabRange {
                start: 0,
                count: num_slabs,
                batch_size,
                min_pivot,
            },
            ComplexFusedOut {
                slabs: PlanarSliceMut {
                    re: &mut slab_re,
                    im: &mut slab_im,
                },
                rhs_slabs: PlanarSliceMut {
                    re: &mut rhs_slabs_re,
                    im: &mut rhs_slabs_im,
                },
                ok: &mut ok_lanes[..batch_size],
            },
            exec,
            sub_stack,
        );

        let scatter_slots = ScatterSpec {
            total_rows: self.num_slots,
            batch_size,
            stride,
            num_slabs,
        };
        let scatter_rhs = ScatterSpec {
            total_rows: self.n,
            batch_size,
            stride,
            num_slabs,
        };
        par_scatter_slabs_to_soa(
            &slab_re,
            slots_re,
            0,
            self.num_slots,
            scatter_slots,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &slab_im,
            slots_im,
            0,
            self.num_slots,
            scatter_slots,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_re,
            rhs_re,
            0,
            self.n,
            scatter_rhs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_im,
            rhs_im,
            0,
            self.n,
            scatter_rhs,
            exec,
            sub_stack,
        );

        Ok(ok_count)
    }

    /// Zero-copy, zero-scratch parallel fused complex factorization + pivoted solve on contiguous
    /// `SOA_SLAB_WIDTH`-wide planar L1-resident slabs.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if
    /// `min_pivot` is negative or non-finite, or [`SolveError::DimensionMismatch`] if `ok_lanes`
    /// or any planar slab slice is shorter than required for `batch_size`.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_slabs_complex_with_executor(
        &self,
        slabs_slots_re: &mut [f64],
        slabs_slots_im: &mut [f64],
        slabs_rhs_re: &mut [f64],
        slabs_rhs_im: &mut [f64],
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

        if slabs_slots_re.len() < need_slots || slabs_slots_im.len() < need_slots {
            return Err(SolveError::DimensionMismatch {
                expected: (need_slots, 1),
                actual: (slabs_slots_re.len().min(slabs_slots_im.len()), 1),
            });
        }

        if slabs_rhs_re.len() < need_rhs || slabs_rhs_im.len() < need_rhs {
            return Err(SolveError::DimensionMismatch {
                expected: (need_rhs, 1),
                actual: (slabs_rhs_re.len().min(slabs_rhs_im.len()), 1),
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
        Ok(self.par_factor_and_solve_slabs_in_place_complex(
            ComplexFusedOut {
                slabs: PlanarSliceMut {
                    re: &mut slabs_slots_re[..need_slots],
                    im: &mut slabs_slots_im[..need_slots],
                },
                rhs_slabs: PlanarSliceMut {
                    re: &mut slabs_rhs_re[..need_rhs],
                    im: &mut slabs_rhs_im[..need_rhs],
                },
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

    fn par_gather_and_factor_complex(
        &self,
        src: ComplexSoaSlots<'_>,
        range: SlabRange,
        slabs_out: PlanarSliceMut<'_>,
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
                let s_re = &mut slabs_out.re[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_out.im[local_s * slab_elems..(local_s + 1) * slab_elems];

                gather_soa_to_slab(src.slots.re, s_re, self.num_slots, src.stride, base, active);
                gather_soa_to_slab(src.slots.im, s_im, self.num_slots, src.stride, base, active);

                let chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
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
            |le, ls| self.par_gather_and_factor_complex(src, range_l, slabs_l, ok_l, le, ls),
            |re, rs| self.par_gather_and_factor_complex(src, range_r, slabs_r, ok_r, re, rs),
        );

        c_l + c_r
    }

    fn par_gather_and_solve_complex(
        &self,
        src: ComplexSoaPair<'_>,
        range: SlabRange,
        rhs_slabs: PlanarSliceMut<'_>,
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
                let r_re = &mut rhs_slabs.re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs.im[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(src.rhs.re, r_re, self.n, src.stride, base, active);
                gather_soa_to_slab(src.rhs.im, r_im, self.n, src.stride, base, active);

                let ok_off = local_s * SOA_SLAB_WIDTH;

                if active == SOA_SLAB_WIDTH {
                    let mut chunk_ok = [true; SOA_SLAB_WIDTH];
                    self.solve_tile_complex_from_soa::<SOA_SLAB_WIDTH>(
                        src.slots,
                        PlanarSliceMut { re: r_re, im: r_im },
                        SoaTileCursor {
                            stride: src.stride,
                            base,
                            min_pivot: range.min_pivot,
                        },
                        &mut chunk_ok,
                    );

                    for j in 0..SOA_SLAB_WIDTH {
                        ok_out[ok_off + j] = chunk_ok[j];
                        ok_count += usize::from(chunk_ok[j]);
                    }
                } else {
                    let slot_src = ComplexSoaSlots {
                        slots: src.slots,
                        stride: src.stride,
                    };
                    let mut rhs_slab = PlanarSliceMut { re: r_re, im: r_im };

                    for j in 0..active {
                        let ok = self.solve_lane_complex_from_soa_into_slab(
                            slot_src,
                            rhs_slab.reborrow(),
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
        let (rhs_l, rhs_r) = rhs_slabs.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| self.par_gather_and_solve_complex(src, range_l, rhs_l, ok_l, le, ls),
            |re, rs| self.par_gather_and_solve_complex(src, range_r, rhs_r, ok_r, re, rs),
        );

        c_l + c_r
    }

    fn solve_tile_complex_from_soa<const TILE: usize>(
        &self,
        slots: PlanarSlice<'_>,
        rhs: PlanarSliceMut<'_>,
        cursor: SoaTileCursor,
        ok: &mut [bool; TILE],
    ) {
        let PlanarSlice {
            re: slots_re,
            im: slots_im,
        } = slots;
        let PlanarSliceMut {
            re: rhs_re,
            im: rhs_im,
        } = rhs;
        let SoaTileCursor {
            stride: slots_stride,
            base: slots_base,
            min_pivot,
        } = cursor;

        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * TILE;
            let mut sum_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                gemmstone_kernels::panel::fnma_slice_c64_planar(
                    &slots_re[s_off..s_off + TILE],
                    &slots_im[s_off..s_off + TILE],
                    &rhs_re[src_off..src_off + TILE],
                    &rhs_im[src_off..src_off + TILE],
                    &mut sum_re,
                    &mut sum_im,
                );
            }

            rhs_re[r_off..r_off + TILE].copy_from_slice(&sum_re);
            rhs_im[r_off..r_off + TILE].copy_from_slice(&sum_im);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * TILE;
            let mut sum_re: [f64; TILE] = rhs_re[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                gemmstone_kernels::panel::fnma_slice_c64_planar(
                    &slots_re[s_off..s_off + TILE],
                    &slots_im[s_off..s_off + TILE],
                    &rhs_re[src_off..src_off + TILE],
                    &rhs_im[src_off..src_off + TILE],
                    &mut sum_re,
                    &mut sum_im,
                );
            }

            let d_off = self.diag_slots[k] as usize * slots_stride + slots_base;
            let diag_re: &[f64; TILE] = slots_re[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let diag_im: &[f64; TILE] = slots_im[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let dst_re: &mut [f64; TILE] = (&mut rhs_re[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");
            let dst_im: &mut [f64; TILE] = (&mut rhs_im[k_off..k_off + TILE])
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    if let Some((xr, xi)) =
                        complex_div_checked(sum_re[j], sum_im[j], diag_re[j], diag_im[j], min_pivot)
                    {
                        dst_re[j] = xr;
                        dst_im[j] = xi;
                    } else {
                        ok[j] = false;
                        dst_re[j] = 0.0;
                        dst_im[j] = 0.0;
                    }
                }
            }
        }
    }

    fn solve_lane_complex_from_soa_into_slab(
        &self,
        src: ComplexSoaSlots<'_>,
        rhs: PlanarSliceMut<'_>,
        slot_lane: usize,
        local_lane: usize,
        min_pivot: f64,
    ) -> bool {
        let ComplexSoaSlots {
            slots:
                PlanarSlice {
                    re: slots_re,
                    im: slots_im,
                },
            stride: slots_stride,
        } = src;
        let PlanarSliceMut {
            re: rhs_re,
            im: rhs_im,
        } = rhs;

        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_idx = r * SOA_SLAB_WIDTH + local_lane;
            let mut sum_re = rhs_re[r_idx];
            let mut sum_im = rhs_im[r_idx];

            for op in &self.fwd_ops[fs..fe] {
                let s_idx = op.slot as usize * slots_stride + slot_lane;
                let src_idx = op.src_row as usize * SOA_SLAB_WIDTH + local_lane;
                let lr = slots_re[s_idx];
                let li = slots_im[s_idx];
                let sr = rhs_re[src_idx];
                let si = rhs_im[src_idx];
                let tr = (-lr).mul_add(sr, sum_re);
                sum_re = li.mul_add(si, tr);
                let ti = (-lr).mul_add(si, sum_im);
                sum_im = (-li).mul_add(sr, ti);
            }

            rhs_re[r_idx] = sum_re;
            rhs_im[r_idx] = sum_im;
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_idx = k * SOA_SLAB_WIDTH + local_lane;
            let mut sum_re = rhs_re[k_idx];
            let mut sum_im = rhs_im[k_idx];

            for op in &self.back_ops[bs..be] {
                let s_idx = op.slot as usize * slots_stride + slot_lane;
                let src_idx = op.src_row as usize * SOA_SLAB_WIDTH + local_lane;
                let ur = slots_re[s_idx];
                let ui = slots_im[s_idx];
                let xr = rhs_re[src_idx];
                let xi = rhs_im[src_idx];
                let tr = (-ur).mul_add(xr, sum_re);
                sum_re = ui.mul_add(xi, tr);
                let ti = (-ur).mul_add(xi, sum_im);
                sum_im = (-ui).mul_add(xr, ti);
            }

            let d_idx = self.diag_slots[k] as usize * slots_stride + slot_lane;
            let Some((xr, xi)) =
                complex_div_checked(sum_re, sum_im, slots_re[d_idx], slots_im[d_idx], min_pivot)
            else {
                return false;
            };

            rhs_re[k_idx] = xr;
            rhs_im[k_idx] = xi;
        }

        true
    }

    fn par_gather_factor_and_solve_complex(
        &self,
        src: ComplexSoaPair<'_>,
        range: SlabRange,
        out: ComplexFusedOut<'_>,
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
                let s_re = &mut out.slabs.re[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut out.slabs.im[local_s * slab_elems..(local_s + 1) * slab_elems];
                let r_re = &mut out.rhs_slabs.re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut out.rhs_slabs.im[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(src.slots.re, s_re, self.num_slots, src.stride, base, active);
                gather_soa_to_slab(src.slots.im, s_im, self.num_slots, src.stride, base, active);
                gather_soa_to_slab(src.rhs.re, r_re, self.n, src.stride, base, active);
                gather_soa_to_slab(src.rhs.im, r_im, self.n, src.stride, base, active);

                let mut chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    range.min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile_complex::<SOA_SLAB_WIDTH>(
                        PlanarSlice { re: s_re, im: s_im },
                        PlanarSliceMut { re: r_re, im: r_im },
                        SoaTileCursor {
                            stride: SOA_SLAB_WIDTH,
                            base: 0,
                            min_pivot: range.min_pivot,
                        },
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
            |le, ls| self.par_gather_factor_and_solve_complex(src, range_l, out_l, le, ls),
            |re, rs| self.par_gather_factor_and_solve_complex(src, range_r, out_r, re, rs),
        );

        c_l + c_r
    }

    fn par_factor_and_solve_slabs_in_place_complex(
        &self,
        out: ComplexFusedOut<'_>,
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
                let s_re = &mut out.slabs.re[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut out.slabs.im[local_s * slab_elems..(local_s + 1) * slab_elems];
                let r_re = &mut out.rhs_slabs.re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut out.rhs_slabs.im[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let mut chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    range.min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile_complex::<SOA_SLAB_WIDTH>(
                        PlanarSlice { re: s_re, im: s_im },
                        PlanarSliceMut { re: r_re, im: r_im },
                        SoaTileCursor {
                            stride: SOA_SLAB_WIDTH,
                            base: 0,
                            min_pivot: range.min_pivot,
                        },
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
            |le, ls| self.par_factor_and_solve_slabs_in_place_complex(out_l, range_l, le, ls),
            |re, rs| self.par_factor_and_solve_slabs_in_place_complex(out_r, range_r, re, rs),
        );

        c_l + c_r
    }
}
