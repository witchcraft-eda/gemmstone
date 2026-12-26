//! Parallel `Executor::join` planar-SoA and zero-copy L1-slab complex (`Complex<f64>`)
//! taped LU factorization, triangular solve, and scratch-requirement helpers.

use gemmstone_core::{Executor, LANE_ALIGN, MemStack, Scratch, SolveError, StackReq};

use super::helpers::{
    complex_div_checked, gather_soa_to_slab, par_scatter_slabs_to_soa, validate_min_pivot,
    validate_single_vec_soa, validate_slots_soa,
};
use super::{BatchRefactorTape, SOA_SLAB_WIDTH};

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
            slots_re,
            slots_im,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut slab_re,
            &mut slab_im,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_re,
            slots_re,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &slab_im,
            slots_im,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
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
            slots_re,
            slots_im,
            rhs_re,
            rhs_im,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut rhs_slabs_re,
            &mut rhs_slabs_im,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &rhs_slabs_re,
            rhs_re,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_im,
            rhs_im,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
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
            slots_re,
            slots_im,
            rhs_re,
            rhs_im,
            stride,
            batch_size,
            min_pivot,
            0,
            num_slabs,
            &mut slab_re,
            &mut slab_im,
            &mut rhs_slabs_re,
            &mut rhs_slabs_im,
            &mut ok_lanes[..batch_size],
            exec,
            sub_stack,
        );

        par_scatter_slabs_to_soa(
            &slab_re,
            slots_re,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &slab_im,
            slots_im,
            self.num_slots,
            0,
            self.num_slots,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_re,
            rhs_re,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
            exec,
            sub_stack,
        );
        par_scatter_slabs_to_soa(
            &rhs_slabs_im,
            rhs_im,
            self.n,
            0,
            self.n,
            batch_size,
            stride,
            num_slabs,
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
            &mut slabs_slots_re[..need_slots],
            &mut slabs_slots_im[..need_slots],
            &mut slabs_rhs_re[..need_rhs],
            &mut slabs_rhs_im[..need_rhs],
            &mut ok_lanes[..batch_size],
            0,
            num_slabs,
            batch_size,
            min_pivot,
            exec,
            MemStack::new(&mut []),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_and_factor_complex(
        &self,
        slots_re_src: &[f64],
        slots_im_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        slabs_re_out: &mut [f64],
        slabs_im_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let s_re = &mut slabs_re_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_im_out[local_s * slab_elems..(local_s + 1) * slab_elems];

                gather_soa_to_slab(slots_re_src, s_re, self.num_slots, stride, base, active);
                gather_soa_to_slab(slots_im_src, s_im, self.num_slots, stride, base, active);

                let chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );
                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (re_l, re_r) = slabs_re_out.split_at_mut(left_slabs * slab_elems);
        let (im_l, im_r) = slabs_im_out.split_at_mut(left_slabs * slab_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_and_factor_complex(
                    slots_re_src,
                    slots_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start,
                    left_slabs,
                    re_l,
                    im_l,
                    ok_l,
                    le,
                    ls,
                )
            },
            |re, rs| {
                self.par_gather_and_factor_complex(
                    slots_re_src,
                    slots_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    re_r,
                    im_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_gather_and_solve_complex(
        &self,
        slots_re_src: &[f64],
        slots_im_src: &[f64],
        rhs_re_src: &[f64],
        rhs_im_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        rhs_slabs_re: &mut [f64],
        rhs_slabs_im: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let r_re = &mut rhs_slabs_re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs_im[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(rhs_re_src, r_re, self.n, stride, base, active);
                gather_soa_to_slab(rhs_im_src, r_im, self.n, stride, base, active);

                let ok_off = local_s * SOA_SLAB_WIDTH;

                if active == SOA_SLAB_WIDTH {
                    let mut chunk_ok = [true; SOA_SLAB_WIDTH];
                    self.solve_tile_complex_from_soa::<SOA_SLAB_WIDTH>(
                        slots_re_src,
                        slots_im_src,
                        r_re,
                        r_im,
                        stride,
                        base,
                        min_pivot,
                        &mut chunk_ok,
                    );

                    for j in 0..SOA_SLAB_WIDTH {
                        ok_out[ok_off + j] = chunk_ok[j];
                        ok_count += usize::from(chunk_ok[j]);
                    }
                } else {
                    for j in 0..active {
                        let ok = self.solve_lane_complex_from_soa_into_slab(
                            slots_re_src,
                            slots_im_src,
                            r_re,
                            r_im,
                            stride,
                            base + j,
                            j,
                            min_pivot,
                        );
                        ok_out[ok_off + j] = ok;
                        ok_count += usize::from(ok);
                    }
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (re_l, re_r) = rhs_slabs_re.split_at_mut(left_slabs * rhs_elems);
        let (im_l, im_r) = rhs_slabs_im.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start,
                    left_slabs,
                    re_l,
                    im_l,
                    ok_l,
                    le,
                    ls,
                )
            },
            |re, rs| {
                self.par_gather_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    re_r,
                    im_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_tile_complex_from_soa<const TILE: usize>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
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
            let mut sum_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * slots_stride + slots_base;
                let src_off = op.src_row as usize * TILE;
                let lr: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let li: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let sr: &[f64; TILE] = rhs_re[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let si: &[f64; TILE] = rhs_im[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    let tr = (-lr[j]).mul_add(sr[j], sum_re[j]);
                    sum_re[j] = li[j].mul_add(si[j], tr);
                    let ti = (-lr[j]).mul_add(si[j], sum_im[j]);
                    sum_im[j] = (-li[j]).mul_add(sr[j], ti);
                }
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
                let ur: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let ui: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let xr: &[f64; TILE] = rhs_re[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let xi: &[f64; TILE] = rhs_im[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    let tr = (-ur[j]).mul_add(xr[j], sum_re[j]);
                    sum_re[j] = ui[j].mul_add(xi[j], tr);
                    let ti = (-ur[j]).mul_add(xi[j], sum_im[j]);
                    sum_im[j] = (-ui[j]).mul_add(xr[j], ti);
                }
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

    #[allow(clippy::too_many_arguments)]
    fn solve_lane_complex_from_soa_into_slab(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        slots_stride: usize,
        slot_lane: usize,
        local_lane: usize,
        min_pivot: f64,
    ) -> bool {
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

    #[allow(clippy::too_many_arguments)]
    fn par_gather_factor_and_solve_complex(
        &self,
        slots_re_src: &[f64],
        slots_im_src: &[f64],
        rhs_re_src: &[f64],
        rhs_im_src: &[f64],
        stride: usize,
        batch_size: usize,
        min_pivot: f64,
        slab_start: usize,
        slab_count: usize,
        slabs_re_out: &mut [f64],
        slabs_im_out: &mut [f64],
        rhs_slabs_re_out: &mut [f64],
        rhs_slabs_im_out: &mut [f64],
        ok_out: &mut [bool],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let s_re = &mut slabs_re_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_im_out[local_s * slab_elems..(local_s + 1) * slab_elems];
                let r_re = &mut rhs_slabs_re_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs_im_out[local_s * rhs_elems..(local_s + 1) * rhs_elems];

                gather_soa_to_slab(slots_re_src, s_re, self.num_slots, stride, base, active);
                gather_soa_to_slab(slots_im_src, s_im, self.num_slots, stride, base, active);
                gather_soa_to_slab(rhs_re_src, r_re, self.n, stride, base, active);
                gather_soa_to_slab(rhs_im_src, r_im, self.n, stride, base, active);

                let mut chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile_complex::<SOA_SLAB_WIDTH>(
                        s_re,
                        s_im,
                        r_re,
                        r_im,
                        SOA_SLAB_WIDTH,
                        0,
                        min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (sre_l, sre_r) = slabs_re_out.split_at_mut(left_slabs * slab_elems);
        let (sim_l, sim_r) = slabs_im_out.split_at_mut(left_slabs * slab_elems);
        let (rre_l, rre_r) = rhs_slabs_re_out.split_at_mut(left_slabs * rhs_elems);
        let (rim_l, rim_r) = rhs_slabs_im_out.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_gather_factor_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start,
                    left_slabs,
                    sre_l,
                    sim_l,
                    rre_l,
                    rim_l,
                    ok_l,
                    le,
                    ls,
                )
            },
            |re, rs| {
                self.par_gather_factor_and_solve_complex(
                    slots_re_src,
                    slots_im_src,
                    rhs_re_src,
                    rhs_im_src,
                    stride,
                    batch_size,
                    min_pivot,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    sre_r,
                    sim_r,
                    rre_r,
                    rim_r,
                    ok_r,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }

    #[allow(clippy::too_many_arguments)]
    fn par_factor_and_solve_slabs_in_place_complex(
        &self,
        slabs_re: &mut [f64],
        slabs_im: &mut [f64],
        rhs_slabs_re: &mut [f64],
        rhs_slabs_im: &mut [f64],
        ok_out: &mut [bool],
        slab_start: usize,
        slab_count: usize,
        batch_size: usize,
        min_pivot: f64,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> usize {
        let slab_elems = self.num_slots * SOA_SLAB_WIDTH;
        let rhs_elems = self.n * SOA_SLAB_WIDTH;

        if exec.lanes() <= 1 || slab_count <= 1 {
            let mut ok_count = 0usize;

            for local_s in 0..slab_count {
                let s = slab_start + local_s;
                let base = s * SOA_SLAB_WIDTH;
                let active = (batch_size - base).min(SOA_SLAB_WIDTH);
                let s_re = &mut slabs_re[local_s * slab_elems..(local_s + 1) * slab_elems];
                let s_im = &mut slabs_im[local_s * slab_elems..(local_s + 1) * slab_elems];
                let r_re = &mut rhs_slabs_re[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let r_im = &mut rhs_slabs_im[local_s * rhs_elems..(local_s + 1) * rhs_elems];
                let mut chunk_ok = self.factor_tile_complex::<SOA_SLAB_WIDTH>(
                    s_re,
                    s_im,
                    SOA_SLAB_WIDTH,
                    0,
                    active,
                    min_pivot,
                );

                if chunk_ok.iter().any(|&v| v) {
                    self.solve_tile_complex::<SOA_SLAB_WIDTH>(
                        s_re,
                        s_im,
                        r_re,
                        r_im,
                        SOA_SLAB_WIDTH,
                        0,
                        min_pivot,
                        &mut chunk_ok,
                    );
                }

                let ok_off = local_s * SOA_SLAB_WIDTH;

                for j in 0..active {
                    ok_out[ok_off + j] = chunk_ok[j];
                    ok_count += usize::from(chunk_ok[j]);
                }
            }

            return ok_count;
        }

        let left_slabs = slab_count / 2;
        let left_lanes = (left_slabs * SOA_SLAB_WIDTH).min(ok_out.len());
        let (sre_l, sre_r) = slabs_re.split_at_mut(left_slabs * slab_elems);
        let (sim_l, sim_r) = slabs_im.split_at_mut(left_slabs * slab_elems);
        let (rre_l, rre_r) = rhs_slabs_re.split_at_mut(left_slabs * rhs_elems);
        let (rim_l, rim_r) = rhs_slabs_im.split_at_mut(left_slabs * rhs_elems);
        let (ok_l, ok_r) = ok_out.split_at_mut(left_lanes);
        let (c_l, c_r) = exec.join(
            stack,
            |le, ls| {
                self.par_factor_and_solve_slabs_in_place_complex(
                    sre_l, sim_l, rre_l, rim_l, ok_l, slab_start, left_slabs, batch_size,
                    min_pivot, le, ls,
                )
            },
            |re, rs| {
                self.par_factor_and_solve_slabs_in_place_complex(
                    sre_r,
                    sim_r,
                    rre_r,
                    rim_r,
                    ok_r,
                    slab_start + left_slabs,
                    slab_count - left_slabs,
                    batch_size,
                    min_pivot,
                    re,
                    rs,
                )
            },
        );
        c_l + c_r
    }
}
