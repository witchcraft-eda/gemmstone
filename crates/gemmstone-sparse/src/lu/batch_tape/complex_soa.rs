//! Sequential planar-SoA complex (`Complex<f64>`) taped LU factorization and triangular
//! solves (`NoTrans` / `Trans` / `ConjTrans`), plus SIMD tile and strided kernels.

use gemmstone_core::{ConjTrans, SolveError};

use super::helpers::{
    complex_div_checked, complex_pivot_inv, validate_min_pivot, validate_single_vec_soa,
    validate_slots_soa,
};
use super::{BatchRefactorTape, SOA_TILE, SOA_TILE_WIDE, U_ROW_CACHE_CAP};

impl BatchRefactorTape {
    /// Factor `batch_size` complex matrices in place in planar-SoA layout
    /// (`slots_re[slot * stride + lane]`, `slots_im[slot * stride + lane]`) using 16/8-wide
    /// cache-line SIMD tiles.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots_re`/`slots_im` is too
    /// short, or `ok_lanes.len() < batch_size`, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_soa_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let chunk_ok = self.factor_tile_complex::<SOA_TILE_WIDE>(
                slots_re,
                slots_im,
                stride,
                base,
                SOA_TILE_WIDE,
                min_pivot,
            );

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let chunk_ok = self.factor_tile_complex::<SOA_TILE>(
                slots_re, slots_im, stride, base, SOA_TILE, min_pivot,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided_complex(slots_re, slots_im, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `L U z = rhs_piv` in place for `batch_size` complex lanes in planar-SoA layout.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size` or any slot, RHS, or status
    /// slice is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_complex(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let mut chunk_ok = [true; SOA_TILE_WIDE];
            self.solve_tile_complex::<SOA_TILE_WIDE>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let mut chunk_ok = [true; SOA_TILE];
            self.solve_tile_complex::<SOA_TILE>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided_complex(
                slots_re, slots_im, rhs_re, rhs_im, stride, base, min_pivot,
            );
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `op(L U) z = rhs_piv` in place for `batch_size` complex lanes in planar-SoA layout
    /// with **zero heap allocations**, reusing the existing taped `L` and `U` factors.
    ///
    /// - [`ConjTrans::NoTrans`]: solves `L U z = rhs_piv` (`rhs_piv = P b`, `x = Q z`).
    /// - [`ConjTrans::Trans`]: solves `Uᵀ Lᵀ y = rhs_piv` (`rhs_piv = Qᵀ b`, `x = Pᵀ y`).
    /// - [`ConjTrans::ConjTrans`]: solves `Uᴴ Lᴴ y = rhs_piv` (`rhs_piv = Qᵀ b`, `x = Pᵀ y`).
    ///
    /// Pair with [`Self::permute_rhs_soa_complex_trans`] and
    /// [`Self::unpermute_sol_soa_complex_trans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size` or any slot, RHS, or status
    /// slice is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_complex_trans(
        &self,
        mode: ConjTrans,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        match mode {
            ConjTrans::NoTrans => self.solve_pivoted_soa_complex(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            ),
            ConjTrans::Trans => self.solve_pivoted_soa_complex_trans_impl::<false>(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            ),
            ConjTrans::ConjTrans => self.solve_pivoted_soa_complex_trans_impl::<true>(
                slots_re, slots_im, rhs_re, rhs_im, batch_size, stride, min_pivot, ok_lanes,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_pivoted_soa_complex_trans_impl<const CONJ: bool>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let mut chunk_ok = [true; SOA_TILE_WIDE];
            self.solve_tile_complex_trans::<SOA_TILE_WIDE, CONJ>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let mut chunk_ok = [true; SOA_TILE];
            self.solve_tile_complex_trans::<SOA_TILE, CONJ>(
                slots_re,
                slots_im,
                rhs_re,
                rhs_im,
                stride,
                base,
                min_pivot,
                &mut chunk_ok,
            );

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided_complex_trans::<CONJ>(
                slots_re, slots_im, rhs_re, rhs_im, stride, base, min_pivot,
            );
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Fused planar-SoA complex factorization + pivoted triangular solve over `batch_size` lanes.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size` or any slot, RHS, or status
    /// slice is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn factor_and_solve_pivoted_soa_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots_re.len().min(slots_im.len()),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_re.len().min(rhs_im.len()))?;

        if batch_size == 0 {
            return Ok(0);
        }

        if self.n == 0 {
            ok_lanes[..batch_size].fill(true);
            return Ok(batch_size);
        }

        let mut ok_count = 0usize;
        let mut base = 0usize;

        while base + SOA_TILE_WIDE <= batch_size {
            let mut chunk_ok = self.factor_tile_complex::<SOA_TILE_WIDE>(
                slots_re,
                slots_im,
                stride,
                base,
                SOA_TILE_WIDE,
                min_pivot,
            );

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile_complex::<SOA_TILE_WIDE>(
                    slots_re,
                    slots_im,
                    rhs_re,
                    rhs_im,
                    stride,
                    base,
                    min_pivot,
                    &mut chunk_ok,
                );
            }

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let mut chunk_ok = self.factor_tile_complex::<SOA_TILE>(
                slots_re, slots_im, stride, base, SOA_TILE, min_pivot,
            );

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile_complex::<SOA_TILE>(
                    slots_re,
                    slots_im,
                    rhs_re,
                    rhs_im,
                    stride,
                    base,
                    min_pivot,
                    &mut chunk_ok,
                );
            }

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided_complex(slots_re, slots_im, stride, base, min_pivot)
                && self.solve_lane_strided_complex(
                    slots_re, slots_im, rhs_re, rhs_im, stride, base, min_pivot,
                );
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    #[inline]
    pub(super) fn factor_tile_complex<const TILE: usize>(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        stride: usize,
        base: usize,
        active_lanes: usize,
        min_pivot: f64,
    ) -> [bool; TILE] {
        let mut ok = [false; TILE];

        for slot in ok.iter_mut().take(active_lanes.min(TILE)) {
            *slot = true;
        }

        let mut u_cache_re = [[0.0_f64; TILE]; U_ROW_CACHE_CAP];
        let mut u_cache_im = [[0.0_f64; TILE]; U_ROW_CACHE_CAP];

        for k in 0..self.n {
            let piv_off = self.diag_slots[k] as usize * stride + base;
            let mut inv_re = [0.0_f64; TILE];
            let mut inv_im = [0.0_f64; TILE];
            let mut any_ok = false;
            let piv_re: &[f64; TILE] = slots_re[piv_off..piv_off + TILE]
                .try_into()
                .expect("checked tile");
            let piv_im: &[f64; TILE] = slots_im[piv_off..piv_off + TILE]
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    if let Some((ir, ii)) = complex_pivot_inv(piv_re[j], piv_im[j], min_pivot) {
                        inv_re[j] = ir;
                        inv_im[j] = ii;
                        any_ok = true;
                    } else {
                        ok[j] = false;
                    }
                }
            }

            if !any_ok {
                return ok;
            }

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            let r_cnt = de - ds;

            if r_cnt == 0 {
                continue;
            }

            let fs = self.fma_ptr[k] as usize;
            let u_start = self.diag_slots[k] as usize + 1;
            let u_end = self.slot_row_ptr[k + 1] as usize;
            let u_len = u_end - u_start;

            let use_u_cache = r_cnt >= 2 && u_len > 0 && u_len <= U_ROW_CACHE_CAP;

            if use_u_cache {
                for (t, u_slot) in (u_start..u_end).enumerate() {
                    let u_off = u_slot * stride + base;
                    u_cache_re[t].copy_from_slice(&slots_re[u_off..u_off + TILE]);
                    u_cache_im[t].copy_from_slice(&slots_im[u_off..u_off + TILE]);
                }
            }

            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_off = op.dst_slot as usize * stride + base;
                let mut neg_l_re = [0.0_f64; TILE];
                let mut neg_l_im = [0.0_f64; TILE];

                {
                    let l_re: &mut [f64; TILE] = (&mut slots_re[l_off..l_off + TILE])
                        .try_into()
                        .expect("checked tile");
                    let l_im: &mut [f64; TILE] = (&mut slots_im[l_off..l_off + TILE])
                        .try_into()
                        .expect("checked tile");

                    for j in 0..TILE {
                        let vr = l_re[j];
                        let vi = l_im[j];
                        let qr = vr * inv_re[j] - vi * inv_im[j];
                        let qi = vr * inv_im[j] + vi * inv_re[j];
                        l_re[j] = qr;
                        l_im[j] = qi;
                        neg_l_re[j] = -qr;
                        neg_l_im[j] = -qi;
                    }
                }

                if use_u_cache {
                    for (t, fma) in self.fma_ops[fma_pos..fma_pos + u_len].iter().enumerate() {
                        let d_off = fma.dst_slot as usize * stride + base;
                        let ur = &u_cache_re[t];
                        let ui = &u_cache_im[t];
                        let dr: &mut [f64; TILE] = (&mut slots_re[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");
                        let di: &mut [f64; TILE] = (&mut slots_im[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            let tr = neg_l_re[j].mul_add(ur[j], dr[j]);
                            dr[j] = (-neg_l_im[j]).mul_add(ui[j], tr);
                            let ti = neg_l_re[j].mul_add(ui[j], di[j]);
                            di[j] = neg_l_im[j].mul_add(ur[j], ti);
                        }
                    }
                } else {
                    for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                        let u_off = fma.u_slot as usize * stride + base;
                        let d_off = fma.dst_slot as usize * stride + base;
                        let ur: [f64; TILE] = slots_re[u_off..u_off + TILE]
                            .try_into()
                            .expect("checked tile");
                        let ui: [f64; TILE] = slots_im[u_off..u_off + TILE]
                            .try_into()
                            .expect("checked tile");
                        let dr: &mut [f64; TILE] = (&mut slots_re[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");
                        let di: &mut [f64; TILE] = (&mut slots_im[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            let tr = neg_l_re[j].mul_add(ur[j], dr[j]);
                            dr[j] = (-neg_l_im[j]).mul_add(ui[j], tr);
                            let ti = neg_l_re[j].mul_add(ui[j], di[j]);
                            di[j] = neg_l_im[j].mul_add(ur[j], ti);
                        }
                    }
                }

                fma_pos += u_len;
            }
        }

        ok
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve_tile_complex<const TILE: usize>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * stride + base;
            let mut sum_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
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
            let k_off = k * stride + base;
            let mut sum_re: [f64; TILE] = rhs_re[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut sum_im: [f64; TILE] = rhs_im[k_off..k_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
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

            let d_off = self.diag_slots[k] as usize * stride + base;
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

    #[inline]
    fn factor_lane_strided_complex(
        &self,
        slots_re: &mut [f64],
        slots_im: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let piv_idx = self.diag_slots[k] as usize * stride + lane;
            let Some((ir, ii)) = complex_pivot_inv(slots_re[piv_idx], slots_im[piv_idx], min_pivot)
            else {
                return false;
            };

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;
            let fs = self.fma_ptr[k] as usize;
            let u_start = self.diag_slots[k] as usize + 1;
            let u_end = self.slot_row_ptr[k + 1] as usize;
            let u_len = u_end - u_start;
            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_idx = op.dst_slot as usize * stride + lane;
                let vr = slots_re[l_idx];
                let vi = slots_im[l_idx];
                let qr = vr * ir - vi * ii;
                let qi = vr * ii + vi * ir;
                slots_re[l_idx] = qr;
                slots_im[l_idx] = qi;
                let nlr = -qr;
                let nli = -qi;

                for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                    let u_idx = fma.u_slot as usize * stride + lane;
                    let d_idx = fma.dst_slot as usize * stride + lane;
                    let ur = slots_re[u_idx];
                    let ui = slots_im[u_idx];
                    let tr = nlr.mul_add(ur, slots_re[d_idx]);
                    slots_re[d_idx] = (-nli).mul_add(ui, tr);
                    let ti = nlr.mul_add(ui, slots_im[d_idx]);
                    slots_im[d_idx] = nli.mul_add(ur, ti);
                }

                fma_pos += u_len;
            }
        }

        true
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_lane_strided_complex(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for r in 1..self.n {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_idx = r * stride + lane;
            let mut sum_re = rhs_re[r_idx];
            let mut sum_im = rhs_im[r_idx];

            for op in &self.fwd_ops[fs..fe] {
                let s_idx = op.slot as usize * stride + lane;
                let src_idx = op.src_row as usize * stride + lane;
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
            let k_idx = k * stride + lane;
            let mut sum_re = rhs_re[k_idx];
            let mut sum_im = rhs_im[k_idx];

            for op in &self.back_ops[bs..be] {
                let s_idx = op.slot as usize * stride + lane;
                let src_idx = op.src_row as usize * stride + lane;
                let ur = slots_re[s_idx];
                let ui = slots_im[s_idx];
                let xr = rhs_re[src_idx];
                let xi = rhs_im[src_idx];
                let tr = (-ur).mul_add(xr, sum_re);
                sum_re = ui.mul_add(xi, tr);
                let ti = (-ur).mul_add(xi, sum_im);
                sum_im = (-ui).mul_add(xr, ti);
            }

            let d_idx = self.diag_slots[k] as usize * stride + lane;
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

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_tile_complex_trans<const TILE: usize, const CONJ: bool>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        // 1. Forward solve `op(U) z = w` (`op = Trans` or `ConjTrans`).
        for k in 0..self.n {
            let k_off = k * stride + base;
            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag_re: &[f64; TILE] = slots_re[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let diag_im: &[f64; TILE] = slots_im[d_off..d_off + TILE]
                .try_into()
                .expect("checked tile");
            let mut z_re = [0.0_f64; TILE];
            let mut z_im = [0.0_f64; TILE];

            {
                let dst_re: &mut [f64; TILE] = (&mut rhs_re[k_off..k_off + TILE])
                    .try_into()
                    .expect("checked tile");
                let dst_im: &mut [f64; TILE] = (&mut rhs_im[k_off..k_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    if ok[j] {
                        let di = if CONJ { -diag_im[j] } else { diag_im[j] };

                        if let Some((xr, xi)) =
                            complex_div_checked(dst_re[j], dst_im[j], diag_re[j], di, min_pivot)
                        {
                            dst_re[j] = xr;
                            dst_im[j] = xi;
                            z_re[j] = xr;
                            z_im[j] = xi;
                        } else {
                            ok[j] = false;
                            dst_re[j] = 0.0;
                            dst_im[j] = 0.0;
                        }
                    } else {
                        dst_re[j] = 0.0;
                        dst_im[j] = 0.0;
                    }
                }
            }

            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let ur: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let ui: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let dst_re: &mut [f64; TILE] = (&mut rhs_re[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");
                let dst_im: &mut [f64; TILE] = (&mut rhs_im[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                if CONJ {
                    for j in 0..TILE {
                        let tr = (-ur[j]).mul_add(z_re[j], dst_re[j]);
                        dst_re[j] = (-ui[j]).mul_add(z_im[j], tr);
                        let ti = (-ur[j]).mul_add(z_im[j], dst_im[j]);
                        dst_im[j] = ui[j].mul_add(z_re[j], ti);
                    }
                } else {
                    for j in 0..TILE {
                        let tr = (-ur[j]).mul_add(z_re[j], dst_re[j]);
                        dst_re[j] = ui[j].mul_add(z_im[j], tr);
                        let ti = (-ur[j]).mul_add(z_im[j], dst_im[j]);
                        dst_im[j] = (-ui[j]).mul_add(z_re[j], ti);
                    }
                }
            }
        }

        // 2. Unit upper-triangular backward solve `op(L) y = z`.
        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * stride + base;
            let y_re: [f64; TILE] = rhs_re[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");
            let y_im: [f64; TILE] = rhs_im[r_off..r_off + TILE]
                .try_into()
                .expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let lr: &[f64; TILE] = slots_re[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let li: &[f64; TILE] = slots_im[s_off..s_off + TILE]
                    .try_into()
                    .expect("checked tile");
                let dst_re: &mut [f64; TILE] = (&mut rhs_re[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");
                let dst_im: &mut [f64; TILE] = (&mut rhs_im[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                if CONJ {
                    for j in 0..TILE {
                        let tr = (-lr[j]).mul_add(y_re[j], dst_re[j]);
                        dst_re[j] = (-li[j]).mul_add(y_im[j], tr);
                        let ti = (-lr[j]).mul_add(y_im[j], dst_im[j]);
                        dst_im[j] = li[j].mul_add(y_re[j], ti);
                    }
                } else {
                    for j in 0..TILE {
                        let tr = (-lr[j]).mul_add(y_re[j], dst_re[j]);
                        dst_re[j] = li[j].mul_add(y_im[j], tr);
                        let ti = (-lr[j]).mul_add(y_im[j], dst_im[j]);
                        dst_im[j] = (-li[j]).mul_add(y_re[j], ti);
                    }
                }
            }
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn solve_lane_strided_complex_trans<const CONJ: bool>(
        &self,
        slots_re: &[f64],
        slots_im: &[f64],
        rhs_re: &mut [f64],
        rhs_im: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let k_idx = k * stride + lane;
            let d_idx = self.diag_slots[k] as usize * stride + lane;
            let di = if CONJ {
                -slots_im[d_idx]
            } else {
                slots_im[d_idx]
            };

            let Some((zr, zi)) =
                complex_div_checked(rhs_re[k_idx], rhs_im[k_idx], slots_re[d_idx], di, min_pivot)
            else {
                return false;
            };

            rhs_re[k_idx] = zr;
            rhs_im[k_idx] = zi;
            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let s_idx = op.slot as usize * stride + lane;
                let c_idx = op.src_row as usize * stride + lane;
                let ur = slots_re[s_idx];
                let ui = slots_im[s_idx];

                if CONJ {
                    let tr = (-ur).mul_add(zr, rhs_re[c_idx]);
                    rhs_re[c_idx] = (-ui).mul_add(zi, tr);
                    let ti = (-ur).mul_add(zi, rhs_im[c_idx]);
                    rhs_im[c_idx] = ui.mul_add(zr, ti);
                } else {
                    let tr = (-ur).mul_add(zr, rhs_re[c_idx]);
                    rhs_re[c_idx] = ui.mul_add(zi, tr);
                    let ti = (-ur).mul_add(zi, rhs_im[c_idx]);
                    rhs_im[c_idx] = (-ui).mul_add(zr, ti);
                }
            }
        }

        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_idx = r * stride + lane;
            let yr = rhs_re[r_idx];
            let yi = rhs_im[r_idx];

            for op in &self.fwd_ops[fs..fe] {
                let s_idx = op.slot as usize * stride + lane;
                let c_idx = op.src_row as usize * stride + lane;
                let lr = slots_re[s_idx];
                let li = slots_im[s_idx];

                if CONJ {
                    let tr = (-lr).mul_add(yr, rhs_re[c_idx]);
                    rhs_re[c_idx] = (-li).mul_add(yi, tr);
                    let ti = (-lr).mul_add(yi, rhs_im[c_idx]);
                    rhs_im[c_idx] = li.mul_add(yr, ti);
                } else {
                    let tr = (-lr).mul_add(yr, rhs_re[c_idx]);
                    rhs_re[c_idx] = li.mul_add(yi, tr);
                    let ti = (-lr).mul_add(yi, rhs_im[c_idx]);
                    rhs_im[c_idx] = (-li).mul_add(yr, ti);
                }
            }
        }

        true
    }
}
