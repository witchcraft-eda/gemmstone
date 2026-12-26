//! Sequential Structure-of-Arrays (`SoA`) real (`f64`) taped LU factorization and
//! triangular solves (`NoTrans` / `Trans`), plus cache-line SIMD tile and strided kernels.

use gemmstone_core::{ConjTrans, SolveError};

use super::helpers::{pivot_ok, validate_min_pivot, validate_single_vec_soa, validate_slots_soa};
use super::{BatchRefactorTape, SOA_TILE, SOA_TILE_WIDE, U_ROW_CACHE_CAP};

impl BatchRefactorTape {
    /// Factor `batch_size` matrices in place in SoA layout (`slots[slot * stride + lane]`),
    /// processing 8 lanes per L1-resident SIMD tile.
    ///
    /// Writes per-lane pivot stability into `ok_lanes[0..batch_size]` and returns the count of
    /// stable lanes. Unstable lanes (`ok_lanes[t] == false`) should fall back to full pivoting.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`,
    /// `slots.len() < self.num_slots() * stride`, or `ok_lanes.len() < batch_size`, or
    /// [`SolveError::OutOfRange`] on size overflow.
    pub fn factor_soa(
        &self,
        slots: &mut [f64],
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
            slots.len(),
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
            let chunk_ok = self.factor_tile::<SOA_TILE_WIDE>(slots, stride, base, min_pivot);

            for j in 0..SOA_TILE_WIDE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE_WIDE;
        }

        while base + SOA_TILE <= batch_size {
            let chunk_ok = self.factor_tile::<SOA_TILE>(slots, stride, base, min_pivot);

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided(slots, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `L U z = rhs_piv` in place for `batch_size` lanes in SoA layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_row * stride + lane]`), processing cache-line
    /// wide SIMD tiles (`16` / `8` lanes).
    ///
    /// Writes per-lane solve validity into `ok_lanes[0..batch_size]` and returns the count of
    /// valid lanes.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots`, `rhs_piv`, or
    /// `ok_lanes` is too short, or [`SolveError::OutOfRange`] on size overflow.
    pub fn solve_pivoted_soa(
        &self,
        slots: &[f64],
        rhs_piv: &mut [f64],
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
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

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
            self.solve_tile::<SOA_TILE_WIDE>(
                slots,
                rhs_piv,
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
            self.solve_tile::<SOA_TILE>(slots, rhs_piv, stride, base, min_pivot, &mut chunk_ok);

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.solve_lane_strided(slots, rhs_piv, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Solve `op(L U) z = rhs_piv` in place for `batch_size` real lanes in SoA layout
    /// (`slots[slot * stride + lane]`, `rhs_piv[piv_idx * stride + lane]`) with **zero heap
    /// allocations**, reusing the existing taped `L` and `U` factors.
    ///
    /// - [`ConjTrans::NoTrans`]: solves `L U z = rhs_piv` (where `rhs_piv = P b`, `x = Q z`).
    /// - [`ConjTrans::Trans`] / [`ConjTrans::ConjTrans`]: solves `Uᵀ Lᵀ y = rhs_piv` (where
    ///   `rhs_piv = Qᵀ b`, `x = Pᵀ y`).
    ///
    /// Pair with [`Self::permute_rhs_soa_trans`] and [`Self::unpermute_sol_soa_trans`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots`, `rhs_piv`, or
    /// `ok_lanes` is too short, or [`SolveError::OutOfRange`] on size overflow.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pivoted_soa_trans(
        &self,
        mode: ConjTrans,
        slots: &[f64],
        rhs_piv: &mut [f64],
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
        ok_lanes: &mut [bool],
    ) -> Result<usize, SolveError> {
        if mode == ConjTrans::NoTrans {
            return self.solve_pivoted_soa(slots, rhs_piv, batch_size, stride, min_pivot, ok_lanes);
        }

        validate_min_pivot(min_pivot)?;
        validate_slots_soa(
            self.num_slots,
            batch_size,
            stride,
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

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
            self.solve_tile_trans::<SOA_TILE_WIDE>(
                slots,
                rhs_piv,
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
            self.solve_tile_trans::<SOA_TILE>(
                slots,
                rhs_piv,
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
            let ok = self.solve_lane_strided_trans(slots, rhs_piv, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    /// Fused cache-blocked SoA factorization + pivoted triangular solve over `batch_size` lanes.
    ///
    /// Each cache-line wide SIMD tile (`16` / `8` lanes) stays L1-resident across factorization,
    /// forward substitution, and back substitution. Writes per-lane validity into
    /// `ok_lanes[0..batch_size]` and returns the number of stable lanes.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `min_pivot` is negative or non-finite,
    /// [`SolveError::DimensionMismatch`] if `stride < batch_size`, `slots`, `rhs_piv`, or
    /// `ok_lanes` is too short, or [`SolveError::OutOfRange`] on size overflow.
    pub fn factor_and_solve_pivoted_soa(
        &self,
        slots: &mut [f64],
        rhs_piv: &mut [f64],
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
            slots.len(),
            ok_lanes.len(),
        )?;
        validate_single_vec_soa(self.n, batch_size, stride, rhs_piv.len())?;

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
            let mut chunk_ok = self.factor_tile::<SOA_TILE_WIDE>(slots, stride, base, min_pivot);

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile::<SOA_TILE_WIDE>(
                    slots,
                    rhs_piv,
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
            let mut chunk_ok = self.factor_tile::<SOA_TILE>(slots, stride, base, min_pivot);

            if chunk_ok.iter().any(|&v| v) {
                self.solve_tile::<SOA_TILE>(slots, rhs_piv, stride, base, min_pivot, &mut chunk_ok);
            }

            for j in 0..SOA_TILE {
                ok_lanes[base + j] = chunk_ok[j];
                ok_count += usize::from(chunk_ok[j]);
            }

            base += SOA_TILE;
        }

        while base < batch_size {
            let ok = self.factor_lane_strided(slots, stride, base, min_pivot)
                && self.solve_lane_strided(slots, rhs_piv, stride, base, min_pivot);
            ok_lanes[base] = ok;
            ok_count += usize::from(ok);
            base += 1;
        }

        Ok(ok_count)
    }

    #[inline]
    fn factor_tile<const TILE: usize>(
        &self,
        slots: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
    ) -> [bool; TILE] {
        self.factor_tile_masked::<TILE>(slots, stride, base, TILE, min_pivot)
    }

    #[inline]
    pub(super) fn factor_tile_masked<const TILE: usize>(
        &self,
        slots: &mut [f64],
        stride: usize,
        base: usize,
        active_lanes: usize,
        min_pivot: f64,
    ) -> [bool; TILE] {
        let mut ok = [false; TILE];

        for slot in ok.iter_mut().take(active_lanes.min(TILE)) {
            *slot = true;
        }

        let mut u_cache = [[0.0_f64; TILE]; U_ROW_CACHE_CAP];

        for k in 0..self.n {
            let piv_off = self.diag_slots[k] as usize * stride + base;
            let mut inv_piv = [0.0_f64; TILE];
            let mut any_ok = false;
            let piv_slice: &[f64; TILE] = slots[piv_off..piv_off + TILE]
                .try_into()
                .expect("checked tile");

            for j in 0..TILE {
                if ok[j] {
                    let p = piv_slice[j];
                    let inv = 1.0 / p;

                    if pivot_ok(p, min_pivot) && inv.is_finite() {
                        inv_piv[j] = inv;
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
                    u_cache[t].copy_from_slice(&slots[u_off..u_off + TILE]);
                }
            }

            let mut fma_pos = fs;

            for op in &self.div_ops[ds..de] {
                let l_off = op.dst_slot as usize * stride + base;
                let mut neg_lv = [0.0_f64; TILE];

                {
                    let l_dst: &mut [f64; TILE] = (&mut slots[l_off..l_off + TILE])
                        .try_into()
                        .expect("checked tile");

                    for j in 0..TILE {
                        let lv = l_dst[j] * inv_piv[j];
                        l_dst[j] = lv;
                        neg_lv[j] = -lv;
                    }
                }

                if use_u_cache {
                    for (t, fma) in self.fma_ops[fma_pos..fma_pos + u_len].iter().enumerate() {
                        let d_off = fma.dst_slot as usize * stride + base;
                        let uv = &u_cache[t];
                        let dst: &mut [f64; TILE] = (&mut slots[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            dst[j] = neg_lv[j].mul_add(uv[j], dst[j]);
                        }
                    }
                } else {
                    for fma in &self.fma_ops[fma_pos..fma_pos + u_len] {
                        let u_off = fma.u_slot as usize * stride + base;
                        let d_off = fma.dst_slot as usize * stride + base;
                        let uv: [f64; TILE] =
                            slots[u_off..u_off + TILE].try_into().expect("checked tile");
                        let dst: &mut [f64; TILE] = (&mut slots[d_off..d_off + TILE])
                            .try_into()
                            .expect("checked tile");

                        for j in 0..TILE {
                            dst[j] = neg_lv[j].mul_add(uv[j], dst[j]);
                        }
                    }
                }

                fma_pos += u_len;
            }
        }

        ok
    }

    #[inline]
    pub(super) fn solve_tile<const TILE: usize>(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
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
            let mut sum: [f64; TILE] = rhs[r_off..r_off + TILE].try_into().expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
                let lv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let sv: &[f64; TILE] = rhs[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    sum[j] = (-lv[j]).mul_add(sv[j], sum[j]);
                }
            }

            rhs[r_off..r_off + TILE].copy_from_slice(&sum);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let k_off = k * stride + base;
            let mut sum: [f64; TILE] = rhs[k_off..k_off + TILE].try_into().expect("checked tile");

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let src_off = op.src_row as usize * stride + base;
                let uv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let xv: &[f64; TILE] = rhs[src_off..src_off + TILE]
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    sum[j] = (-uv[j]).mul_add(xv[j], sum[j]);
                }
            }

            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag: &[f64; TILE] = slots[d_off..d_off + TILE].try_into().expect("checked tile");
            let dst: &mut [f64; TILE] = (&mut rhs[k_off..k_off + TILE])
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
    fn factor_lane_strided(
        &self,
        slots: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let piv = slots[self.diag_slots[k] as usize * stride + lane];

            if !pivot_ok(piv, min_pivot) {
                return false;
            }

            let inv_piv = 1.0 / piv;

            if !inv_piv.is_finite() {
                return false;
            }

            let ds = self.div_ptr[k] as usize;
            let de = self.div_ptr[k + 1] as usize;

            for op in &self.div_ops[ds..de] {
                slots[op.dst_slot as usize * stride + lane] *= inv_piv;
            }

            let fs = self.fma_ptr[k] as usize;
            let fe = self.fma_ptr[k + 1] as usize;

            for op in &self.fma_ops[fs..fe] {
                let lv = slots[op.l_slot as usize * stride + lane];
                let uv = slots[op.u_slot as usize * stride + lane];
                let dst = &mut slots[op.dst_slot as usize * stride + lane];
                *dst = (-lv).mul_add(uv, *dst);
            }
        }

        true
    }

    #[inline]
    fn solve_lane_strided(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for op in &self.fwd_ops {
            let lv = slots[op.slot as usize * stride + lane];
            let src = rhs[op.src_row as usize * stride + lane];
            let dst = &mut rhs[op.dst_row as usize * stride + lane];
            *dst = (-lv).mul_add(src, *dst);
        }

        for step in 0..self.n {
            let k = self.n - 1 - step;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;
            let mut sum = rhs[k * stride + lane];

            for op in &self.back_ops[bs..be] {
                let uv = slots[op.slot as usize * stride + lane];
                let xv = rhs[op.src_row as usize * stride + lane];
                sum = (-uv).mul_add(xv, sum);
            }

            let diag = slots[self.diag_slots[k] as usize * stride + lane];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let xk = sum / diag;

            if !xk.is_finite() {
                return false;
            }

            rhs[k * stride + lane] = xk;
        }

        true
    }

    #[inline]
    fn solve_tile_trans<const TILE: usize>(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        base: usize,
        min_pivot: f64,
        ok: &mut [bool; TILE],
    ) {
        // 1. Forward solve `Uᵀ z = w` across `TILE` contiguous lanes.
        for k in 0..self.n {
            let k_off = k * stride + base;
            let d_off = self.diag_slots[k] as usize * stride + base;
            let diag: &[f64; TILE] = slots[d_off..d_off + TILE].try_into().expect("checked tile");
            let mut zk = [0.0_f64; TILE];

            {
                let dst: &mut [f64; TILE] = (&mut rhs[k_off..k_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    if ok[j] {
                        let d = diag[j];
                        let val = dst[j] / d;

                        if pivot_ok(d, min_pivot) && val.is_finite() {
                            dst[j] = val;
                            zk[j] = val;
                        } else {
                            ok[j] = false;
                            dst[j] = 0.0;
                            zk[j] = 0.0;
                        }
                    } else {
                        dst[j] = 0.0;
                    }
                }
            }

            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let uv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let dst: &mut [f64; TILE] = (&mut rhs[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    dst[j] = (-uv[j]).mul_add(zk[j], dst[j]);
                }
            }
        }

        // 2. Backward solve `Lᵀ y = z` across `TILE` contiguous lanes.
        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let r_off = r * stride + base;
            let yr: [f64; TILE] = rhs[r_off..r_off + TILE].try_into().expect("checked tile");

            for op in &self.fwd_ops[fs..fe] {
                let s_off = op.slot as usize * stride + base;
                let c_off = op.src_row as usize * stride + base;
                let lv: &[f64; TILE] = slots[s_off..s_off + TILE].try_into().expect("checked tile");
                let dst: &mut [f64; TILE] = (&mut rhs[c_off..c_off + TILE])
                    .try_into()
                    .expect("checked tile");

                for j in 0..TILE {
                    dst[j] = (-lv[j]).mul_add(yr[j], dst[j]);
                }
            }
        }
    }

    #[inline]
    fn solve_lane_strided_trans(
        &self,
        slots: &[f64],
        rhs: &mut [f64],
        stride: usize,
        lane: usize,
        min_pivot: f64,
    ) -> bool {
        for k in 0..self.n {
            let diag = slots[self.diag_slots[k] as usize * stride + lane];

            if !pivot_ok(diag, min_pivot) {
                return false;
            }

            let k_idx = k * stride + lane;
            let zk = rhs[k_idx] / diag;

            if !zk.is_finite() {
                return false;
            }

            rhs[k_idx] = zk;
            let step = self.n - 1 - k;
            let bs = self.back_ptr[step] as usize;
            let be = self.back_ptr[step + 1] as usize;

            for op in &self.back_ops[bs..be] {
                let uv = slots[op.slot as usize * stride + lane];
                let dst = &mut rhs[op.src_row as usize * stride + lane];
                *dst = (-uv).mul_add(zk, *dst);
            }
        }

        for r in (1..self.n).rev() {
            let fs = self.fwd_ptr[r] as usize;
            let fe = self.fwd_ptr[r + 1] as usize;

            if fs == fe {
                continue;
            }

            let yr = rhs[r * stride + lane];

            for op in &self.fwd_ops[fs..fe] {
                let lv = slots[op.slot as usize * stride + lane];
                let dst = &mut rhs[op.src_row as usize * stride + lane];
                *dst = (-lv).mul_add(yr, *dst);
            }
        }

        true
    }
}
