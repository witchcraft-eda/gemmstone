//! Zero-allocation CPU batched apply (`apply_batch_f32` and `apply_batch_f64`) for [`BlrMatrix`].
//!
//! `apply_batch_f32` evaluates every `FP32` tile and max-abs-scaled `FP16` tile with **strict
//! IEEE `FP32` accumulation** (never `TF32`) using caller-supplied `&mut MemStack` scratch.
#![forbid(unsafe_code)]

use super::{BlrMatrix, BlrTile, BlrTilePrecision, f16_bits_to_f32};
#[cfg(not(feature = "std"))]
use gemmstone_core::Arithmetic as _;
use gemmstone_core::{LANE_ALIGN, MatrixView, MatrixViewMut, MemStack, SolveError, StackReq};

impl BlrMatrix {
    /// Exact transient scratch memory required by [`Self::apply_batch_f32`] for `batch_cols`
    /// right-hand sides (`0` heap allocations inside `apply_batch_f32`).
    #[inline]
    pub fn apply_batch_scratch_req_f32(&self, batch_cols: usize) -> StackReq {
        if batch_cols == 0 || self.nrows == 0 || self.ncols == 0 {
            return StackReq::EMPTY;
        }

        let x_req = StackReq::new_aligned::<f32>(self.ncols.saturating_mul(batch_cols), LANE_ALIGN);
        let y_req = StackReq::new_aligned::<f32>(self.nrows.saturating_mul(batch_cols), LANE_ALIGN);
        let z_req =
            StackReq::new_aligned::<f32>(self.max_rank.saturating_mul(batch_cols), LANE_ALIGN);

        x_req.and(y_req).and(z_req)
    }

    /// Exact transient scratch memory required by [`Self::apply_batch_f64`] for `batch_cols`
    /// right-hand sides (`0` heap allocations inside `apply_batch_f64`).
    #[inline]
    pub fn apply_batch_scratch_req_f64(&self, batch_cols: usize) -> StackReq {
        if batch_cols == 0 || self.nrows == 0 || self.ncols == 0 {
            return StackReq::EMPTY;
        }

        let x_req = StackReq::new_aligned::<f64>(self.ncols.saturating_mul(batch_cols), LANE_ALIGN);
        let y_req = StackReq::new_aligned::<f64>(self.nrows.saturating_mul(batch_cols), LANE_ALIGN);
        let z_req =
            StackReq::new_aligned::<f64>(self.max_rank.saturating_mul(batch_cols), LANE_ALIGN);

        x_req.and(y_req).and(z_req)
    }

    /// Compute `y = A * x` for a batch of `B = x.ncols()` vectors (`x` is `J × B`, `y` is
    /// `M × B`) using the derived mixed-precision `FP32` / scaled-`FP16` tiles with **strict
    /// `FP32` accumulation** and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.nrows() != self.ncols()` or
    /// `y.shape() != (self.nrows(), x.ncols())`, [`SolveError::InsufficientScratch`] if `stack`
    /// is smaller than [`Self::apply_batch_scratch_req_f32`], or [`SolveError::NonFinite`] if
    /// `x` contains NaN/Inf.
    pub fn apply_batch_f32(
        &self,
        x: MatrixView<'_, f32>,
        mut y: MatrixViewMut<'_, f32>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let batch = x.ncols();

        if x.nrows() != self.ncols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.ncols, batch),
                actual: x.shape(),
            });
        }

        if y.shape() != (self.nrows, batch) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, batch),
                actual: y.shape(),
            });
        }

        if batch == 0 || self.nrows == 0 {
            return Ok(());
        }

        if self.ncols == 0 {
            y.fill(0.0);
            return Ok(());
        }

        let need = self.apply_batch_scratch_req_f32(batch);

        if !stack.can_hold(need) {
            return Err(SolveError::InsufficientScratch {
                required_bytes: need.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }

        let (mut x_perm, stack) =
            stack.make_aligned_with::<f32>(self.ncols * batch, LANE_ALIGN, |_| 0.0_f32);
        let (mut y_perm, stack) =
            stack.make_aligned_with::<f32>(self.nrows * batch, LANE_ALIGN, |_| 0.0_f32);
        let (mut z_buf, _) =
            stack.make_aligned_with::<f32>(self.max_rank * batch, LANE_ALIGN, |_| 0.0_f32);

        // Gather `X` into row-major cluster-permuted layout (`J × B`).
        for (gc, &orig_c) in self.col_perm.iter().enumerate() {
            let row = &mut x_perm[gc * batch..(gc + 1) * batch];

            for (b, dst) in row.iter_mut().enumerate() {
                let v = x[(orig_c, b)];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                *dst = v;
            }
        }

        let nc = self.col_ranges.len();

        for (bi, r_range) in self.row_ranges.iter().enumerate() {
            let r0 = r_range.start;
            let m = r_range.len();

            for (bj, c_range) in self.col_ranges.iter().enumerate() {
                let c0 = c_range.start;
                let n = c_range.len();

                match &self.tiles[bi * nc + bj] {
                    BlrTile::Zero { .. } => {}
                    BlrTile::Dense(d) => match d.precision() {
                        BlrTilePrecision::Fp32 => {
                            let d_f32 = d.data_f32();

                            for lr in 0..m {
                                let d_row = &d_f32[lr * n..(lr + 1) * n];
                                let y_row = &mut y_perm[(r0 + lr) * batch..(r0 + lr + 1) * batch];

                                for (lc, &d_val) in d_row.iter().enumerate() {
                                    let x_row = &x_perm[(c0 + lc) * batch..(c0 + lc + 1) * batch];

                                    for (dst, &xv) in y_row.iter_mut().zip(x_row.iter()) {
                                        *dst = d_val.mul_add(xv, *dst);
                                    }
                                }
                            }
                        }
                        BlrTilePrecision::ScaledFp16 => {
                            let d_f16 = d.data_f16_bits();
                            let scale = d.fp16_scale();

                            for lr in 0..m {
                                let d_row = &d_f16[lr * n..(lr + 1) * n];
                                let y_row = &mut y_perm[(r0 + lr) * batch..(r0 + lr + 1) * batch];

                                for (lc, &bits) in d_row.iter().enumerate() {
                                    let d_val = f16_bits_to_f32(bits) * scale;
                                    let x_row = &x_perm[(c0 + lc) * batch..(c0 + lc + 1) * batch];

                                    for (dst, &xv) in y_row.iter_mut().zip(x_row.iter()) {
                                        *dst = d_val.mul_add(xv, *dst);
                                    }
                                }
                            }
                        }
                    },
                    BlrTile::LowRank(lr_tile) => {
                        let rank = lr_tile.rank();

                        if rank == 0 {
                            continue;
                        }

                        let z = &mut z_buf[..rank * batch];
                        z.fill(0.0_f32);

                        match lr_tile.precision() {
                            BlrTilePrecision::Fp32 => {
                                let v_f32 = lr_tile.v_scaled_f32();
                                let u_f32 = lr_tile.u_f32();

                                // Step 1: `Z = V_scaled^T * X_tile` (`rank × B`, strictly FP32).
                                for lc in 0..n {
                                    let v_row = &v_f32[lc * rank..(lc + 1) * rank];
                                    let x_row = &x_perm[(c0 + lc) * batch..(c0 + lc + 1) * batch];

                                    for (q, &vq) in v_row.iter().enumerate() {
                                        let z_row = &mut z[q * batch..(q + 1) * batch];

                                        for (dst, &xv) in z_row.iter_mut().zip(x_row.iter()) {
                                            *dst = vq.mul_add(xv, *dst);
                                        }
                                    }
                                }

                                // Step 2: `Y_tile += U * Z` (`m × B`, strictly FP32).
                                for lr in 0..m {
                                    let u_row = &u_f32[lr * rank..(lr + 1) * rank];
                                    let y_row =
                                        &mut y_perm[(r0 + lr) * batch..(r0 + lr + 1) * batch];

                                    for (q, &uq) in u_row.iter().enumerate() {
                                        let z_row = &z[q * batch..(q + 1) * batch];

                                        for (dst, &zv) in y_row.iter_mut().zip(z_row.iter()) {
                                            *dst = uq.mul_add(zv, *dst);
                                        }
                                    }
                                }
                            }
                            BlrTilePrecision::ScaledFp16 => {
                                let v_f16 = lr_tile.v_scaled_f16_bits();
                                let u_f16 = lr_tile.u_f16_bits();
                                let scale = lr_tile.fp16_scale();

                                // Step 1: `Z = (V_hat^T * X_tile) * fp16_scale` (strictly FP32).
                                for lc in 0..n {
                                    let v_row = &v_f16[lc * rank..(lc + 1) * rank];
                                    let x_row = &x_perm[(c0 + lc) * batch..(c0 + lc + 1) * batch];

                                    for (q, &bits) in v_row.iter().enumerate() {
                                        let vq = f16_bits_to_f32(bits);
                                        let z_row = &mut z[q * batch..(q + 1) * batch];

                                        for (dst, &xv) in z_row.iter_mut().zip(x_row.iter()) {
                                            *dst = vq.mul_add(xv, *dst);
                                        }
                                    }
                                }

                                for val in z.iter_mut() {
                                    *val *= scale;
                                }

                                // Step 2: `Y_tile += U_hat * Z` (strictly FP32).
                                for lr in 0..m {
                                    let u_row = &u_f16[lr * rank..(lr + 1) * rank];
                                    let y_row =
                                        &mut y_perm[(r0 + lr) * batch..(r0 + lr + 1) * batch];

                                    for (q, &bits) in u_row.iter().enumerate() {
                                        let uq = f16_bits_to_f32(bits);
                                        let z_row = &z[q * batch..(q + 1) * batch];

                                        for (dst, &zv) in y_row.iter_mut().zip(z_row.iter()) {
                                            *dst = uq.mul_add(zv, *dst);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Scatter `Y_perm` back into original row ordering.
        for (gr, &orig_r) in self.row_perm.iter().enumerate() {
            let src = &y_perm[gr * batch..(gr + 1) * batch];

            for (b, &v) in src.iter().enumerate() {
                y[(orig_r, b)] = v;
            }
        }

        Ok(())
    }

    /// Compute `y = A * x` in full `FP64` precision for a batch of `B = x.ncols()` vectors
    /// (`x` is `J × B`, `y` is `M × B`) with **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.nrows() != self.ncols()` or
    /// `y.shape() != (self.nrows(), x.ncols())`, [`SolveError::InsufficientScratch`] if `stack`
    /// is smaller than [`Self::apply_batch_scratch_req_f64`], or [`SolveError::NonFinite`] if
    /// `x` contains NaN/Inf.
    pub fn apply_batch_f64(
        &self,
        x: MatrixView<'_, f64>,
        mut y: MatrixViewMut<'_, f64>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let batch = x.ncols();

        if x.nrows() != self.ncols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.ncols, batch),
                actual: x.shape(),
            });
        }

        if y.shape() != (self.nrows, batch) {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, batch),
                actual: y.shape(),
            });
        }

        if batch == 0 || self.nrows == 0 {
            return Ok(());
        }

        if self.ncols == 0 {
            y.fill(0.0);
            return Ok(());
        }

        let need = self.apply_batch_scratch_req_f64(batch);

        if !stack.can_hold(need) {
            return Err(SolveError::InsufficientScratch {
                required_bytes: need.size_bytes(),
                available_bytes: stack.len_bytes(),
            });
        }

        let (mut x_perm, stack) =
            stack.make_aligned_with::<f64>(self.ncols * batch, LANE_ALIGN, |_| 0.0_f64);
        let (mut y_perm, stack) =
            stack.make_aligned_with::<f64>(self.nrows * batch, LANE_ALIGN, |_| 0.0_f64);
        let (mut z_buf, _) =
            stack.make_aligned_with::<f64>(self.max_rank * batch, LANE_ALIGN, |_| 0.0_f64);

        for (gc, &orig_c) in self.col_perm.iter().enumerate() {
            let row = &mut x_perm[gc * batch..(gc + 1) * batch];

            for (b, dst) in row.iter_mut().enumerate() {
                let v = x[(orig_c, b)];

                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                *dst = v;
            }
        }

        let nc = self.col_ranges.len();

        for (bi, r_range) in self.row_ranges.iter().enumerate() {
            let r0 = r_range.start;
            let m = r_range.len();

            for (bj, c_range) in self.col_ranges.iter().enumerate() {
                let c0 = c_range.start;
                let n = c_range.len();

                match &self.tiles[bi * nc + bj] {
                    BlrTile::Zero { .. } => {}
                    BlrTile::Dense(d) => {
                        let dv = d.as_view_f64();

                        for lr in 0..m {
                            let y_row = &mut y_perm[(r0 + lr) * batch..(r0 + lr + 1) * batch];

                            for lc in 0..n {
                                let d_val = dv[(lr, lc)];
                                let x_row = &x_perm[(c0 + lc) * batch..(c0 + lc + 1) * batch];

                                for (dst, &xv) in y_row.iter_mut().zip(x_row.iter()) {
                                    *dst = d_val.mul_add(xv, *dst);
                                }
                            }
                        }
                    }
                    BlrTile::LowRank(lr_tile) => {
                        let rank = lr_tile.rank();

                        if rank == 0 {
                            continue;
                        }

                        let u = lr_tile.u_f64();
                        let v = lr_tile.v_f64();
                        let svs = lr_tile.singular_values();
                        let z = &mut z_buf[..rank * batch];
                        z.fill(0.0_f64);

                        for lc in 0..n {
                            let x_row = &x_perm[(c0 + lc) * batch..(c0 + lc + 1) * batch];

                            for (q, &sq) in svs.iter().enumerate() {
                                let vq = v[(lc, q)] * sq;
                                let z_row = &mut z[q * batch..(q + 1) * batch];

                                for (dst, &xv) in z_row.iter_mut().zip(x_row.iter()) {
                                    *dst = vq.mul_add(xv, *dst);
                                }
                            }
                        }

                        for lr in 0..m {
                            let y_row = &mut y_perm[(r0 + lr) * batch..(r0 + lr + 1) * batch];

                            for q in 0..rank {
                                let uq = u[(lr, q)];
                                let z_row = &z[q * batch..(q + 1) * batch];

                                for (dst, &zv) in y_row.iter_mut().zip(z_row.iter()) {
                                    *dst = uq.mul_add(zv, *dst);
                                }
                            }
                        }
                    }
                }
            }
        }

        for (gr, &orig_r) in self.row_perm.iter().enumerate() {
            let src = &y_perm[gr * batch..(gr + 1) * batch];

            for (b, &v) in src.iter().enumerate() {
                y[(orig_r, b)] = v;
            }
        }

        Ok(())
    }
}
