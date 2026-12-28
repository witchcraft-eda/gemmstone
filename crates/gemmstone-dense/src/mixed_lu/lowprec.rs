use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::trsm::{trsm, trsm_scratch_req};
use gemmstone_core::{
    Arithmetic, Complex, Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    StackReq,
};
use gemmstone_kernels::{
    Accum, LowPrecFormat, bf16_bits_to_f32, f16_bits_to_f32, f32_to_bf16_bits, f32_to_f16_bits,
    f64_to_bf16_bits, f64_to_f16_bits, gemm_lowprec_to_f32,
};

/// Tile edge for complex low-precision Schur complement buffers (`256` matches Apple Silicon SME2
/// `LOWPREC_NC = 256` strip width while keeping scratch bounded on very large matrices; real
/// matrices update `a22` directly at full matrix width with zero tile buffer).
const COMPLEX_LOWPREC_TILE: usize = 256;

mod sealed {
    use super::*;

    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for gemmstone_core::Complex<f64> {}

    /// Internal low-precision Schur complement dispatch for `f32` (direct full-width `Accum::Add`
    /// onto `a22`) and `Complex<f32>` (256-wide SME2-aligned column-major tiles).
    pub trait LowPrecInner: KernelScalar<Real = f32> {
        fn lowprec_schur_scratch_req(rem: usize, nb: usize) -> StackReq;

        fn lowprec_schur_update(
            format: LowPrecFormat,
            l21: MatrixViewMut<'_, Self>,
            u12: MatrixViewMut<'_, Self>,
            a22: MatrixViewMut<'_, Self>,
            exec: Executor<'_>,
            stack: &mut MemStack,
        ) -> Result<(), SolveError>;
    }

    impl LowPrecInner for f32 {
        fn lowprec_schur_scratch_req(rem: usize, nb: usize) -> StackReq {
            let panel_elems = rem.saturating_mul(nb);

            StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
        }

        fn lowprec_schur_update(
            format: LowPrecFormat,
            mut l21: MatrixViewMut<'_, f32>,
            mut u12: MatrixViewMut<'_, f32>,
            mut a22: MatrixViewMut<'_, f32>,
            exec: Executor<'_>,
            stack: &mut MemStack,
        ) -> Result<(), SolveError> {
            let (rem, kb) = l21.shape();
            let (mut l_bits, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
            let (mut u_bits, _) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);

            for k in 0..kb {
                let col_off = k * rem;

                for i in 0..rem {
                    let bits = encode_f32_lowprec(l21[(i, k)], format);
                    let q = decode_lowprec_f32(bits, format);

                    if !q.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    l_bits[col_off + i] = bits;
                    l21[(i, k)] = q;
                }
            }

            for j in 0..rem {
                let col_off = j * kb;

                for k in 0..kb {
                    let bits = encode_f32_lowprec(u12[(k, j)], format);
                    let q = decode_lowprec_f32(bits, format);

                    if !q.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    u_bits[col_off + k] = bits;
                    u12[(k, j)] = q;
                }
            }

            let l_view = MatrixView::from_col_major(&l_bits, rem, kb)?;
            let u_view = MatrixView::from_col_major(&u_bits, kb, rem)?;

            // Full-width direct `Accum::Add` into trailing `a22` so Apple Silicon SME2
            // `FMOPA`/`BFMOPA` runs at full matrix width with zero temporary `c_tile` copy.
            gemm_lowprec_to_f32(
                format,
                l_view,
                u_view,
                a22.reborrow(),
                Accum::Add,
                -1.0_f32,
                exec,
            )?;

            for j in 0..rem {
                let col = a22.as_view().column(j)?;

                if let Some(slice) = col.as_slice() {
                    if slice.iter().any(|v| !v.is_finite()) {
                        return Err(SolveError::OutOfRange);
                    }
                } else {
                    for i in 0..rem {
                        if !col[i].is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                    }
                }
            }

            Ok(())
        }
    }

    impl LowPrecInner for Complex<f32> {
        fn lowprec_schur_scratch_req(rem: usize, nb: usize) -> StackReq {
            let panel_elems = rem.saturating_mul(nb);
            let tile = rem.min(COMPLEX_LOWPREC_TILE);
            let tile_elems = tile.saturating_mul(tile);

            StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN)
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<u16>(panel_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
                .and(StackReq::new_aligned::<f32>(tile_elems, LANE_ALIGN))
        }

        fn lowprec_schur_update(
            format: LowPrecFormat,
            mut l21: MatrixViewMut<'_, Complex<f32>>,
            mut u12: MatrixViewMut<'_, Complex<f32>>,
            mut a22: MatrixViewMut<'_, Complex<f32>>,
            exec: Executor<'_>,
            stack: &mut MemStack,
        ) -> Result<(), SolveError> {
            let (rem, kb) = l21.shape();
            let tile = rem.min(COMPLEX_LOWPREC_TILE);

            let (mut l_re, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
            let (mut l_im, stack) = stack.make_aligned_with::<u16>(rem * kb, LANE_ALIGN, |_| 0);
            let (mut u_re, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
            let (mut u_im, stack) = stack.make_aligned_with::<u16>(kb * rem, LANE_ALIGN, |_| 0);
            let (mut c_re, stack) =
                stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);
            let (mut c_im, _) = stack.make_aligned_with::<f32>(tile * tile, LANE_ALIGN, |_| 0.0);

            for k in 0..kb {
                let col_off = k * rem;

                for i in 0..rem {
                    let v = l21[(i, k)];
                    let rb = encode_f32_lowprec(v.re, format);
                    let ib = encode_f32_lowprec(v.im, format);
                    let rq = decode_lowprec_f32(rb, format);
                    let iq = decode_lowprec_f32(ib, format);

                    if !rq.is_finite() || !iq.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    l_re[col_off + i] = rb;
                    l_im[col_off + i] = ib;
                    l21[(i, k)] = Complex::from_cartesian(rq, iq);
                }
            }

            for j in 0..rem {
                let col_off = j * kb;

                for k in 0..kb {
                    let v = u12[(k, j)];
                    let rb = encode_f32_lowprec(v.re, format);
                    let ib = encode_f32_lowprec(v.im, format);
                    let rq = decode_lowprec_f32(rb, format);
                    let iq = decode_lowprec_f32(ib, format);

                    if !rq.is_finite() || !iq.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }

                    u_re[col_off + k] = rb;
                    u_im[col_off + k] = ib;
                    u12[(k, j)] = Complex::from_cartesian(rq, iq);
                }
            }

            let lr_view = MatrixView::from_col_major(&l_re, rem, kb)?;
            let li_view = MatrixView::from_col_major(&l_im, rem, kb)?;
            let ur_view = MatrixView::from_col_major(&u_re, kb, rem)?;
            let ui_view = MatrixView::from_col_major(&u_im, kb, rem)?;

            for bj in (0..rem).step_by(tile) {
                let bn = tile.min(rem - bj);
                let ur_sub = ur_view.slice(0..kb, bj..bj + bn)?;
                let ui_sub = ui_view.slice(0..kb, bj..bj + bn)?;

                for bi in (0..rem).step_by(tile) {
                    let bm = tile.min(rem - bi);
                    let lr_sub = lr_view.slice(bi..bi + bm, 0..kb)?;
                    let li_sub = li_view.slice(bi..bi + bm, 0..kb)?;

                    // C_re = -(L_re * U_re - L_im * U_im) in column-major layout for contiguous
                    // accumulation into column-major `a22`.
                    let mut cr = MatrixViewMut::from_col_major(&mut c_re[..bm * bn], bm, bn)?;
                    gemm_lowprec_to_f32(
                        format,
                        lr_sub,
                        ur_sub,
                        cr.reborrow(),
                        Accum::Replace,
                        -1.0_f32,
                        exec,
                    )?;
                    gemm_lowprec_to_f32(format, li_sub, ui_sub, cr, Accum::Add, 1.0_f32, exec)?;

                    // C_im = -(L_re * U_im + L_im * U_re)
                    let mut ci = MatrixViewMut::from_col_major(&mut c_im[..bm * bn], bm, bn)?;
                    gemm_lowprec_to_f32(
                        format,
                        lr_sub,
                        ui_sub,
                        ci.reborrow(),
                        Accum::Replace,
                        -1.0_f32,
                        exec,
                    )?;
                    gemm_lowprec_to_f32(format, li_sub, ur_sub, ci, Accum::Add, -1.0_f32, exec)?;

                    for j in 0..bn {
                        let col_off = j * bm;

                        for i in 0..bm {
                            let delta =
                                Complex::from_cartesian(c_re[col_off + i], c_im[col_off + i]);
                            let updated = a22[(bi + i, bj + j)] + delta;

                            if !updated.is_finite() {
                                return Err(SolveError::OutOfRange);
                            }

                            a22[(bi + i, bj + j)] = updated;
                        }
                    }
                }
            }

            Ok(())
        }
    }
}

/// Sealed trait linking `FP64` outer scalars (`f64`, `Complex<f64>`) to their `FP32` inner types.
pub trait MixedPrecisionScalar: sealed::Sealed + KernelScalar<Real = f64> {
    /// Single-precision counterpart used for factorization.
    type Inner: KernelScalar<Real = f32> + sealed::LowPrecInner;

    /// Smallest matrix order for automatic mixed-precision dispatch.
    fn default_min_dim(exec: Executor<'_>) -> usize;
    /// Round each component to single precision.
    fn demote(self) -> Self::Inner;
    /// Widen each component to double precision.
    fn promote(v: Self::Inner) -> Self;
}

impl MixedPrecisionScalar for f64 {
    type Inner = f32;

    #[inline]
    fn default_min_dim(exec: Executor<'_>) -> usize {
        gemmstone_core::KernelThresholds::for_executor(exec).mixed_prec_real_min_dim
    }

    #[inline]
    fn demote(self) -> f32 {
        self as f32
    }

    #[inline]
    fn promote(v: f32) -> f64 {
        v as f64
    }
}

impl MixedPrecisionScalar for Complex<f64> {
    type Inner = Complex<f32>;

    #[inline]
    fn default_min_dim(exec: Executor<'_>) -> usize {
        gemmstone_core::KernelThresholds::for_executor(exec).mixed_prec_complex_min_dim
    }

    #[inline]
    fn demote(self) -> Complex<f32> {
        Complex::from_cartesian(self.re as f32, self.im as f32)
    }

    #[inline]
    fn promote(v: Complex<f32>) -> Complex<f64> {
        Complex::from_cartesian(v.re as f64, v.im as f64)
    }
}

#[inline]
pub(crate) const fn lowprec_block_size(n: usize) -> usize {
    if n >= 256 { 64 } else { 32 }
}

#[inline]
pub(crate) const fn encode_f32_lowprec(v: f32, format: LowPrecFormat) -> u16 {
    match format {
        LowPrecFormat::Fp16 => f32_to_f16_bits(v),
        LowPrecFormat::Bf16 => f32_to_bf16_bits(v),
    }
}

#[inline]
pub(crate) const fn decode_lowprec_f32(bits: u16, format: LowPrecFormat) -> f32 {
    match format {
        LowPrecFormat::Fp16 => f16_bits_to_f32(bits),
        LowPrecFormat::Bf16 => bf16_bits_to_f32(bits),
    }
}

#[inline]
const fn encode_f64_lowprec(v: f64, format: LowPrecFormat) -> u16 {
    match format {
        LowPrecFormat::Fp16 => f64_to_f16_bits(v),
        LowPrecFormat::Bf16 => f64_to_bf16_bits(v),
    }
}

#[inline]
pub(crate) fn demote_scaled_lowprec<T: MixedPrecisionScalar>(
    v: T,
    scale: f64,
    format: LowPrecFormat,
) -> Result<T::Inner, SolveError> {
    let re_bits = encode_f64_lowprec(v.real() * scale, format);
    let re_q = decode_lowprec_f32(re_bits, format);

    if !re_q.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    if T::IS_REAL {
        Ok(T::Inner::from_real(re_q))
    } else {
        let im_bits = encode_f64_lowprec(v.imag() * scale, format);
        let im_q = decode_lowprec_f32(im_bits, format);

        if !im_q.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        Ok(T::Inner::from_real_imag(re_q, im_q))
    }
}

pub(crate) fn lowprec_lu_factor_scratch_req<T: MixedPrecisionScalar>(
    n: usize,
    exec: Executor<'_>,
) -> StackReq {
    use sealed::LowPrecInner;

    let nb = lowprec_block_size(n);

    if n <= nb {
        return StackReq::EMPTY;
    }

    let rem = n - nb;
    let pivots_req = StackReq::new::<usize>(nb);
    let trsm_req = trsm_scratch_req::<T::Inner>(OpSide::Left, nb, rem, exec);
    let gemm_req = T::Inner::lowprec_schur_scratch_req(rem, nb);

    pivots_req.and(trsm_req.or(gemm_req))
}

/// Unblocked partial-pivoting LU panel factorization in `FP32` for `panel` (`m × kb`, `m >= kb`).
fn lowprec_lu_panel_fp32<S: KernelScalar<Real = f32>>(
    mut panel: MatrixViewMut<'_, S>,
    row_perm: &mut [usize],
    mut local_pivs: Option<&mut [usize]>,
) -> Result<(), SolveError> {
    let (m, kb) = panel.shape();

    for j in 0..kb {
        let mut piv_row = j;
        let mut piv_abs = 0.0_f32;

        for r in j..m {
            let v = panel[(r, j)];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let a = v.abs();

            if a > piv_abs {
                piv_abs = a;
                piv_row = r;
            }
        }

        if piv_abs == 0.0_f32 {
            return Err(SolveError::singular(j));
        }

        if let Some(pivs) = local_pivs.as_deref_mut() {
            pivs[j] = piv_row;
        }

        if piv_row != j {
            row_perm.swap(j, piv_row);

            for c in 0..kb {
                let tmp = panel[(j, c)];
                panel[(j, c)] = panel[(piv_row, c)];
                panel[(piv_row, c)] = tmp;
            }
        }

        let diag = panel[(j, j)];

        for r in (j + 1)..m {
            let mult = KernelScalar::div_fast(panel[(r, j)], diag);

            if !mult.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            panel[(r, j)] = mult;
        }

        for c in (j + 1)..kb {
            let u_jc = panel[(j, c)];

            if u_jc == S::ZERO {
                continue;
            }

            for r in (j + 1)..m {
                let updated = Arithmetic::mul_add(-panel[(r, j)], u_jc, panel[(r, c)]);

                if !updated.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                panel[(r, c)] = updated;
            }
        }
    }

    Ok(())
}

/// Quantize `l21` (`rem × kb`) and `u12` (`kb × rem`) into `format` bits (writing quantized
/// values back into `l21`/`u12` for factor consistency) and execute `a22 -= l21 * u12` via
/// [`gemm_lowprec_to_f32`] (live Apple Silicon SME2 `FMOPA`/`BFMOPA`).
#[inline]
fn lowprec_lu_schur_update<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    l21: MatrixViewMut<'_, T::Inner>,
    u12: MatrixViewMut<'_, T::Inner>,
    a22: MatrixViewMut<'_, T::Inner>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    use sealed::LowPrecInner;

    T::Inner::lowprec_schur_update(format, l21, u12, a22, exec, stack)
}

/// Higham–Pranesh–Zounon (2019) blocked low-precision LU factorization using `FP32` panels and
/// `FP16`/`BF16` SME2-accelerated Schur complement updates.
pub(crate) fn factor_lowprec_lu_blocked<T: MixedPrecisionScalar>(
    format: LowPrecFormat,
    mut mat: MatrixViewMut<'_, T::Inner>,
    row_perm: &mut [usize],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = mat.nrows();

    if n == 0 {
        return Ok(());
    }

    let nb = lowprec_block_size(n);

    if n <= nb {
        return lowprec_lu_panel_fp32(mat, row_perm, None);
    }

    let (mut panel_pivs, stack) = stack.make_with::<usize>(nb, |_| 0);

    for step in (0..n).step_by(nb) {
        exec.check_cancelled()?;
        let kb = nb.min(n - step);

        // 1. Panel factorization A[step..n, step..step+kb] in FP32 with partial pivoting.
        {
            let panel = mat.slice_mut(step..n, step..step + kb)?;
            lowprec_lu_panel_fp32(panel, &mut row_perm[step..n], Some(&mut panel_pivs[..kb]))
                .map_err(|e| e.map_pivot(|j| step + j))?;
        }

        // 2. Apply panel row swaps to left columns `0..step` and trailing columns `step+kb..n`.
        for c in (0..step).chain((step + kb)..n) {
            for (j, &piv_rel) in panel_pivs[..kb].iter().enumerate() {
                if piv_rel != j {
                    let r1 = step + j;
                    let r2 = step + piv_rel;
                    let tmp = mat[(r1, c)];
                    mat[(r1, c)] = mat[(r2, c)];
                    mat[(r2, c)] = tmp;
                }
            }
        }

        // 3. Solve L_11 * U_12 = A_12 and update trailing Schur complement A_22 -= L_21 * U_12.
        if step + kb < n {
            let (_, mut active) = mat.reborrow().split_at_rows(step)?;
            let (mut top_strip, mut bot_strip) = active.reborrow().split_at_rows(kb)?;
            let (_, mut top_cols) = top_strip.reborrow().split_at_columns(step)?;
            let (l11_mut, mut u12) = top_cols.reborrow().split_at_columns(kb)?;
            let l11 = l11_mut.as_view();

            let (_, mut bot_cols) = bot_strip.reborrow().split_at_columns(step)?;
            let (l21, a22) = bot_cols.reborrow().split_at_columns(kb)?;

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                l11,
                u12.reborrow(),
                exec,
                stack,
            )?;

            lowprec_lu_schur_update::<T>(format, l21, u12, a22, exec, stack)?;
        }
    }

    Ok(())
}
