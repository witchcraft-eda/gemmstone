//! Cache-line-tiled `Complex64` iterative-refinement polish, diagonal pivot restoration, and CPU
//! complex fallback for [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::Complex64;
use gemmstone_sparse::BatchRefactorTape;

use super::pack::unpack_complex_slots_into;
use super::polish::{LazyUnpackCtx, LuChunkMut, LuLaneMut, StridedLaneRef};

pub(super) struct ComplexTileScratch<'a> {
    pub(super) x: &'a mut [[Complex64; 4]],
    pub(super) res: &'a mut [[Complex64; 4]],
    pub(super) res_cand: &'a mut [[Complex64; 4]],
    pub(super) dx: &'a mut [[Complex64; 4]],
    pub(super) x_cand: &'a mut [[Complex64; 4]],
    pub(super) x_abs: &'a mut [[f64; 4]],
}

pub(super) struct ComplexLaneScratch<'a> {
    pub(super) x: &'a mut [Complex64],
    pub(super) dx: &'a mut [Complex64],
    pub(super) x_cand: &'a mut [Complex64],
    pub(super) x_abs: &'a mut [f64],
}

pub(super) struct CpuComplexScratch<'a> {
    pub(super) inv_diag: &'a mut [Complex64],
    pub(super) use_inv_diag: &'a mut [bool],
}

#[derive(Clone, Copy)]
pub(super) struct CpuTapedBatch {
    pub(super) batch_size: usize,
    pub(super) stride: usize,
    pub(super) min_pivot: f64,
}

#[inline]
pub(super) fn cabs_fast(z: Complex64) -> f64 {
    let m = z.re.abs().max(z.im.abs());
    if (1e-150..1e150).contains(&m) {
        (z.re * z.re + z.im * z.im).sqrt()
    } else {
        z.re.hypot(z.im)
    }
}

/// Sequential row-major restoration of `U[k, k] = 1 / inv_piv` for all stable complex lanes in a chunk.
#[inline]
pub(super) fn restore_complex_diag_pivots_chunk(
    tape: &BatchRefactorTape,
    slots_out: &mut [Complex64],
    stride: usize,
    start: usize,
    st: &[u32],
) {
    let end = start + st.len();
    for &d in tape.diag_slots() {
        let row = &mut slots_out[d as usize * stride + start..d as usize * stride + end];
        for (val, &st_val) in row.iter_mut().zip(st) {
            if st_val == 1 {
                let inv_d = *val;
                if inv_d.re.is_finite()
                    && inv_d.im.is_finite()
                    && (inv_d.re.abs() + inv_d.im.abs()) > 0.0
                {
                    *val = Complex64::ONE / inv_d;
                }
            }
        }
    }
}

/// Restore `U[k, k] = 1 / inv_piv` in `slots_out` for a single stable complex lane after GPU
/// factorization + division-free host polish.
#[cfg(test)]
#[inline]
pub(super) fn restore_complex_diag_pivots_lane(
    tape: &BatchRefactorTape,
    slots_out: &mut [Complex64],
    lane: usize,
    stride: usize,
) {
    for &d in tape.diag_slots() {
        let idx = d as usize * stride + lane;
        let inv_d = slots_out[idx];

        if inv_d.re.is_finite() && inv_d.im.is_finite() && (inv_d.re.abs() + inv_d.im.abs()) > 0.0 {
            slots_out[idx] = Complex64::ONE / inv_d;
        }
    }
}

/// Cache-line-tiled 4-lane Zen 5 `Complex64` iterative-refinement polish for contiguous complex
/// SoA lanes (4 × 16 B = 64 B full L1 cache line per slot).
///
/// Fuses residual computation (`r = b - A*x`) and componentwise backward-error evaluation into a
/// single branchless vectorized `SpMV` pass per step (with exact `hypot` fallback on extreme
/// exponents), cutting complex `SpMV` work in half.
pub(super) fn polish_taped_complex_tile4(
    tape: &BatchRefactorTape,
    orig: StridedLaneRef<'_, Complex64>,
    lu: LuChunkMut<'_, Complex64>,
    unpack: LazyUnpackCtx<'_>,
    steps: usize,
    scratch: ComplexTileScratch<'_>,
) -> f64 {
    let StridedLaneRef {
        slots: orig_slots,
        rhs: orig_rhs,
        stride: orig_stride,
        base: orig_base,
    } = orig;
    let LuChunkMut {
        lu_slots,
        x_slots,
        stride: lu_stride,
        base: lu_base,
    } = lu;
    let LazyUnpackCtx {
        lu_unpacked,
        prec,
        ps,
        chunk_count,
    } = unpack;
    let ComplexTileScratch {
        x,
        res,
        res_cand,
        dx,
        x_cand,
        x_abs,
    } = scratch;
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        let src = &x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 4];
        x[r].copy_from_slice(src);
    }

    let eval_res_and_berr = |x_cur: &[[Complex64; 4]],
                             r_out: &mut [[Complex64; 4]],
                             x_abs_buf: &mut [[f64; 4]]|
     -> [f64; 4] {
        // Branchless `|x|_inf + |x|_1`? Use exact branchless Euclidean norm `(re^2 + im^2).sqrt()`
        // (vectorizes to a single `vsqrtpd` per 4 lanes!) with exact `hypot` fallback if any lane
        // hits overflow or underflow (`!is_finite()` or `0.0` from extreme exponents).
        for i in 0..n {
            for j in 0..4 {
                let z = x_cur[i][j];
                x_abs_buf[i][j] = (z.re * z.re + z.im * z.im).sqrt();
            }
        }

        let mut max_rel = [0.0_f64; 4];

        for r in 0..n {
            let b = &orig_rhs[r * orig_stride + orig_base..r * orig_stride + orig_base + 4];
            let mut ax_re = [0.0_f64; 4];
            let mut ax_im = [0.0_f64; 4];
            let mut abs_ax = [
                (b[0].re * b[0].re + b[0].im * b[0].im).sqrt(),
                (b[1].re * b[1].re + b[1].im * b[1].im).sqrt(),
                (b[2].re * b[2].re + b[2].im * b[2].im).sqrt(),
                (b[3].re * b[3].re + b[3].im * b[3].im).sqrt(),
            ];

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = &orig_slots[s * orig_stride + orig_base..s * orig_stride + orig_base + 4];
                let c = col_idx[s] as usize;
                let xc = &x_cur[c];
                let xac = &x_abs_buf[c];
                for j in 0..4 {
                    let ar = a[j].re;
                    let ai = a[j].im;
                    let xr = xc[j].re;
                    let xi = xc[j].im;
                    ax_re[j] = ar.mul_add(xr, (-ai).mul_add(xi, ax_re[j]));
                    ax_im[j] = ar.mul_add(xi, ai.mul_add(xr, ax_im[j]));
                    let a_mag = (ar * ar + ai * ai).sqrt();
                    abs_ax[j] = a_mag.mul_add(xac[j], abs_ax[j]);
                }
            }

            let rr = &mut r_out[r];
            for j in 0..4 {
                let dr = b[j].re - ax_re[j];
                let di = b[j].im - ax_im[j];
                rr[j] = Complex64::new(dr, di);
                let den = abs_ax[j];
                let num = (dr * dr + di * di).sqrt();
                if den.is_finite() && den > 0.0 && num.is_finite() {
                    max_rel[j] = max_rel[j].max(num / den);
                } else {
                    // Exact `hypot` fallback for extreme (>1e150 or <1e-150) exponents.
                    let mut exact_den = cabs_fast(b[j]);
                    for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                        let av = orig_slots[s * orig_stride + orig_base + j];
                        let c = col_idx[s] as usize;
                        exact_den = cabs_fast(av).mul_add(cabs_fast(x_cur[c][j]), exact_den);
                    }
                    if exact_den > 0.0 {
                        max_rel[j] = max_rel[j].max(cabs_fast(rr[j]) / exact_den);
                    }
                }
            }
        }

        max_rel
    };

    let mut berr = eval_res_and_berr(x, res, x_abs);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut active = [false; 4];
    for j in 0..4 {
        active[j] = berr[j] > target;
    }
    let mut updated = [false; 4];

    for _ in 0..steps {
        if !active.iter().any(|&a| a) {
            break;
        }
        if !*lu_unpacked {
            unpack_complex_slots_into(
                prec,
                tape.num_slots(),
                chunk_count,
                lu_stride,
                0,
                ps,
                lu_slots,
            );
            *lu_unpacked = true;
        }

        dx.copy_from_slice(res);

        for op in fwd {
            let lv = &lu_slots[op.slot as usize * lu_stride + lu_base
                ..op.slot as usize * lu_stride + lu_base + 4];
            let sv = dx[op.src_row as usize];
            let dst = &mut dx[op.dst_row as usize];
            for j in 0..4 {
                let lr = lv[j].re;
                let li = lv[j].im;
                let sr = sv[j].re;
                let si = sv[j].im;
                dst[j].re = (-lr).mul_add(sr, li.mul_add(si, dst[j].re));
                dst[j].im = (-lr).mul_add(si, (-li).mul_add(sr, dst[j].im));
            }
        }

        let mut solve_ok = active;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = &lu_slots[op.slot as usize * lu_stride + lu_base
                    ..op.slot as usize * lu_stride + lu_base + 4];
                let xv = &dx[op.src_row as usize];
                for j in 0..4 {
                    let ur = uv[j].re;
                    let ui = uv[j].im;
                    let xr = xv[j].re;
                    let xi = xv[j].im;
                    sum[j].re = (-ur).mul_add(xr, ui.mul_add(xi, sum[j].re));
                    sum[j].im = (-ur).mul_add(xi, (-ui).mul_add(xr, sum[j].im));
                }
            }

            let inv_d = &lu_slots[diag[k] as usize * lu_stride + lu_base
                ..diag[k] as usize * lu_stride + lu_base + 4];
            let dk = &mut dx[k];
            for j in 0..4 {
                let id = inv_d[j];
                let xk = Complex64::new(
                    sum[j].re.mul_add(id.re, -(sum[j].im * id.im)),
                    sum[j].re.mul_add(id.im, sum[j].im * id.re),
                );
                if !id.re.is_finite()
                    || !id.im.is_finite()
                    || (id.re.abs() + id.im.abs()) == 0.0
                    || !xk.re.is_finite()
                    || !xk.im.is_finite()
                {
                    solve_ok[j] = false;
                    dk[j] = Complex64::ZERO;
                } else {
                    dk[j] = xk;
                }
            }
        }

        if !solve_ok.iter().any(|&ok| ok) {
            break;
        }

        for r in 0..n {
            for j in 0..4 {
                x_cand[r][j] = x[r][j] + dx[r][j];
            }
        }

        let next_berr = eval_res_and_berr(x_cand, res_cand, x_abs);
        let mut accept = [false; 4];
        let mut any_accept = false;

        for j in 0..4 {
            if active[j] {
                if solve_ok[j] && next_berr[j] < berr[j] {
                    berr[j] = next_berr[j];
                    updated[j] = true;
                    accept[j] = true;
                    any_accept = true;
                    if berr[j] <= target {
                        active[j] = false;
                    }
                } else {
                    active[j] = false;
                }
            }
        }

        if any_accept {
            for r in 0..n {
                for j in 0..4 {
                    if accept[j] {
                        x[r][j] = x_cand[r][j];
                        res[r][j] = res_cand[r][j];
                    }
                }
            }
        } else {
            break;
        }
    }

    if updated.iter().any(|&u| u) {
        for (r, xr) in x.iter().enumerate() {
            let dst = &mut x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 4];
            for j in 0..4 {
                if updated[j] {
                    dst[j] = xr[j];
                }
            }
        }
    }

    berr.into_iter().fold(0.0_f64, f64::max)
}

/// Overlapped host `Complex64` iterative-refinement polish for a single complex lane supporting
/// distinct `(orig_stride, orig_lane)` and `(lu_stride, lu_lane)` addressing.
pub(super) fn polish_taped_complex_lane_strided(
    tape: &BatchRefactorTape,
    orig: StridedLaneRef<'_, Complex64>,
    lu: LuLaneMut<'_, Complex64>,
    steps: usize,
    scratch: ComplexLaneScratch<'_>,
) -> f64 {
    let StridedLaneRef {
        slots: orig_slots,
        rhs: orig_rhs,
        stride: orig_stride,
        base: orig_lane,
    } = orig;
    let LuLaneMut {
        lu_slots,
        x_slots,
        stride: lu_stride,
        lane: lu_lane,
    } = lu;
    let ComplexLaneScratch {
        x,
        dx,
        x_cand,
        x_abs,
    } = scratch;
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        x[r] = x_slots[r * lu_stride + lu_lane];
    }

    let eval_berr = |x_cur: &[Complex64], x_abs_buf: &mut [f64]| -> f64 {
        for i in 0..n {
            x_abs_buf[i] = cabs_fast(x_cur[i]);
        }

        let mut max_rel = 0.0_f64;

        for r in 0..n {
            let b = orig_rhs[r * orig_stride + orig_lane];
            let mut ax = Complex64::new(0.0, 0.0);
            let mut abs_ax = cabs_fast(b);

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * orig_stride + orig_lane];
                let c = col_idx[s] as usize;
                ax += a * x_cur[c];
                abs_ax = cabs_fast(a).mul_add(x_abs_buf[c], abs_ax);
            }

            let diff = b - ax;

            if abs_ax > 0.0 {
                max_rel = max_rel.max(cabs_fast(diff) / abs_ax);
            }
        }

        max_rel
    };

    let mut berr = eval_berr(x, x_abs);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut updated = false;

    for _ in 0..steps {
        if berr <= target {
            break;
        }

        for r in 0..n {
            let mut ax = Complex64::new(0.0, 0.0);

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                ax += orig_slots[s * orig_stride + orig_lane] * x[col_idx[s] as usize];
            }

            dx[r] = orig_rhs[r * orig_stride + orig_lane] - ax;
        }

        for op in fwd {
            let lv = lu_slots[op.slot as usize * lu_stride + lu_lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] -= lv * sv;
        }

        let mut solve_ok = true;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * lu_stride + lu_lane];
                sum -= uv * dx[op.src_row as usize];
            }

            let inv_d = lu_slots[diag[k] as usize * lu_stride + lu_lane];

            if !inv_d.re.is_finite()
                || !inv_d.im.is_finite()
                || (inv_d.re.abs() + inv_d.im.abs()) == 0.0
            {
                solve_ok = false;
                break;
            }

            let xk = sum * inv_d;

            if !xk.re.is_finite() || !xk.im.is_finite() {
                solve_ok = false;
                break;
            }

            dx[k] = xk;
        }

        if !solve_ok {
            break;
        }

        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }

        let next_berr = eval_berr(x_cand, x_abs);

        if next_berr < berr {
            x.copy_from_slice(x_cand);
            berr = next_berr;
            updated = true;
        } else {
            break;
        }
    }

    if updated {
        for (r, &v) in x.iter().enumerate() {
            x_slots[r * lu_stride + lu_lane] = v;
        }
    }

    berr
}

pub(super) fn cpu_taped_complex_with_scratch(
    tape: &BatchRefactorTape,
    slots: &mut [Complex64],
    rhs_piv: &mut [Complex64],
    batch: CpuTapedBatch,
    ok_lanes: &mut [bool],
    scratch: CpuComplexScratch<'_>,
) -> usize {
    let CpuTapedBatch {
        batch_size,
        stride,
        min_pivot,
    } = batch;
    let CpuComplexScratch {
        inv_diag,
        use_inv_diag,
    } = scratch;
    let n = tape.nrows();
    let diag = tape.diag_slots();
    let div_ptr = tape.div_ptr();
    let div_ops = tape.div_ops();
    let fma_ptr = tape.fma_ptr();
    let fma_ops = tape.fma_ops();
    let fwd_ops = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();
    let mut stable = 0usize;

    for (lane, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let mut ok = true;

        for k in 0..n {
            let piv = slots[diag[k] as usize * stride + lane];
            let pm = piv.re.abs() + piv.im.abs();

            if !piv.re.is_finite()
                || !piv.im.is_finite()
                || !pm.is_finite()
                || pm < min_pivot
                || pm == 0.0
            {
                ok = false;
                break;
            }

            let inv_piv = Complex64::ONE / piv;
            let inv_ok = inv_piv.re.is_finite()
                && inv_piv.im.is_finite()
                && (inv_piv.re.abs() + inv_piv.im.abs()) > 0.0;
            inv_diag[k] = inv_piv;
            use_inv_diag[k] = inv_ok;

            for op in &div_ops[div_ptr[k] as usize..div_ptr[k + 1] as usize] {
                let d = op.dst_slot as usize * stride + lane;

                if inv_ok {
                    slots[d] *= inv_piv;
                } else {
                    slots[d] /= piv;
                }
            }

            for op in &fma_ops[fma_ptr[k] as usize..fma_ptr[k + 1] as usize] {
                let lv = slots[op.l_slot as usize * stride + lane];
                let uv = slots[op.u_slot as usize * stride + lane];
                let dst = op.dst_slot as usize * stride + lane;
                slots[dst] -= lv * uv;
            }
        }

        if ok {
            for op in fwd_ops {
                let lv = slots[op.slot as usize * stride + lane];
                let sv = rhs_piv[op.src_row as usize * stride + lane];
                rhs_piv[op.dst_row as usize * stride + lane] -= lv * sv;
            }

            for step in 0..n {
                let k = n - 1 - step;
                let mut sum = rhs_piv[k * stride + lane];

                for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                    let uv = slots[op.slot as usize * stride + lane];
                    let xv = rhs_piv[op.src_row as usize * stride + lane];
                    sum -= uv * xv;
                }

                let xk = if use_inv_diag[k] {
                    sum * inv_diag[k]
                } else {
                    let d = slots[diag[k] as usize * stride + lane];
                    let dm = d.re.abs() + d.im.abs();

                    if !dm.is_finite() || dm < min_pivot || dm == 0.0 {
                        ok = false;
                        break;
                    }

                    sum / d
                };

                if !xk.re.is_finite() || !xk.im.is_finite() {
                    ok = false;
                    break;
                }

                rhs_piv[k * stride + lane] = xk;
            }
        }

        *ok_slot = ok;
        stable += usize::from(ok);
    }

    stable
}

#[cfg(test)]
pub(super) fn cpu_taped_complex(
    tape: &BatchRefactorTape,
    slots: &mut [Complex64],
    rhs_piv: &mut [Complex64],
    batch_size: usize,
    stride: usize,
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> usize {
    let n = tape.nrows();
    let mut inv_diag = vec![Complex64::ZERO; n];
    let mut use_inv_diag = vec![false; n];
    cpu_taped_complex_with_scratch(
        tape,
        slots,
        rhs_piv,
        CpuTapedBatch {
            batch_size,
            stride,
            min_pivot,
        },
        ok_lanes,
        CpuComplexScratch {
            inv_diag: &mut inv_diag,
            use_inv_diag: &mut use_inv_diag,
        },
    )
}
