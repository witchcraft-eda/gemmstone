//! Cache-line-tiled real `FP64` iterative-refinement polish and diagonal pivot restoration for
//! [`super::HipBatchedTapedLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use cauldrun_hip::PinnedHostBuffer;
use gemmstone_sparse::BatchRefactorTape;

use crate::kernels::HipGpuPrecision;

use super::pack::unpack_real_slots_into;

/// Sequential row-major restoration of `U[k, k] = 1 / inv_piv` for all stable real lanes in a chunk.
#[inline]
pub(super) fn restore_real_diag_pivots_chunk(
    tape: &BatchRefactorTape,
    slots_out: &mut [f64],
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
                if inv_d.is_finite() && inv_d != 0.0 {
                    *val = 1.0 / inv_d;
                }
            }
        }
    }
}

/// Restore `U[k, k] = 1 / inv_piv` in `slots_out` for a single stable real lane after GPU
/// factorization + division-free host polish so caller-visible `slots_out` matches CPU
/// [`BatchRefactorTape::factor_and_solve_pivoted_soa`] layout.
#[cfg(test)]
#[inline]
pub(super) fn restore_real_diag_pivots_lane(
    tape: &BatchRefactorTape,
    slots_out: &mut [f64],
    lane: usize,
    stride: usize,
) {
    for &d in tape.diag_slots() {
        let idx = d as usize * stride + lane;
        let inv_d = slots_out[idx];

        if inv_d.is_finite() && inv_d != 0.0 {
            slots_out[idx] = 1.0 / inv_d;
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct StridedLaneRef<'a, T> {
    pub(super) slots: &'a [T],
    pub(super) rhs: &'a [T],
    pub(super) stride: usize,
    pub(super) base: usize,
}

pub(super) struct LuChunkMut<'a, T> {
    pub(super) lu_slots: &'a mut [T],
    pub(super) x_slots: &'a mut [T],
    pub(super) stride: usize,
    pub(super) base: usize,
}

pub(super) struct LuLaneMut<'a, T> {
    pub(super) lu_slots: &'a [T],
    pub(super) x_slots: &'a mut [T],
    pub(super) stride: usize,
    pub(super) lane: usize,
}

pub(super) struct LazyUnpackCtx<'a> {
    pub(super) lu_unpacked: &'a mut bool,
    pub(super) prec: HipGpuPrecision,
    pub(super) ps: &'a PinnedHostBuffer,
    pub(super) chunk_count: usize,
}

pub(super) struct RealTileScratch<'a> {
    pub(super) x: &'a mut [[f64; 8]],
    pub(super) res: &'a mut [[f64; 8]],
    pub(super) res_cand: &'a mut [[f64; 8]],
    pub(super) dx: &'a mut [[f64; 8]],
    pub(super) x_cand: &'a mut [[f64; 8]],
}

pub(super) struct RealLaneScratch<'a> {
    pub(super) x: &'a mut [f64],
    pub(super) dx: &'a mut [f64],
    pub(super) x_cand: &'a mut [f64],
}

/// Cache-line-tiled 8-lane Zen 5 `FP64` iterative-refinement polish for contiguous real SoA lanes.
///
/// Fuses residual computation (`r = b - A*x`) and componentwise backward-error evaluation into a
/// single `SpMV` pass per step (cutting `SpMV` count in half), with full 64-byte cache-line
/// utilization and exact per-lane rollback guarantees.
pub(super) fn polish_taped_real_tile8(
    tape: &BatchRefactorTape,
    orig: StridedLaneRef<'_, f64>,
    lu: LuChunkMut<'_, f64>,
    unpack: LazyUnpackCtx<'_>,
    steps: usize,
    scratch: RealTileScratch<'_>,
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
    let RealTileScratch {
        x,
        res,
        res_cand,
        dx,
        x_cand,
    } = scratch;
    let n = tape.nrows();
    let row_ptr = tape.slot_row_ptr();
    let col_idx = tape.slot_col_idx();
    let diag = tape.diag_slots();
    let fwd = tape.fwd_ops();
    let back_ptr = tape.back_ptr();
    let back_ops = tape.back_ops();

    for r in 0..n {
        let src = &x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 8];
        x[r].copy_from_slice(src);
    }

    let eval_res_and_berr = |x_cur: &[[f64; 8]], r_out: &mut [[f64; 8]]| -> [f64; 8] {
        let mut max_rel = [0.0_f64; 8];

        for r in 0..n {
            let b = &orig_rhs[r * orig_stride + orig_base..r * orig_stride + orig_base + 8];
            let mut ax = [0.0_f64; 8];
            let mut abs_ax = [
                b[0].abs(),
                b[1].abs(),
                b[2].abs(),
                b[3].abs(),
                b[4].abs(),
                b[5].abs(),
                b[6].abs(),
                b[7].abs(),
            ];

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = &orig_slots[s * orig_stride + orig_base..s * orig_stride + orig_base + 8];
                let xc = &x_cur[col_idx[s] as usize];
                for j in 0..8 {
                    let av = a[j];
                    ax[j] = av.mul_add(xc[j], ax[j]);
                    abs_ax[j] = av.abs().mul_add(xc[j].abs(), abs_ax[j]);
                }
            }

            let rr = &mut r_out[r];
            for j in 0..8 {
                let diff = b[j] - ax[j];
                rr[j] = diff;
                if abs_ax[j] > 0.0 {
                    max_rel[j] = max_rel[j].max(diff.abs() / abs_ax[j]);
                }
            }
        }

        max_rel
    };

    let mut berr = eval_res_and_berr(x, res);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut active = [false; 8];
    for j in 0..8 {
        active[j] = berr[j] > target;
    }
    let mut updated = [false; 8];

    for _ in 0..steps {
        if !active.iter().any(|&a| a) {
            break;
        }
        if !*lu_unpacked {
            unpack_real_slots_into(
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
                ..op.slot as usize * lu_stride + lu_base + 8];
            let sv = dx[op.src_row as usize];
            let dst = &mut dx[op.dst_row as usize];
            for j in 0..8 {
                dst[j] = (-lv[j]).mul_add(sv[j], dst[j]);
            }
        }

        let mut solve_ok = active;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = &lu_slots[op.slot as usize * lu_stride + lu_base
                    ..op.slot as usize * lu_stride + lu_base + 8];
                let xv = &dx[op.src_row as usize];
                for j in 0..8 {
                    sum[j] = (-uv[j]).mul_add(xv[j], sum[j]);
                }
            }

            let inv_d = &lu_slots[diag[k] as usize * lu_stride + lu_base
                ..diag[k] as usize * lu_stride + lu_base + 8];
            let dk = &mut dx[k];
            for j in 0..8 {
                let id = inv_d[j];
                let xk = sum[j] * id;
                if !id.is_finite() || id == 0.0 || !xk.is_finite() {
                    solve_ok[j] = false;
                    dk[j] = 0.0;
                } else {
                    dk[j] = xk;
                }
            }
        }

        if !solve_ok.iter().any(|&ok| ok) {
            break;
        }

        for r in 0..n {
            for j in 0..8 {
                x_cand[r][j] = x[r][j] + dx[r][j];
            }
        }

        let next_berr = eval_res_and_berr(x_cand, res_cand);
        let mut accept = [false; 8];
        let mut any_accept = false;

        for j in 0..8 {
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
                for j in 0..8 {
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
            let dst = &mut x_slots[r * lu_stride + lu_base..r * lu_stride + lu_base + 8];
            for j in 0..8 {
                if updated[j] {
                    dst[j] = xr[j];
                }
            }
        }
    }

    berr.into_iter().fold(0.0_f64, f64::max)
}

/// Overlapped host `FP64` iterative-refinement polish for a single real lane supporting distinct
/// `(orig_stride, orig_lane)` and `(lu_stride, lu_lane)` addressing.
pub(super) fn polish_taped_real_lane_strided(
    tape: &BatchRefactorTape,
    orig: StridedLaneRef<'_, f64>,
    lu: LuLaneMut<'_, f64>,
    steps: usize,
    scratch: RealLaneScratch<'_>,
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
    let RealLaneScratch { x, dx, x_cand } = scratch;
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

    let eval_berr = |x_cur: &[f64]| -> f64 {
        let mut max_rel = 0.0_f64;

        for r in 0..n {
            let b = orig_rhs[r * orig_stride + orig_lane];
            let mut ax = 0.0_f64;
            let mut abs_ax = b.abs();

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                let a = orig_slots[s * orig_stride + orig_lane];
                let c = col_idx[s] as usize;
                ax = a.mul_add(x_cur[c], ax);
                abs_ax = a.abs().mul_add(x_cur[c].abs(), abs_ax);
            }

            if abs_ax > 0.0 {
                max_rel = max_rel.max((b - ax).abs() / abs_ax);
            }
        }

        max_rel
    };

    let mut berr = eval_berr(x);
    let target = 8.0 * (n as f64) * f64::EPSILON;
    let mut updated = false;

    for _ in 0..steps {
        if berr <= target {
            break;
        }

        for r in 0..n {
            let mut ax = 0.0_f64;

            for s in row_ptr[r] as usize..row_ptr[r + 1] as usize {
                ax = orig_slots[s * orig_stride + orig_lane].mul_add(x[col_idx[s] as usize], ax);
            }

            dx[r] = orig_rhs[r * orig_stride + orig_lane] - ax;
        }

        for op in fwd {
            let lv = lu_slots[op.slot as usize * lu_stride + lu_lane];
            let sv = dx[op.src_row as usize];
            dx[op.dst_row as usize] = (-lv).mul_add(sv, dx[op.dst_row as usize]);
        }

        let mut solve_ok = true;

        for step in 0..n {
            let k = n - 1 - step;
            let mut sum = dx[k];

            for op in &back_ops[back_ptr[step] as usize..back_ptr[step + 1] as usize] {
                let uv = lu_slots[op.slot as usize * lu_stride + lu_lane];
                sum = (-uv).mul_add(dx[op.src_row as usize], sum);
            }

            let inv_d = lu_slots[diag[k] as usize * lu_stride + lu_lane];

            if !inv_d.is_finite() || inv_d == 0.0 {
                solve_ok = false;
                break;
            }

            let xk = sum * inv_d;

            if !xk.is_finite() {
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

        let next_berr = eval_berr(x_cand);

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
