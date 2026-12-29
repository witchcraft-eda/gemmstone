//! Speculative Cluster-Mode + Pipeline-Mode factorization with pivot stability checks,
//! atomic interrupt handling (deadlock-free), and ETree tail restart with full pivoting
//! (arXiv:2411.14082v1).
#![forbid(unsafe_code)]

use super::egraph::{
    AtomicScalarBuf, EGraphBlock, NONE, STATE_DONE, STATE_FAILED, STATE_NOT_STARTED,
};
use super::{SpeculativeEGraphWorkspace, SpeculativeLuOptions};
use crate::index::SparseIndex;
use crate::lu::numeric::{div_with_inv, safe_inv_diag_from};
use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, MemStack, SolveError, Zero,
};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

/// Per-block outcome of speculative factorization (fast path or ETree tail restart).
#[derive(Clone, Copy, Debug)]
pub(super) struct BlockSpecOutcome {
    pub(super) cluster_cols: usize,
    pub(super) pipeline_cols: usize,
    pub(super) kept_cols: usize,
    pub(super) tail_repivoted_cols: usize,
    pub(super) repivoted: bool,
    pub(super) egraph_rebuilt: bool,
    pub(super) first_bad_pivot_col: Option<usize>,
}

/// Read-only view of an [`EGraphBlock`] passed into Cluster Mode workers.
struct ClusterReadCtx<'a, T: KernelScalar, I: SparseIndex> {
    n: usize,
    mat_values: &'a [T],
    col_of_slot: &'a [usize],
    slot_scatter_ptrs: &'a [usize],
    slot_scatter_pairs: &'a [(u32, u32)],
    slot_l_ptrs: &'a [usize],
    slot_l_indices: &'a [I],
    prev_l_values: &'a [T],
    slot_u_ptrs: &'a [usize],
    slot_u_indices: &'a [I],
    slot_u_dep_slots: &'a [u32],
    eps: T::Real,
    min_piv: T::Real,
    interrupt: &'a AtomicBool,
    first_bad_col: &'a AtomicUsize,
}

/// Mutable output slices for a contiguous slot chunk `[slot_start..slot_end)` in Cluster Mode.
struct ClusterOutSlices<'a, T> {
    l_values: &'a mut [T],
    u_values: &'a mut [T],
    u_diag: &'a mut [T],
    u_inv_diag: &'a mut [T],
    col_state: &'a [AtomicU8],
}

impl<T: KernelScalar, I: SparseIndex> EGraphBlock<T, I> {
    /// Speculatively refactorize this diagonal block across `cauldrun` threads:
    /// 1. **Cluster Mode** on wide front levels (`0..split_level`) with `split_at_mut` slices.
    /// 2. **Pipeline Mode** on narrow tail levels (`split_level..num_levels`) with atomic
    ///    predecessor flags and deadlock-free `interrupt` polling.
    /// 3. On any pivot stability failure (`|x_i| < eps * max_{k>i} |x_k|`), collect unfinished
    ///    EGraph nodes plus their ETree/DAG forward closure and complete cleanly via
    ///    **Pipelined Tail Factorization with Pivoting**, updating the EGraph only when pivoting
    ///    actually occurred.
    pub(super) fn refactor_speculative(
        &mut self,
        mat_values: &[T],
        options: SpeculativeLuOptions,
        work: &mut SpeculativeEGraphWorkspace<T>,
        exec: Executor<'_>,
    ) -> Result<BlockSpecOutcome, SolveError> {
        let n = self.size;

        if n == 0 {
            return Ok(BlockSpecOutcome {
                cluster_cols: 0,
                pipeline_cols: 0,
                kept_cols: 0,
                tail_repivoted_cols: 0,
                repivoted: false,
                egraph_rebuilt: false,
                first_bad_pivot_col: None,
            });
        }

        let eps = T::Real::from_f64(options.pivot_tolerance);
        let min_piv = T::Real::from_f64(options.min_pivot_abs);

        // Reset pre-allocated per-slot state flags (0 heap allocations).
        for flag in work.col_state.iter().take(n) {
            flag.store(STATE_NOT_STARTED, Ordering::Relaxed);
        }

        let interrupt = AtomicBool::new(false);
        let first_bad_col = AtomicUsize::new(NONE);
        let stack = MemStack::new(&mut work.stack_buf);

        // --------------------------------------------------------------------
        // Phase 1: Cluster Mode over wide front levels `0..split_level`
        // --------------------------------------------------------------------
        let mut cluster_cols = 0usize;

        for lvl in 0..self.split_level {
            if interrupt.load(Ordering::Acquire) {
                break;
            }

            exec.check_cancelled()?;

            let s0 = self.level_ptrs[lvl];
            let s1 = self.level_ptrs[lvl + 1];

            if s0 >= s1 {
                continue;
            }

            let l_off0 = self.slot_l_ptrs[s0];
            let l_off1 = self.slot_l_ptrs[s1];
            let u_off0 = self.slot_u_ptrs[s0];
            let u_off1 = self.slot_u_ptrs[s1];

            let (prev_l, rest_l) = self.slot_l_values.split_at_mut(l_off0);
            let (lvl_l, _) = rest_l.split_at_mut(l_off1 - l_off0);
            let lvl_u = &mut self.slot_u_values[u_off0..u_off1];
            let lvl_diag = &mut self.slot_u_diag[s0..s1];
            let lvl_inv_diag = &mut self.slot_u_inv_diag[s0..s1];

            let ctx = ClusterReadCtx {
                n,
                mat_values,
                col_of_slot: &self.col_of_slot,
                slot_scatter_ptrs: &self.slot_scatter_ptrs,
                slot_scatter_pairs: &self.slot_scatter_pairs,
                slot_l_ptrs: &self.slot_l_ptrs,
                slot_l_indices: &self.slot_l_indices,
                prev_l_values: prev_l,
                slot_u_ptrs: &self.slot_u_ptrs,
                slot_u_indices: &self.slot_u_indices,
                slot_u_dep_slots: &self.slot_u_dep_slots,
                eps,
                min_piv,
                interrupt: &interrupt,
                first_bad_col: &first_bad_col,
            };

            let out = ClusterOutSlices {
                l_values: lvl_l,
                u_values: lvl_u,
                u_diag: lvl_diag,
                u_inv_diag: lvl_inv_diag,
                col_state: &work.col_state[..n],
            };

            run_cluster_chunk(&ctx, s0, s1, out, exec, stack)?;
            cluster_cols += s1 - s0;
        }

        // --------------------------------------------------------------------
        // Phase 2: Pipeline Mode over narrow tail slots `tail_slot_start..n`
        // --------------------------------------------------------------------
        let tail_start = self.tail_slot_start;
        let pipeline_cols = n.saturating_sub(tail_start);

        if !interrupt.load(Ordering::Acquire) && tail_start < n {
            let tail_l_base = self.slot_l_ptrs[tail_start];
            let tail_u_base = self.slot_u_ptrs[tail_start];
            let prefix_l_values = &self.slot_l_values[..tail_l_base];

            let max_w = if options.pipeline_max_workers == 0 {
                exec.lanes()
            } else {
                exec.lanes().min(options.pipeline_max_workers)
            };
            let workers = max_w.max(1).min(pipeline_cols);

            let next_slot = AtomicUsize::new(tail_start);
            let nonfinite_err = AtomicBool::new(false);

            let col_of_slot = &self.col_of_slot;
            let slot_scatter_ptrs = &self.slot_scatter_ptrs;
            let slot_scatter_pairs = &self.slot_scatter_pairs;
            let slot_l_ptrs = &self.slot_l_ptrs;
            let slot_l_indices = &self.slot_l_indices;
            let slot_u_ptrs = &self.slot_u_ptrs;
            let slot_u_indices = &self.slot_u_indices;
            let slot_u_dep_slots = &self.slot_u_dep_slots;
            let col_state = &work.col_state[..n];
            let atomic_l = &work.atomic_l_vals;
            let atomic_u = &work.atomic_u_vals;
            let atomic_diag = &work.atomic_u_diag;
            let atomic_inv_diag = &work.atomic_u_inv_diag;

            exec.fission_for_each(workers, stack, |_wid, sub_exec, sub_stack| {
                let (mut x, _) = sub_stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

                loop {
                    if interrupt.load(Ordering::Acquire) || sub_exec.is_cancelled() {
                        break;
                    }

                    let slot = next_slot.fetch_add(1, Ordering::Relaxed);

                    if slot >= n {
                        break;
                    }

                    let k = col_of_slot[slot];
                    let us = slot_u_ptrs[slot];
                    let ue = slot_u_ptrs[slot + 1];

                    // Wait for every in-pipeline predecessor `dep_slot >= tail_start`, polling
                    // `interrupt` on every spin iteration so a bad pivot NEVER deadlocks!
                    let mut aborted = false;

                    for &dep_u32 in &slot_u_dep_slots[us..ue] {
                        let dep_slot = dep_u32 as usize;

                        if dep_slot >= tail_start {
                            let mut spins = 0u32;

                            while col_state[dep_slot].load(Ordering::Acquire) != STATE_DONE {
                                if interrupt.load(Ordering::Acquire) || sub_exec.is_cancelled() {
                                    aborted = true;
                                    break;
                                }

                                spins = spins.wrapping_add(1);

                                if spins & 0xFF == 0 {
                                    std::thread::yield_now();
                                } else {
                                    std::hint::spin_loop();
                                }
                            }

                            if aborted {
                                break;
                            }
                        }
                    }

                    if aborted {
                        break;
                    }

                    // Scatter input column `k` into thread-local `x`.
                    let sc_s = slot_scatter_ptrs[slot];
                    let sc_e = slot_scatter_ptrs[slot + 1];
                    let mut saw_nonfinite = false;

                    for &(src, piv_r) in &slot_scatter_pairs[sc_s..sc_e] {
                        let v = mat_values[src as usize];

                        if !v.is_finite() {
                            saw_nonfinite = true;
                            break;
                        }

                        x[piv_r as usize] = v;
                    }

                    if saw_nonfinite {
                        x.fill(T::ZERO);
                        nonfinite_err.store(true, Ordering::Release);
                        interrupt.store(true, Ordering::Release);
                        break;
                    }

                    // Left-looking sparse triangular solve across `U[:, k]`.
                    let mut bad_num = false;

                    for u_pos in us..ue {
                        let j = slot_u_indices[u_pos].to_usize();
                        let dep_slot = slot_u_dep_slots[u_pos] as usize;
                        let xj = x[j];
                        x[j] = T::ZERO;

                        if !xj.is_finite() {
                            bad_num = true;
                        }

                        atomic_u.store(u_pos - tail_u_base, xj);

                        if xj == T::ZERO {
                            continue;
                        }

                        let neg_xj = -xj;
                        let ls = slot_l_ptrs[dep_slot];
                        let le = slot_l_ptrs[dep_slot + 1];

                        if dep_slot < tail_start {
                            for (&l_idx, &lv) in
                                slot_l_indices[ls..le].iter().zip(&prefix_l_values[ls..le])
                            {
                                let r = l_idx.to_usize();
                                x[r] = Arithmetic::mul_add(lv, neg_xj, x[r]);
                            }
                        } else {
                            for (offset, &l_idx) in slot_l_indices[ls..le].iter().enumerate() {
                                let r = l_idx.to_usize();
                                let lv = atomic_l.load((ls + offset) - tail_l_base);
                                x[r] = Arithmetic::mul_add(lv, neg_xj, x[r]);
                            }
                        }
                    }

                    let diag = x[k];
                    x[k] = T::ZERO;

                    let ls = slot_l_ptrs[slot];
                    let le = slot_l_ptrs[slot + 1];

                    // Check exact pivot stability condition: `|x_k| >= eps * max_{r > k} |x_r|`.
                    let diag_abs = diag.abs();
                    let mut max_below = T::Real::ZERO;

                    for &r_idx in &slot_l_indices[ls..le] {
                        let r = r_idx.to_usize();
                        let xr = x[r];

                        if !xr.is_finite() {
                            bad_num = true;
                        }

                        let a = xr.abs();

                        if a > max_below {
                            max_below = a;
                        }
                    }

                    let unstable = bad_num
                        || !diag.is_finite()
                        || diag == T::ZERO
                        || diag_abs < min_piv
                        || (max_below > T::Real::ZERO && diag_abs < eps * max_below);

                    if unstable {
                        for &r_idx in &slot_l_indices[ls..le] {
                            x[r_idx.to_usize()] = T::ZERO;
                        }

                        col_state[slot].store(STATE_FAILED, Ordering::Release);
                        first_bad_col.fetch_min(k, Ordering::AcqRel);
                        interrupt.store(true, Ordering::Release);
                        break;
                    }

                    let inv_diag = KernelScalar::div_fast(T::ONE, diag);
                    let safe_inv = safe_inv_diag_from(diag, inv_diag);
                    let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
                    let mut l_bad = false;

                    for (offset, &l_idx) in slot_l_indices[ls..le].iter().enumerate() {
                        let r = l_idx.to_usize();
                        let xr = x[r];
                        x[r] = T::ZERO;
                        let val = if safe_inv != T::ZERO {
                            KernelScalar::mul_fast(xr, safe_inv)
                        } else {
                            div_with_inv(xr, diag, inv_diag, use_mul)
                        };

                        if !val.is_finite() {
                            l_bad = true;
                        }

                        atomic_l.store((ls + offset) - tail_l_base, val);
                    }

                    if l_bad {
                        col_state[slot].store(STATE_FAILED, Ordering::Release);
                        first_bad_col.fetch_min(k, Ordering::AcqRel);
                        interrupt.store(true, Ordering::Release);
                        break;
                    }

                    atomic_diag.store(slot - tail_start, diag);
                    atomic_inv_diag.store(slot - tail_start, safe_inv);
                    col_state[slot].store(STATE_DONE, Ordering::Release);
                }
            });

            if nonfinite_err.load(Ordering::Acquire) {
                return Err(SolveError::NonFinite);
            }

            exec.check_cancelled()?;

            // Copy completed Pipeline Mode tail entries back into flat slot arrays (0 allocs).
            copy_completed_pipeline_tail(
                tail_start,
                n,
                &self.slot_l_ptrs,
                &self.slot_u_ptrs,
                &work.col_state[..n],
                &work.atomic_l_vals,
                &work.atomic_u_vals,
                &work.atomic_u_diag,
                &work.atomic_u_inv_diag,
                &mut self.slot_l_values,
                &mut self.slot_u_values,
                &mut self.slot_u_diag,
                &mut self.slot_u_inv_diag,
            );
        }

        // Fast path succeeded with zero re-pivoting and zero heap allocations!
        if !interrupt.load(Ordering::Acquire) {
            return Ok(BlockSpecOutcome {
                cluster_cols,
                pipeline_cols,
                kept_cols: n,
                tail_repivoted_cols: 0,
                repivoted: false,
                egraph_rebuilt: false,
                first_bad_pivot_col: None,
            });
        }

        // --------------------------------------------------------------------
        // Phase 3: ETree Tail Restart with Full Partial Pivoting
        // --------------------------------------------------------------------
        let bad_col_raw = first_bad_col.load(Ordering::Acquire);
        let first_bad_pivot_col = (bad_col_raw != NONE).then_some(bad_col_raw);

        let (kept_cols, tail_repivoted_cols, egraph_rebuilt) =
            self.finish_etree_tail_restart(mat_values, options, &work.col_state[..n], exec)?;

        Ok(BlockSpecOutcome {
            cluster_cols,
            pipeline_cols,
            kept_cols,
            tail_repivoted_cols,
            repivoted: true,
            egraph_rebuilt,
            first_bad_pivot_col,
        })
    }
}

fn run_cluster_chunk<T: KernelScalar, I: SparseIndex>(
    ctx: &ClusterReadCtx<'_, T, I>,
    slot_start: usize,
    slot_end: usize,
    out: ClusterOutSlices<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if ctx.interrupt.load(Ordering::Acquire) {
        return Ok(());
    }

    let len = slot_end - slot_start;

    if len == 0 {
        return Ok(());
    }

    if exec.lanes() > 1 && len >= 2 {
        let mid = slot_start + len / 2;
        let left_len = mid - slot_start;
        let l_mid = ctx.slot_l_ptrs[mid] - ctx.slot_l_ptrs[slot_start];
        let u_mid = ctx.slot_u_ptrs[mid] - ctx.slot_u_ptrs[slot_start];

        let (l_lo, l_hi) = out.l_values.split_at_mut(l_mid);
        let (u_lo, u_hi) = out.u_values.split_at_mut(u_mid);
        let (d_lo, d_hi) = out.u_diag.split_at_mut(left_len);
        let (id_lo, id_hi) = out.u_inv_diag.split_at_mut(left_len);

        let out_lo = ClusterOutSlices {
            l_values: l_lo,
            u_values: u_lo,
            u_diag: d_lo,
            u_inv_diag: id_lo,
            col_state: out.col_state,
        };
        let out_hi = ClusterOutSlices {
            l_values: l_hi,
            u_values: u_hi,
            u_diag: d_hi,
            u_inv_diag: id_hi,
            col_state: out.col_state,
        };

        let (res_l, res_r) = exec.join(
            stack,
            |el, sl| run_cluster_chunk(ctx, slot_start, mid, out_lo, el, sl),
            |er, sr| run_cluster_chunk(ctx, mid, slot_end, out_hi, er, sr),
        );

        res_l?;
        res_r?;
        return Ok(());
    }

    let n = ctx.n;
    let l_base = ctx.slot_l_ptrs[slot_start];
    let u_base = ctx.slot_u_ptrs[slot_start];
    let (mut x, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    for slot in slot_start..slot_end {
        if ctx.interrupt.load(Ordering::Acquire) {
            break;
        }

        if (slot - slot_start).is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let k = ctx.col_of_slot[slot];
        let sc_s = ctx.slot_scatter_ptrs[slot];
        let sc_e = ctx.slot_scatter_ptrs[slot + 1];

        for &(src, piv_r) in &ctx.slot_scatter_pairs[sc_s..sc_e] {
            let v = ctx.mat_values[src as usize];

            if !v.is_finite() {
                x.fill(T::ZERO);
                ctx.interrupt.store(true, Ordering::Release);
                return Err(SolveError::NonFinite);
            }

            x[piv_r as usize] = v;
        }

        let us = ctx.slot_u_ptrs[slot];
        let ue = ctx.slot_u_ptrs[slot + 1];
        let mut bad_num = false;

        for u_pos in us..ue {
            let j = ctx.slot_u_indices[u_pos].to_usize();
            let dep_slot = ctx.slot_u_dep_slots[u_pos] as usize;
            let xj = x[j];
            x[j] = T::ZERO;

            if !xj.is_finite() {
                bad_num = true;
            }

            out.u_values[u_pos - u_base] = xj;

            if xj == T::ZERO {
                continue;
            }

            let neg_xj = -xj;
            let ls = ctx.slot_l_ptrs[dep_slot];
            let le = ctx.slot_l_ptrs[dep_slot + 1];

            for (&l_idx, &lv) in ctx.slot_l_indices[ls..le]
                .iter()
                .zip(&ctx.prev_l_values[ls..le])
            {
                let r = l_idx.to_usize();
                x[r] = Arithmetic::mul_add(lv, neg_xj, x[r]);
            }
        }

        let diag = x[k];
        x[k] = T::ZERO;

        let ls = ctx.slot_l_ptrs[slot];
        let le = ctx.slot_l_ptrs[slot + 1];

        let diag_abs = diag.abs();
        let mut max_below = T::Real::ZERO;

        for &r_idx in &ctx.slot_l_indices[ls..le] {
            let xr = x[r_idx.to_usize()];

            if !xr.is_finite() {
                bad_num = true;
            }

            let a = xr.abs();

            if a > max_below {
                max_below = a;
            }
        }

        let unstable = bad_num
            || !diag.is_finite()
            || diag == T::ZERO
            || diag_abs < ctx.min_piv
            || (max_below > T::Real::ZERO && diag_abs < ctx.eps * max_below);

        if unstable {
            for &r_idx in &ctx.slot_l_indices[ls..le] {
                x[r_idx.to_usize()] = T::ZERO;
            }

            out.col_state[slot].store(STATE_FAILED, Ordering::Release);
            ctx.first_bad_col.fetch_min(k, Ordering::AcqRel);
            ctx.interrupt.store(true, Ordering::Release);
            break;
        }

        let inv_diag = KernelScalar::div_fast(T::ONE, diag);
        let safe_inv = safe_inv_diag_from(diag, inv_diag);
        let use_mul = inv_diag.is_finite() && inv_diag != T::ZERO;
        let mut l_bad = false;

        for l_pos in ls..le {
            let r = ctx.slot_l_indices[l_pos].to_usize();
            let xr = x[r];
            x[r] = T::ZERO;
            let val = if safe_inv != T::ZERO {
                KernelScalar::mul_fast(xr, safe_inv)
            } else {
                div_with_inv(xr, diag, inv_diag, use_mul)
            };

            if !val.is_finite() {
                l_bad = true;
            }

            out.l_values[l_pos - l_base] = val;
        }

        if l_bad {
            out.col_state[slot].store(STATE_FAILED, Ordering::Release);
            ctx.first_bad_col.fetch_min(k, Ordering::AcqRel);
            ctx.interrupt.store(true, Ordering::Release);
            break;
        }

        let local_s = slot - slot_start;
        out.u_diag[local_s] = diag;
        out.u_inv_diag[local_s] = safe_inv;
        out.col_state[slot].store(STATE_DONE, Ordering::Release);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn copy_completed_pipeline_tail<T: KernelScalar>(
    tail_start: usize,
    n: usize,
    slot_l_ptrs: &[usize],
    slot_u_ptrs: &[usize],
    col_state: &[AtomicU8],
    atomic_l: &AtomicScalarBuf<T>,
    atomic_u: &AtomicScalarBuf<T>,
    atomic_diag: &AtomicScalarBuf<T>,
    atomic_inv_diag: &AtomicScalarBuf<T>,
    dst_l: &mut [T],
    dst_u: &mut [T],
    dst_diag: &mut [T],
    dst_inv_diag: &mut [T],
) {
    let tail_l_base = slot_l_ptrs[tail_start];
    let tail_u_base = slot_u_ptrs[tail_start];

    for slot in tail_start..n {
        if col_state[slot].load(Ordering::Acquire) != STATE_DONE {
            continue;
        }

        let ls = slot_l_ptrs[slot];
        let le = slot_l_ptrs[slot + 1];

        for (offset, dst) in dst_l[ls..le].iter_mut().enumerate() {
            *dst = atomic_l.load((ls + offset) - tail_l_base);
        }

        let us = slot_u_ptrs[slot];
        let ue = slot_u_ptrs[slot + 1];

        for (offset, dst) in dst_u[us..ue].iter_mut().enumerate() {
            *dst = atomic_u.load((us + offset) - tail_u_base);
        }

        dst_diag[slot] = atomic_diag.load(slot - tail_start);
        dst_inv_diag[slot] = atomic_inv_diag.load(slot - tail_start);
    }
}
