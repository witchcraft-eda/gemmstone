//! Caracal-style right-looking out-of-core supernodal Cholesky factorization with target-`cblk`
//! residency caching, immediate source-`cblk` slot recycling upon final trailing `GEMM`
//! consumption, and overlapped asynchronous eviction (SC '25 `10.1145/3712285.3759792`).
#![forbid(unsafe_code)]

use super::cholesky::{
    deterministic_gemm_options, gather_lower_entry_value, map_sorted_subset,
    snode_kernel_scratch_req,
};
use crate::cholesky::symbolic::{SupernodalSymbolic, SymbolicCholesky};
use crate::index::SparseIndex;
use crate::ooc::pager::{BudgetGuard, OocFactorStore, OocOptions, OocScalar};
use gemmstone_core::{
    Accum, Conj, ConjTrans, Diag, Executor, Float, KernelScalar, Magnitude, MatrixView,
    MatrixViewMut, MemBuffer, MemStack, One, OpSide, Side, SolveError, Zero,
};
use gemmstone_kernels::{HerkTrans, gemm_conj_with_options, herk_with_options, potrf, trsm};
use std::sync::Arc;

struct TargetResidentSlot<T> {
    buf: Vec<T>,
    guard: BudgetGuard,
}

/// Pop a recycled working buffer of length `len` (reusing existing capacity when available),
/// recording a slot recycle in `store`'s telemetry whenever a buffer is reused.
fn acquire_slot_vec<T: KernelScalar>(
    free_slots: &mut Vec<Vec<T>>,
    len: usize,
    store: &OocFactorStore,
) -> Vec<T> {
    // Prefer the smallest recycled buffer whose capacity already covers `len`.
    let mut best_idx: Option<usize> = None;
    let mut best_cap = usize::MAX;

    for (idx, v) in free_slots.iter().enumerate() {
        let c = v.capacity();

        if c >= len && c < best_cap {
            best_cap = c;
            best_idx = Some(idx);
        }
    }

    if let Some(idx) = best_idx {
        let mut buf = free_slots.swap_remove(idx);
        buf.clear();
        buf.resize(len, T::ZERO);
        store.record_recycled_slot();
        return buf;
    }

    if let Some(mut buf) = free_slots.pop() {
        buf.clear();
        buf.resize(len, T::ZERO);
        store.record_recycled_slot();
        return buf;
    }

    vec![T::ZERO; len]
}

/// Right-looking supernodal out-of-core Cholesky factorization with target-`cblk` residency
/// caching and immediate source-`cblk` slot recycling + overlapped asynchronous eviction.
///
/// Returns `Ok(Some((store, max_panel_elems)))` on success, or `Ok(None)` if the hard RAM budget
/// is too narrow to hold a `(source_cblk, target_cblk)` pair simultaneously (allowing clean
/// fallback to left-looking OOC Cholesky with final-consumer eviction).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_factor_supernodal_ooc_right_looking<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    sn: &SupernodalSymbolic,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    options: &OocOptions,
    exec: Executor<'_>,
) -> Result<Option<(OocFactorStore, usize)>, SolveError> {
    let num_snodes = sn.num_supernodes();
    let budget_limit = options.effective_budget_bytes();

    // 1. Build outgoing right-looking update lists `out_upds[k]` (transpose of `sn.upd_entries`)
    //    and verify that every active `(source_k, target_dst)` pair fits inside `budget_limit`.
    let mut out_upds: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); num_snodes];
    let mut max_panel_elems = 0usize;

    for s in 0..num_snodes {
        let elems = sn.val_ptrs[s + 1] - sn.val_ptrs[s];

        if elems > max_panel_elems {
            max_panel_elems = elems;
        }

        for upd in &sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]] {
            out_upds[upd.src_snode].push((s, upd.p_start, upd.p_end));
        }
    }

    for (k, list) in out_upds.iter_mut().enumerate() {
        list.sort_unstable_by_key(|&(dst, _, _)| dst);
        let k_bytes =
            ((sn.val_ptrs[k + 1] - sn.val_ptrs[k]) as u64).saturating_mul(T::BYTE_SIZE as u64);

        for &(dst, _, _) in list.iter() {
            let dst_bytes = ((sn.val_ptrs[dst + 1] - sn.val_ptrs[dst]) as u64)
                .saturating_mul(T::BYTE_SIZE as u64);

            if k_bytes.saturating_add(dst_bytes) > budget_limit {
                return Ok(None);
            }
        }
    }

    let store = OocFactorStore::with_capacity(num_snodes, options)?;
    let shared_budget = Arc::clone(store.budget());
    let mut spill_opts = options.clone();
    spill_opts.shared_budget = Some(shared_budget);
    spill_opts.prefetch_depth = 0;

    let mut spill_store: Option<OocFactorStore> = None;
    let mut target_resident: Vec<Option<TargetResidentSlot<T>>> =
        (0..num_snodes).map(|_| None).collect();
    let mut target_spilled: Vec<Option<usize>> = vec![None; num_snodes];
    let mut target_initialized = vec![false; num_snodes];
    let mut free_slots: Vec<Vec<T>> = Vec::new();

    let gemm_opts = deterministic_gemm_options(exec, true);
    let mut upd_buf = vec![T::ZERO; sn.max_upd_elems];
    let mut rel_map = vec![0usize; sn.max_panel_rows];
    let mut kernel_buf = MemBuffer::new(snode_kernel_scratch_req::<T>(sn, exec));

    // Helper closure to reserve `need_bytes` against `store`'s shared `MemoryBudget`, spilling
    // farthest-future resident targets into `spill_store` if resident targets occupy RAM.
    let reserve_or_spill_target = |need_bytes: u64,
                                   exclude_a: usize,
                                   exclude_b: usize,
                                   store: &OocFactorStore,
                                   spill_store: &mut Option<OocFactorStore>,
                                   target_resident: &mut [Option<TargetResidentSlot<T>>],
                                   target_spilled: &mut [Option<usize>],
                                   free_slots: &mut Vec<Vec<T>>|
     -> Result<BudgetGuard, SolveError> {
        loop {
            if let Some(guard) = store.try_reserve_working_bytes(need_bytes)? {
                return Ok(guard);
            }

            // Pick the farthest-future (largest `t`) resident target to spill to NVMe scratch.
            let mut victim_opt: Option<usize> = None;

            for t in (0..num_snodes).rev() {
                if t != exclude_a && t != exclude_b && target_resident[t].is_some() {
                    victim_opt = Some(t);
                    break;
                }
            }

            let Some(victim) = victim_opt else {
                return store.reserve_working_bytes(need_bytes);
            };

            let Some(slot) = target_resident[victim].take() else {
                continue;
            };

            if spill_store.is_none() {
                *spill_store = Some(OocFactorStore::with_capacity(num_snodes, &spill_opts)?);
            }

            let sp = spill_store
                .as_ref()
                .ok_or(SolveError::InvalidFactorization)?;
            let mut encoded = Vec::with_capacity(slot.guard.bytes() as usize);
            T::encode_slice(&slot.buf, &mut encoded);
            sp.store_block_and_evict_async(victim, encoded, slot.guard)?;
            target_spilled[victim] = Some(victim);
            free_slots.push(slot.buf);
            // Wait until the spilled write completes so RAM bytes are actually released.
            sp.evict_unpinned()?;
        }
    };

    for k in 0..num_snodes {
        if k.is_multiple_of(32) {
            exec.check_cancelled()?;
        }

        let c0 = sn.col_ptrs[k];
        let c1 = sn.col_ptrs[k + 1];
        let w_k = c1 - c0;
        let k_rows = &sn.rows[sn.row_ptrs[k]..sn.row_ptrs[k + 1]];
        let m_k = k_rows.len();
        let h_k = m_k - w_k;
        let k_len = sn.val_ptrs[k + 1] - sn.val_ptrs[k];
        let k_bytes = (k_len as u64).saturating_mul(T::BYTE_SIZE as u64);

        // 1. Obtain `k`'s accumulated target-`cblk` panel (preferring already-resident cache!).
        let mut active_k = if let Some(slot) = target_resident[k].take() {
            store.record_target_residency_hit();
            slot
        } else if let Some(sp_id) = target_spilled[k].take() {
            let pre_guard = reserve_or_spill_target(
                k_bytes,
                k,
                k,
                &store,
                &mut spill_store,
                &mut target_resident,
                &mut target_spilled,
                &mut free_slots,
            )?;
            let mut buf = acquire_slot_vec(&mut free_slots, k_len, &store);
            drop(pre_guard);

            if let Some(ref sp) = spill_store {
                let pinned = sp.pin_block(sp_id)?;
                T::decode_into(pinned.as_bytes(), &mut buf)?;
                drop(pinned);
                sp.mark_block_final_consumed(sp_id)?;
            }

            let guard = store.reserve_working_bytes(k_bytes)?;
            TargetResidentSlot { buf, guard }
        } else {
            let guard = reserve_or_spill_target(
                k_bytes,
                k,
                k,
                &store,
                &mut spill_store,
                &mut target_resident,
                &mut target_spilled,
                &mut free_slots,
            )?;
            let mut buf = acquire_slot_vec(&mut free_slots, k_len, &store);

            if !target_initialized[k] {
                scatter_panel_input(
                    vals,
                    symbolic,
                    sn,
                    k,
                    local_a_scale,
                    eps_imag_scale,
                    &mut buf,
                )?;
                target_initialized[k] = true;
            }

            TargetResidentSlot { buf, guard }
        };

        // 2. Factor `k`'s diagonal block `L_11` with `potrf` and off-diagonal `L_21` with `trsm`.
        {
            let kernel_stack = MemStack::new(&mut kernel_buf);
            let panel_view = MatrixViewMut::from_col_major(&mut active_k.buf, m_k, w_k)?;
            let (mut l11, l21) = panel_view.split_at_rows(w_k)?;

            potrf::factor_in_place_with_policy(
                l11.reborrow(),
                Side::Lower,
                potrf::HermitianDiagPolicy::ProjectReal,
                Executor::Seq,
                kernel_stack,
            )
            .map_err(|e| e.map_pivot(|local_i| symbolic.perm()[c0 + local_i]))?;

            if h_k > 0 {
                trsm(
                    OpSide::Right,
                    Side::Lower,
                    Diag::NonUnit,
                    ConjTrans::ConjTrans,
                    l11.as_view(),
                    l21,
                    Executor::Seq,
                    kernel_stack,
                )?;
            }
        }

        // 3. Apply right-looking trailing `HERK + GEMM` updates from `k` to every target `dst`,
        //    keeping active target `cblk`s resident in `target_resident`.
        let lk_view = MatrixView::from_col_major(&active_k.buf, m_k, w_k)?;

        for &(dst, p_start, p_end) in &out_upds[k] {
            let dst_c0 = sn.col_ptrs[dst];
            let dst_c1 = sn.col_ptrs[dst + 1];
            let w_dst = dst_c1 - dst_c0;
            let dst_rows = &sn.rows[sn.row_ptrs[dst]..sn.row_ptrs[dst + 1]];
            let m_dst = dst_rows.len();
            let h_dst = m_dst - w_dst;
            let dst_len = sn.val_ptrs[dst + 1] - sn.val_ptrs[dst];
            let dst_bytes = (dst_len as u64).saturating_mul(T::BYTE_SIZE as u64);

            if target_resident[dst].is_some() {
                store.record_target_residency_hit();
            } else if let Some(sp_id) = target_spilled[dst].take() {
                let pre_guard = reserve_or_spill_target(
                    dst_bytes,
                    k,
                    dst,
                    &store,
                    &mut spill_store,
                    &mut target_resident,
                    &mut target_spilled,
                    &mut free_slots,
                )?;
                let mut buf_dst = acquire_slot_vec(&mut free_slots, dst_len, &store);
                drop(pre_guard);

                if let Some(ref sp) = spill_store {
                    let pinned = sp.pin_block(sp_id)?;
                    T::decode_into(pinned.as_bytes(), &mut buf_dst)?;
                    drop(pinned);
                    sp.mark_block_final_consumed(sp_id)?;
                }

                let guard_dst = store.reserve_working_bytes(dst_bytes)?;
                target_resident[dst] = Some(TargetResidentSlot {
                    buf: buf_dst,
                    guard: guard_dst,
                });
            } else {
                let guard_dst = reserve_or_spill_target(
                    dst_bytes,
                    k,
                    dst,
                    &store,
                    &mut spill_store,
                    &mut target_resident,
                    &mut target_spilled,
                    &mut free_slots,
                )?;
                let mut buf_dst = acquire_slot_vec(&mut free_slots, dst_len, &store);

                if !target_initialized[dst] {
                    scatter_panel_input(
                        vals,
                        symbolic,
                        sn,
                        dst,
                        local_a_scale,
                        eps_imag_scale,
                        &mut buf_dst,
                    )?;
                    target_initialized[dst] = true;
                }

                target_resident[dst] = Some(TargetResidentSlot {
                    buf: buf_dst,
                    guard: guard_dst,
                });
            }

            let Some(dst_slot) = target_resident[dst].as_mut() else {
                return Err(SolveError::InvalidFactorization);
            };
            let panel_dst = &mut dst_slot.buf;

            let r_top = p_end - p_start;
            let r_bot = m_k - p_end;
            let r_tot = m_k - p_start;
            let a1 = lk_view.slice(p_start..p_end, 0..w_k)?;
            let kernel_stack = MemStack::new(&mut kernel_buf);

            if r_top == w_dst {
                {
                    let panel_view = MatrixViewMut::from_col_major(panel_dst, m_dst, w_dst)?;
                    let (mut l11, mut l21) = panel_view.split_at_rows(w_dst)?;

                    herk_with_options(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        a1,
                        l11.reborrow(),
                        Accum::Add,
                        -T::Real::ONE,
                        exec,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    if r_bot > 0 && r_bot == h_dst {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            l21.reborrow(),
                            Accum::Add,
                            -T::ONE,
                            exec,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                if r_bot > 0 && r_bot < h_dst {
                    let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                    let upd_bot_len = r_bot * w_dst;
                    let upd_bot_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_bot_len], r_bot, w_dst)?;
                    gemm_conj_with_options(
                        a2,
                        Conj::No,
                        a1.transpose(),
                        Conj::Yes,
                        upd_bot_view,
                        Accum::Replace,
                        T::ONE,
                        exec,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    map_sorted_subset(
                        &k_rows[p_end..m_k],
                        &dst_rows[w_dst..m_dst],
                        w_dst,
                        &mut rel_map[..r_bot],
                    );

                    for j in 0..w_dst {
                        let dst_col = &mut panel_dst[j * m_dst..(j + 1) * m_dst];
                        let src_col = &upd_buf[j * r_bot..(j + 1) * r_bot];

                        for (i, &dst_r) in rel_map[..r_bot].iter().enumerate() {
                            dst_col[dst_r] -= src_col[i];
                        }
                    }
                }
            } else {
                let upd_len = r_tot * r_top;
                {
                    let upd_view =
                        MatrixViewMut::from_col_major(&mut upd_buf[..upd_len], r_tot, r_top)?;
                    let (mut upd_top, mut upd_bot) = upd_view.split_at_rows(r_top)?;

                    herk_with_options(
                        Side::Lower,
                        HerkTrans::NoTrans,
                        a1,
                        upd_top.reborrow(),
                        Accum::Replace,
                        T::Real::ONE,
                        exec,
                        gemm_opts,
                        kernel_stack,
                    )?;

                    if r_bot > 0 {
                        let a2 = lk_view.slice(p_end..m_k, 0..w_k)?;
                        gemm_conj_with_options(
                            a2,
                            Conj::No,
                            a1.transpose(),
                            Conj::Yes,
                            upd_bot.reborrow(),
                            Accum::Replace,
                            T::ONE,
                            exec,
                            gemm_opts,
                            kernel_stack,
                        )?;
                    }
                }

                for (i, &r_global) in k_rows[p_start..p_end].iter().enumerate() {
                    rel_map[i] = r_global - dst_c0;
                }

                if r_bot > 0 {
                    map_sorted_subset(
                        &k_rows[p_end..m_k],
                        &dst_rows[w_dst..m_dst],
                        w_dst,
                        &mut rel_map[r_top..r_tot],
                    );
                }

                for j in 0..r_top {
                    let dst_col_idx = rel_map[j];
                    let dst_col = &mut panel_dst[dst_col_idx * m_dst..(dst_col_idx + 1) * m_dst];
                    let src_col = &upd_buf[j * r_tot..(j + 1) * r_tot];

                    dst_col[dst_col_idx] =
                        T::from_real(dst_col[dst_col_idx].real() - src_col[j].real());

                    for i in (j + 1)..r_tot {
                        dst_col[rel_map[i]] -= src_col[i];
                    }
                }
            }
        }

        // 4. Final trailing GEMM consumption of source `cblk = k` just finished!
        //    Persist `k` into `OocFactorStore` with immediate overlapped async eviction AND
        //    immediately recycle `active_k.buf` back into `free_slots` for upcoming target `cblk`s.
        let mut encoded = Vec::with_capacity(k_bytes as usize);
        T::encode_slice(&active_k.buf, &mut encoded);
        store.store_block_and_evict_async(k, encoded, active_k.guard)?;
        free_slots.push(active_k.buf);
    }

    drop(spill_store);
    Ok(Some((store, max_panel_elems)))
}

fn scatter_panel_input<T: KernelScalar, I: SparseIndex>(
    vals: &[T],
    symbolic: &SymbolicCholesky<I>,
    sn: &SupernodalSymbolic,
    s: usize,
    local_a_scale: &[T::Real],
    eps_imag_scale: T::Real,
    panel_s: &mut [T],
) -> Result<(), SolveError> {
    let c0 = sn.col_ptrs[s];
    let c1 = sn.col_ptrs[s + 1];
    let w = c1 - c0;
    let m = sn.row_ptrs[s + 1] - sn.row_ptrs[s];
    panel_s.fill(T::ZERO);

    for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
        panel_s[entry.panel_offset] = gather_lower_entry_value(vals, entry);
    }

    for c in 0..w {
        let global_k = c0 + c;
        let b_kk = panel_s[c * m + c];
        let b_re = b_kk.real();

        if b_re <= T::Real::ZERO {
            return Err(SolveError::not_positive_definite(symbolic.perm()[global_k]));
        }

        if b_kk.imag() != T::Real::ZERO {
            let local_scale = local_a_scale[global_k].max(b_re);
            let imag_tol = eps_imag_scale * local_scale;

            if b_kk.imag().abs() > imag_tol {
                return Err(SolveError::NotHermitian);
            }
        }

        panel_s[c * m + c] = T::from_real(b_re);
    }

    Ok(())
}
