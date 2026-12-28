//! Pre-resolved scalar and supernodal `SME2` refactorization tapes for zero-DFS `NumericLu::refactor`.

use crate::index::SparseIndex;
use crate::lu::symbolic::MAX_SUPERNODE_PANEL;
use gemmstone_core::{Executor, KernelScalar, MemStack};
use gemmstone_kernels::{Accum, gemm_field_scratch_req, gemm_field_slice};

use super::{BlockFactor, UNPIVOTED};

/// Dimensions `(h_sub, sw, pw)` of a dense supernode GEMM tile `T = L21 * U`.
#[derive(Clone, Copy)]
pub(super) struct TileDims {
    pub(super) h_sub: usize,
    pub(super) sw: usize,
    pub(super) pw: usize,
}

/// Safe `SME2`-accelerated dense tile multiplication `T(h_sub × pw) = L21(h_sub × sw) * U(sw × pw)`
/// delegating to `gemmstone_kernels::gemm_field_slice` under `#![forbid(unsafe_code)]`.
#[inline]
pub(super) fn gemm_l21_u_tile<T: KernelScalar>(
    l21: &[T],
    u_tile: &[T],
    t_tile: &mut [T],
    dims: TileDims,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> bool {
    let TileDims { h_sub, sw, pw } = dims;
    let req = gemm_field_scratch_req::<T>(h_sub, sw, pw, exec);
    if !stack.can_hold(req) {
        return false;
    }
    let _permit = exec.try_acquire_matrix_unit();
    gemm_field_slice(
        l21,
        u_tile,
        t_tile,
        h_sub,
        sw,
        pw,
        Accum::Replace,
        T::ONE,
        exec,
        stack,
    )
    .is_ok()
}

/// Pre-resolved branchless scatter tape for fixed-pivot `NumericLu::refactor`.
///
/// Stores only `(mat_values_idx, pivoted_row)` pairs (`1` allocation of size `nnz(block)`)
/// so `NumericLu::factor` pays negligible setup cost while `refactor` eliminates every
/// `inv_row_perm[local_rows[pos]]` indirection and bounds branch.
#[derive(Clone, Debug, Default)]
pub(super) struct RefactorTape {
    pub(super) scatter_pairs: Vec<(u32, u32)>,
    pub(super) source_id: u64,
    pub(super) valid: bool,
}

/// Contiguous row-major dense lower-triangular panel `[L_11; L_21]` for a supernode `[col_start..col_start+width)`.
#[derive(Clone, Debug)]
pub(super) struct SupernodePanel<T: KernelScalar> {
    pub(super) col_start: usize,
    pub(super) width: usize,
    /// Pivoted row indices (`0..width` are `col_start..col_start+width`, `width..` are strictly below).
    pub(super) rows: Vec<u32>,
    /// Contiguous row-major `(rows.len() × width)` dense storage of `[L_11; L_21]`.
    pub(super) l_dense: Vec<T>,
}

/// One pre-recorded upstream update step inside a supernodal refactor panel.
#[derive(Clone, Debug)]
pub(super) enum RefactorUpdateStep {
    /// Upstream dense supernode update (`L_11` forward solve + `SME2` `L_21 * U_tile` GEMM).
    Supernode {
        snode_id: usize,
        active_cols: Vec<u16>,
        u_slots: Vec<(u16, u16, u32)>,
    },
    /// Upstream standalone sparse column update.
    Column { col: u32, u_slots: Vec<(u16, u32)> },
}

#[derive(Clone, Debug)]
pub(super) struct RefactorPanelPlan {
    pub(super) col_start: usize,
    pub(super) width: usize,
    pub(super) upstream: Vec<RefactorUpdateStep>,
    pub(super) intra_u_slots: Vec<(u16, u16, u32)>,
    pub(super) target_snode: Option<usize>,
    pub(super) l_base_pos: usize,
    pub(super) l_dense_offsets: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub(super) struct SupernodalRefactorPlan<T: KernelScalar> {
    pub(super) snodes: Vec<SupernodePanel<T>>,
    pub(super) panels: Vec<RefactorPanelPlan>,
    pub(super) max_pw: usize,
    pub(super) max_sw: usize,
    pub(super) max_h_sub: usize,
    pub(super) enabled: bool,
}

impl<T: KernelScalar, I: SparseIndex> BlockFactor<T, I> {
    /// Build pre-resolved branchless [`RefactorTape`] after `factor_block` establishes `inv_row_perm`.
    pub(super) fn compile_refactor_tape(
        &mut self,
        local_rows: &[I],
        src_indices: &[usize],
        source_id: u64,
    ) {
        let n = self.size;
        self.tape.scatter_pairs.clear();
        self.tape.source_id = source_id;
        self.tape.valid = false;
        if n > u32::MAX as usize {
            return;
        }
        self.tape.scatter_pairs.reserve(src_indices.len());
        for (&lr, &src) in local_rows.iter().zip(src_indices.iter()) {
            let piv_r = self.inv_row_perm[lr.to_usize()];
            if piv_r >= n || src > u32::MAX as usize {
                self.tape.scatter_pairs.clear();
                return;
            }
            self.tape.scatter_pairs.push((src as u32, piv_r as u32));
        }
        self.tape.valid = true;
    }

    /// Compile the supernodal `SME2` refactor plan (`ZERO` DFS during `refactor`) from finalized
    /// pivoted `L`/`U` factors and packed supernodes.
    pub(super) fn compile_supernodal_refactor_plan(
        &mut self,
        snodes: Vec<SupernodePanel<T>>,
        col_to_snode: &[usize],
    ) {
        let n = self.size;
        self.snode_plan.enabled = false;
        self.snode_plan.panels.clear();
        // With pivots resolved, the scalar tape is competitive on moderate
        // fill. Reserve packed updates for denser factors with SME2-viable supernodes.
        if self.l_values.len().saturating_add(self.u_values.len()) < n.saturating_mul(48) {
            self.snode_plan.snodes.clear();
            return;
        }
        self.snode_plan.snodes = snodes;
        if self.snode_plan.snodes.is_empty() || !self.tape.valid {
            return;
        }
        let mut has_sme2_snode = false;
        let mut max_sw = 0usize;
        let mut max_h_sub = 0usize;
        for s in &self.snode_plan.snodes {
            let h_sub = s.rows.len().saturating_sub(s.width);
            max_sw = max_sw.max(s.width);
            max_h_sub = max_h_sub.max(h_sub);
            if s.width >= 16 && h_sub >= 16 {
                has_sme2_snode = true;
            }
        }
        if !has_sme2_snode {
            self.snode_plan.snodes.clear();
            return;
        }

        let mut raw_panels: Vec<(usize, usize, Option<usize>)> = Vec::new();
        let mut c = 0usize;
        while c < n {
            let sid = col_to_snode[c];
            if sid != UNPIVOTED {
                let s = &self.snode_plan.snodes[sid];
                debug_assert_eq!(s.col_start, c);
                raw_panels.push((c, c + s.width, Some(sid)));
                c += s.width;
            } else {
                raw_panels.push((c, c + 1, None));
                c += 1;
            }
        }

        let mut row_pos = vec![u32::MAX; n];
        let mut max_pw = 0usize;
        let mut panels = Vec::with_capacity(raw_panels.len());

        for (k0, k1, target_snode) in raw_panels {
            let pw = k1 - k0;
            max_pw = max_pw.max(pw);

            let mut upstream_keys: Vec<(usize, bool, usize, u16, u32)> = Vec::new();
            let mut intra_u_slots: Vec<(u16, u16, u32)> = Vec::new();
            for pc in 0..pw {
                let k = k0 + pc;
                for u_pos in self.u_ptrs[k]..self.u_ptrs[k + 1] {
                    let j = self.u_indices[u_pos].to_usize();
                    if j >= k0 {
                        debug_assert!(j < k);
                        intra_u_slots.push(((j - k0) as u16, pc as u16, u_pos as u32));
                    } else {
                        let sid = col_to_snode[j];
                        if sid != UNPIVOTED {
                            let s0 = self.snode_plan.snodes[sid].col_start;
                            upstream_keys.push((s0, true, sid, pc as u16, u_pos as u32));
                        } else {
                            upstream_keys.push((j, false, j, pc as u16, u_pos as u32));
                        }
                    }
                }
            }
            intra_u_slots.sort_unstable();
            upstream_keys
                .sort_unstable_by_key(|&(col, is_sn, id, pc, upos)| (col, !is_sn, id, pc, upos));

            let mut upstream: Vec<RefactorUpdateStep> = Vec::new();
            let mut idx = 0usize;
            while idx < upstream_keys.len() {
                let (sort_col, is_sn, id, _, _) = upstream_keys[idx];
                if is_sn {
                    let s0 = self.snode_plan.snodes[id].col_start;
                    let start_idx = idx;
                    let mut active_cols: Vec<u16> = Vec::new();
                    while idx < upstream_keys.len()
                        && upstream_keys[idx].1
                        && upstream_keys[idx].2 == id
                    {
                        let pc = upstream_keys[idx].3;
                        if active_cols.last().copied() != Some(pc) {
                            active_cols.push(pc);
                        }
                        idx += 1;
                    }
                    let mut col_to_act = [u16::MAX; MAX_SUPERNODE_PANEL];
                    for (a_idx, &pc) in active_cols.iter().enumerate() {
                        col_to_act[pc as usize] = a_idx as u16;
                    }
                    let mut u_slots = Vec::with_capacity(idx - start_idx);
                    for &(_, _, _, pc, u_pos) in &upstream_keys[start_idx..idx] {
                        let j = self.u_indices[u_pos as usize].to_usize();
                        u_slots.push(((j - s0) as u16, col_to_act[pc as usize], u_pos));
                    }
                    upstream.push(RefactorUpdateStep::Supernode {
                        snode_id: id,
                        active_cols,
                        u_slots,
                    });
                } else {
                    let mut u_slots = Vec::new();
                    while idx < upstream_keys.len()
                        && !upstream_keys[idx].1
                        && upstream_keys[idx].0 == sort_col
                    {
                        u_slots.push((upstream_keys[idx].3, upstream_keys[idx].4));
                        idx += 1;
                    }
                    upstream.push(RefactorUpdateStep::Column {
                        col: sort_col as u32,
                        u_slots,
                    });
                }
            }

            let l_base_pos = self.l_ptrs[k0];
            let l_end_pos = self.l_ptrs[k1];
            let mut l_dense_offsets = Vec::new();
            if let Some(sid) = target_snode {
                let s = &self.snode_plan.snodes[sid];
                for (r_idx, &r_piv) in s.rows.iter().enumerate() {
                    row_pos[r_piv as usize] = r_idx as u32;
                }
                l_dense_offsets.reserve(l_end_pos - l_base_pos);
                for pc in 0..pw {
                    let k = k0 + pc;
                    for l_pos in self.l_ptrs[k]..self.l_ptrs[k + 1] {
                        let r_local = row_pos[self.l_indices[l_pos].to_usize()];
                        debug_assert_ne!(r_local, u32::MAX);
                        l_dense_offsets.push(r_local * (s.width as u32) + (pc as u32));
                    }
                }
                for &r_piv in &s.rows {
                    row_pos[r_piv as usize] = u32::MAX;
                }
            }

            panels.push(RefactorPanelPlan {
                col_start: k0,
                width: pw,
                upstream,
                intra_u_slots,
                target_snode,
                l_base_pos,
                l_dense_offsets,
            });
        }

        self.snode_plan.panels = panels;
        self.snode_plan.max_pw = max_pw;
        self.snode_plan.max_sw = max_sw;
        self.snode_plan.max_h_sub = max_h_sub;
        self.snode_plan.enabled = true;
    }
}
