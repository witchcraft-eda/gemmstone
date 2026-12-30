//! Wave-free dynamic critical-path Communication-Avoiding Tournament-Pivoting LU (`tile_calu`)
//! over Morton Z-order [`TileMat<T>`].
//!
//! Each panel step `k` executes both the leaf extractions (`TourneyLeaf`) and the binary-tree
//! blocked BLAS-3 tournament reductions (`TourneyMerge`, depth `ceil(log2(mt - k))`) directly as
//! parallel tasks inside the wave-free DAG, followed by `PanelFactor(k)` (column-`k` swaps +
//! blocked diagonal `GETRF`), `SwapCol(k, j)`, `TrsmPanel(k, i)`, `TrsmTop(k, j)`, and
//! `TrailingGemm(k, i, j)` with deferred parallel left-`L` swaps.

use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::tile_dag::scheduler::{LockedRegions, TileDagWorkspace, reserve_exact_grow};
use alloc::vec::Vec;
use gemmstone_core::{
    Executor, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemBuffer, MemStack,
    NumericError, ShapeError, StackReq, Zero, checked_div_field,
};
use gemmstone_kernels::{
    Accum, Conj, gemm_conj, gemm_scratch_req, panel::axpy_contiguous, trsm, trsm_scratch_req,
};
use gemmstone_matrix::TileMat;

/// Inner panel block size for BLAS-3 blocked tournament selection & diagonal `GETRF`.
const CALU_INNER_BLOCK: usize = 32;

#[derive(Clone, Copy, Debug)]
enum CaluTask {
    /// Parallel leaf tournament selection on tile `(i, k)` writing into tournament slot `dst_slot`.
    TourneyLeaf { k: usize, i: usize, dst_slot: usize },
    /// Parallel binary-tree merge of two tournament slots `(left_slot, right_slot) -> dst_slot`.
    TourneyMerge {
        k: usize,
        left_slot: usize,
        right_slot: usize,
        dst_slot: usize,
    },
    /// Read tournament root slot `root_slot` (`usize::MAX` for final single tile), apply swaps
    /// to column `k`, and run blocked BLAS-3 diagonal `GETRF` on `A_{k, k}`.
    PanelFactor { k: usize, root_slot: usize },
    /// Apply step-`k` row swaps to trailing column `j > k` (`A_{k..mt, j}`).
    SwapCol { k: usize, j: usize },
    /// Solve `L_{i, k} * U_{k, k} = A_{i, k}` for panel tile `(i, k)`, `i > k`.
    TrsmPanel { k: usize, i: usize },
    /// Solve `L_{k, k} * U_{k, j} = A_{k, j}` for top row tile `(k, j)`, `j > k`.
    TrsmTop { k: usize, j: usize },
    /// Update `A_{i, j} -= L_{i, k} * U_{k, j}` for `i > k, j > k`.
    Gemm { k: usize, i: usize, j: usize },
    /// Deferred left-`L` swaps on column `j < mt - 1` (applies steps `k = j+1..mt`).
    DeferredSwapLeft { j: usize },
}

/// Owned Tile-DAG CALU factorization `P * A = L * U` stored in Morton Z-order tiles.
///
/// Can be reused across repeated factorizations via [`Self::copy_from_view`] and
/// [`tile_calu_in_place`] with **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct TileCaluFactors<T: KernelScalar> {
    tiles: TileMat<T>,
    global_swaps: Vec<usize>,
    local_swaps: Vec<usize>,
    row_perm: Vec<usize>,
    step_offsets: Vec<usize>,
}

impl<T: KernelScalar> TileCaluFactors<T> {
    /// Allocate storage for a Tile-DAG CALU factorization of an `n × n` matrix with square tile
    /// dimension `tile_size`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_size == 0`, or [`SolveError::Shape`] if
    /// dimensions overflow or allocation fails.
    pub fn try_alloc(n: usize, tile_size: usize) -> Result<Self, SolveError> {
        let tiles = TileMat::try_zeros(n, n, tile_size, tile_size)?;
        let mt = tiles.num_tile_rows();

        let mut global_swaps = Vec::new();
        global_swaps
            .try_reserve_exact(n)
            .map_err(|_| ShapeError::AllocationFailed { elements: n })?;
        global_swaps.resize(n, 0);

        let mut local_swaps = Vec::new();
        local_swaps
            .try_reserve_exact(n)
            .map_err(|_| ShapeError::AllocationFailed { elements: n })?;
        local_swaps.resize(n, 0);

        let mut row_perm = Vec::new();
        row_perm
            .try_reserve_exact(n)
            .map_err(|_| ShapeError::AllocationFailed { elements: n })?;
        row_perm.extend(0..n);

        let mut step_offsets = Vec::new();
        step_offsets
            .try_reserve_exact(mt + 1)
            .map_err(|_| ShapeError::AllocationFailed { elements: mt + 1 })?;
        step_offsets.push(0usize);

        for k in 0..mt {
            let w = n.saturating_sub(k * tile_size).min(tile_size);
            step_offsets.push(step_offsets[k] + w);
        }

        Ok(Self {
            tiles,
            global_swaps,
            local_swaps,
            row_perm,
            step_offsets,
        })
    }

    /// Copy `src` (`n × n`) into this factor container's Morton tiles without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `src.shape() != (self.nrows(), self.nrows())`.
    #[inline]
    pub fn copy_from_view(&mut self, src: MatrixView<'_, T>) -> Result<(), SolveError> {
        self.tiles.copy_from_view(src)
    }

    /// Matrix dimension `n`.
    #[inline]
    pub const fn nrows(&self) -> usize {
        self.tiles.nrows()
    }

    /// Nominal square tile dimension `nb`.
    #[inline]
    pub const fn tile_size(&self) -> usize {
        self.tiles.tile_rows()
    }

    /// Borrow the underlying Morton-ordered `L / U` tile matrix (`L` is unit lower-triangular,
    /// `U` is upper-triangular).
    #[inline]
    pub fn tiles(&self) -> &TileMat<T> {
        &self.tiles
    }

    /// Composed row permutation vector (`row_perm[i]` is the original row residing at row `i`).
    #[inline]
    pub fn row_perm(&self) -> &[usize] {
        &self.row_perm
    }
}

/// Reusable workspace for wave-free Tile-DAG CALU factorization and solve (`alloc_count == 0` on
/// warm loops).
pub struct TileCaluWorkspace<T: KernelScalar> {
    dag: TileDagWorkspace,
    tasks: Vec<CaluTask>,
    last_tile: Vec<usize>,
    trsm_panel_ids: Vec<usize>,
    trsm_top_ids: Vec<usize>,
    col_last_gemms: Vec<Vec<usize>>,
    /// Parallel binary-tree tournament slots (`2 * mt` slots: alternating banks `[0..mt)` and
    /// `[mt..2*mt)` reused across steps `k` with zero races and zero warm allocations).
    slot_vals: Vec<T>,
    slot_val_offsets: Vec<usize>,
    slot_rows: Vec<usize>,
    slot_row_offsets: Vec<usize>,
    slot_counts: Vec<usize>,
    slot_count_offsets: Vec<usize>,
    /// Reusable tournament-level builder scratch (zero warm allocations).
    cur_level_nodes: Vec<(usize, usize)>,
    next_level_nodes: Vec<(usize, usize)>,
    solve_scratch: MemBuffer,
    solve_req: StackReq,
    _marker: core::marker::PhantomData<T>,
}

impl<T: KernelScalar> core::fmt::Debug for TileCaluWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("TileCaluWorkspace")
            .field("dag", &self.dag)
            .field("tasks_cap", &self.tasks.capacity())
            .finish()
    }
}

impl<T: KernelScalar> Default for TileCaluWorkspace<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> TileCaluWorkspace<T> {
    /// Construct an empty workspace with zero heap allocations.
    #[inline]
    pub fn new() -> Self {
        Self {
            dag: TileDagWorkspace::new(),
            tasks: Vec::new(),
            last_tile: Vec::new(),
            trsm_panel_ids: Vec::new(),
            trsm_top_ids: Vec::new(),
            col_last_gemms: Vec::new(),
            slot_vals: Vec::new(),
            slot_val_offsets: Vec::new(),
            slot_rows: Vec::new(),
            slot_row_offsets: Vec::new(),
            slot_counts: Vec::new(),
            slot_count_offsets: Vec::new(),
            cur_level_nodes: Vec::new(),
            next_level_nodes: Vec::new(),
            solve_scratch: MemBuffer::new(StackReq::EMPTY),
            solve_req: StackReq::EMPTY,
            _marker: core::marker::PhantomData,
        }
    }

    /// Preallocate all DAG, parallel tournament-tree, worker scratch, and triangular solve
    /// buffers for matrices up to `n × n` with tile size `tile_size` and up to `max_nrhs`
    /// right-hand side columns.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `tile_size == 0`, or [`SolveError::Shape`] if
    /// allocation fails.
    pub fn prepare(
        &mut self,
        n: usize,
        tile_size: usize,
        max_nrhs: usize,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        if tile_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "tile_size",
                requirement: "tile_size >= 1",
            });
        }

        let mt = n.div_ceil(tile_size);
        let (max_tasks, max_edges) = calu_task_edge_bound(mt);
        let per_worker = calu_worker_scratch_req::<T>(tile_size);
        let lanes = exec.lanes().max(1).min(max_tasks.max(1));
        let fission_req = if lanes > 1 {
            exec.fission_scratch_req(StackReq::EMPTY)
        } else {
            StackReq::EMPTY
        };

        reserve_exact_grow(&mut self.tasks, max_tasks)?;
        reserve_exact_grow(&mut self.last_tile, mt.saturating_mul(mt))?;
        reserve_exact_grow(&mut self.trsm_panel_ids, mt)?;
        reserve_exact_grow(&mut self.trsm_top_ids, mt)?;
        reserve_exact_grow(&mut self.cur_level_nodes, mt)?;
        reserve_exact_grow(&mut self.next_level_nodes, mt)?;
        self.ensure_col_gemm_vecs(mt)?;
        self.ensure_slot_buffers(mt, tile_size)?;
        self.dag
            .reserve(max_tasks, max_edges, lanes, per_worker, fission_req)?;

        if max_nrhs > 0 {
            let sreq = calu_solve_scratch_req::<T>(n, tile_size, max_nrhs, exec);
            self.ensure_solve_scratch(sreq)?;
        }

        Ok(())
    }

    fn ensure_slot_buffers(&mut self, mt: usize, nb: usize) -> Result<(), SolveError> {
        // `2 * mt` slots (bank 0: `0..mt`, bank 1: `mt..2*mt`) allow parallel binary-tree merges
        // with strictly disjoint read/write slots at every tree level!
        let num_slots = mt.saturating_mul(2);
        let block_elems = nb.saturating_mul(nb);
        let total_vals = num_slots.saturating_mul(block_elems);
        let total_rows = num_slots.saturating_mul(nb);

        reserve_exact_grow(&mut self.slot_vals, total_vals)?;
        reserve_exact_grow(&mut self.slot_val_offsets, num_slots + 1)?;
        reserve_exact_grow(&mut self.slot_rows, total_rows)?;
        reserve_exact_grow(&mut self.slot_row_offsets, num_slots + 1)?;
        reserve_exact_grow(&mut self.slot_counts, num_slots)?;
        reserve_exact_grow(&mut self.slot_count_offsets, num_slots + 1)?;

        self.slot_vals.resize(total_vals, T::ZERO);
        self.slot_rows.resize(total_rows, 0);
        self.slot_counts.resize(num_slots, 0);

        self.slot_val_offsets.clear();
        self.slot_row_offsets.clear();
        self.slot_count_offsets.clear();

        for i in 0..=num_slots {
            self.slot_val_offsets.push(i * block_elems);
            self.slot_row_offsets.push(i * nb);
            self.slot_count_offsets.push(i);
        }

        Ok(())
    }

    fn ensure_col_gemm_vecs(&mut self, mt: usize) -> Result<(), SolveError> {
        if self.col_last_gemms.len() < mt {
            let extra = mt - self.col_last_gemms.len();
            self.col_last_gemms
                .try_reserve(extra)
                .map_err(|_| ShapeError::AllocationFailed { elements: mt })?;

            for _ in 0..extra {
                self.col_last_gemms.push(Vec::new());
            }
        }

        for (j, slot) in self.col_last_gemms.iter_mut().enumerate().take(mt) {
            slot.clear();
            let rem = mt.saturating_sub(j + 1);
            reserve_exact_grow(slot, rem.saturating_mul(rem))?;
        }

        Ok(())
    }

    fn ensure_solve_scratch(&mut self, req: StackReq) -> Result<(), SolveError> {
        if req.size_bytes() > self.solve_req.size_bytes()
            || req.align_bytes() > self.solve_req.align_bytes()
        {
            let merged = self.solve_req.or(req);
            self.solve_scratch =
                MemBuffer::try_new(merged).map_err(|_| ShapeError::AllocationFailed {
                    elements: merged.size_bytes(),
                })?;
            self.solve_req = merged;
        }

        Ok(())
    }
}

#[inline]
fn calu_task_edge_bound(mt: usize) -> (usize, usize) {
    let mut tasks = mt.saturating_sub(1); // DeferredSwapLeft
    let mut edges = 0usize;

    for k in 0..mt {
        let rem = mt - 1 - k;
        // (rem+1) TourneyLeaf + rem TourneyMerge + 1 PanelFactor + rem TrsmPanel + rem SwapCol +
        // rem TrsmTop + rem^2 Gemm
        tasks += (rem + 1) + rem + 1 + 3 * rem + rem * rem;
        edges += 2 * (rem + 1)
            + 2 * rem
            + 1
            + rem * (rem + 2)
            + rem
            + 2 * rem
            + 3 * rem * rem
            + rem * rem
            + mt;
    }

    (tasks, edges)
}

#[inline]
fn calu_worker_scratch_req<T: KernelScalar>(nb: usize) -> StackReq {
    // Only ONE `(2*nb) × nb` pair buffer per worker (L2-resident!) — no O(mt) banks!
    let pair_elems = (2 * nb).saturating_mul(nb);
    let inner_trsm = trsm_scratch_req::<T>(OpSide::Left, CALU_INNER_BLOCK, nb, Executor::Seq);
    let inner_gemm = gemm_scratch_req::<T>(2 * nb, CALU_INNER_BLOCK, nb, Executor::Seq);
    let merge_req = StackReq::new_aligned::<T>(pair_elems, LANE_ALIGN)
        .and(StackReq::new::<usize>(2 * nb))
        .and(StackReq::new::<usize>(2 * nb))
        .and(StackReq::new::<usize>(2 * nb))
        .and(StackReq::new::<usize>(nb))
        .and(inner_trsm.or(inner_gemm));

    let trsm_r = trsm_scratch_req::<T>(OpSide::Right, nb, nb, Executor::Seq);
    let trsm_l = trsm_scratch_req::<T>(OpSide::Left, nb, nb, Executor::Seq);
    let gemm_r = gemm_scratch_req::<T>(nb, nb, nb, Executor::Seq);
    merge_req.or(trsm_r).or(trsm_l).or(gemm_r)
}

#[inline]
fn calu_solve_scratch_req<T: KernelScalar>(
    n: usize,
    nb: usize,
    nrhs: usize,
    exec: Executor<'_>,
) -> StackReq {
    let perm_buf = StackReq::new_aligned::<T>(n.saturating_mul(nrhs), LANE_ALIGN);
    let trsm_r = trsm_scratch_req::<T>(OpSide::Left, nb, nrhs, exec);
    let gemm_r = gemm_scratch_req::<T>(nb, nb, nrhs, exec);
    perm_buf.and(trsm_r.or(gemm_r))
}

/// Blocked BLAS-3 rectangular partial-pivoting LU on `rows × cols` column-major scratch matrix `a`,
/// returning the top `r = min(rows, cols)` winning row labels in `out_rows[..r]`.
fn tournament_select_rows<T: KernelScalar>(
    a: &mut [T],
    rows: usize,
    cols: usize,
    in_rows: &[usize],
    piv_rows: &mut [usize],
    out_rows: &mut [usize],
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    let r = rows.min(cols);
    piv_rows[..rows].copy_from_slice(&in_rows[..rows]);
    let mut local_swaps = [0usize; CALU_INNER_BLOCK];

    let mut j0 = 0usize;

    while j0 < r {
        let jb = (r - j0).min(CALU_INNER_BLOCK);

        for (p, swap_slot) in local_swaps.iter_mut().enumerate().take(jb) {
            let j = j0 + p;
            let mut best_row = j;
            let mut best_abs = T::Real::ZERO;
            let col_j = &a[j * rows..(j + 1) * rows];

            for (i, &val) in col_j.iter().enumerate().skip(j) {
                if !val.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let mag = val.abs();

                if mag > best_abs {
                    best_abs = mag;
                    best_row = i;
                }
            }

            *swap_slot = best_row;

            if best_row != j {
                piv_rows.swap(j, best_row);

                for c in j0..(j0 + jb) {
                    a.swap(c * rows + j, c * rows + best_row);
                }
            }

            let piv = a[j * rows + j];

            if piv == T::ZERO {
                continue;
            }

            for i in (j + 1)..rows {
                a[j * rows + i] = checked_div_field(a[j * rows + i], piv)?;
            }

            let rem_rows = rows - (j + 1);

            if rem_rows > 0 && p + 1 < jb {
                let (left_part, right_part) = a.split_at_mut((j + 1) * rows);
                let l_col = &left_part[j * rows + (j + 1)..(j + 1) * rows];

                for c_rel in 0..(jb - p - 1) {
                    let col_slice = &mut right_part[c_rel * rows..(c_rel + 1) * rows];
                    let u_jc = col_slice[j];

                    if u_jc != T::ZERO {
                        axpy_contiguous(-u_jc, l_col, &mut col_slice[(j + 1)..rows])?;
                    }
                }
            }
        }

        let j_next = j0 + jb;

        if j_next < cols {
            for c in j_next..cols {
                let col_c = &mut a[c * rows..(c + 1) * rows];

                for (p, &swap_r) in local_swaps[..jb].iter().enumerate() {
                    let row_p = j0 + p;

                    if swap_r != row_p {
                        col_c.swap(row_p, swap_r);
                    }
                }
            }

            let (left_cols, right_cols) = a.split_at_mut(j_next * rows);
            let panel_slice = &left_cols[j0 * rows..j_next * rows];
            let l_panel = MatrixView::from_col_major(panel_slice, rows, jb)?;
            let l11 = l_panel.slice(j0..j_next, 0..jb)?;
            let mut right_view = MatrixViewMut::from_col_major(right_cols, rows, cols - j_next)?;
            let (top_r, bot_r) = right_view.reborrow().split_at_rows(j_next)?;
            let mut u12 = top_r.into_slice(j0..j_next, 0..(cols - j_next))?;

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                l11,
                u12.reborrow(),
                Executor::Seq,
                stack,
            )?;

            if j_next < rows {
                let l21 = l_panel.slice(j_next..rows, 0..jb)?;
                gemm_conj(
                    l21,
                    Conj::No,
                    u12.as_view(),
                    Conj::No,
                    bot_r,
                    Accum::Add,
                    -T::ONE,
                    Executor::Seq,
                    stack,
                )?;
            }
        }

        j0 = j_next;
    }

    out_rows[..r].copy_from_slice(&piv_rows[..r]);
    Ok(r)
}

/// Blocked BLAS-3 square partial-pivoting LU on `w × w` column-major tile `a`, recording local
/// pivot targets `local_swaps[p] in row_base+p .. row_base+w`.
fn local_tile_getrf<T: KernelScalar>(
    a: &mut [T],
    w: usize,
    row_base: usize,
    local_swaps: &mut [usize],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let mut j0 = 0usize;

    while j0 < w {
        let jb = (w - j0).min(CALU_INNER_BLOCK);

        for p in 0..jb {
            let j = j0 + p;
            let mut best_row = j;
            let mut best_abs = T::Real::ZERO;
            let col_j = &a[j * w..(j + 1) * w];

            for (i, &val) in col_j.iter().enumerate().skip(j) {
                if !val.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let mag = val.abs();

                if mag > best_abs {
                    best_abs = mag;
                    best_row = i;
                }
            }

            if best_abs == T::Real::ZERO {
                return Err(SolveError::Numeric(NumericError::Singular {
                    pivot: row_base + j,
                }));
            }

            local_swaps[j] = row_base + best_row;

            if best_row != j {
                for c in j0..(j0 + jb) {
                    a.swap(c * w + j, c * w + best_row);
                }
            }

            let piv = a[j * w + j];

            for i in (j + 1)..w {
                a[j * w + i] = checked_div_field(a[j * w + i], piv)?;
            }

            let rem_rows = w - (j + 1);

            if rem_rows > 0 && p + 1 < jb {
                let (left_part, right_part) = a.split_at_mut((j + 1) * w);
                let l_col = &left_part[j * w + (j + 1)..(j + 1) * w];

                for c_rel in 0..(jb - p - 1) {
                    let col_slice = &mut right_part[c_rel * w..(c_rel + 1) * w];
                    let u_jc = col_slice[j];

                    if u_jc != T::ZERO {
                        axpy_contiguous(-u_jc, l_col, &mut col_slice[(j + 1)..w])?;
                    }
                }
            }
        }

        for c in 0..j0 {
            let col_c = &mut a[c * w..(c + 1) * w];

            for p in 0..jb {
                let j = j0 + p;
                let swap_r = local_swaps[j] - row_base;

                if swap_r != j {
                    col_c.swap(j, swap_r);
                }
            }
        }

        let j_next = j0 + jb;

        if j_next < w {
            for c in j_next..w {
                let col_c = &mut a[c * w..(c + 1) * w];

                for p in 0..jb {
                    let j = j0 + p;
                    let swap_r = local_swaps[j] - row_base;

                    if swap_r != j {
                        col_c.swap(j, swap_r);
                    }
                }
            }

            let (left_cols, right_cols) = a.split_at_mut(j_next * w);
            let panel_slice = &left_cols[j0 * w..j_next * w];
            let l_panel = MatrixView::from_col_major(panel_slice, w, jb)?;
            let l11 = l_panel.slice(j0..j_next, 0..jb)?;
            let mut right_view = MatrixViewMut::from_col_major(right_cols, w, w - j_next)?;
            let (top_r, bot_r) = right_view.reborrow().split_at_rows(j_next)?;
            let mut u12 = top_r.into_slice(j0..j_next, 0..(w - j_next))?;

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                l11,
                u12.reborrow(),
                Executor::Seq,
                stack,
            )?;

            let l21 = l_panel.slice(j_next..w, 0..jb)?;
            gemm_conj(
                l21,
                Conj::No,
                u12.as_view(),
                Conj::No,
                bot_r,
                Accum::Add,
                -T::ONE,
                Executor::Seq,
                stack,
            )?;
        }

        j0 = j_next;
    }

    Ok(())
}

/// Convert `w` distinct desired winner row indices (`winners[p] >= row_base`) into an equivalent
/// sequence of pairwise swaps `(row_base + p, swap_targets[p])` with `swap_targets[p] >= row_base + p`.
fn winners_to_swap_targets(winners: &mut [usize], row_base: usize, swap_targets: &mut [usize]) {
    let w = winners.len();

    for p in 0..w {
        let dst = row_base + p;
        let src = winners[p];
        swap_targets[p] = src;

        for slot in &mut winners[(p + 1)..w] {
            if *slot == dst {
                *slot = src;
            }
        }
    }
}

/// Apply a sequence of row swaps `(row_base + p, swap_targets[p])` across tile column `col_j`
/// of `a_regions` (locking at most 2 tiles at a time — zero allocations, zero `unsafe`).
#[allow(clippy::too_many_arguments)]
fn apply_swaps_to_tile_col<T: KernelScalar>(
    a_regions: &LockedRegions<'_, T>,
    mt: usize,
    n: usize,
    nb: usize,
    col_j: usize,
    row_base: usize,
    swap_targets: &[usize],
) -> Result<(), SolveError> {
    let tile_h = |tr: usize| n.saturating_sub(tr * nb).min(nb);
    let w_j = n.saturating_sub(col_j * nb).min(nb);

    for (p, &target) in swap_targets.iter().enumerate() {
        let r_a = row_base + p;

        if target == r_a {
            continue;
        }

        let tr_a = r_a / nb;
        let lr_a = r_a - tr_a * nb;
        let tr_b = target / nb;
        let lr_b = target - tr_b * nb;

        if tr_a == tr_b {
            let h = tile_h(tr_a);
            a_regions.with_write(tr_a * mt + col_j, |tile| {
                for c in 0..w_j {
                    tile.swap(c * h + lr_a, c * h + lr_b);
                }

                Ok(())
            })?;
        } else {
            let ha = tile_h(tr_a);
            let hb = tile_h(tr_b);
            a_regions.with_write2(tr_a * mt + col_j, tr_b * mt + col_j, |ta, tb| {
                for c in 0..w_j {
                    core::mem::swap(&mut ta[c * ha + lr_a], &mut tb[c * hb + lr_b]);
                }

                Ok(())
            })?;
        }
    }

    Ok(())
}

/// Parallel leaf extraction task: copies/selects up to `w` rows from tile `(tr, k)` into a
/// tournament slot.
#[allow(clippy::too_many_arguments)]
fn kernel_tourney_leaf<T: KernelScalar>(
    a_regions: &LockedRegions<'_, T>,
    mt: usize,
    n: usize,
    nb: usize,
    k: usize,
    tr: usize,
    out_vals: &mut [T],
    out_rows: &mut [usize],
    out_count: &mut [usize],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let w = n.saturating_sub(k * nb).min(nb);
    let h = n.saturating_sub(tr * nb).min(nb);
    let r0 = tr * nb;

    if h <= w {
        for (r, slot) in out_rows.iter_mut().enumerate().take(h) {
            *slot = r0 + r;
        }

        out_count[0] = h;
        return a_regions.with_read(tr * mt + k, |tile| {
            out_vals[..h * w].copy_from_slice(&tile[..h * w]);
            Ok(())
        });
    }

    let (mut work, stack) = stack.make_aligned_with::<T>(h * w, LANE_ALIGN, |_| T::ZERO);
    let (in_rows, stack) = stack.make_with::<usize>(h, |idx| r0 + idx);
    let (mut piv_tmp, stack) = stack.make_with::<usize>(h, |_| 0);

    a_regions.with_read(tr * mt + k, |tile| {
        work.copy_from_slice(&tile[..h * w]);
        Ok(())
    })?;

    let selected = tournament_select_rows(
        &mut work,
        h,
        w,
        &in_rows,
        &mut piv_tmp,
        &mut out_rows[..w],
        stack,
    )?;
    out_count[0] = selected;

    a_regions.with_read(tr * mt + k, |tile| {
        for c in 0..w {
            for (lr, &grow) in out_rows[..selected].iter().enumerate() {
                out_vals[c * selected + lr] = tile[c * h + (grow - r0)];
            }
        }

        Ok(())
    })
}

/// Parallel binary-tree tournament merge task: stacks `(left_slot, right_slot)`, runs blocked
/// BLAS-3 partial-pivoting LU to pick the top `min(c_l + c_r, w)` rows, and writes their original
/// entries & global row labels into `dst_slot`.
#[allow(clippy::too_many_arguments)]
fn kernel_tourney_merge<T: KernelScalar>(
    slot_vals: &LockedRegions<'_, T>,
    slot_rows: &LockedRegions<'_, usize>,
    slot_cnt: &LockedRegions<'_, usize>,
    w: usize,
    left_slot: usize,
    right_slot: usize,
    dst_slot: usize,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let c_l = slot_cnt.with_read(left_slot, |c| Ok(c[0]))?;
    let c_r = slot_cnt.with_read(right_slot, |c| Ok(c[0]))?;
    let total_r = c_l + c_r;
    let sel_cap = total_r.min(w);

    let (mut stacked, stack) = stack.make_aligned_with::<T>(total_r * w, LANE_ALIGN, |_| T::ZERO);
    let (mut local_ids, stack) = stack.make_with::<usize>(total_r, |idx| idx);
    let (mut local_piv, stack) = stack.make_with::<usize>(total_r, |_| 0);
    let (mut local_win, stack) = stack.make_with::<usize>(sel_cap, |_| 0);

    // Silence unused-mut warning cleanly.
    let _ = &mut local_ids;

    slot_vals.with_read2_write1(left_slot, right_slot, dst_slot, |lv, rv, dv| {
        for c in 0..w {
            let dst_col = &mut stacked[c * total_r..(c + 1) * total_r];
            dst_col[..c_l].copy_from_slice(&lv[c * c_l..(c + 1) * c_l]);
            dst_col[c_l..total_r].copy_from_slice(&rv[c * c_r..(c + 1) * c_r]);
        }

        let sel = tournament_select_rows(
            &mut stacked,
            total_r,
            w,
            &local_ids,
            &mut local_piv,
            &mut local_win,
            stack,
        )?;

        for (lr, &pos) in local_win[..sel].iter().enumerate() {
            for c in 0..w {
                dv[c * sel + lr] = if pos < c_l {
                    lv[c * c_l + pos]
                } else {
                    rv[c * c_r + (pos - c_l)]
                };
            }
        }

        slot_rows.with_read2_write1(left_slot, right_slot, dst_slot, |lrow, rrow, drow| {
            for (lr, &pos) in local_win[..sel].iter().enumerate() {
                drow[lr] = if pos < c_l {
                    lrow[pos]
                } else {
                    rrow[pos - c_l]
                };
            }

            Ok(())
        })?;

        slot_cnt.with_write(dst_slot, |dc| {
            dc[0] = sel;
            Ok(())
        })
    })
}

/// Factor an `n × n` matrix stored in `factors.tiles` in place using wave-free critical-path
/// Communication-Avoiding Tournament-Pivoting LU (`tile_calu`).
///
/// Warm calls reusing both `factors` and `ws` perform **zero heap allocations** (for matrices with
/// `<= 1024` tiles).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if not square, [`SolveError::InvalidOption`] if tiles are not
/// square, [`SolveError::Numeric`] if singular, [`SolveError::NonFinite`] on non-finite input, or
/// [`SolveError::Cancelled`] if execution is cancelled.
pub fn tile_calu_in_place<T: KernelScalar>(
    factors: &mut TileCaluFactors<T>,
    exec: Executor<'_>,
    ws: &mut TileCaluWorkspace<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if factors.tiles.nrows() != factors.tiles.ncols() {
        return Err(SolveError::NonSquare);
    }

    if factors.tiles.tile_rows() != factors.tiles.tile_cols() {
        return Err(SolveError::InvalidOption {
            name: "tile_size",
            requirement: "square tiles (tile_rows == tile_cols) are required for tile_calu",
        });
    }

    let n = factors.nrows();

    if n == 0 {
        return Ok(());
    }

    let nb = factors.tile_size();
    let mt = factors.tiles.num_tile_rows();
    let (max_tasks, _) = calu_task_edge_bound(mt);

    reserve_exact_grow(&mut ws.tasks, max_tasks)?;
    reserve_exact_grow(&mut ws.last_tile, mt * mt)?;
    reserve_exact_grow(&mut ws.trsm_panel_ids, mt)?;
    reserve_exact_grow(&mut ws.trsm_top_ids, mt)?;
    reserve_exact_grow(&mut ws.cur_level_nodes, mt)?;
    reserve_exact_grow(&mut ws.next_level_nodes, mt)?;
    ws.ensure_col_gemm_vecs(mt)?;
    ws.ensure_slot_buffers(mt, nb)?;

    ws.tasks.clear();
    ws.last_tile.clear();
    ws.last_tile.resize(mt * mt, usize::MAX);
    ws.trsm_panel_ids.clear();
    ws.trsm_panel_ids.resize(mt, usize::MAX);
    ws.trsm_top_ids.clear();
    ws.trsm_top_ids.resize(mt, usize::MAX);
    ws.dag.reset();

    let mut panel_ids_stack = [0usize; 1024];
    let mut panel_ids_heap = Vec::new();
    let panel_ids: &mut [usize] = if mt <= panel_ids_stack.len() {
        &mut panel_ids_stack[..mt]
    } else {
        panel_ids_heap.resize(mt, 0);
        &mut panel_ids_heap
    };

    for k in 0..mt {
        let step_base = ((mt - k) as u32) * 16 + 4;
        let num_blocks = mt - k;

        let pf_id = if num_blocks == 1 {
            let id = ws.dag.add_task(step_base + 10);
            ws.tasks.push(CaluTask::PanelFactor {
                k,
                root_slot: usize::MAX,
            });
            let prev = ws.last_tile[k * mt + k];

            if prev != usize::MAX {
                ws.dag.add_edge(prev, id);
            }

            ws.last_tile[k * mt + k] = id;
            id
        } else {
            // 1a. Parallel leaf extraction tasks writing into bank 0 (`slot = b`).
            ws.cur_level_nodes.clear();

            for b in 0..num_blocks {
                let tr = k + b;
                let leaf_id = ws.dag.add_task(step_base + 14);
                ws.tasks.push(CaluTask::TourneyLeaf {
                    k,
                    i: tr,
                    dst_slot: b,
                });

                let prev = ws.last_tile[tr * mt + k];

                if prev != usize::MAX {
                    ws.dag.add_edge(prev, leaf_id);
                }

                // Wait for previous step's PanelFactor to finish using shared tournament slots.
                if k > 0 {
                    ws.dag.add_edge(panel_ids[k - 1], leaf_id);
                }

                ws.cur_level_nodes.push((leaf_id, b));
            }

            // 1b. Parallel binary-tree merge levels (alternating bank 0 `[0..mt)` and bank 1
            // `[mt..2*mt)` -> depth `ceil(log2(mt - k))`).
            let mut dst_bank = 1usize;
            let mut level = 0u32;

            while ws.cur_level_nodes.len() > 1 {
                ws.next_level_nodes.clear();
                let count = ws.cur_level_nodes.len();
                let pairs = count / 2;

                for p in 0..pairs {
                    let (lt_id, l_slot) = ws.cur_level_nodes[2 * p];
                    let (rt_id, r_slot) = ws.cur_level_nodes[2 * p + 1];
                    let dst_slot = dst_bank * mt + p;
                    let merge_prio = step_base + 13_u32.saturating_sub(level.min(4));
                    let mid = ws.dag.add_task(merge_prio);
                    ws.tasks.push(CaluTask::TourneyMerge {
                        k,
                        left_slot: l_slot,
                        right_slot: r_slot,
                        dst_slot,
                    });
                    ws.dag.add_edge(lt_id, mid);
                    ws.dag.add_edge(rt_id, mid);
                    ws.next_level_nodes.push((mid, dst_slot));
                }

                if count % 2 == 1 {
                    let odd = ws.cur_level_nodes[count - 1];
                    ws.next_level_nodes.push(odd);
                }

                core::mem::swap(&mut ws.cur_level_nodes, &mut ws.next_level_nodes);
                dst_bank = 1 - dst_bank;
                level += 1;
            }

            let (root_task, root_slot) = ws.cur_level_nodes[0];
            let id = ws.dag.add_task(step_base + 8);
            ws.tasks.push(CaluTask::PanelFactor { k, root_slot });
            ws.dag.add_edge(root_task, id);

            for tr in k..mt {
                ws.last_tile[tr * mt + k] = id;
            }

            id
        };

        panel_ids[k] = pf_id;

        // 2. TrsmPanel(k, i) for i in (k + 1)..mt.
        for i in (k + 1)..mt {
            let tid = ws.dag.add_task(step_base + 5);
            ws.tasks.push(CaluTask::TrsmPanel { k, i });
            ws.dag.add_edge(pf_id, tid);
            ws.last_tile[i * mt + k] = tid;
            ws.trsm_panel_ids[i] = tid;
        }

        // 3. Trailing SwapCol(k, j) -> TrsmTop(k, j) -> Gemm(k, i, j) for j in (k + 1)..mt.
        for j in (k + 1)..mt {
            let swap_prio = if j == k + 1 {
                step_base + 6
            } else {
                step_base + 4
            };
            let sw_id = ws.dag.add_task(swap_prio);
            ws.tasks.push(CaluTask::SwapCol { k, j });
            ws.dag.add_edge(pf_id, sw_id);

            for i in k..mt {
                let prev = ws.last_tile[i * mt + j];

                if prev != usize::MAX {
                    ws.dag.add_edge(prev, sw_id);
                }

                ws.last_tile[i * mt + j] = sw_id;
            }

            let top_prio = if j == k + 1 {
                step_base + 5
            } else {
                step_base + 3
            };
            let top_id = ws.dag.add_task(top_prio);
            ws.tasks.push(CaluTask::TrsmTop { k, j });
            ws.dag.add_edge(sw_id, top_id);
            ws.dag.add_edge(pf_id, top_id);
            ws.last_tile[k * mt + j] = top_id;
            ws.trsm_top_ids[j] = top_id;

            for i in (k + 1)..mt {
                let g_prio = if j == k + 1 {
                    step_base + 4
                } else {
                    step_base + 1
                };
                let gid = ws.dag.add_task(g_prio);
                ws.tasks.push(CaluTask::Gemm { k, i, j });
                ws.dag.add_edge(ws.trsm_panel_ids[i], gid);
                ws.dag.add_edge(top_id, gid);
                ws.dag.add_edge(sw_id, gid);
                ws.last_tile[i * mt + j] = gid;
                ws.col_last_gemms[k].push(gid);
            }
        }
    }

    // 4. Deferred parallel left-L swaps for each panel column `j < mt - 1`.
    for j in 0..mt.saturating_sub(1) {
        let did = ws.dag.add_task(1);
        ws.tasks.push(CaluTask::DeferredSwapLeft { j });

        for &gid in &ws.col_last_gemms[j] {
            ws.dag.add_edge(gid, did);
        }

        for &pf_k in &panel_ids[(j + 1)..mt] {
            ws.dag.add_edge(pf_k, did);
        }
    }

    ws.dag.finalize_graph()?;

    let per_worker = calu_worker_scratch_req::<T>(nb);
    let tasks_ref = &ws.tasks;
    let tile_dim = |t: usize| n.saturating_sub(t * nb).min(nb);

    let a_regions = LockedRegions::from_tile_mat(&mut factors.tiles)?;
    let gswap_regions =
        LockedRegions::from_offsets(&mut factors.global_swaps, &factors.step_offsets)?;
    let lswap_regions =
        LockedRegions::from_offsets(&mut factors.local_swaps, &factors.step_offsets)?;
    let slot_vals_regions = LockedRegions::from_offsets(&mut ws.slot_vals, &ws.slot_val_offsets)?;
    let slot_rows_regions = LockedRegions::from_offsets(&mut ws.slot_rows, &ws.slot_row_offsets)?;
    let slot_cnt_regions =
        LockedRegions::from_offsets(&mut ws.slot_counts, &ws.slot_count_offsets)?;

    ws.dag
        .run(exec, per_worker, |tid, stack| match tasks_ref[tid] {
            CaluTask::TourneyLeaf { k, i, dst_slot } => {
                slot_vals_regions.with_write(dst_slot, |sv| {
                    slot_rows_regions.with_write(dst_slot, |sr| {
                        slot_cnt_regions.with_write(dst_slot, |sc| {
                            kernel_tourney_leaf(&a_regions, mt, n, nb, k, i, sv, sr, sc, stack)
                        })
                    })
                })
            }
            CaluTask::TourneyMerge {
                k,
                left_slot,
                right_slot,
                dst_slot,
            } => {
                let w = tile_dim(k);
                kernel_tourney_merge(
                    &slot_vals_regions,
                    &slot_rows_regions,
                    &slot_cnt_regions,
                    w,
                    left_slot,
                    right_slot,
                    dst_slot,
                    stack,
                )
            }
            CaluTask::PanelFactor { k, root_slot } => {
                let row_base = k * nb;
                let w = tile_dim(k);
                gswap_regions.with_write(k, |gs| {
                    lswap_regions.with_write(k, |ls| {
                        if root_slot == usize::MAX {
                            for (p, slot) in gs[..w].iter_mut().enumerate() {
                                *slot = row_base + p;
                            }
                        } else {
                            let (mut win, _) = stack.make_with::<usize>(w, |_| 0);
                            slot_rows_regions.with_read(root_slot, |rr| {
                                win.copy_from_slice(&rr[..w]);
                                Ok(())
                            })?;
                            winners_to_swap_targets(&mut win, row_base, &mut gs[..w]);
                            apply_swaps_to_tile_col(&a_regions, mt, n, nb, k, row_base, &gs[..w])?;
                        }

                        a_regions.with_write(k * mt + k, |diag| {
                            local_tile_getrf(diag, w, row_base, &mut ls[..w], stack)
                        })
                    })
                })
            }
            CaluTask::SwapCol { k, j } => {
                let row_base = k * nb;
                gswap_regions.with_read(k, |gs| {
                    apply_swaps_to_tile_col(&a_regions, mt, n, nb, j, row_base, gs)
                })?;
                lswap_regions.with_read(k, |ls| {
                    apply_swaps_to_tile_col(&a_regions, mt, n, nb, j, row_base, ls)
                })
            }
            CaluTask::TrsmPanel { k, i } => {
                let dk = tile_dim(k);
                let di = tile_dim(i);
                a_regions.with_read1_write1(k * mt + k, i * mt + k, |ukk, aik| {
                    let u = MatrixView::from_col_major(ukk, dk, dk)?;
                    let b = MatrixViewMut::from_col_major(aik, di, dk)?;
                    trsm(
                        OpSide::Right,
                        Side::Upper,
                        Diag::NonUnit,
                        ConjTrans::NoTrans,
                        u,
                        b,
                        Executor::Seq,
                        stack,
                    )
                })
            }
            CaluTask::TrsmTop { k, j } => {
                let dk = tile_dim(k);
                let dj = tile_dim(j);
                a_regions.with_read1_write1(k * mt + k, k * mt + j, |lkk, akj| {
                    let l = MatrixView::from_col_major(lkk, dk, dk)?;
                    let b = MatrixViewMut::from_col_major(akj, dk, dj)?;
                    trsm(
                        OpSide::Left,
                        Side::Lower,
                        Diag::Unit,
                        ConjTrans::NoTrans,
                        l,
                        b,
                        Executor::Seq,
                        stack,
                    )
                })
            }
            CaluTask::Gemm { k, i, j } => {
                let dk = tile_dim(k);
                let di = tile_dim(i);
                let dj = tile_dim(j);
                a_regions.with_read2_write1(i * mt + k, k * mt + j, i * mt + j, |lik, ukj, aij| {
                    let a = MatrixView::from_col_major(lik, di, dk)?;
                    let b = MatrixView::from_col_major(ukj, dk, dj)?;
                    let c = MatrixViewMut::from_col_major(aij, di, dj)?;
                    gemm_conj(
                        a,
                        Conj::No,
                        b,
                        Conj::No,
                        c,
                        Accum::Add,
                        -T::ONE,
                        Executor::Seq,
                        stack,
                    )?;
                    Ok(())
                })
            }
            CaluTask::DeferredSwapLeft { j } => {
                for k in (j + 1)..mt {
                    let row_base = k * nb;
                    gswap_regions.with_read(k, |gs| {
                        apply_swaps_to_tile_col(&a_regions, mt, n, nb, j, row_base, gs)
                    })?;
                    lswap_regions.with_read(k, |ls| {
                        apply_swaps_to_tile_col(&a_regions, mt, n, nb, j, row_base, ls)
                    })?;
                }

                Ok(())
            }
        })?;

    // Compose exact global row permutation `row_perm`.
    for (i, slot) in factors.row_perm.iter_mut().enumerate() {
        *slot = i;
    }

    for k in 0..mt {
        let row_base = k * nb;
        let s = factors.step_offsets[k];
        let e = factors.step_offsets[k + 1];

        for (p, &target) in factors.global_swaps[s..e].iter().enumerate() {
            factors.row_perm.swap(row_base + p, target);
        }

        for (p, &target) in factors.local_swaps[s..e].iter().enumerate() {
            factors.row_perm.swap(row_base + p, target);
        }
    }

    Ok(())
}

/// Convert `mat` (`n × n`) into Morton Z-order tiles (`tile_size × tile_size`) and compute its
/// wave-free Tile-DAG CALU factorization.
///
/// # Errors
///
/// Returns [`SolveError`] if `mat` is non-square, singular, `tile_size == 0`, allocation fails,
/// or execution is cancelled.
pub fn tile_calu<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    tile_size: usize,
    exec: Executor<'_>,
    ws: &mut TileCaluWorkspace<T>,
) -> Result<TileCaluFactors<T>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }

    let mut factors = TileCaluFactors::try_alloc(mat.nrows(), tile_size)?;
    factors.copy_from_view(mat)?;
    tile_calu_in_place(&mut factors, exec, ws)?;
    Ok(factors)
}

/// Solve `op(A) * X = B` in place using [`TileCaluFactors<T>`] (`P * A = L * U`), supporting
/// [`ConjTrans::NoTrans`], [`ConjTrans::Trans`], and [`ConjTrans::ConjTrans`] with **zero warm-loop
/// heap allocations**.
///
/// # Errors
///
/// Returns [`SolveError`] if dimensions do not match, factors are singular, or execution is
/// cancelled.
pub fn tile_calu_solve_in_place<T: KernelScalar>(
    factors: &TileCaluFactors<T>,
    trans: ConjTrans,
    mut rhs: MatrixViewMut<'_, T>,
    exec: Executor<'_>,
    ws: &mut TileCaluWorkspace<T>,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let n = factors.nrows();
    let nrhs = rhs.ncols();

    if rhs.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, nrhs),
            actual: rhs.shape(),
        });
    }

    if n == 0 || nrhs == 0 {
        return Ok(());
    }

    let nb = factors.tile_size();
    let mt = factors.tiles.num_tile_rows();
    let req = calu_solve_scratch_req::<T>(n, nb, nrhs, exec);
    ws.ensure_solve_scratch(req)?;
    let stack = MemStack::new(ws.solve_scratch.as_mut());
    let (mut tmp, stack) = stack.make_aligned_with::<T>(n * nrhs, LANE_ALIGN, |_| T::ZERO);

    match trans {
        ConjTrans::NoTrans => {
            for c in 0..nrhs {
                for (i, &orig) in factors.row_perm.iter().enumerate() {
                    tmp[c * n + i] = rhs[(orig, c)];
                }
            }

            for c in 0..nrhs {
                for i in 0..n {
                    rhs[(i, c)] = tmp[c * n + i];
                }
            }

            for k in 0..mt {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);
                let lkk = factors.tiles.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    ConjTrans::NoTrans,
                    lkk,
                    bk,
                    exec,
                    stack,
                )?;

                for i in (k + 1)..mt {
                    let ri = i * nb;
                    let hi = n.saturating_sub(ri).min(nb);
                    let lik = factors.tiles.tile_view(i, k)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
                    let bk_v = top.as_view().slice(r0..r0 + h, 0..nrhs)?;
                    let bi_m = bot.into_slice(0..hi, 0..nrhs)?;
                    gemm_conj(
                        lik,
                        Conj::No,
                        bk_v,
                        Conj::No,
                        bi_m,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }
            }

            for k in (0..mt).rev() {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);

                for j in (k + 1)..mt {
                    let rj = j * nb;
                    let hj = n.saturating_sub(rj).min(nb);
                    let ukj = factors.tiles.tile_view(k, j)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(rj)?;
                    let xj_v = bot.as_view().slice(0..hj, 0..nrhs)?;
                    let bk_m = top.into_slice(r0..r0 + h, 0..nrhs)?;
                    gemm_conj(
                        ukj,
                        Conj::No,
                        xj_v,
                        Conj::No,
                        bk_m,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }

                let ukk = factors.tiles.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    ConjTrans::NoTrans,
                    ukk,
                    bk,
                    exec,
                    stack,
                )?;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            let conj_mode = if trans == ConjTrans::ConjTrans {
                Conj::Yes
            } else {
                Conj::No
            };

            for k in 0..mt {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);
                let ukk = factors.tiles.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Upper,
                    Diag::NonUnit,
                    trans,
                    ukk,
                    bk,
                    exec,
                    stack,
                )?;

                for j in (k + 1)..mt {
                    let rj = j * nb;
                    let hj = n.saturating_sub(rj).min(nb);
                    let ukj = factors.tiles.tile_view(k, j)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(rj)?;
                    let bk_v = top.as_view().slice(r0..r0 + h, 0..nrhs)?;
                    let bj_m = bot.into_slice(0..hj, 0..nrhs)?;
                    gemm_conj(
                        ukj.transpose(),
                        conj_mode,
                        bk_v,
                        Conj::No,
                        bj_m,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }
            }

            for k in (0..mt).rev() {
                exec.check_cancelled()?;
                let r0 = k * nb;
                let h = n.saturating_sub(r0).min(nb);

                for i in (k + 1)..mt {
                    let ri = i * nb;
                    let hi = n.saturating_sub(ri).min(nb);
                    let lik = factors.tiles.tile_view(i, k)?;
                    let (top, bot) = rhs.reborrow().split_at_rows(ri)?;
                    let yi_v = bot.as_view().slice(0..hi, 0..nrhs)?;
                    let bk_m = top.into_slice(r0..r0 + h, 0..nrhs)?;
                    gemm_conj(
                        lik.transpose(),
                        conj_mode,
                        yi_v,
                        Conj::No,
                        bk_m,
                        Accum::Add,
                        -T::ONE,
                        exec,
                        stack,
                    )?;
                }

                let lkk = factors.tiles.tile_view(k, k)?;
                let bk = rhs.reborrow().into_slice(r0..r0 + h, 0..nrhs)?;
                trsm(
                    OpSide::Left,
                    Side::Lower,
                    Diag::Unit,
                    trans,
                    lkk,
                    bk,
                    exec,
                    stack,
                )?;
            }

            for c in 0..nrhs {
                for (i, &orig) in factors.row_perm.iter().enumerate() {
                    tmp[c * n + orig] = rhs[(i, c)];
                }
            }

            for c in 0..nrhs {
                for i in 0..n {
                    rhs[(i, c)] = tmp[c * n + i];
                }
            }
        }
    }

    Ok(())
}
