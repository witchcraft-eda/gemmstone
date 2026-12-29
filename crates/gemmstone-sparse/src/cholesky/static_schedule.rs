//! Caracal-style Static GPU Supernodal Schedule Planner (`StaticSupernodalSchedule`) assigning
//! supernodal `POTRF` / sub-block `TRSM` / conflict-free trailing `SYRK+GEMM` tasks statically
//! across 1D block-cyclic lanes/streams with explicit dependency barriers and immediate
//! source-`cblk` slot-recycling lifetime analysis (SC '25 `10.1145/3712285.3759792`).
#![forbid(unsafe_code)]

use crate::cholesky::symbolic::{NONE, SymbolicCholesky};
use crate::index::SparseIndex;
use gemmstone_core::SolveError;

/// Default number of 1D block-cyclic lanes/streams assigned by [`StaticSupernodalSchedule`].
pub const DEFAULT_STATIC_SCHEDULE_LANES: usize = 4;
/// Default sub-block row tile height for supernodal `TRSM` tasks (`64`).
pub const DEFAULT_STATIC_SCHEDULE_ROW_TILE: usize = 64;

/// Configuration options for [`StaticSupernodalSchedule::plan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticScheduleOptions {
    /// Number of 1D block-cyclic execution lanes / GPU streams (`>= 1`, default `4`).
    pub num_lanes: usize,
    /// Maximum row height per sub-block `TRSM` task (`>= 1`, default `64`).
    pub row_tile_size: usize,
}

impl Default for StaticScheduleOptions {
    #[inline]
    fn default() -> Self {
        Self {
            num_lanes: DEFAULT_STATIC_SCHEDULE_LANES,
            row_tile_size: DEFAULT_STATIC_SCHEDULE_ROW_TILE,
        }
    }
}

impl StaticScheduleOptions {
    /// Return a copy with `num_lanes` updated.
    #[inline]
    pub const fn with_num_lanes(mut self, num_lanes: usize) -> Self {
        self.num_lanes = num_lanes;
        self
    }

    /// Return a copy with `row_tile_size` updated.
    #[inline]
    pub const fn with_row_tile_size(mut self, row_tile_size: usize) -> Self {
        self.row_tile_size = row_tile_size;
        self
    }

    /// Validate schedule options.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `num_lanes == 0` or `row_tile_size == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.num_lanes == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_lanes",
                requirement: "at least 1",
            });
        }

        if self.row_tile_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "row_tile_size",
                requirement: "at least 1",
            });
        }

        Ok(())
    }
}

/// Pre-resolved lower-triangle input scatter entry mapping `mat.values()` directly into a
/// supernode's flat column-major panel arena.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LowerScatterEntry {
    /// Owning supernode (`cblk`) index.
    pub cblk: usize,
    /// Absolute element offset inside the flat concatenated panel buffer (`val_offset + local`).
    pub flat_panel_offset: usize,
    /// Source offset inside `mat.values()`.
    pub src_offset: usize,
    /// Optional mirror entry offset inside `mat.values()` (`usize::MAX` when absent).
    pub mirror_offset: usize,
    /// `true` if this entry lies on the diagonal `row == col`.
    pub is_diag: bool,
}

/// Static layout and lifetime metadata for a single supernode (`cblk`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupernodeLayoutInfo {
    /// Supernode index `0..num_supernodes`.
    pub cblk: usize,
    /// Starting permuted column index (`col_ptrs[cblk]`).
    pub col_start: usize,
    /// Supernode width `w` (number of columns).
    pub width: usize,
    /// Total panel height `m = w + h` (diagonal + off-diagonal rows).
    pub num_rows: usize,
    /// Starting element offset in the concatenated dense panel buffer.
    pub val_offset: usize,
    /// Starting index in [`StaticSupernodalSchedule::rows`].
    pub row_start: usize,
    /// Supernode elimination tree parent (`None` for roots).
    pub parent: Option<usize>,
    /// DAG wave depth (`0` for leaves).
    pub dag_level: usize,
    /// Statically assigned 1D block-cyclic lane (`cblk % num_lanes`).
    pub lane: usize,
    /// Number of outgoing right-looking trailing `SYRK+GEMM` updates consuming this `cblk`.
    pub outgoing_consumers: usize,
    /// Highest target `cblk` that consumes this source `cblk` (`None` if no outgoing updates).
    pub last_consumer: Option<usize>,
    /// Reusable arena slot index assigned by interval coloring (`0..peak_live_slots`).
    pub assigned_slot: usize,
}

/// Operation kind for one static supernodal task inside [`StaticSupernodalSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupernodalTaskKind {
    /// Factor the `width × width` lower-triangular diagonal block `L_11` of `cblk` in place.
    Potrf {
        /// Target supernode (`cblk`).
        cblk: usize,
        /// Diagonal block dimension `w`.
        width: usize,
        /// Panel leading dimension `m = w + h`.
        ld: usize,
        /// Element offset of `cblk`'s panel in the flat panel buffer.
        panel_offset: usize,
    },
    /// Solve sub-block rows `[row_start..row_start + row_len)` of `L_21` against `L_11^T` in place.
    Trsm {
        /// Target supernode (`cblk`).
        cblk: usize,
        /// Starting row offset inside the off-diagonal block `L_21` (`0..h`, shifted by `w` in panel).
        row_start: usize,
        /// Number of rows in this `TRSM` sub-block.
        row_len: usize,
        /// Supernode width `w`.
        width: usize,
        /// Panel leading dimension `m = w + h`.
        ld: usize,
        /// Element offset of `cblk`'s panel in the flat panel buffer.
        panel_offset: usize,
    },
    /// Right-looking trailing `SYRK` + `GEMM` Schur update from `src_cblk` onto `dst_cblk`.
    SyrkGemmUpdate {
        /// Source supernode supplying `A_1` (`p_start..p_end`) and `A_2` (`p_end..src_m`).
        src_cblk: usize,
        /// Target supernode updated in place.
        dst_cblk: usize,
        /// Starting row index inside `src_cblk`'s row list where rows enter `dst_cblk`'s columns.
        src_p_start: usize,
        /// Exclusive ending row index inside `src_cblk`'s row list matching `dst_cblk`'s columns.
        src_p_end: usize,
        /// Source panel height `m_src`.
        src_m: usize,
        /// Source panel width `w_src`.
        src_w: usize,
        /// Source panel offset in the flat panel buffer.
        src_panel_offset: usize,
        /// Destination panel height `m_dst`.
        dst_m: usize,
        /// Destination panel width `w_dst`.
        dst_w: usize,
        /// Destination panel offset in the flat panel buffer.
        dst_panel_offset: usize,
        /// Starting offset inside [`StaticSupernodalSchedule::rel_map`] of length `src_m - src_p_start`.
        rel_map_offset: usize,
        /// `true` iff this is the final trailing update consuming `src_cblk`, enabling immediate
        /// arena slot recycling and asynchronous eviction of `src_cblk`.
        is_final_consumption: bool,
    },
}

/// One statically scheduled supernodal compute task mapped to a 1D block-cyclic lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupernodalTask {
    /// Monotonic task ID (`0..tasks.len()`).
    pub id: usize,
    /// Barrier-separated wave index (`0..waves.len()`).
    pub wave: usize,
    /// 1D block-cyclic execution lane (`0..num_lanes`).
    pub lane: usize,
    /// `true` when an explicit GPU/stream memory barrier must precede this task.
    pub barrier_before: bool,
    /// Concrete supernodal kernel operation and buffer offsets.
    pub kind: SupernodalTaskKind,
}

/// Descriptor for one conflict-free concurrent wave of tasks inside [`StaticSupernodalSchedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticScheduleWave {
    /// Wave index.
    pub wave_id: usize,
    /// Inclusive start index inside [`StaticSupernodalSchedule::tasks`].
    pub task_start: usize,
    /// Exclusive end index inside [`StaticSupernodalSchedule::tasks`].
    pub task_end: usize,
    /// Whether an explicit barrier precedes this wave.
    pub barrier_before: bool,
}

/// Complete Caracal-style static supernodal factorization schedule over 1D block-cyclic lanes
/// with explicit dependency barriers, pre-resolved scatter & row-map indices, and immediate
/// source-`cblk` slot-recycling assignments.
///
/// Compilable directly into a reusable Apple Metal `MetalComputeGraph` ICB command buffer via
/// `gemmstone_metal::MetalStaticSupernodalExecutor`.
#[derive(Clone, Debug)]
pub struct StaticSupernodalSchedule {
    dim: usize,
    num_lanes: usize,
    row_tile_size: usize,
    total_panel_elems: usize,
    peak_live_slots: usize,
    max_snode_width: usize,
    max_panel_rows: usize,
    perm: Vec<usize>,
    supernodes: Vec<SupernodeLayoutInfo>,
    rows: Vec<usize>,
    scatter_entries: Vec<LowerScatterEntry>,
    rel_map: Vec<u32>,
    tasks: Vec<SupernodalTask>,
    waves: Vec<StaticScheduleWave>,
}

impl StaticSupernodalSchedule {
    /// Build a static 1D block-cyclic supernodal schedule from a [`SymbolicCholesky`] analysis.
    ///
    /// Supports both supernodal and simplicial [`SymbolicCholesky`] plans (simplicial plans are
    /// lifted seamlessly into width-1 supernodes). Guarantees that no two tasks in the same wave
    /// write to the same target `cblk` or panel region, enabling lock-free, atomic-free GPU ICB
    /// compilation.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation, or
    /// [`SolveError::OutOfRange`] if panel offsets or row maps overflow `u32`.
    pub fn plan<I: SparseIndex>(
        symbolic: &SymbolicCholesky<I>,
        options: StaticScheduleOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        let n = symbolic.nrows();
        let perm = symbolic.perm().to_vec();

        if n == 0 {
            return Ok(Self {
                dim: 0,
                num_lanes: options.num_lanes,
                row_tile_size: options.row_tile_size,
                total_panel_elems: 0,
                peak_live_slots: 0,
                max_snode_width: 0,
                max_panel_rows: 0,
                perm,
                supernodes: Vec::new(),
                rows: Vec::new(),
                scatter_entries: Vec::new(),
                rel_map: Vec::new(),
                tasks: Vec::new(),
                waves: Vec::new(),
            });
        }

        // Extract raw supernodal structure (or lift simplicial columns into width-1 supernodes).
        let raw = extract_raw_supernodes(symbolic)?;
        let num_snodes = raw.col_ptrs.len().saturating_sub(1);

        // 1. Build outgoing trailing update lists `out_upds[src]` (transpose of left-looking `upd_entries`).
        let mut out_upds: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); num_snodes];

        for (dst, in_list) in raw.in_upds.iter().enumerate() {
            for &(src, p_start, p_end) in in_list {
                out_upds[src].push((dst, p_start, p_end));
            }
        }

        for list in &mut out_upds {
            list.sort_unstable_by_key(|&(dst, _, _)| dst);
        }

        // 2. Compute DAG level per supernode (`0` for leaves, `1 + max_src level[src]`).
        let mut dag_level = vec![0usize; num_snodes];
        let mut max_dag_level = 0usize;

        for dst in 0..num_snodes {
            let mut lvl = 0usize;

            for &(src, _, _) in &raw.in_upds[dst] {
                lvl = lvl.max(dag_level[src] + 1);
            }

            dag_level[dst] = lvl;

            if lvl > max_dag_level {
                max_dag_level = lvl;
            }
        }

        // 3. Static interval-coloring arena slot assignment assuming immediate recycling of each
        //    source `cblk` upon its final trailing consumption (`last_consumer[k]`).
        let mut last_consumer: Vec<Option<usize>> = vec![None; num_snodes];

        for k in 0..num_snodes {
            last_consumer[k] = out_upds[k].last().map(|&(dst, _, _)| dst);
        }

        let mut assigned_slot = vec![0usize; num_snodes];
        let mut slot_free_after: Vec<usize> = Vec::new();
        let mut free_slots: Vec<usize> = Vec::new();

        // Track for each step `s` which source `cblk`s finish their last consumption at step `s`.
        let mut expire_at: Vec<Vec<usize>> = vec![Vec::new(); num_snodes];

        for (k, &last) in last_consumer.iter().enumerate() {
            let end_step = last.unwrap_or(k);
            expire_at[end_step].push(k);
        }

        for s in 0..num_snodes {
            let slot = if let Some(reused) = free_slots.pop() {
                reused
            } else {
                let id = slot_free_after.len();
                slot_free_after.push(0);
                id
            };

            assigned_slot[s] = slot;

            // Immediately recycle every `cblk` whose final trailing update completes at step `s`.
            for &done_cblk in &expire_at[s] {
                free_slots.push(assigned_slot[done_cblk]);
            }
        }

        let peak_live_slots = slot_free_after.len();

        // 4. Assemble `SupernodeLayoutInfo` descriptors.
        let mut supernodes = Vec::with_capacity(num_snodes);
        let mut max_snode_width = 0usize;
        let mut max_panel_rows = 0usize;

        for s in 0..num_snodes {
            let c0 = raw.col_ptrs[s];
            let w = raw.col_ptrs[s + 1] - c0;
            let r0 = raw.row_ptrs[s];
            let m = raw.row_ptrs[s + 1] - r0;
            max_snode_width = max_snode_width.max(w);
            max_panel_rows = max_panel_rows.max(m);

            supernodes.push(SupernodeLayoutInfo {
                cblk: s,
                col_start: c0,
                width: w,
                num_rows: m,
                val_offset: raw.val_ptrs[s],
                row_start: r0,
                parent: (raw.parent[s] != NONE).then_some(raw.parent[s]),
                dag_level: dag_level[s],
                lane: s % options.num_lanes,
                outgoing_consumers: out_upds[s].len(),
                last_consumer: last_consumer[s],
                assigned_slot: assigned_slot[s],
            });
        }

        // 5. Group supernodes by DAG level and emit conflict-free static waves with explicit
        //    dependency barriers (`Potrf` wave -> `Trsm` wave -> conflict-free `SyrkGemmUpdate`
        //    sub-waves) plus pre-resolved `rel_map` row indices.
        let num_dag_levels = max_dag_level + 1;
        let mut level_snodes: Vec<Vec<usize>> = vec![Vec::new(); num_dag_levels];

        for s in 0..num_snodes {
            level_snodes[dag_level[s]].push(s);
        }

        let mut tasks: Vec<SupernodalTask> = Vec::new();
        let mut waves: Vec<StaticScheduleWave> = Vec::new();
        let mut rel_map: Vec<u32> = Vec::new();
        let mut dst_taken = vec![0usize; num_snodes];
        let mut subwave_stamp = 0usize;

        for snodes_in_lvl in &level_snodes {
            if snodes_in_lvl.is_empty() {
                continue;
            }

            // Wave A: Diagonal `POTRF` for every supernode in this DAG level.
            let wave_id = waves.len();
            let task_start = tasks.len();
            let barrier_before = wave_id > 0;

            for (idx, &s) in snodes_in_lvl.iter().enumerate() {
                let info = supernodes[s];
                tasks.push(SupernodalTask {
                    id: tasks.len(),
                    wave: wave_id,
                    lane: info.lane,
                    barrier_before: barrier_before && idx == 0,
                    kind: SupernodalTaskKind::Potrf {
                        cblk: s,
                        width: info.width,
                        ld: info.num_rows,
                        panel_offset: info.val_offset,
                    },
                });
            }

            waves.push(StaticScheduleWave {
                wave_id,
                task_start,
                task_end: tasks.len(),
                barrier_before,
            });

            // Wave B: Sub-block `TRSM` across off-diagonal panels of this DAG level.
            let trsm_wave_id = waves.len();
            let trsm_start = tasks.len();

            for &s in snodes_in_lvl {
                let info = supernodes[s];
                let h = info.num_rows.saturating_sub(info.width);

                if h == 0 {
                    continue;
                }

                let mut r0 = 0usize;
                let mut tile_idx = 0usize;

                while r0 < h {
                    let r_len = options.row_tile_size.min(h - r0);
                    let is_first = tasks.len() == trsm_start;
                    tasks.push(SupernodalTask {
                        id: tasks.len(),
                        wave: trsm_wave_id,
                        lane: (info.lane + tile_idx) % options.num_lanes,
                        barrier_before: is_first,
                        kind: SupernodalTaskKind::Trsm {
                            cblk: s,
                            row_start: r0,
                            row_len: r_len,
                            width: info.width,
                            ld: info.num_rows,
                            panel_offset: info.val_offset,
                        },
                    });
                    r0 += r_len;
                    tile_idx += 1;
                }
            }

            if tasks.len() > trsm_start {
                waves.push(StaticScheduleWave {
                    wave_id: trsm_wave_id,
                    task_start: trsm_start,
                    task_end: tasks.len(),
                    barrier_before: true,
                });
            }

            // Wave C: Pack all outgoing `SyrkGemmUpdate` tasks from `snodes_in_lvl` into minimal
            // target-conflict-free sub-waves (no two tasks in the same sub-wave write to the same
            // `dst_cblk`), marking `is_final_consumption = true` on each source `cblk`'s last update.
            let mut pending: Vec<(usize, usize, usize, usize, bool)> = Vec::new();

            for &src in snodes_in_lvl {
                let list = &out_upds[src];
                let last_idx = list.len().saturating_sub(1);

                for (u_idx, &(dst, p_start, p_end)) in list.iter().enumerate() {
                    pending.push((src, dst, p_start, p_end, u_idx == last_idx));
                }
            }

            // Keep source's final-consumption flag strictly on the update scheduled in the latest
            // sub-wave for that `src_cblk` (reconciled cleanly after greedy sub-wave packing).
            let mut scheduled_subwaves: Vec<Vec<(usize, usize, usize, usize)>> = Vec::new();
            let mut placed = vec![false; pending.len()];
            let mut remaining = pending.len();

            while remaining > 0 {
                subwave_stamp += 1;
                let mut cur_wave = Vec::new();

                for (idx, &(src, dst, p_start, p_end, _)) in pending.iter().enumerate() {
                    if placed[idx] || dst_taken[dst] == subwave_stamp {
                        continue;
                    }

                    dst_taken[dst] = subwave_stamp;
                    placed[idx] = true;
                    remaining -= 1;
                    cur_wave.push((src, dst, p_start, p_end));
                }

                scheduled_subwaves.push(cur_wave);
            }

            // Determine exact final wave index for each `src` in `snodes_in_lvl`.
            let mut last_wave_of_src: Vec<(usize, usize, usize)> = Vec::new();

            for (sw_idx, sw) in scheduled_subwaves.iter().enumerate() {
                for (t_idx, &(src, _, _, _)) in sw.iter().enumerate() {
                    if let Some(entry) = last_wave_of_src.iter_mut().find(|e| e.0 == src) {
                        entry.1 = sw_idx;
                        entry.2 = t_idx;
                    } else {
                        last_wave_of_src.push((src, sw_idx, t_idx));
                    }
                }
            }

            for (sw_idx, sw) in scheduled_subwaves.iter().enumerate() {
                let upd_wave_id = waves.len();
                let upd_start = tasks.len();

                for (t_idx, &(src, dst, p_start, p_end)) in sw.iter().enumerate() {
                    let src_info = supernodes[src];
                    let dst_info = supernodes[dst];
                    let src_rows =
                        &raw.rows[src_info.row_start..src_info.row_start + src_info.num_rows];
                    let dst_rows =
                        &raw.rows[dst_info.row_start..dst_info.row_start + dst_info.num_rows];

                    let rel_map_offset = rel_map.len();
                    let mut pos = 0usize;

                    for &target_r in &src_rows[p_start..src_info.num_rows] {
                        while pos < dst_rows.len() && dst_rows[pos] < target_r {
                            pos += 1;
                        }

                        debug_assert!(pos < dst_rows.len() && dst_rows[pos] == target_r);
                        let local_u32 = u32::try_from(pos).map_err(|_| SolveError::OutOfRange)?;
                        rel_map.push(local_u32);
                        pos += 1;
                    }

                    let is_final = last_wave_of_src
                        .iter()
                        .any(|&(s, lw, lt)| s == src && lw == sw_idx && lt == t_idx);

                    tasks.push(SupernodalTask {
                        id: tasks.len(),
                        wave: upd_wave_id,
                        lane: dst_info.lane,
                        barrier_before: t_idx == 0,
                        kind: SupernodalTaskKind::SyrkGemmUpdate {
                            src_cblk: src,
                            dst_cblk: dst,
                            src_p_start: p_start,
                            src_p_end: p_end,
                            src_m: src_info.num_rows,
                            src_w: src_info.width,
                            src_panel_offset: src_info.val_offset,
                            dst_m: dst_info.num_rows,
                            dst_w: dst_info.width,
                            dst_panel_offset: dst_info.val_offset,
                            rel_map_offset,
                            is_final_consumption: is_final,
                        },
                    });
                }

                waves.push(StaticScheduleWave {
                    wave_id: upd_wave_id,
                    task_start: upd_start,
                    task_end: tasks.len(),
                    barrier_before: true,
                });
            }
        }

        Ok(Self {
            dim: n,
            num_lanes: options.num_lanes,
            row_tile_size: options.row_tile_size,
            total_panel_elems: raw.val_ptrs[num_snodes],
            peak_live_slots,
            max_snode_width,
            max_panel_rows,
            perm,
            supernodes,
            rows: raw.rows,
            scatter_entries: raw.scatter_entries,
            rel_map,
            tasks,
            waves,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured 1D block-cyclic lane count.
    #[inline]
    pub fn num_lanes(&self) -> usize {
        self.num_lanes
    }

    /// Configured `TRSM` sub-block row tile height.
    #[inline]
    pub fn row_tile_size(&self) -> usize {
        self.row_tile_size
    }

    /// Total number of supernodes (`cblk`s).
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.supernodes.len()
    }

    /// Total scalar elements across all concatenated column-major supernode panels.
    #[inline]
    pub fn total_panel_elems(&self) -> usize {
        self.total_panel_elems
    }

    /// Minimum concurrent arena slot count achieved by immediate source-`cblk` slot recycling.
    #[inline]
    pub fn peak_live_slots(&self) -> usize {
        self.peak_live_slots
    }

    /// Maximum supernode width `w`.
    #[inline]
    pub fn max_snode_width(&self) -> usize {
        self.max_snode_width
    }

    /// Maximum panel height `m = w + h`.
    #[inline]
    pub fn max_panel_rows(&self) -> usize {
        self.max_panel_rows
    }

    /// Fill-reducing permutation `perm[permuted] = original`.
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Supernode (`cblk`) layout and lifetime metadata.
    #[inline]
    pub fn supernodes(&self) -> &[SupernodeLayoutInfo] {
        &self.supernodes
    }

    /// Flat permuted row indices for all supernode panels.
    #[inline]
    pub fn rows(&self) -> &[usize] {
        &self.rows
    }

    /// Pre-resolved lower-triangle input scatter entries.
    #[inline]
    pub fn scatter_entries(&self) -> &[LowerScatterEntry] {
        &self.scatter_entries
    }

    /// Pre-resolved local target-row mappings for all `SyrkGemmUpdate` tasks.
    #[inline]
    pub fn rel_map(&self) -> &[u32] {
        &self.rel_map
    }

    /// Flat sequence of statically scheduled supernodal tasks.
    #[inline]
    pub fn tasks(&self) -> &[SupernodalTask] {
        &self.tasks
    }

    /// Barrier-separated concurrent execution waves.
    #[inline]
    pub fn waves(&self) -> &[StaticScheduleWave] {
        &self.waves
    }

    /// Number of tasks marked with an explicit dependency barrier (`barrier_before == true`).
    pub fn barrier_count(&self) -> usize {
        self.tasks.iter().filter(|t| t.barrier_before).count()
    }
}

struct RawSupernodeGraph {
    col_ptrs: Vec<usize>,
    parent: Vec<usize>,
    row_ptrs: Vec<usize>,
    rows: Vec<usize>,
    val_ptrs: Vec<usize>,
    scatter_entries: Vec<LowerScatterEntry>,
    in_upds: Vec<Vec<(usize, usize, usize)>>,
}

fn extract_raw_supernodes<I: SparseIndex>(
    symbolic: &SymbolicCholesky<I>,
) -> Result<RawSupernodeGraph, SolveError> {
    if let Some(sn) = symbolic.supernodal_data() {
        let num_snodes = sn.num_supernodes();
        let mut scatter_entries = Vec::with_capacity(sn.lower_entries.len());

        for s in 0..num_snodes {
            let base = sn.val_ptrs[s];

            for entry in &sn.lower_entries[sn.lower_ptrs[s]..sn.lower_ptrs[s + 1]] {
                scatter_entries.push(LowerScatterEntry {
                    cblk: s,
                    flat_panel_offset: base + entry.panel_offset,
                    src_offset: entry.src_offset,
                    mirror_offset: entry.mirror_offset,
                    is_diag: entry.is_diag,
                });
            }
        }

        let mut in_upds: Vec<Vec<(usize, usize, usize)>> = Vec::with_capacity(num_snodes);

        for s in 0..num_snodes {
            let list = sn.upd_entries[sn.upd_ptrs[s]..sn.upd_ptrs[s + 1]]
                .iter()
                .map(|u| (u.src_snode, u.p_start, u.p_end))
                .collect();
            in_upds.push(list);
        }

        return Ok(RawSupernodeGraph {
            col_ptrs: sn.col_ptrs.clone(),
            parent: sn.parent.clone(),
            row_ptrs: sn.row_ptrs.clone(),
            rows: sn.rows.clone(),
            val_ptrs: sn.val_ptrs.clone(),
            scatter_entries,
            in_upds,
        });
    }

    // Lift simplicial `SymbolicCholesky` cleanly into width-1 supernodes (`0..n`).
    let n = symbolic.nrows();
    let l_ptrs = symbolic.l_col_ptrs();
    let l_rows = symbolic.l_row_indices();
    let etree = symbolic.etree_raw();

    let col_ptrs: Vec<usize> = (0..=n).collect();
    let parent = etree.to_vec();
    let mut row_ptrs = Vec::with_capacity(n + 1);
    let mut rows = Vec::with_capacity(n + l_rows.len());
    let mut val_ptrs = Vec::with_capacity(n + 1);
    row_ptrs.push(0usize);
    val_ptrs.push(0usize);

    for k in 0..n {
        rows.push(k);

        for &r_i in &l_rows[l_ptrs[k]..l_ptrs[k + 1]] {
            rows.push(r_i.to_usize());
        }

        row_ptrs.push(rows.len());
        val_ptrs.push(rows.len());
    }

    let mut scatter_entries = Vec::with_capacity(symbolic.b_entries.len());

    for col in 0..n {
        let r = col;

        for entry in &symbolic.b_entries[symbolic.b_col_ptrs[col]..symbolic.b_col_ptrs[col + 1]] {
            let c = entry.row.to_usize();
            let r0 = row_ptrs[c];
            let r1 = row_ptrs[c + 1];
            let local_r = rows[r0..r1]
                .binary_search(&r)
                .map_err(|_| SolveError::InvalidFactorization)?;

            scatter_entries.push(LowerScatterEntry {
                cblk: c,
                flat_panel_offset: val_ptrs[c] + local_r,
                src_offset: entry.src_offset,
                mirror_offset: entry.mirror_offset,
                is_diag: r == c,
            });
        }
    }

    let mut in_upds: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n];

    for k in 0..n {
        let r0 = row_ptrs[k];
        let r1 = row_ptrs[k + 1];

        for (offset, &dst) in rows[(r0 + 1)..r1].iter().enumerate() {
            let p_rel = offset + 1;
            in_upds[dst].push((k, p_rel, p_rel + 1));
        }
    }

    Ok(RawSupernodeGraph {
        col_ptrs,
        parent,
        row_ptrs,
        rows,
        val_ptrs,
        scatter_entries,
        in_upds,
    })
}
