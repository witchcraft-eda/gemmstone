//! Pure-Rust (`#![forbid(unsafe_code)]`) multilevel hypergraph $k$-way partitioner
//! (`METIS`/`KaHyPar`-class) and multilevel vertex-separator nested dissection ordering.

use super::coarsen::{CoarsenLevel, coarsen_hypergraph_level, initial_bisection};
use super::fm::{fm_refine_2way, fm_refine_kway};
use super::nd::multilevel_nd_raw;
use super::rng::{NONE, SplitMix64};
use crate::compressed::CompressedPattern;
use crate::index::SparseIndex;
use gemmstone_core::{Executor, MemStack, SolveError, StructureError};

/// Default deterministic 64-bit seed (`SplitMix64` Weyl constant).
pub const DEFAULT_MULTILEVEL_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Validated undirected weighted hypergraph storing both net-to-pin CSR (`net_ptrs`/`net_pins`)
/// and cached vertex-to-net CSR incidence (`v_ptrs`/`v_nets`) for $O(\text{pins})$ traversal.
///
/// Every stored hyperedge has at least two strictly ascending, deduplicated vertex pins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hypergraph {
    num_vertices: usize,
    vertex_weights: Vec<u64>,
    total_vertex_weight: u64,
    net_ptrs: Vec<usize>,
    net_pins: Vec<usize>,
    net_weights: Vec<u64>,
    v_ptrs: Vec<usize>,
    v_nets: Vec<usize>,
}

impl Hypergraph {
    /// Construct a unit-weighted hypergraph from net-to-pin CSR arrays.
    ///
    /// Pins within each hyperedge are sorted and deduplicated, and empty or 1-pin nets are
    /// dropped safely after validating every pin is `< num_vertices`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] if `net_ptrs` is empty, does not start at `0`, is
    /// non-monotonic, disagrees with `net_pins.len()`, or contains any pin `>= num_vertices`.
    pub fn new(
        num_vertices: usize,
        net_ptrs: Vec<usize>,
        net_pins: Vec<usize>,
    ) -> Result<Self, SolveError> {
        if net_ptrs.is_empty() {
            return Err(StructureError::InvalidPointerLength {
                expected: 1,
                actual: 0,
            }
            .into());
        }

        let num_input_nets = net_ptrs.len() - 1;
        let vertex_weights = vec![1u64; num_vertices];
        let net_weights = vec![1u64; num_input_nets];

        Self::with_weights(
            num_vertices,
            vertex_weights,
            net_ptrs,
            net_pins,
            net_weights,
        )
    }

    /// Construct a weighted hypergraph from vertex weights, net-to-pin CSR arrays, and net weights.
    ///
    /// Pins within each hyperedge are sorted and deduplicated, and empty or 1-pin nets are
    /// dropped safely after validating bounds and weight dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `vertex_weights.len() != num_vertices` or
    /// `net_weights.len() + 1 != net_ptrs.len()`; or [`SolveError::Structure`] if CSR pointers
    /// are malformed, any pin is `>= num_vertices`, or total vertex/net weight overflows `u64`.
    pub fn with_weights(
        num_vertices: usize,
        vertex_weights: Vec<u64>,
        net_ptrs: Vec<usize>,
        net_pins: Vec<usize>,
        net_weights: Vec<u64>,
    ) -> Result<Self, SolveError> {
        if net_ptrs.is_empty() {
            return Err(StructureError::InvalidPointerLength {
                expected: 1,
                actual: 0,
            }
            .into());
        }

        let num_input_nets = net_ptrs.len() - 1;

        if vertex_weights.len() != num_vertices {
            return Err(SolveError::DimensionMismatch {
                expected: (num_vertices, 1),
                actual: (vertex_weights.len(), 1),
            });
        }

        if net_weights.len() != num_input_nets {
            return Err(SolveError::DimensionMismatch {
                expected: (num_input_nets, 1),
                actual: (net_weights.len(), 1),
            });
        }

        if net_ptrs[0] != 0 {
            return Err(StructureError::FirstPointerNotZero {
                actual: net_ptrs[0],
            }
            .into());
        }

        for lane in 0..num_input_nets {
            let start = net_ptrs[lane];
            let end = net_ptrs[lane + 1];

            if end < start {
                return Err(StructureError::NonMonotonicPointers {
                    lane,
                    prev: start,
                    next: end,
                }
                .into());
            }

            if end > net_pins.len() {
                return Err(StructureError::PointerIndexMismatch {
                    ptr_nnz: end,
                    indices_len: net_pins.len(),
                }
                .into());
            }
        }

        let final_ptr = net_ptrs[num_input_nets];

        if final_ptr != net_pins.len() {
            return Err(StructureError::PointerIndexMismatch {
                ptr_nnz: final_ptr,
                indices_len: net_pins.len(),
            }
            .into());
        }

        for &pin in &net_pins {
            if pin >= num_vertices {
                return Err(StructureError::IndexOutOfBounds {
                    index: pin,
                    bound: num_vertices,
                }
                .into());
            }
        }

        let total_vertex_weight = vertex_weights
            .iter()
            .try_fold(0u64, |acc, &w| acc.checked_add(w))
            .ok_or(StructureError::IndexOverflow)?;

        let mut clean_ptrs = Vec::with_capacity(num_input_nets + 1);
        let mut clean_pins = Vec::with_capacity(net_pins.len());
        let mut clean_weights = Vec::with_capacity(num_input_nets);
        let mut scratch: Vec<usize> = Vec::new();
        clean_ptrs.push(0usize);

        for e in 0..num_input_nets {
            let s = net_ptrs[e];
            let end = net_ptrs[e + 1];
            scratch.clear();
            scratch.extend_from_slice(&net_pins[s..end]);
            scratch.sort_unstable();
            scratch.dedup();

            if scratch.len() < 2 {
                continue;
            }

            clean_pins.extend_from_slice(&scratch);
            clean_ptrs.push(clean_pins.len());
            clean_weights.push(net_weights[e]);
        }

        clean_weights
            .iter()
            .try_fold(0u64, |acc, &w| acc.checked_add(w))
            .ok_or(StructureError::IndexOverflow)?;

        let (v_ptrs, v_nets) = build_vertex_incidence(num_vertices, &clean_ptrs, &clean_pins);

        Ok(Self {
            num_vertices,
            vertex_weights,
            total_vertex_weight,
            net_ptrs: clean_ptrs,
            net_pins: clean_pins,
            net_weights: clean_weights,
            v_ptrs,
            v_nets,
        })
    }

    /// Build a row/column hypergraph directly from a validated sparse [`CompressedPattern`].
    ///
    /// Each compressed lane becomes one unit-weight hyperedge over the minor axis:
    /// - For CSR (`Major::Row`): vertices are columns (`0..ncols`), and each row is a hyperedge.
    /// - For CSC (`Major::Col`): vertices are rows (`0..nrows`), and each column is a hyperedge.
    ///
    /// Empty and 1-entry lanes are dropped automatically.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] if total vertex or net weights overflow `u64`.
    pub fn from_pattern<I: SparseIndex>(
        pattern: &CompressedPattern<I>,
    ) -> Result<Self, SolveError> {
        let num_vertices = pattern.minor_dim();
        let num_lanes = pattern.major_dim();
        let ptrs = pattern.ptrs();
        let indices = pattern.indices();

        let mut clean_ptrs = Vec::with_capacity(num_lanes + 1);
        let mut clean_pins = Vec::with_capacity(indices.len());
        let mut clean_weights = Vec::with_capacity(num_lanes);
        clean_ptrs.push(0usize);

        for lane in 0..num_lanes {
            let s = ptrs[lane].to_usize();
            let e = ptrs[lane + 1].to_usize();

            if e - s < 2 {
                continue;
            }

            for &idx in &indices[s..e] {
                clean_pins.push(idx.to_usize());
            }

            clean_ptrs.push(clean_pins.len());
            clean_weights.push(1u64);
        }

        let vertex_weights = vec![1u64; num_vertices];
        let total_vertex_weight = num_vertices as u64;
        let (v_ptrs, v_nets) = build_vertex_incidence(num_vertices, &clean_ptrs, &clean_pins);

        Ok(Self {
            num_vertices,
            vertex_weights,
            total_vertex_weight,
            net_ptrs: clean_ptrs,
            net_pins: clean_pins,
            net_weights: clean_weights,
            v_ptrs,
            v_nets,
        })
    }

    /// Build a 2-pin hypergraph from an undirected graph stored in CSR format.
    ///
    /// Self-loops (`u == v`) are ignored. Both symmetric CSR (storing `(u, v)` and `(v, u)`)
    /// and single-triangle CSR are supported without double-counting undirected edge weights.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `edge_weights` is provided with length
    /// different from `adj_indices.len()`, or [`SolveError::Structure`] if `adj_ptrs` /
    /// `adj_indices` are malformed or contain out-of-bounds vertex indices.
    pub fn from_undirected_graph(
        num_vertices: usize,
        adj_ptrs: &[usize],
        adj_indices: &[usize],
        edge_weights: Option<&[u64]>,
    ) -> Result<Self, SolveError> {
        let expected_ptrs = num_vertices
            .checked_add(1)
            .ok_or(StructureError::IndexOverflow)?;

        if adj_ptrs.len() != expected_ptrs {
            return Err(StructureError::InvalidPointerLength {
                expected: expected_ptrs,
                actual: adj_ptrs.len(),
            }
            .into());
        }

        if adj_ptrs[0] != 0 {
            return Err(StructureError::FirstPointerNotZero {
                actual: adj_ptrs[0],
            }
            .into());
        }

        if let Some(ew) = edge_weights
            && ew.len() != adj_indices.len()
        {
            return Err(SolveError::DimensionMismatch {
                expected: (adj_indices.len(), 1),
                actual: (ew.len(), 1),
            });
        }

        for u in 0..num_vertices {
            let s = adj_ptrs[u];
            let e = adj_ptrs[u + 1];

            if e < s {
                return Err(StructureError::NonMonotonicPointers {
                    lane: u,
                    prev: s,
                    next: e,
                }
                .into());
            }

            if e > adj_indices.len() {
                return Err(StructureError::PointerIndexMismatch {
                    ptr_nnz: e,
                    indices_len: adj_indices.len(),
                }
                .into());
            }
        }

        if adj_ptrs[num_vertices] != adj_indices.len() {
            return Err(StructureError::PointerIndexMismatch {
                ptr_nnz: adj_ptrs[num_vertices],
                indices_len: adj_indices.len(),
            }
            .into());
        }

        let mut pairs: Vec<(usize, usize, bool, u64)> = Vec::with_capacity(adj_indices.len());

        for u in 0..num_vertices {
            let s = adj_ptrs[u];
            let e = adj_ptrs[u + 1];

            for pos in s..e {
                let v = adj_indices[pos];

                if v >= num_vertices {
                    return Err(StructureError::IndexOutOfBounds {
                        index: v,
                        bound: num_vertices,
                    }
                    .into());
                }

                if u == v {
                    continue;
                }

                let w = edge_weights.map_or(1u64, |ew| ew[pos]);

                if u < v {
                    pairs.push((u, v, true, w));
                } else {
                    pairs.push((v, u, false, w));
                }
            }
        }

        pairs.sort_unstable_by_key(|&(lo, hi, _, _)| (lo, hi));

        let mut net_ptrs = Vec::with_capacity(pairs.len() / 2 + 1);
        let mut net_pins = Vec::with_capacity(pairs.len());
        let mut net_weights = Vec::with_capacity(pairs.len() / 2);
        net_ptrs.push(0usize);

        let mut idx = 0usize;

        while idx < pairs.len() {
            let (lo, hi, _, _) = pairs[idx];
            let mut w_fwd = 0u64;
            let mut w_rev = 0u64;
            let mut has_fwd = false;
            let mut has_rev = false;

            while idx < pairs.len() && pairs[idx].0 == lo && pairs[idx].1 == hi {
                if pairs[idx].2 {
                    w_fwd = w_fwd.saturating_add(pairs[idx].3);
                    has_fwd = true;
                } else {
                    w_rev = w_rev.saturating_add(pairs[idx].3);
                    has_rev = true;
                }

                idx += 1;
            }

            let weight = match (has_fwd, has_rev) {
                (true, true) => w_fwd.max(w_rev),
                (true, false) => w_fwd,
                (false, true) => w_rev,
                (false, false) => 0,
            };

            net_pins.push(lo);
            net_pins.push(hi);
            net_ptrs.push(net_pins.len());
            net_weights.push(weight);
        }

        let vertex_weights = vec![1u64; num_vertices];

        Ok(Self::from_validated(
            num_vertices,
            vertex_weights,
            net_ptrs,
            net_pins,
            net_weights,
        ))
    }

    /// Construct from already-validated, deduplicated internal arrays.
    pub(crate) fn from_validated(
        num_vertices: usize,
        vertex_weights: Vec<u64>,
        net_ptrs: Vec<usize>,
        net_pins: Vec<usize>,
        net_weights: Vec<u64>,
    ) -> Self {
        let total_vertex_weight = vertex_weights
            .iter()
            .fold(0u64, |acc, &w| acc.saturating_add(w));
        let (v_ptrs, v_nets) = build_vertex_incidence(num_vertices, &net_ptrs, &net_pins);

        Self {
            num_vertices,
            vertex_weights,
            total_vertex_weight,
            net_ptrs,
            net_pins,
            net_weights,
            v_ptrs,
            v_nets,
        }
    }

    /// Number of vertices in the hypergraph.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    /// Number of retained hyperedges (each with at least 2 distinct pins).
    #[inline]
    pub fn num_nets(&self) -> usize {
        self.net_weights.len()
    }

    /// Total number of pins summed across all retained hyperedges.
    #[inline]
    pub fn num_pins(&self) -> usize {
        self.net_pins.len()
    }

    /// Sum of all vertex weights.
    #[inline]
    pub fn total_vertex_weight(&self) -> u64 {
        self.total_vertex_weight
    }

    /// Vertex weight slice of length [`Self::num_vertices`].
    #[inline]
    pub fn vertex_weights(&self) -> &[u64] {
        &self.vertex_weights
    }

    /// Strictly ascending vertex pin slice for hyperedge `net`.
    #[inline]
    pub fn net_pins(&self, net: usize) -> &[usize] {
        &self.net_pins[self.net_ptrs[net]..self.net_ptrs[net + 1]]
    }

    /// Weight of hyperedge `net`.
    #[inline]
    pub fn net_weight(&self, net: usize) -> u64 {
        self.net_weights[net]
    }

    /// Incident hyperedge indices for vertex `v` in O(1).
    #[inline]
    pub(crate) fn vertex_nets(&self, v: usize) -> &[usize] {
        &self.v_nets[self.v_ptrs[v]..self.v_ptrs[v + 1]]
    }

    /// Maximum single vertex weight (`0` if empty).
    #[inline]
    pub(crate) fn max_vertex_weight(&self) -> u64 {
        self.vertex_weights.iter().copied().max().unwrap_or(0)
    }

    /// Extract the induced sub-hypergraph on `subset` using cut-net splitting (retaining
    /// `e ∩ subset` whenever `|e ∩ subset| >= 2` so recursive bisection minimizes `(λ - 1)`).
    fn extract_subhypergraph(&self, subset: &[usize], local_map: &mut [usize]) -> Self {
        let m = subset.len();
        let mut sub_v_weights = Vec::with_capacity(m);

        for (loc, &v) in subset.iter().enumerate() {
            local_map[v] = loc;
            sub_v_weights.push(self.vertex_weights[v]);
        }

        let mut net_ptrs = Vec::new();
        let mut net_pins = Vec::new();
        let mut net_weights = Vec::new();
        net_ptrs.push(0usize);

        let mut touched_nets: Vec<usize> = Vec::new();

        for &v in subset {
            for &e in self.vertex_nets(v) {
                touched_nets.push(e);
            }
        }

        touched_nets.sort_unstable();
        touched_nets.dedup();

        let mut tmp_pins: Vec<usize> = Vec::new();

        for e in touched_nets {
            tmp_pins.clear();

            for &v in self.net_pins(e) {
                let loc = local_map[v];

                if loc != NONE {
                    tmp_pins.push(loc);
                }
            }

            if tmp_pins.len() >= 2 {
                tmp_pins.sort_unstable();
                net_pins.extend_from_slice(&tmp_pins);
                net_ptrs.push(net_pins.len());
                net_weights.push(self.net_weights[e]);
            }
        }

        for &v in subset {
            local_map[v] = NONE;
        }

        Self::from_validated(m, sub_v_weights, net_ptrs, net_pins, net_weights)
    }
}

fn build_vertex_incidence(
    num_vertices: usize,
    net_ptrs: &[usize],
    net_pins: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let num_nets = net_ptrs.len().saturating_sub(1);
    let mut deg = vec![0usize; num_vertices];

    for &v in net_pins {
        deg[v] += 1;
    }

    let mut v_ptrs = Vec::with_capacity(num_vertices + 1);
    v_ptrs.push(0usize);

    for &d in &deg {
        v_ptrs.push(v_ptrs.last().copied().unwrap_or(0) + d);
    }

    let mut cursor = v_ptrs[..num_vertices].to_vec();
    let mut v_nets = vec![0usize; net_pins.len()];

    for e in 0..num_nets {
        for &v in &net_pins[net_ptrs[e]..net_ptrs[e + 1]] {
            let pos = cursor[v];
            v_nets[pos] = e;
            cursor[v] = pos + 1;
        }
    }

    (v_ptrs, v_nets)
}

/// Configuration for [`partition_hypergraph_kway`] and [`partition_graph_kway`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PartitionOptions {
    /// Target number of parts `k >= 1` (default `2`).
    pub num_parts: usize,
    /// Relative balance tolerance `eps >= 0.0` (`max_part_weight <= (1 + eps) * W / k`,
    /// default `0.03`).
    pub imbalance_tol: f64,
    /// Coarsening stops once `n <= max(coarsen_threshold, 8 * k_sub)` (default `64`).
    pub coarsen_threshold: usize,
    /// Maximum number of multilevel coarsening levels per bisection (default `32`).
    pub max_coarsen_levels: usize,
    /// Number of FM boundary refinement passes per uncoarsening level (default `4`).
    pub fm_passes: usize,
    /// Number of deterministic initial Greedy Hypergraph Growing trials on the coarsest level
    /// (default `6`).
    pub initial_trials: usize,
    /// Deterministic 64-bit PRNG seed (default `0x9E37_79B9_7F4A_7C15`).
    pub seed: u64,
}

impl Default for PartitionOptions {
    fn default() -> Self {
        Self {
            num_parts: 2,
            imbalance_tol: 0.03,
            coarsen_threshold: 64,
            max_coarsen_levels: 32,
            fm_passes: 4,
            initial_trials: 6,
            seed: DEFAULT_MULTILEVEL_SEED,
        }
    }
}

impl PartitionOptions {
    /// Create default options targeting `num_parts` parts.
    #[inline]
    pub fn new(num_parts: usize) -> Self {
        Self {
            num_parts,
            ..Self::default()
        }
    }

    /// Set the target number of parts `k >= 1`.
    #[inline]
    pub fn with_num_parts(mut self, num_parts: usize) -> Self {
        self.num_parts = num_parts;
        self
    }

    /// Set the allowed relative part weight imbalance (`>= 0.0`).
    #[inline]
    pub fn with_imbalance_tol(mut self, imbalance_tol: f64) -> Self {
        self.imbalance_tol = imbalance_tol;
        self
    }

    /// Set the coarsest-graph stopping threshold (`>= 2`).
    #[inline]
    pub fn with_coarsen_threshold(mut self, coarsen_threshold: usize) -> Self {
        self.coarsen_threshold = coarsen_threshold;
        self
    }

    /// Set the maximum number of coarsening levels.
    #[inline]
    pub fn with_max_coarsen_levels(mut self, max_coarsen_levels: usize) -> Self {
        self.max_coarsen_levels = max_coarsen_levels;
        self
    }

    /// Set the number of FM refinement passes per uncoarsening level.
    #[inline]
    pub fn with_fm_passes(mut self, fm_passes: usize) -> Self {
        self.fm_passes = fm_passes;
        self
    }

    /// Set the number of deterministic initial bisection trials (`>= 1`).
    #[inline]
    pub fn with_initial_trials(mut self, initial_trials: usize) -> Self {
        self.initial_trials = initial_trials;
        self
    }

    /// Set the deterministic 64-bit seed.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all partitioning options.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `num_parts == 0`, `imbalance_tol` is negative or
    /// non-finite, `coarsen_threshold < 2`, or `initial_trials == 0`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.num_parts == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_parts",
                requirement: "at least 1",
            });
        }

        if !self.imbalance_tol.is_finite() || self.imbalance_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "imbalance_tol",
                requirement: "finite and nonnegative",
            });
        }

        if self.coarsen_threshold < 2 {
            return Err(SolveError::InvalidOption {
                name: "coarsen_threshold",
                requirement: "at least 2",
            });
        }

        if self.initial_trials == 0 {
            return Err(SolveError::InvalidOption {
                name: "initial_trials",
                requirement: "at least 1",
            });
        }

        Ok(())
    }
}

/// Output of [`partition_hypergraph_kway`] and [`partition_graph_kway`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Debug, PartialEq)]
pub struct HypergraphPartition {
    /// Assigned part index in `0..k` for every vertex `0..n`.
    pub part_of: Vec<usize>,
    /// Total vertex weight assigned to each part `0..k`.
    pub part_weights: Vec<u64>,
    /// Number of hyperedges spanning at least two distinct parts.
    pub cut_nets: usize,
    /// Sum of weights of all cut hyperedges (`parts_spanned >= 2`).
    pub cut_weight: u64,
    /// Standard KaHyPar `(λ - 1)` connectivity objective:
    /// `Σ_{cut e} w(e) * (parts_spanned(e) - 1)`.
    pub connectivity_minus_one: u64,
    /// Relative balance imbalance `max_p (part_weights[p] / ideal_weight) - 1.0`.
    pub imbalance: f64,
}

impl HypergraphPartition {
    /// Compute exact partition quality metrics from `part_of` over `hg` and `k` parts.
    fn from_assignment(hg: &Hypergraph, part_of: Vec<usize>, k: usize) -> Self {
        let mut part_weights = vec![0u64; k];

        for (v, &p) in part_of.iter().enumerate() {
            part_weights[p] = part_weights[p].saturating_add(hg.vertex_weights[v]);
        }

        let mut cut_nets = 0usize;
        let mut cut_weight = 0u64;
        let mut connectivity_minus_one = 0u64;
        let mut seen_stamp = vec![0usize; k];
        let mut stamp = 0usize;

        for e in 0..hg.num_nets() {
            stamp += 1;
            let mut spanned = 0usize;

            for &v in hg.net_pins(e) {
                let p = part_of[v];

                if seen_stamp[p] != stamp {
                    seen_stamp[p] = stamp;
                    spanned += 1;
                }
            }

            if spanned >= 2 {
                let we = hg.net_weight(e);
                cut_nets += 1;
                cut_weight = cut_weight.saturating_add(we);
                connectivity_minus_one =
                    connectivity_minus_one.saturating_add(we.saturating_mul((spanned - 1) as u64));
            }
        }

        let total_w = hg.total_vertex_weight();
        let imbalance = if total_w == 0 || k <= 1 {
            0.0
        } else {
            let ideal = (total_w as f64) / (k as f64);
            let max_w = part_weights.iter().copied().max().unwrap_or(0) as f64;
            ((max_w / ideal) - 1.0).max(0.0)
        };

        Self {
            part_of,
            part_weights,
            cut_nets,
            cut_weight,
            connectivity_minus_one,
            imbalance,
        }
    }
}

/// Configuration for [`multilevel_nested_dissection_order_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultilevelNdOptions {
    /// Subgraphs with at most `leaf_size` vertices switch to halo-aware constrained `AMD`
    /// (default `128`).
    pub leaf_size: usize,
    /// Relative balance tolerance for edge bisection and `FM-VSEP` vertex-separator refinement
    /// (default `0.05`).
    pub imbalance_tol: f64,
    /// Stop graph coarsening once `n <= coarsen_threshold` (default `64`).
    pub coarsen_threshold: usize,
    /// Number of `FM-VSEP` refinement passes per uncoarsening level (default `4`).
    pub fm_passes: usize,
    /// Deterministic 64-bit PRNG seed (default `0x9E37_79B9_7F4A_7C15`).
    pub seed: u64,
}

impl Default for MultilevelNdOptions {
    fn default() -> Self {
        Self {
            leaf_size: 128,
            imbalance_tol: 0.05,
            coarsen_threshold: 64,
            fm_passes: 4,
            seed: DEFAULT_MULTILEVEL_SEED,
        }
    }
}

impl MultilevelNdOptions {
    /// Set the leaf threshold at which recursion switches to constrained `AMD` (`>= 1`).
    #[inline]
    pub fn with_leaf_size(mut self, leaf_size: usize) -> Self {
        self.leaf_size = leaf_size;
        self
    }

    /// Set the separator balance tolerance (`in [0.0, 1.0)`).
    #[inline]
    pub fn with_imbalance_tol(mut self, imbalance_tol: f64) -> Self {
        self.imbalance_tol = imbalance_tol;
        self
    }

    /// Set the coarsest-graph stopping threshold (`>= 2`).
    #[inline]
    pub fn with_coarsen_threshold(mut self, coarsen_threshold: usize) -> Self {
        self.coarsen_threshold = coarsen_threshold;
        self
    }

    /// Set the number of `FM-VSEP` passes per uncoarsening level.
    #[inline]
    pub fn with_fm_passes(mut self, fm_passes: usize) -> Self {
        self.fm_passes = fm_passes;
        self
    }

    /// Set the deterministic 64-bit PRNG seed.
    #[inline]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all nested-dissection options.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `leaf_size == 0`, `imbalance_tol` is not finite
    /// or not in `[0.0, 1.0)`, or `coarsen_threshold < 2`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.leaf_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "leaf_size",
                requirement: "at least 1",
            });
        }

        if !self.imbalance_tol.is_finite() || self.imbalance_tol < 0.0 || self.imbalance_tol >= 1.0
        {
            return Err(SolveError::InvalidOption {
                name: "imbalance_tol",
                requirement: "finite and in [0.0, 1.0)",
            });
        }

        if self.coarsen_threshold < 2 {
            return Err(SolveError::InvalidOption {
                name: "coarsen_threshold",
                requirement: "at least 2",
            });
        }

        Ok(())
    }
}

/// Partition a [`Hypergraph`] into `options.num_parts` balanced parts using multilevel
/// heavy-edge coarsening, spectral Fiedler + Greedy Hypergraph Growing initial bisection,
/// Fiduccia–Mattheyses (`FM`) refinement, deterministic parallel recursive bisection via
/// [`Executor::join`], and direct $k$-way `(λ - 1)` boundary polish.
///
/// Produces bit-identical results across single-threaded (`Executor::Seq`) and multi-threaded
/// executors for any fixed `options.seed`.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `options` fails validation, or
/// [`SolveError::Cancelled`] if execution is cancelled.
pub fn partition_hypergraph_kway(
    hypergraph: &Hypergraph,
    options: PartitionOptions,
    exec: Executor<'_>,
) -> Result<HypergraphPartition, SolveError> {
    exec.check_cancelled()?;
    options.validate()?;

    let n = hypergraph.num_vertices();
    let k = options.num_parts;

    if n == 0 {
        return Ok(HypergraphPartition::from_assignment(
            hypergraph,
            Vec::new(),
            k,
        ));
    }

    if k == 1 {
        return Ok(HypergraphPartition::from_assignment(
            hypergraph,
            vec![0usize; n],
            1,
        ));
    }

    if k >= n {
        let part_of: Vec<usize> = (0..n).collect();
        return Ok(HypergraphPartition::from_assignment(hypergraph, part_of, k));
    }

    let total_w = hypergraph.total_vertex_weight();
    let max_vw = hypergraph.max_vertex_weight();
    let l_max = ((1.0 + options.imbalance_tol) * (total_w as f64) / (k as f64))
        .max(total_w.div_ceil(k as u64) as f64)
        .max(max_vw as f64);

    let mut part_of = recursive_bisect_kway(hypergraph, 0, k, l_max, options, exec)?;

    // Final top-level direct k-way boundary FM polish optimizing `(λ - 1)` connectivity.
    if k >= 3 {
        let global_max_part_w = (l_max.floor() as u64)
            .max(total_w.div_ceil(k as u64))
            .max(max_vw);
        fm_refine_kway(
            hypergraph,
            &mut part_of,
            k,
            global_max_part_w,
            options.fm_passes,
            SplitMix64::derive(options.seed, 0x9999),
        );
    }

    Ok(HypergraphPartition::from_assignment(hypergraph, part_of, k))
}

/// Partition an undirected CSR graph into `options.num_parts` balanced parts.
///
/// # Errors
///
/// Propagates any validation error from [`Hypergraph::from_undirected_graph`] or
/// [`partition_hypergraph_kway`].
pub fn partition_graph_kway(
    num_vertices: usize,
    adj_ptrs: &[usize],
    adj_indices: &[usize],
    edge_weights: Option<&[u64]>,
    options: PartitionOptions,
    exec: Executor<'_>,
) -> Result<HypergraphPartition, SolveError> {
    options.validate()?;
    let hg = Hypergraph::from_undirected_graph(num_vertices, adj_ptrs, adj_indices, edge_weights)?;
    partition_hypergraph_kway(&hg, options, exec)
}

/// Compute a fill-reducing multilevel vertex-separator Nested Dissection ordering of a square
/// sparse pattern using [`MultilevelNdOptions::default()`] and [`Executor::Seq`].
///
/// Returns a permutation `perm` of `0..n` such that `perm[k]` is the original node placed at
/// elimination step `k`.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square.
pub fn multilevel_nested_dissection_order<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<Vec<usize>, SolveError> {
    multilevel_nested_dissection_order_with_options(
        pattern,
        MultilevelNdOptions::default(),
        Executor::Seq,
    )
}

/// Compute a fill-reducing multilevel vertex-separator Nested Dissection ordering of a square
/// sparse pattern with explicit [`MultilevelNdOptions`] and [`Executor`].
///
/// Produces bit-identical permutations across single-threaded and multi-threaded executors for
/// any fixed `options.seed`.
///
/// # Errors
///
/// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::NonSquare`] if
/// `pattern` is not square, or [`SolveError::InvalidOption`] if `options` fails validation.
pub fn multilevel_nested_dissection_order_with_options<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    options: MultilevelNdOptions,
    exec: Executor<'_>,
) -> Result<Vec<usize>, SolveError> {
    exec.check_cancelled()?;
    options.validate()?;

    if pattern.nrows() != pattern.ncols() {
        return Err(SolveError::NonSquare);
    }

    Ok(multilevel_nested_dissection_order_raw(
        pattern.nrows(),
        pattern.ptrs(),
        pattern.indices(),
        options,
        exec,
    ))
}

/// Internal raw entry point wired into `SymbolicLu`, `SymbolicCholesky`, and
/// `SymbolicComplexSymmetric` for [`crate::Ordering::MultilevelNd`].
pub(crate) fn multilevel_nested_dissection_order_raw<I: SparseIndex>(
    n: usize,
    col_ptrs: &[I],
    row_indices: &[I],
    options: MultilevelNdOptions,
    exec: Executor<'_>,
) -> Vec<usize> {
    multilevel_nd_raw(n, col_ptrs, row_indices, options, exec)
}

/// Recursive balanced $k$-way hypergraph bisection splitting `k_sub` into
/// `k_left = k_sub / 2` and `k_right = k_sub - k_left` with adaptive KaHyPar weight caps and
/// deterministic derived seeds across [`Executor::join`].
fn recursive_bisect_kway(
    hg: &Hypergraph,
    part_offset: usize,
    k_sub: usize,
    l_max: f64,
    options: PartitionOptions,
    exec: Executor<'_>,
) -> Result<Vec<usize>, SolveError> {
    exec.check_cancelled()?;

    let n = hg.num_vertices();

    if n == 0 {
        return Ok(Vec::new());
    }

    if k_sub == 1 {
        return Ok(vec![part_offset; n]);
    }

    if k_sub >= n {
        return Ok((0..n).map(|i| part_offset + i).collect());
    }

    let k_left = k_sub / 2;
    let k_right = k_sub - k_left;
    let total_w = hg.total_vertex_weight();
    let max_vw = hg.max_vertex_weight();

    let (target_w0, max_w) =
        compute_adaptive_bisection_bounds(total_w, max_vw, k_sub, k_left, k_right, l_max);

    let sub_seed = SplitMix64::derive(
        options.seed,
        ((part_offset as u64) << 20) ^ (k_sub as u64) ^ 0xBEEF,
    );

    let bisection = multilevel_bisect(hg, k_sub, target_w0, max_w, options, sub_seed);

    let mut left_verts = Vec::new();
    let mut right_verts = Vec::new();

    for (v, &side) in bisection.iter().enumerate() {
        if side == 0 {
            left_verts.push(v);
        } else {
            right_verts.push(v);
        }
    }

    // Guard against degenerate empty side on extreme weight inputs.
    if left_verts.is_empty() && right_verts.len() > 1 {
        let moved = right_verts.pop().expect("non-empty right side");
        left_verts.push(moved);
    } else if right_verts.is_empty() && left_verts.len() > 1 {
        let moved = left_verts.pop().expect("non-empty left side");
        right_verts.push(moved);
    }

    let mut part_of = vec![part_offset; n];

    if k_left == 1 && k_right == 1 {
        for &v in &left_verts {
            part_of[v] = part_offset;
        }

        for &v in &right_verts {
            part_of[v] = part_offset + 1;
        }

        return Ok(part_of);
    }

    let mut local_map = vec![NONE; n];
    let left_hg = if k_left > 1 {
        Some(hg.extract_subhypergraph(&left_verts, &mut local_map))
    } else {
        None
    };
    let right_hg = if k_right > 1 {
        Some(hg.extract_subhypergraph(&right_verts, &mut local_map))
    } else {
        None
    };
    drop(local_map);

    let (left_res, right_res) = match (left_hg, right_hg) {
        (Some(lhg), Some(rhg)) if exec.lanes() > 1 => {
            let mut empty = [];
            exec.join(
                MemStack::new(&mut empty),
                |le, _| recursive_bisect_kway(&lhg, part_offset, k_left, l_max, options, le),
                |re, _| {
                    recursive_bisect_kway(&rhg, part_offset + k_left, k_right, l_max, options, re)
                },
            )
        }
        (Some(lhg), Some(rhg)) => {
            let l = recursive_bisect_kway(&lhg, part_offset, k_left, l_max, options, exec);
            let r =
                recursive_bisect_kway(&rhg, part_offset + k_left, k_right, l_max, options, exec);
            (l, r)
        }
        (Some(lhg), None) => {
            let l = recursive_bisect_kway(&lhg, part_offset, k_left, l_max, options, exec);
            (l, Ok(vec![part_offset + k_left; right_verts.len()]))
        }
        (None, Some(rhg)) => {
            let r =
                recursive_bisect_kway(&rhg, part_offset + k_left, k_right, l_max, options, exec);
            (Ok(vec![part_offset; left_verts.len()]), r)
        }
        (None, None) => unreachable!("handled above"),
    };

    let left_parts = left_res?;
    let right_parts = right_res?;

    for (&orig_v, &p) in left_verts.iter().zip(left_parts.iter()) {
        part_of[orig_v] = p;
    }

    for (&orig_v, &p) in right_verts.iter().zip(right_parts.iter()) {
        part_of[orig_v] = p;
    }

    Ok(part_of)
}

/// Compute exact adaptive bisection bounds `(target_w0, [max_w0, max_w1])` so recursive
/// bisection never compounds imbalance above the global leaf bound `l_max`.
fn compute_adaptive_bisection_bounds(
    total_w: u64,
    max_vw: u64,
    k_sub: usize,
    k_left: usize,
    k_right: usize,
    l_max: f64,
) -> (u64, [u64; 2]) {
    if total_w == 0 {
        return (0, [0, 0]);
    }

    let t0_f = (total_w as f64) * (k_left as f64) / (k_sub as f64);
    let t1_f = (total_w as f64) * (k_right as f64) / (k_sub as f64);
    let target_w0 = t0_f.round() as u64;

    let ratio = ((l_max * (k_sub as f64)) / (total_w as f64)).max(1.0);

    let side_bound = |k_side: usize, t_side: f64| -> u64 {
        let raw = if k_side == 1 {
            l_max.floor()
        } else {
            let d_side = (k_side.next_power_of_two().trailing_zeros()) as f64;
            let alpha = ratio.powf(1.0 / (1.0 + d_side));
            (alpha * t_side)
                .floor()
                .min((k_side as f64 * l_max).floor())
        };

        (raw as u64).max(t_side.ceil() as u64).max(max_vw)
    };

    let mut max_w0 = side_bound(k_left, t0_f);
    let mut max_w1 = side_bound(k_right, t1_f);

    if max_w0.saturating_add(max_w1) < total_w {
        let deficit = total_w - max_w0.saturating_add(max_w1);
        max_w0 = max_w0.saturating_add(deficit.div_ceil(2));
        max_w1 = max_w1.saturating_add(deficit / 2);
    }

    (target_w0, [max_w0, max_w1])
}

/// Core 2-way multilevel hypergraph bisection: runs multi-start heavy-edge coarsening
/// (when small enough to keep cost negligible), GGG + multi-Ritz Spectral Fiedler initial
/// bisection with coarse-level slack accommodation, and FM boundary uncoarsening.
fn multilevel_bisect(
    hg: &Hypergraph,
    k_sub: usize,
    target_w0: u64,
    max_w: [u64; 2],
    options: PartitionOptions,
    seed: u64,
) -> Vec<u8> {
    let num_vcycles = if hg.num_vertices() <= 8192 {
        3usize
    } else {
        1usize
    };
    let mut best_part = Vec::new();
    let mut best_key = (u64::MAX, u64::MAX, u64::MAX);

    for vcycle in 0..num_vcycles {
        let cycle_seed = SplitMix64::derive(seed, 0xC1C0 + vcycle as u64);
        let cand = multilevel_bisect_single(hg, k_sub, target_w0, max_w, options, cycle_seed);
        let (pw, _, cut) = super::fm::evaluate_2way(hg, &cand);
        let excess = pw[0]
            .saturating_sub(max_w[0])
            .saturating_add(pw[1].saturating_sub(max_w[1]));
        let imb = pw[0].abs_diff(target_w0);
        let key = (excess, cut, imb);

        if best_part.is_empty() || key < best_key {
            best_key = key;
            best_part = cand;
        }
    }

    best_part
}

fn multilevel_bisect_single(
    hg: &Hypergraph,
    k_sub: usize,
    target_w0: u64,
    max_w: [u64; 2],
    options: PartitionOptions,
    seed: u64,
) -> Vec<u8> {
    let stop_n = options.coarsen_threshold.max(8 * k_sub);
    let total_w = hg.total_vertex_weight();
    let target_w1 = total_w.saturating_sub(target_w0);
    let mut levels: Vec<CoarsenLevel> = Vec::new();
    let mut level_idx = 0usize;

    loop {
        let curr = levels.last().map_or(hg, |l| &l.coarse);

        if curr.num_vertices() <= stop_n || level_idx >= options.max_coarsen_levels {
            break;
        }

        let avg_target = (total_w as f64) / (stop_n.max(16) as f64);
        let avg_curr = (total_w as f64) / (curr.num_vertices() as f64);
        let max_cw = (1.5 * avg_target)
            .max(2.0 * avg_curr)
            .ceil()
            .max(curr.max_vertex_weight() as f64)
            .max(2.0) as u64;

        let lvl_seed = SplitMix64::derive(seed, 0x100 + level_idx as u64);
        let next = coarsen_hypergraph_level(curr, max_cw, lvl_seed);

        if next.coarse.num_vertices() * 100 > curr.num_vertices() * 85
            || next.coarse.num_vertices() == curr.num_vertices()
        {
            break;
        }

        levels.push(next);
        level_idx += 1;
    }

    let coarsest = levels.last().map_or(hg, |l| &l.coarse);
    let coarsest_max_vw = coarsest.max_vertex_weight();

    // Relax balance by `max_v_weight` on coarse levels so coarse super-vertices are never frozen
    // when a single super-vertex exceeds the fine-level imbalance window.
    let coarsest_max_w = if levels.is_empty() {
        max_w
    } else {
        [
            max_w[0].max(target_w0.saturating_add(coarsest_max_vw)),
            max_w[1].max(target_w1.saturating_add(coarsest_max_vw)),
        ]
    };

    let mut part = initial_bisection(
        coarsest,
        target_w0,
        coarsest_max_w,
        options.initial_trials,
        options.fm_passes,
        SplitMix64::derive(seed, 0x5EED),
    );

    // Uncoarsen back to `hg`, tightening balance smoothly to exact `max_w` at level 0.
    for lvl in (0..levels.len()).rev() {
        let fine = if lvl == 0 {
            hg
        } else {
            &levels[lvl - 1].coarse
        };
        let f2c = &levels[lvl].fine_to_coarse;
        let mut fine_part = vec![0u8; fine.num_vertices()];

        for (u, slot) in fine_part.iter_mut().enumerate() {
            *slot = part[f2c[u]];
        }

        let level_max_w = if lvl == 0 {
            max_w
        } else {
            let f_max_vw = fine.max_vertex_weight();
            [
                max_w[0].max(target_w0.saturating_add(f_max_vw)),
                max_w[1].max(target_w1.saturating_add(f_max_vw)),
            ]
        };

        let refine_seed = SplitMix64::derive(seed, 0x3000 + lvl as u64);
        fm_refine_2way(
            fine,
            &mut fine_part,
            target_w0,
            level_max_w,
            options.fm_passes,
            refine_seed,
        );
        part = fine_part;
    }

    part
}
