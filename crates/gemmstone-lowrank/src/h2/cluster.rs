//! Geometric binary KD/bisection cluster tree and strong-admissibility block partition for
//! $\mathcal{H}^2$-matrices (`H2ClusterTree`).
#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};
use core::ops::Range;
use gemmstone_core::{Elementary, SolveError};

/// A node in an [`H2ClusterTree`], storing tight axis-aligned bounding geometry, parent/child
/// topology, tree depth, and level-local position for lock-free parallel sweeps.
#[derive(Clone, Debug, PartialEq)]
pub struct H2ClusterNode {
    /// Contiguous index range in cluster-permuted ordering.
    pub range: Range<usize>,
    /// Minimum corner of the tight axis-aligned bounding box.
    pub bbox_min: Vec<f64>,
    /// Maximum corner of the tight axis-aligned bounding box.
    pub bbox_max: Vec<f64>,
    /// Geometric center `0.5 * (bbox_min + bbox_max)` of the bounding box.
    pub center: Vec<f64>,
    /// Bounding-box half-diameter `0.5 * diam(bbox)`.
    pub radius: f64,
    /// Parent node index, or `None` for the root.
    pub parent: Option<usize>,
    /// Left child node index, or `None` for a leaf.
    pub left: Option<usize>,
    /// Right child node index, or `None` for a leaf.
    pub right: Option<usize>,
    /// Depth from root (`0` at the root).
    pub depth: usize,
    /// Position of this node within [`H2ClusterTree::levels`]`[depth]`.
    pub level_pos: usize,
    /// Leaf index in `0..num_leaves`, or `None` for an internal node.
    pub leaf_id: Option<usize>,
}

impl H2ClusterNode {
    /// Number of point indices in this cluster.
    #[inline]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Whether this cluster contains zero points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// Whether this node is a leaf (has no children).
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    /// Euclidean diameter `2 * radius` of the cluster bounding box.
    #[inline]
    pub fn diameter(&self) -> f64 {
        2.0 * self.radius
    }

    /// Euclidean distance between the bounding geometries of `self` and `other`
    /// (`max(aabb_distance, bounding_ball_distance)`, a tight, rotation-invariant lower bound on
    /// exact pairwise point distance).
    pub fn distance_to(&self, other: &Self) -> f64 {
        let mut aabb_sq = 0.0_f64;

        for ((&a_min, &a_max), (&b_min, &b_max)) in self
            .bbox_min
            .iter()
            .zip(self.bbox_max.iter())
            .zip(other.bbox_min.iter().zip(other.bbox_max.iter()))
        {
            let gap = (a_min - b_max).max(b_min - a_max).max(0.0);
            aabb_sq += gap * gap;
        }

        let aabb_dist = Elementary::sqrt(aabb_sq);
        let center_dist = euclidean_dist(&self.center, &other.center);
        let ball_dist = (center_dist - self.radius - other.radius).max(0.0);

        aabb_dist.max(ball_dist)
    }

    /// Lower bound on Euclidean distance from `point` to any point in `self`
    /// (`max(aabb_distance, ||point - center|| - radius)`).
    pub fn distance_from_point(&self, point: &[f64]) -> f64 {
        let mut aabb_sq = 0.0_f64;

        for (&p, (&lo, &hi)) in point
            .iter()
            .zip(self.bbox_min.iter().zip(self.bbox_max.iter()))
        {
            let gap = (lo - p).max(p - hi).max(0.0);
            aabb_sq += gap * gap;
        }

        let aabb_dist = Elementary::sqrt(aabb_sq);
        let ball_dist = (euclidean_dist(point, &self.center) - self.radius).max(0.0);

        aabb_dist.max(ball_dist)
    }

    /// Strong admissibility predicate:
    /// `dist(self, other) > 0` and `min(diam(self), diam(other)) <= eta * dist(self, other)`.
    #[inline]
    pub fn is_strongly_admissible(&self, other: &Self, eta: f64) -> bool {
        let dist = self.distance_to(other);

        if dist <= 0.0 {
            return false;
        }

        self.diameter().min(other.diameter()) <= eta * dist
    }
}

/// Geometric binary KD/bisection cluster tree designed for $O(N)$ $\mathcal{H}^2$-matrices.
///
/// Stores parent pointers, per-level node lists (for lock-free parallel upward/downward sweeps),
/// and leaf indices in strictly ascending contiguous index order (`0..n`).
#[derive(Clone, Debug, PartialEq)]
pub struct H2ClusterTree {
    dim: usize,
    leaf_size: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    nodes: Vec<H2ClusterNode>,
    levels: Vec<Vec<usize>>,
    leaves: Vec<usize>,
}

/// Output of strong-admissibility dual-tree block partitioning on an [`H2ClusterTree`].
#[derive(Clone, Debug)]
pub(crate) struct StrongBlockPartition {
    /// Admissible far-field cluster pairs `(row_node, col_node)`.
    pub(crate) far_pairs: Vec<(usize, usize)>,
    /// Inadmissible near-field leaf pairs `(row_leaf_node, col_leaf_node)`.
    pub(crate) near_pairs: Vec<(usize, usize)>,
    /// Whether each node participates in at least one far-field interaction (directly or via an
    /// ancestor), so a cluster basis is required.
    pub(crate) needs_basis: Vec<bool>,
    /// Minimum Euclidean distance from each node's center to any far-field target box (`+inf` if
    /// no far interactions exist).
    pub(crate) min_far_center_dist: Vec<f64>,
}

impl H2ClusterTree {
    /// Build a geometric binary cluster tree from `d`-dimensional points with maximum leaf size
    /// `leaf_size` by recursive median bisection along the longest bounding-box axis.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `leaf_size == 0`,
    /// [`SolveError::DimensionMismatch`] if point dimensions disagree, or
    /// [`SolveError::NonFinite`] if any coordinate is non-finite.
    pub fn from_points(points: &[&[f64]], leaf_size: usize) -> Result<Self, SolveError> {
        if leaf_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "leaf_size",
                requirement: "at least 1",
            });
        }

        let n = points.len();

        if n == 0 {
            return Ok(Self {
                dim: 0,
                leaf_size,
                perm: Vec::new(),
                inv_perm: Vec::new(),
                nodes: Vec::new(),
                levels: Vec::new(),
                leaves: Vec::new(),
            });
        }

        let dim = points[0].len();

        for p in points {
            if p.len() != dim {
                return Err(SolveError::DimensionMismatch {
                    expected: (dim, 1),
                    actual: (p.len(), 1),
                });
            }

            for &c in *p {
                if !c.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let mut perm: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::new();
        build_h2_node(points, dim, leaf_size, 0..n, None, 0, &mut perm, &mut nodes);

        let mut inv_perm = vec![0usize; n];

        for (cluster_idx, &orig_idx) in perm.iter().enumerate() {
            inv_perm[orig_idx] = cluster_idx;
        }

        let max_depth = nodes.iter().map(|nd| nd.depth).max().unwrap_or(0);
        let mut levels: Vec<Vec<usize>> = vec![Vec::new(); max_depth + 1];
        let mut leaves = Vec::new();

        for (idx, nd) in nodes.iter_mut().enumerate() {
            nd.level_pos = levels[nd.depth].len();
            levels[nd.depth].push(idx);

            if nd.is_leaf() {
                nd.leaf_id = Some(leaves.len());
                leaves.push(idx);
            }
        }

        Ok(Self {
            dim,
            leaf_size,
            perm,
            inv_perm,
            nodes,
            levels,
            leaves,
        })
    }

    /// Build a geometric cluster tree from 3D coordinates.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `leaf_size == 0` or any coordinate is non-finite.
    pub fn from_points_3d(points: &[[f64; 3]], leaf_size: usize) -> Result<Self, SolveError> {
        let refs: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();

        Self::from_points(&refs, leaf_size)
    }

    /// Build a geometric cluster tree from 2D coordinates.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `leaf_size == 0` or any coordinate is non-finite.
    pub fn from_points_2d(points: &[[f64; 2]], leaf_size: usize) -> Result<Self, SolveError> {
        let refs: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();

        Self::from_points(&refs, leaf_size)
    }

    /// Build a geometric cluster tree from 1D coordinates.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `leaf_size == 0` or any coordinate is non-finite.
    pub fn from_points_1d(points: &[f64], leaf_size: usize) -> Result<Self, SolveError> {
        let refs: Vec<&[f64]> = points.iter().map(core::slice::from_ref).collect();

        Self::from_points(&refs, leaf_size)
    }

    /// Total number of clustered points.
    #[inline]
    pub fn len(&self) -> usize {
        self.perm.len()
    }

    /// Whether the tree contains zero points.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.perm.is_empty()
    }

    /// Ambient spatial dimension `d`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured maximum leaf cardinality.
    #[inline]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Permutation mapping cluster index -> original point index.
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse permutation mapping original point index -> cluster index.
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// All cluster nodes stored in pre-order (root at index `0` when non-empty).
    #[inline]
    pub fn nodes(&self) -> &[H2ClusterNode] {
        &self.nodes
    }

    /// Node indices grouped by tree depth (`0..num_levels`).
    #[inline]
    pub fn levels(&self) -> &[Vec<usize>] {
        &self.levels
    }

    /// Leaf node indices in ascending contiguous index order (`0..n`).
    #[inline]
    pub fn leaves(&self) -> &[usize] {
        &self.leaves
    }

    /// Number of levels in the tree (`0` if empty).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len()
    }

    /// Root node index (`Some(0)` when non-empty).
    #[inline]
    pub fn root(&self) -> Option<usize> {
        (!self.nodes.is_empty()).then_some(0)
    }

    /// Build the strong-admissibility block cluster partition `(far_pairs, near_pairs)` for
    /// parameter `eta > 0`, ensuring every far-field cluster pair satisfies both
    /// `min(diam(tau), diam(sigma)) <= eta * dist(tau, sigma)` and strict proxy-ball separation.
    pub(crate) fn build_strong_block_partition(&self, eta: f64) -> StrongBlockPartition {
        let num_nodes = self.nodes.len();
        let mut far_pairs = Vec::new();
        let mut near_pairs = Vec::new();
        let mut needs_basis = vec![false; num_nodes];
        let mut min_far_center_dist = vec![f64::INFINITY; num_nodes];

        let Some(root) = self.root() else {
            return StrongBlockPartition {
                far_pairs,
                near_pairs,
                needs_basis,
                min_far_center_dist,
            };
        };

        // Explicit stack avoids deep recursion on pathological point sets.
        let mut stack = vec![(root, root)];

        while let Some((tau, sigma)) = stack.pop() {
            let n_tau = &self.nodes[tau];
            let n_sigma = &self.nodes[sigma];

            if tau != sigma && n_tau.is_strongly_admissible(n_sigma, eta) {
                let d_tau = n_sigma.distance_from_point(&n_tau.center);
                let d_sigma = n_tau.distance_from_point(&n_sigma.center);

                // Ensure each cluster's bounding ball is well separated from its far partner
                // (at least `1.8 * radius`) so nested proxy spheres achieve fast multipole decay
                // and low constant skeleton rank even on non-uniform or curved 3D manifolds.
                let min_sep_factor = (1.0 + 1.2 / eta).clamp(1.75, 2.5);
                let tau_separated = n_tau.radius == 0.0 || d_tau >= min_sep_factor * n_tau.radius;
                let sigma_separated =
                    n_sigma.radius == 0.0 || d_sigma >= min_sep_factor * n_sigma.radius;

                if tau_separated && sigma_separated {
                    far_pairs.push((tau, sigma));
                    needs_basis[tau] = true;
                    needs_basis[sigma] = true;

                    if d_tau < min_far_center_dist[tau] {
                        min_far_center_dist[tau] = d_tau;
                    }

                    if d_sigma < min_far_center_dist[sigma] {
                        min_far_center_dist[sigma] = d_sigma;
                    }

                    continue;
                }
            }

            if n_tau.is_leaf() && n_sigma.is_leaf() {
                near_pairs.push((tau, sigma));
                continue;
            }

            if tau == sigma {
                if let (Some(l), Some(r)) = (n_tau.left, n_tau.right) {
                    stack.push((r, r));
                    stack.push((r, l));
                    stack.push((l, r));
                    stack.push((l, l));
                }

                continue;
            }

            // Always split the larger-diameter non-leaf node so far-field partner diameters stay
            // closely balanced (guaranteeing O(1) interaction list size per cluster -> O(N) total).
            let split_tau = if n_tau.is_leaf() {
                false
            } else if n_sigma.is_leaf() || n_tau.radius > n_sigma.radius {
                true
            } else if n_sigma.radius > n_tau.radius {
                false
            } else {
                n_tau.depth <= n_sigma.depth
            };

            if split_tau {
                if let (Some(l), Some(r)) = (n_tau.left, n_tau.right) {
                    stack.push((r, sigma));
                    stack.push((l, sigma));
                }
            } else if let (Some(l), Some(r)) = (n_sigma.left, n_sigma.right) {
                stack.push((tau, r));
                stack.push((tau, l));
            }
        }

        // Propagate `needs_basis` and `min_far_center_dist` top-down so every descendant of a node
        // with far interactions builds a nested basis valid for all inherited ancestor far blocks.
        for level in &self.levels {
            for &node_idx in level {
                let parent_needs = needs_basis[node_idx];
                let parent_dist = min_far_center_dist[node_idx];

                if !parent_needs {
                    continue;
                }

                let parent_center = &self.nodes[node_idx].center;

                for c_idx in [self.nodes[node_idx].left, self.nodes[node_idx].right]
                    .into_iter()
                    .flatten()
                {
                    needs_basis[c_idx] = true;

                    if parent_dist.is_finite() {
                        let shift = euclidean_dist(parent_center, &self.nodes[c_idx].center);
                        let inherited = (parent_dist - shift).max(0.0);

                        if inherited < min_far_center_dist[c_idx] {
                            min_far_center_dist[c_idx] = inherited;
                        }
                    }
                }
            }
        }

        StrongBlockPartition {
            far_pairs,
            near_pairs,
            needs_basis,
            min_far_center_dist,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_h2_node(
    points: &[&[f64]],
    dim: usize,
    leaf_size: usize,
    range: Range<usize>,
    parent: Option<usize>,
    depth: usize,
    perm: &mut [usize],
    nodes: &mut Vec<H2ClusterNode>,
) -> usize {
    let mut bbox_min = vec![f64::INFINITY; dim];
    let mut bbox_max = vec![f64::NEG_INFINITY; dim];

    for &orig in &perm[range.clone()] {
        let p = points[orig];

        for d in 0..dim {
            let v = p[d];

            if v < bbox_min[d] {
                bbox_min[d] = v;
            }

            if v > bbox_max[d] {
                bbox_max[d] = v;
            }
        }
    }

    let mut center = vec![0.0_f64; dim];

    for d in 0..dim {
        center[d] = 0.5 * (bbox_min[d] + bbox_max[d]);
    }

    // Tight Euclidean bounding-ball radius around `center`: avoids sqrt(d) AABB diagonal inflation
    // on curved 3D BEM surfaces and rotated clusters!
    let mut max_r2 = 0.0_f64;

    for &orig in &perm[range.clone()] {
        let p = points[orig];
        let mut r2 = 0.0_f64;

        for d in 0..dim {
            let diff = p[d] - center[d];
            r2 += diff * diff;
        }

        if r2 > max_r2 {
            max_r2 = r2;
        }
    }

    let radius = Elementary::sqrt(max_r2);

    let node_idx = nodes.len();
    nodes.push(H2ClusterNode {
        range: range.clone(),
        bbox_min: bbox_min.clone(),
        bbox_max: bbox_max.clone(),
        center,
        radius,
        parent,
        left: None,
        right: None,
        depth,
        level_pos: 0,
        leaf_id: None,
    });

    if range.len() <= leaf_size || dim == 0 || radius == 0.0 {
        return node_idx;
    }

    // Choose axis with maximum bounding-box extent.
    let mut split_axis = 0usize;
    let mut best_extent = -1.0_f64;

    for d in 0..dim {
        let ext = bbox_max[d] - bbox_min[d];

        if ext > best_extent {
            best_extent = ext;
            split_axis = d;
        }
    }

    if best_extent <= 0.0 {
        return node_idx;
    }

    // Partition at the exact median along `split_axis` using `select_nth_unstable_by` (O(n)) so
    // the tree stays strictly balanced with height O(log(N / leaf_size)).
    let local_slice = &mut perm[range.clone()];
    let mid_rel = local_slice.len() / 2;

    local_slice.select_nth_unstable_by(mid_rel, |&a, &b| {
        points[a][split_axis]
            .total_cmp(&points[b][split_axis])
            .then_with(|| a.cmp(&b))
    });

    let mid = range.start + mid_rel;
    let left_idx = build_h2_node(
        points,
        dim,
        leaf_size,
        range.start..mid,
        Some(node_idx),
        depth + 1,
        perm,
        nodes,
    );
    let right_idx = build_h2_node(
        points,
        dim,
        leaf_size,
        mid..range.end,
        Some(node_idx),
        depth + 1,
        perm,
        nodes,
    );

    nodes[node_idx].left = Some(left_idx);
    nodes[node_idx].right = Some(right_idx);

    node_idx
}

#[inline]
fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut sum_sq = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = x - y;
        sum_sq += d * d;
    }

    Elementary::sqrt(sum_sq)
}
