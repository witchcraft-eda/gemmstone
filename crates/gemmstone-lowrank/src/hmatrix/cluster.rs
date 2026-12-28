use alloc::{vec, vec::Vec};
use core::ops::Range;
use gemmstone_core::{Elementary, SolveError};

/// Geometric admissibility criterion deciding whether an off-diagonal cluster pair `(t, s)`
/// can be compressed into a low-rank block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Admissibility {
    /// Standard strong admissibility: `dist(t, s) > 0` and
    /// `min(diam(t), diam(s)) <= eta * dist(t, s)`.
    Strong {
        /// Admissibility parameter `eta > 0` (commonly `1.0` to `2.0`).
        eta: f64,
    },
    /// Weak admissibility: disjoint bounding boxes (`dist(t, s) > 0.0`).
    Weak,
}

impl Default for Admissibility {
    #[inline]
    fn default() -> Self {
        Self::Strong { eta: 1.0 }
    }
}

impl Admissibility {
    /// Validate admissibility parameters.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `Self::Strong { eta }` has non-finite or
    /// non-positive `eta`.
    pub fn validate(self) -> Result<(), SolveError> {
        if let Self::Strong { eta } = self
            && (!eta.is_finite() || eta <= 0.0)
        {
            return Err(SolveError::InvalidOption {
                name: "eta",
                requirement: "finite and strictly positive",
            });
        }

        Ok(())
    }

    /// Test whether cluster nodes `row` and `col` satisfy this admissibility condition.
    pub fn is_admissible(self, row: &ClusterNode, col: &ClusterNode) -> bool {
        let dist = row.distance_to(col);

        if dist <= 0.0 {
            return false;
        }

        match self {
            Self::Weak => true,
            Self::Strong { eta } => row.diameter().min(col.diameter()) <= eta * dist,
        }
    }
}

/// A node in a geometric binary [`ClusterTree`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterNode {
    /// Contiguous index range in cluster-permuted ordering.
    pub range: Range<usize>,
    /// Minimum corner of the tight axis-aligned bounding box.
    pub bbox_min: Vec<f64>,
    /// Maximum corner of the tight axis-aligned bounding box.
    pub bbox_max: Vec<f64>,
    /// Left child node index in [`ClusterTree::nodes`], or `None` for a leaf.
    pub left: Option<usize>,
    /// Right child node index in [`ClusterTree::nodes`], or `None` for a leaf.
    pub right: Option<usize>,
}

impl ClusterNode {
    /// Number of indices contained in this cluster.
    #[inline]
    pub fn len(&self) -> usize {
        self.range.len()
    }

    /// Whether this cluster contains zero indices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }

    /// Whether this node is a leaf (has no children).
    #[inline]
    pub fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }

    /// Euclidean diameter of the cluster's bounding box.
    pub fn diameter(&self) -> f64 {
        let mut sum_sq = 0.0_f64;

        for (&lo, &hi) in self.bbox_min.iter().zip(self.bbox_max.iter()) {
            let diff = hi - lo;
            sum_sq += diff * diff;
        }

        Elementary::sqrt(sum_sq)
    }

    /// Euclidean distance between the axis-aligned bounding boxes of `self` and `other`.
    pub fn distance_to(&self, other: &Self) -> f64 {
        let mut sum_sq = 0.0_f64;

        for ((&a_min, &a_max), (&b_min, &b_max)) in self
            .bbox_min
            .iter()
            .zip(self.bbox_max.iter())
            .zip(other.bbox_min.iter().zip(other.bbox_max.iter()))
        {
            let gap = (a_min - b_max).max(b_min - a_max).max(0.0);
            sum_sq += gap * gap;
        }

        Elementary::sqrt(sum_sq)
    }
}

/// Binary geometric cluster tree built by recursive bounding-box bisection along the longest axis.
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterTree {
    dim: usize,
    leaf_size: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    nodes: Vec<ClusterNode>,
}

impl ClusterTree {
    /// Build a geometric cluster tree from `d`-dimensional points with maximum leaf cardinality
    /// `leaf_size`.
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

            for &coord in *p {
                if !coord.is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let mut perm: Vec<usize> = (0..n).collect();
        let mut nodes = Vec::new();
        build_cluster_node(points, dim, leaf_size, 0..n, &mut perm, &mut nodes);

        let mut inv_perm = vec![0usize; n];

        for (cluster_idx, &orig_idx) in perm.iter().enumerate() {
            inv_perm[orig_idx] = cluster_idx;
        }

        Ok(Self {
            dim,
            leaf_size,
            perm,
            inv_perm,
            nodes,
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

    /// Spatial dimension `d` of the clustered points.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Configured maximum leaf size.
    #[inline]
    pub fn leaf_size(&self) -> usize {
        self.leaf_size
    }

    /// Permutation mapping cluster index -> original index (`perm[cluster_idx] = orig_idx`).
    #[inline]
    pub fn perm(&self) -> &[usize] {
        &self.perm
    }

    /// Inverse permutation mapping original index -> cluster index (`inv_perm[orig_idx] = cluster_idx`).
    #[inline]
    pub fn inv_perm(&self) -> &[usize] {
        &self.inv_perm
    }

    /// All nodes stored in pre-order (root at index `0` when non-empty).
    #[inline]
    pub fn nodes(&self) -> &[ClusterNode] {
        &self.nodes
    }

    /// Root node index (`Some(0)` when non-empty, `None` when empty).
    #[inline]
    pub fn root(&self) -> Option<usize> {
        (!self.nodes.is_empty()).then_some(0)
    }

    /// Maximum depth of the tree (`0` for an empty tree, `1` for a single leaf).
    pub fn depth(&self) -> usize {
        fn node_depth(nodes: &[ClusterNode], idx: usize) -> usize {
            let node = &nodes[idx];

            match (node.left, node.right) {
                (Some(l), Some(r)) => 1 + node_depth(nodes, l).max(node_depth(nodes, r)),
                _ => 1,
            }
        }

        self.root().map_or(0, |r| node_depth(&self.nodes, r))
    }
}

fn build_cluster_node(
    points: &[&[f64]],
    dim: usize,
    leaf_size: usize,
    range: Range<usize>,
    perm: &mut [usize],
    nodes: &mut Vec<ClusterNode>,
) -> usize {
    let mut bbox_min = vec![f64::INFINITY; dim];
    let mut bbox_max = vec![f64::NEG_INFINITY; dim];

    for &orig_idx in &perm[range.clone()] {
        let p = points[orig_idx];

        for k in 0..dim {
            if p[k] < bbox_min[k] {
                bbox_min[k] = p[k];
            }
            if p[k] > bbox_max[k] {
                bbox_max[k] = p[k];
            }
        }
    }

    let node_idx = nodes.len();
    nodes.push(ClusterNode {
        range: range.clone(),
        bbox_min: bbox_min.clone(),
        bbox_max: bbox_max.clone(),
        left: None,
        right: None,
    });

    if range.len() <= leaf_size {
        return node_idx;
    }

    let mut split_axis = 0usize;
    let mut best_extent = -1.0_f64;

    for k in 0..dim {
        let extent = bbox_max[k] - bbox_min[k];

        if extent > best_extent {
            best_extent = extent;
            split_axis = k;
        }
    }

    let split = if dim > 0 && best_extent > 0.0 {
        let mid = 0.5 * (bbox_min[split_axis] + bbox_max[split_axis]);
        let slice = &mut perm[range.clone()];
        let mut left_count = 0usize;

        for idx in 0..slice.len() {
            if points[slice[idx]][split_axis] < mid {
                slice.swap(left_count, idx);
                left_count += 1;
            }
        }

        if left_count == 0 || left_count == slice.len() {
            slice.sort_by(|&a, &b| {
                points[a][split_axis]
                    .total_cmp(&points[b][split_axis])
                    .then_with(|| a.cmp(&b))
            });
            range.start + slice.len() / 2
        } else {
            range.start + left_count
        }
    } else {
        range.start + range.len() / 2
    };

    let left = build_cluster_node(points, dim, leaf_size, range.start..split, perm, nodes);
    let right = build_cluster_node(points, dim, leaf_size, split..range.end, perm, nodes);

    nodes[node_idx].left = Some(left);
    nodes[node_idx].right = Some(right);

    node_idx
}
