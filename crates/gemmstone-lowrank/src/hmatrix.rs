//! Geometric cluster trees, admissibility rules, hierarchical matrices (`HMatrix`), and
//! approximate recursive block `H-LU` preconditioning (`HMatrixLu`).
#![forbid(unsafe_code)]

use crate::aca::{AcaOptions, LowRankBlock, aca_plus};
use crate::util::{adjoint_mat, check_matrix_finite, gemm_alloc, gemm_into, validate_tol};
use alloc::{boxed::Box, vec, vec::Vec};
use core::ops::Range;
use gemmstone_core::{
    Accum, ConjTrans, Diag, Elementary, Executor, KernelScalar, LANE_ALIGN, LinOp, MatrixView,
    MatrixViewMut, MemBuffer, MemStack, OpSide, Preconditioner, Scratch, Side, SolveError,
    StackReq, VectorView, VectorViewMut, checked_div_scale,
};
use gemmstone_dense::Lu;
use gemmstone_kernels::{gemv, trsm, trsm_scratch_req};
use gemmstone_matrix::Mat;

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

/// Configuration for assembling and recompressing an [`HMatrix`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HMatrixOptions {
    /// Geometric admissibility criterion (default `Admissibility::Strong { eta: 1.0 }`).
    pub admissibility: Admissibility,
    /// ACA+ options for compressing admissible blocks.
    pub aca: AcaOptions,
    /// Relative Frobenius truncation tolerance for formatted arithmetic and recompression.
    pub truncate_tol: f64,
    /// Maximum rank permitted in low-rank blocks.
    pub max_rank: usize,
}

impl Default for HMatrixOptions {
    fn default() -> Self {
        Self {
            admissibility: Admissibility::default(),
            aca: AcaOptions::default(),
            truncate_tol: 1e-6,
            max_rank: 64,
        }
    }
}

impl HMatrixOptions {
    /// Return a copy with `admissibility` updated.
    #[inline]
    pub const fn with_admissibility(mut self, admissibility: Admissibility) -> Self {
        self.admissibility = admissibility;
        self
    }

    /// Return a copy with `aca` options updated.
    #[inline]
    pub const fn with_aca(mut self, aca: AcaOptions) -> Self {
        self.aca = aca;
        self
    }

    /// Return a copy with `truncate_tol` updated.
    #[inline]
    pub const fn with_truncate_tol(mut self, truncate_tol: f64) -> Self {
        self.truncate_tol = truncate_tol;
        self
    }

    /// Return a copy with `max_rank` updated.
    #[inline]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank;
        self
    }

    fn validate(self) -> Result<(), SolveError> {
        self.admissibility.validate()?;
        validate_tol("aca.tolerance", self.aca.tolerance)?;
        validate_tol("truncate_tol", self.truncate_tol)?;

        Ok(())
    }
}

#[derive(Clone, Debug)]
enum HBlock<T: KernelScalar> {
    Dense(Mat<T>),
    LowRank(LowRankBlock<T>),
    Block2x2 {
        nrows: usize,
        ncols: usize,
        row_split: usize,
        col_split: usize,
        children: Box<[[HBlock<T>; 2]; 2]>,
    },
    Block2x1 {
        nrows: usize,
        ncols: usize,
        row_split: usize,
        children: Box<[HBlock<T>; 2]>,
    },
    Block1x2 {
        nrows: usize,
        ncols: usize,
        col_split: usize,
        children: Box<[HBlock<T>; 2]>,
    },
}

impl<T: KernelScalar> HBlock<T> {
    fn nrows(&self) -> usize {
        match self {
            Self::Dense(d) => d.nrows(),
            Self::LowRank(lr) => lr.nrows(),
            Self::Block2x2 { nrows, .. }
            | Self::Block2x1 { nrows, .. }
            | Self::Block1x2 { nrows, .. } => *nrows,
        }
    }

    fn ncols(&self) -> usize {
        match self {
            Self::Dense(d) => d.ncols(),
            Self::LowRank(lr) => lr.ncols(),
            Self::Block2x2 { ncols, .. }
            | Self::Block2x1 { ncols, .. }
            | Self::Block1x2 { ncols, .. } => *ncols,
        }
    }

    fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    fn dense_entries(&self) -> usize {
        match self {
            Self::Dense(d) => d.nrows().saturating_mul(d.ncols()),
            Self::LowRank(_) => 0,
            Self::Block2x2 { children, .. } => {
                children[0][0].dense_entries()
                    + children[0][1].dense_entries()
                    + children[1][0].dense_entries()
                    + children[1][1].dense_entries()
            }
            Self::Block2x1 { children, .. } | Self::Block1x2 { children, .. } => {
                children[0].dense_entries() + children[1].dense_entries()
            }
        }
    }

    fn low_rank_entries(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::LowRank(lr) => lr.storage_entries(),
            Self::Block2x2 { children, .. } => {
                children[0][0].low_rank_entries()
                    + children[0][1].low_rank_entries()
                    + children[1][0].low_rank_entries()
                    + children[1][1].low_rank_entries()
            }
            Self::Block2x1 { children, .. } | Self::Block1x2 { children, .. } => {
                children[0].low_rank_entries() + children[1].low_rank_entries()
            }
        }
    }

    fn max_block_rank(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::LowRank(lr) => lr.rank(),
            Self::Block2x2 { children, .. } => children[0][0]
                .max_block_rank()
                .max(children[0][1].max_block_rank())
                .max(children[1][0].max_block_rank())
                .max(children[1][1].max_block_rank()),
            Self::Block2x1 { children, .. } | Self::Block1x2 { children, .. } => children[0]
                .max_block_rank()
                .max(children[1].max_block_rank()),
        }
    }

    fn scale(&self, alpha: T) -> Self {
        match self {
            Self::Dense(d) => Self::Dense(d.scale(alpha)),
            Self::LowRank(lr) => Self::LowRank(lr.scale(alpha)),
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => Self::Block2x2 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                col_split: *col_split,
                children: Box::new([
                    [children[0][0].scale(alpha), children[0][1].scale(alpha)],
                    [children[1][0].scale(alpha), children[1][1].scale(alpha)],
                ]),
            },
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => Self::Block2x1 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                children: Box::new([children[0].scale(alpha), children[1].scale(alpha)]),
            },
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => Self::Block1x2 {
                nrows: *nrows,
                ncols: *ncols,
                col_split: *col_split,
                children: Box::new([children[0].scale(alpha), children[1].scale(alpha)]),
            },
        }
    }

    fn write_to_dense(&self, mut dst: MatrixViewMut<'_, T>) {
        match self {
            Self::Dense(d) => {
                dst.copy_from(d.view()).expect("dense copy shape");
            }
            Self::LowRank(lr) => {
                let d = lr.to_dense();
                dst.copy_from(d.view()).expect("low-rank copy shape");
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => {
                children[0][0]
                    .write_to_dense(dst.slice_mut(0..*row_split, 0..*col_split).expect("slice"));
                children[0][1].write_to_dense(
                    dst.slice_mut(0..*row_split, *col_split..*ncols)
                        .expect("slice"),
                );
                children[1][0].write_to_dense(
                    dst.slice_mut(*row_split..*nrows, 0..*col_split)
                        .expect("slice"),
                );
                children[1][1].write_to_dense(
                    dst.slice_mut(*row_split..*nrows, *col_split..*ncols)
                        .expect("slice"),
                );
            }
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => {
                children[0].write_to_dense(dst.slice_mut(0..*row_split, 0..*ncols).expect("slice"));
                children[1]
                    .write_to_dense(dst.slice_mut(*row_split..*nrows, 0..*ncols).expect("slice"));
            }
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => {
                children[0].write_to_dense(dst.slice_mut(0..*nrows, 0..*col_split).expect("slice"));
                children[1]
                    .write_to_dense(dst.slice_mut(0..*nrows, *col_split..*ncols).expect("slice"));
            }
        }
    }

    fn to_dense(&self) -> Mat<T> {
        let mut out = Mat::zeros(self.nrows(), self.ncols());
        self.write_to_dense(out.view_mut());

        out
    }

    fn matvec_add(
        &self,
        trans: ConjTrans,
        alpha: T,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        lr_buf: &mut [T],
    ) -> Result<(), SolveError> {
        match self {
            Self::Dense(d) => {
                gemv(d.view(), trans, x, y, Accum::Add, alpha)?;
            }
            Self::LowRank(lr) => {
                lr.matvec_add_with_buf(alpha, x, y, trans, lr_buf)?;
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split)?;
                    let x1 = x.slice(*col_split..*ncols)?;
                    let (mut y0, mut y1) = y.split_at(*row_split)?;

                    children[0][0].matvec_add(trans, alpha, x0, y0.reborrow(), lr_buf)?;
                    children[0][1].matvec_add(trans, alpha, x1, y0, lr_buf)?;
                    children[1][0].matvec_add(trans, alpha, x0, y1.reborrow(), lr_buf)?;
                    children[1][1].matvec_add(trans, alpha, x1, y1, lr_buf)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split)?;
                    let x1 = x.slice(*row_split..*nrows)?;
                    let (mut y0, mut y1) = y.split_at(*col_split)?;

                    children[0][0].matvec_add(trans, alpha, x0, y0.reborrow(), lr_buf)?;
                    children[1][0].matvec_add(trans, alpha, x1, y0, lr_buf)?;
                    children[0][1].matvec_add(trans, alpha, x0, y1.reborrow(), lr_buf)?;
                    children[1][1].matvec_add(trans, alpha, x1, y1, lr_buf)?;
                }
            },
            Self::Block2x1 {
                nrows,
                row_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (y0, y1) = y.split_at(*row_split)?;
                    children[0].matvec_add(trans, alpha, x, y0, lr_buf)?;
                    children[1].matvec_add(trans, alpha, x, y1, lr_buf)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split)?;
                    let x1 = x.slice(*row_split..*nrows)?;
                    children[0].matvec_add(trans, alpha, x0, y.reborrow(), lr_buf)?;
                    children[1].matvec_add(trans, alpha, x1, y, lr_buf)?;
                }
            },
            Self::Block1x2 {
                ncols,
                col_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split)?;
                    let x1 = x.slice(*col_split..*ncols)?;
                    children[0].matvec_add(trans, alpha, x0, y.reborrow(), lr_buf)?;
                    children[1].matvec_add(trans, alpha, x1, y, lr_buf)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (y0, y1) = y.split_at(*col_split)?;
                    children[0].matvec_add(trans, alpha, x, y0, lr_buf)?;
                    children[1].matvec_add(trans, alpha, x, y1, lr_buf)?;
                }
            },
        }

        Ok(())
    }

    fn apply_mat_add(
        &self,
        trans: ConjTrans,
        alpha: T,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
    ) -> Result<(), SolveError> {
        let nrhs = x.ncols();

        if nrhs == 0 || alpha == T::ZERO {
            return Ok(());
        }

        match self {
            Self::Dense(d) => {
                gemm_into(d.view(), trans, x, ConjTrans::NoTrans, y, Accum::Add, alpha)?;
            }
            Self::LowRank(lr) => {
                if lr.rank() == 0 {
                    return Ok(());
                }

                match trans {
                    ConjTrans::NoTrans => {
                        let tmp = gemm_alloc(
                            lr.v(),
                            ConjTrans::ConjTrans,
                            x,
                            ConjTrans::NoTrans,
                            T::ONE,
                        )?;
                        gemm_into(
                            lr.u(),
                            ConjTrans::NoTrans,
                            tmp.view(),
                            ConjTrans::NoTrans,
                            y,
                            Accum::Add,
                            alpha,
                        )?;
                    }
                    ConjTrans::ConjTrans => {
                        let tmp = gemm_alloc(
                            lr.u(),
                            ConjTrans::ConjTrans,
                            x,
                            ConjTrans::NoTrans,
                            T::ONE,
                        )?;
                        gemm_into(
                            lr.v(),
                            ConjTrans::NoTrans,
                            tmp.view(),
                            ConjTrans::NoTrans,
                            y,
                            Accum::Add,
                            alpha,
                        )?;
                    }
                    ConjTrans::Trans => {
                        let tmp =
                            gemm_alloc(lr.u(), ConjTrans::Trans, x, ConjTrans::NoTrans, T::ONE)?;
                        let v_conj =
                            Mat::try_from_fn(lr.ncols(), lr.rank(), |i, j| lr.v()[(i, j)].conj())?;
                        gemm_into(
                            v_conj.view(),
                            ConjTrans::NoTrans,
                            tmp.view(),
                            ConjTrans::NoTrans,
                            y,
                            Accum::Add,
                            alpha,
                        )?;
                    }
                }
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split, 0..nrhs)?;
                    let x1 = x.slice(*col_split..*ncols, 0..nrhs)?;
                    let (mut y0, mut y1) = y.split_at_rows(*row_split)?;

                    children[0][0].apply_mat_add(trans, alpha, x0, y0.reborrow())?;
                    children[0][1].apply_mat_add(trans, alpha, x1, y0)?;
                    children[1][0].apply_mat_add(trans, alpha, x0, y1.reborrow())?;
                    children[1][1].apply_mat_add(trans, alpha, x1, y1)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split, 0..nrhs)?;
                    let x1 = x.slice(*row_split..*nrows, 0..nrhs)?;
                    let (mut y0, mut y1) = y.split_at_rows(*col_split)?;

                    children[0][0].apply_mat_add(trans, alpha, x0, y0.reborrow())?;
                    children[1][0].apply_mat_add(trans, alpha, x1, y0)?;
                    children[0][1].apply_mat_add(trans, alpha, x0, y1.reborrow())?;
                    children[1][1].apply_mat_add(trans, alpha, x1, y1)?;
                }
            },
            Self::Block2x1 {
                nrows,
                row_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (y0, y1) = y.split_at_rows(*row_split)?;
                    children[0].apply_mat_add(trans, alpha, x, y0)?;
                    children[1].apply_mat_add(trans, alpha, x, y1)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let x0 = x.slice(0..*row_split, 0..nrhs)?;
                    let x1 = x.slice(*row_split..*nrows, 0..nrhs)?;
                    children[0].apply_mat_add(trans, alpha, x0, y.reborrow())?;
                    children[1].apply_mat_add(trans, alpha, x1, y)?;
                }
            },
            Self::Block1x2 {
                ncols,
                col_split,
                children,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let x0 = x.slice(0..*col_split, 0..nrhs)?;
                    let x1 = x.slice(*col_split..*ncols, 0..nrhs)?;
                    children[0].apply_mat_add(trans, alpha, x0, y.reborrow())?;
                    children[1].apply_mat_add(trans, alpha, x1, y)?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (y0, y1) = y.split_at_rows(*col_split)?;
                    children[0].apply_mat_add(trans, alpha, x, y0)?;
                    children[1].apply_mat_add(trans, alpha, x, y1)?;
                }
            },
        }

        Ok(())
    }

    fn apply_mat(&self, trans: ConjTrans, x: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        let out_rows = match trans {
            ConjTrans::NoTrans => self.nrows(),
            ConjTrans::Trans | ConjTrans::ConjTrans => self.ncols(),
        };
        let mut y = Mat::try_zeros(out_rows, x.ncols())?;
        self.apply_mat_add(trans, T::ONE, x, y.view_mut())?;

        Ok(y)
    }

    fn to_low_rank(&self, tol: f64, max_rank: usize) -> Result<LowRankBlock<T>, SolveError> {
        match self {
            Self::LowRank(lr) => lr.recompress(tol, max_rank),
            Self::Dense(d) => LowRankBlock::from_dense_truncated(d.view(), tol, max_rank),
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => {
                let b00 = children[0][0].to_low_rank(tol, max_rank)?;
                let b01 = children[0][1].to_low_rank(tol, max_rank)?;
                let b10 = children[1][0].to_low_rank(tol, max_rank)?;
                let b11 = children[1][1].to_low_rank(tol, max_rank)?;

                let r00 = b00.rank();
                let r01 = b01.rank();
                let r10 = b10.rank();
                let r11 = b11.rank();
                let total_r = r00 + r01 + r10 + r11;

                if total_r == 0 {
                    return Ok(LowRankBlock::zeros(*nrows, *ncols));
                }

                let mut u = Mat::try_zeros(*nrows, total_r)?;
                let mut v = Mat::try_zeros(*ncols, total_r)?;

                let mut off = 0usize;
                copy_submatrix(b00.u(), u.slice_mut(0..*row_split, off..off + r00)?);
                copy_submatrix(b00.v(), v.slice_mut(0..*col_split, off..off + r00)?);
                off += r00;

                copy_submatrix(b01.u(), u.slice_mut(0..*row_split, off..off + r01)?);
                copy_submatrix(b01.v(), v.slice_mut(*col_split..*ncols, off..off + r01)?);
                off += r01;

                copy_submatrix(b10.u(), u.slice_mut(*row_split..*nrows, off..off + r10)?);
                copy_submatrix(b10.v(), v.slice_mut(0..*col_split, off..off + r10)?);
                off += r10;

                copy_submatrix(b11.u(), u.slice_mut(*row_split..*nrows, off..off + r11)?);
                copy_submatrix(b11.v(), v.slice_mut(*col_split..*ncols, off..off + r11)?);

                LowRankBlock::from_factors(u, v)?.recompress(tol, max_rank)
            }
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => {
                let b0 = children[0].to_low_rank(tol, max_rank)?;
                let b1 = children[1].to_low_rank(tol, max_rank)?;
                let r0 = b0.rank();
                let r1 = b1.rank();
                let total_r = r0 + r1;

                if total_r == 0 {
                    return Ok(LowRankBlock::zeros(*nrows, *ncols));
                }

                let mut u = Mat::try_zeros(*nrows, total_r)?;
                let mut v = Mat::try_zeros(*ncols, total_r)?;

                copy_submatrix(b0.u(), u.slice_mut(0..*row_split, 0..r0)?);
                copy_submatrix(b0.v(), v.slice_mut(0..*ncols, 0..r0)?);
                copy_submatrix(b1.u(), u.slice_mut(*row_split..*nrows, r0..total_r)?);
                copy_submatrix(b1.v(), v.slice_mut(0..*ncols, r0..total_r)?);

                LowRankBlock::from_factors(u, v)?.recompress(tol, max_rank)
            }
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => {
                let b0 = children[0].to_low_rank(tol, max_rank)?;
                let b1 = children[1].to_low_rank(tol, max_rank)?;
                let r0 = b0.rank();
                let r1 = b1.rank();
                let total_r = r0 + r1;

                if total_r == 0 {
                    return Ok(LowRankBlock::zeros(*nrows, *ncols));
                }

                let mut u = Mat::try_zeros(*nrows, total_r)?;
                let mut v = Mat::try_zeros(*ncols, total_r)?;

                copy_submatrix(b0.u(), u.slice_mut(0..*nrows, 0..r0)?);
                copy_submatrix(b0.v(), v.slice_mut(0..*col_split, 0..r0)?);
                copy_submatrix(b1.u(), u.slice_mut(0..*nrows, r0..total_r)?);
                copy_submatrix(b1.v(), v.slice_mut(*col_split..*ncols, r0..total_r)?);

                LowRankBlock::from_factors(u, v)?.recompress(tol, max_rank)
            }
        }
    }

    fn add_low_rank_in_place(
        &mut self,
        lr: &LowRankBlock<T>,
        tol: f64,
        max_rank: usize,
    ) -> Result<(), SolveError> {
        if lr.rank() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(d) => {
                gemm_into(
                    lr.u(),
                    ConjTrans::NoTrans,
                    lr.v(),
                    ConjTrans::ConjTrans,
                    d.view_mut(),
                    Accum::Add,
                    T::ONE,
                )?;
            }
            Self::LowRank(cur) => {
                *cur = cur.add_formatted(lr, tol, max_rank)?;
            }
            Self::Block2x2 {
                row_split,
                col_split,
                children,
                ..
            } => {
                let (top, bot) = lr.split_rows(*row_split)?;
                let (lr00, lr01) = top.split_cols(*col_split)?;
                let (lr10, lr11) = bot.split_cols(*col_split)?;

                children[0][0].add_low_rank_in_place(&lr00, tol, max_rank)?;
                children[0][1].add_low_rank_in_place(&lr01, tol, max_rank)?;
                children[1][0].add_low_rank_in_place(&lr10, tol, max_rank)?;
                children[1][1].add_low_rank_in_place(&lr11, tol, max_rank)?;
            }
            Self::Block2x1 {
                row_split,
                children,
                ..
            } => {
                let (top, bot) = lr.split_rows(*row_split)?;
                children[0].add_low_rank_in_place(&top, tol, max_rank)?;
                children[1].add_low_rank_in_place(&bot, tol, max_rank)?;
            }
            Self::Block1x2 {
                col_split,
                children,
                ..
            } => {
                let (left, right) = lr.split_cols(*col_split)?;
                children[0].add_low_rank_in_place(&left, tol, max_rank)?;
                children[1].add_low_rank_in_place(&right, tol, max_rank)?;
            }
        }

        Ok(())
    }

    fn add_dense_in_place(
        &mut self,
        dense: MatrixView<'_, T>,
        tol: f64,
        max_rank: usize,
    ) -> Result<(), SolveError> {
        match self {
            Self::Dense(d) => {
                let (m, n) = d.shape();

                for j in 0..n {
                    for i in 0..m {
                        d[(i, j)] += dense[(i, j)];
                    }
                }
            }
            Self::LowRank(cur) => {
                let lr_d = LowRankBlock::from_dense_truncated(dense, tol, max_rank)?;
                *cur = cur.add_formatted(&lr_d, tol, max_rank)?;
            }
            Self::Block2x2 {
                nrows,
                ncols,
                row_split,
                col_split,
                children,
            } => {
                children[0][0].add_dense_in_place(
                    dense.slice(0..*row_split, 0..*col_split)?,
                    tol,
                    max_rank,
                )?;
                children[0][1].add_dense_in_place(
                    dense.slice(0..*row_split, *col_split..*ncols)?,
                    tol,
                    max_rank,
                )?;
                children[1][0].add_dense_in_place(
                    dense.slice(*row_split..*nrows, 0..*col_split)?,
                    tol,
                    max_rank,
                )?;
                children[1][1].add_dense_in_place(
                    dense.slice(*row_split..*nrows, *col_split..*ncols)?,
                    tol,
                    max_rank,
                )?;
            }
            Self::Block2x1 {
                nrows,
                ncols,
                row_split,
                children,
            } => {
                children[0].add_dense_in_place(
                    dense.slice(0..*row_split, 0..*ncols)?,
                    tol,
                    max_rank,
                )?;
                children[1].add_dense_in_place(
                    dense.slice(*row_split..*nrows, 0..*ncols)?,
                    tol,
                    max_rank,
                )?;
            }
            Self::Block1x2 {
                nrows,
                ncols,
                col_split,
                children,
            } => {
                children[0].add_dense_in_place(
                    dense.slice(0..*nrows, 0..*col_split)?,
                    tol,
                    max_rank,
                )?;
                children[1].add_dense_in_place(
                    dense.slice(0..*nrows, *col_split..*ncols)?,
                    tol,
                    max_rank,
                )?;
            }
        }

        Ok(())
    }

    fn add_formatted(&self, other: &Self, tol: f64, max_rank: usize) -> Result<Self, SolveError> {
        if self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: self.shape(),
                actual: other.shape(),
            });
        }

        match (self, other) {
            (Self::Dense(a), Self::Dense(b)) => {
                let mut out = a.clone();
                let (m, n) = out.shape();

                for j in 0..n {
                    for i in 0..m {
                        out[(i, j)] += b[(i, j)];
                    }
                }

                Ok(Self::Dense(out))
            }
            (Self::LowRank(a), Self::LowRank(b)) => {
                Ok(Self::LowRank(a.add_formatted(b, tol, max_rank)?))
            }
            (Self::Dense(a), Self::LowRank(b)) | (Self::LowRank(b), Self::Dense(a)) => {
                let mut out = Self::Dense(a.clone());
                out.add_low_rank_in_place(b, tol, max_rank)?;
                Ok(out)
            }
            (
                Self::Block2x2 {
                    nrows,
                    ncols,
                    row_split: rs_a,
                    col_split: cs_a,
                    children: ch_a,
                },
                Self::Block2x2 {
                    row_split: rs_b,
                    col_split: cs_b,
                    children: ch_b,
                    ..
                },
            ) if rs_a == rs_b && cs_a == cs_b => Ok(Self::Block2x2 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *rs_a,
                col_split: *cs_a,
                children: Box::new([
                    [
                        ch_a[0][0].add_formatted(&ch_b[0][0], tol, max_rank)?,
                        ch_a[0][1].add_formatted(&ch_b[0][1], tol, max_rank)?,
                    ],
                    [
                        ch_a[1][0].add_formatted(&ch_b[1][0], tol, max_rank)?,
                        ch_a[1][1].add_formatted(&ch_b[1][1], tol, max_rank)?,
                    ],
                ]),
            }),
            (
                Self::Block2x1 {
                    nrows,
                    ncols,
                    row_split: rs_a,
                    children: ch_a,
                },
                Self::Block2x1 {
                    row_split: rs_b,
                    children: ch_b,
                    ..
                },
            ) if rs_a == rs_b => Ok(Self::Block2x1 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *rs_a,
                children: Box::new([
                    ch_a[0].add_formatted(&ch_b[0], tol, max_rank)?,
                    ch_a[1].add_formatted(&ch_b[1], tol, max_rank)?,
                ]),
            }),
            (
                Self::Block1x2 {
                    nrows,
                    ncols,
                    col_split: cs_a,
                    children: ch_a,
                },
                Self::Block1x2 {
                    col_split: cs_b,
                    children: ch_b,
                    ..
                },
            ) if cs_a == cs_b => Ok(Self::Block1x2 {
                nrows: *nrows,
                ncols: *ncols,
                col_split: *cs_a,
                children: Box::new([
                    ch_a[0].add_formatted(&ch_b[0], tol, max_rank)?,
                    ch_a[1].add_formatted(&ch_b[1], tol, max_rank)?,
                ]),
            }),
            (sub, Self::LowRank(lr)) | (Self::LowRank(lr), sub) => {
                let mut out = sub.clone();
                out.add_low_rank_in_place(lr, tol, max_rank)?;
                Ok(out)
            }
            (sub, Self::Dense(d)) | (Self::Dense(d), sub) => {
                let mut out = sub.clone();
                out.add_dense_in_place(d.view(), tol, max_rank)?;
                Ok(out)
            }
            (a, b) => {
                let mut out = a.clone();
                let b_dense = b.to_dense();
                out.add_dense_in_place(b_dense.view(), tol, max_rank)?;
                Ok(out)
            }
        }
    }
}

fn copy_submatrix<T: KernelScalar>(src: MatrixView<'_, T>, mut dst: MatrixViewMut<'_, T>) {
    if src.nrows() == 0 || src.ncols() == 0 {
        return;
    }

    dst.copy_from(src).expect("submatrix copy dimensions match");
}

/// Hierarchical matrix ($\mathcal{H}$-matrix) storing near-field blocks densely and admissible
/// far-field blocks in low-rank [`LowRankBlock`] form over geometric row and column
/// [`ClusterTree`]s.
///
/// [`LinOp`] application automatically permutes/unpermutes vectors so callers always work in the
/// original point ordering.
#[derive(Clone, Debug)]
pub struct HMatrix<T: KernelScalar> {
    row_tree: ClusterTree,
    col_tree: ClusterTree,
    root: Option<HBlock<T>>,
    max_block_rank: usize,
}

impl<T: KernelScalar> HMatrix<T> {
    /// Lazily assemble an `HMatrix` from an entrywise kernel `kernel(orig_i, orig_j) -> T`.
    ///
    /// Admissible far-field blocks are compressed on the fly via [`aca_plus`] without ever
    /// materializing the dense `nrows × ncols` matrix; inadmissible leaf blocks are evaluated
    /// densely.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `opts` are invalid, `kernel` returns a non-finite entry, ACA+
    /// fails, or allocation fails.
    pub fn assemble_kernel<F>(
        row_tree: ClusterTree,
        col_tree: ClusterTree,
        mut kernel: F,
        opts: HMatrixOptions,
    ) -> Result<Self, SolveError>
    where
        F: FnMut(usize, usize) -> T,
    {
        opts.validate()?;

        let (Some(r_root), Some(c_root)) = (row_tree.root(), col_tree.root()) else {
            return Ok(Self {
                row_tree,
                col_tree,
                root: None,
                max_block_rank: 0,
            });
        };

        let root_block = assemble_block(&row_tree, &col_tree, r_root, c_root, &mut kernel, opts)?;
        let max_block_rank = root_block.max_block_rank();

        Ok(Self {
            row_tree,
            col_tree,
            root: Some(root_block),
            max_block_rank,
        })
    }

    /// Lazily assemble a square `HMatrix` sharing a single [`ClusterTree`] for both rows and
    /// columns.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::assemble_kernel`].
    pub fn assemble_symmetric_kernel<F>(
        tree: ClusterTree,
        kernel: F,
        opts: HMatrixOptions,
    ) -> Result<Self, SolveError>
    where
        F: FnMut(usize, usize) -> T,
    {
        Self::assemble_kernel(tree.clone(), tree, kernel, opts)
    }

    /// Compress an existing square dense matrix `mat` into an `HMatrix` using `tree`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `mat.shape() != (tree.len(), tree.len())`, or
    /// any error from [`Self::assemble_symmetric_kernel`].
    pub fn from_dense(
        mat: MatrixView<'_, T>,
        tree: ClusterTree,
        opts: HMatrixOptions,
    ) -> Result<Self, SolveError> {
        let n = tree.len();

        if mat.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: mat.shape(),
            });
        }

        check_matrix_finite(mat)?;

        Self::assemble_symmetric_kernel(tree, |i, j| mat[(i, j)], opts)
    }

    /// Number of rows `m`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.row_tree.len()
    }

    /// Number of columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.col_tree.len()
    }

    /// Matrix dimensions `(nrows, ncols)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Borrow the row cluster tree.
    #[inline]
    pub fn row_tree(&self) -> &ClusterTree {
        &self.row_tree
    }

    /// Borrow the column cluster tree.
    #[inline]
    pub fn col_tree(&self) -> &ClusterTree {
        &self.col_tree
    }

    /// Total scalar entries stored in dense leaf blocks.
    pub fn dense_entries(&self) -> usize {
        self.root.as_ref().map_or(0, HBlock::dense_entries)
    }

    /// Total scalar entries stored in low-rank factors `(m + n) * r`.
    pub fn low_rank_entries(&self) -> usize {
        self.root.as_ref().map_or(0, HBlock::low_rank_entries)
    }

    /// Total scalar entries stored across all dense and low-rank blocks.
    pub fn storage_entries(&self) -> usize {
        self.dense_entries().saturating_add(self.low_rank_entries())
    }

    /// Ratio `storage_entries() / (nrows * ncols)` (`0.0` for empty matrices).
    pub fn compression_ratio(&self) -> f64 {
        let dense_total = self.nrows().saturating_mul(self.ncols());

        if dense_total == 0 {
            return 0.0;
        }

        (self.storage_entries() as f64) / (dense_total as f64)
    }

    /// Maximum numerical rank among all stored low-rank blocks.
    #[inline]
    pub fn max_block_rank(&self) -> usize {
        self.max_block_rank
    }

    /// Unpack this hierarchical matrix into a dense `nrows × ncols` matrix in original index order.
    pub fn to_dense(&self) -> Mat<T> {
        let m = self.nrows();
        let n = self.ncols();

        let Some(root) = &self.root else {
            return Mat::zeros(m, n);
        };

        let perm_mat = root.to_dense();
        let r_perm = self.row_tree.perm();
        let c_perm = self.col_tree.perm();
        let mut out = Mat::zeros(m, n);

        for c in 0..n {
            let orig_c = c_perm[c];

            for r in 0..m {
                out[(r_perm[r], orig_c)] = perm_mat[(r, c)];
            }
        }

        out
    }

    /// Return a scaled copy `alpha * self`.
    pub fn scale(&self, alpha: T) -> Self {
        let root = self.root.as_ref().map(|b| b.scale(alpha));
        let max_block_rank = root.as_ref().map_or(0, HBlock::max_block_rank);

        Self {
            row_tree: self.row_tree.clone(),
            col_tree: self.col_tree.clone(),
            root,
            max_block_rank,
        }
    }

    /// Formatted hierarchical matrix addition `self + other` with low-rank recompression at
    /// tolerance `tol` and maximum rank `max_rank`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if shapes differ, [`SolveError::SymbolicMismatch`]
    /// if the cluster permutations differ, [`SolveError::InvalidOption`] if `tol` is invalid, or
    /// any allocation/recompression error.
    pub fn add_formatted(
        &self,
        other: &Self,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        if self.shape() != other.shape() {
            return Err(SolveError::DimensionMismatch {
                expected: self.shape(),
                actual: other.shape(),
            });
        }

        if self.row_tree.perm() != other.row_tree.perm()
            || self.col_tree.perm() != other.col_tree.perm()
        {
            return Err(SolveError::SymbolicMismatch);
        }

        let root = match (&self.root, &other.root) {
            (Some(a), Some(b)) => Some(a.add_formatted(b, tol, max_rank)?),
            (None, None) => None,
            _ => return Err(SolveError::SymbolicMismatch),
        };
        let max_block_rank = root.as_ref().map_or(0, HBlock::max_block_rank);

        Ok(Self {
            row_tree: self.row_tree.clone(),
            col_tree: self.col_tree.clone(),
            root,
            max_block_rank,
        })
    }
}

fn assemble_block<T: KernelScalar, F: FnMut(usize, usize) -> T>(
    row_tree: &ClusterTree,
    col_tree: &ClusterTree,
    row_idx: usize,
    col_idx: usize,
    kernel: &mut F,
    opts: HMatrixOptions,
) -> Result<HBlock<T>, SolveError> {
    let r_node = &row_tree.nodes()[row_idx];
    let c_node = &col_tree.nodes()[col_idx];
    let m = r_node.len();
    let n = c_node.len();

    if opts.admissibility.is_admissible(r_node, c_node) {
        let r_start = r_node.range.start;
        let c_start = c_node.range.start;
        let r_perm = row_tree.perm();
        let c_perm = col_tree.perm();

        let aca_opts = AcaOptions::new(opts.aca.tolerance, opts.aca.max_rank.min(opts.max_rank));
        let lr = aca_plus(
            m,
            n,
            |i, j| kernel(r_perm[r_start + i], c_perm[c_start + j]),
            aca_opts,
        )?;

        if lr.storage_entries() < m.saturating_mul(n) {
            return Ok(HBlock::LowRank(lr));
        }

        return Ok(HBlock::Dense(lr.to_dense()));
    }

    match ((r_node.left, r_node.right), (c_node.left, c_node.right)) {
        ((Some(rl), Some(rr)), (Some(cl), Some(cr))) => {
            let row_split = row_tree.nodes()[rl].len();
            let col_split = col_tree.nodes()[cl].len();

            let b00 = assemble_block(row_tree, col_tree, rl, cl, kernel, opts)?;
            let b01 = assemble_block(row_tree, col_tree, rl, cr, kernel, opts)?;
            let b10 = assemble_block(row_tree, col_tree, rr, cl, kernel, opts)?;
            let b11 = assemble_block(row_tree, col_tree, rr, cr, kernel, opts)?;

            Ok(HBlock::Block2x2 {
                nrows: m,
                ncols: n,
                row_split,
                col_split,
                children: Box::new([[b00, b01], [b10, b11]]),
            })
        }
        ((Some(rl), Some(rr)), (None, None)) => {
            let row_split = row_tree.nodes()[rl].len();
            let b0 = assemble_block(row_tree, col_tree, rl, col_idx, kernel, opts)?;
            let b1 = assemble_block(row_tree, col_tree, rr, col_idx, kernel, opts)?;

            Ok(HBlock::Block2x1 {
                nrows: m,
                ncols: n,
                row_split,
                children: Box::new([b0, b1]),
            })
        }
        ((None, None), (Some(cl), Some(cr))) => {
            let col_split = col_tree.nodes()[cl].len();
            let b0 = assemble_block(row_tree, col_tree, row_idx, cl, kernel, opts)?;
            let b1 = assemble_block(row_tree, col_tree, row_idx, cr, kernel, opts)?;

            Ok(HBlock::Block1x2 {
                nrows: m,
                ncols: n,
                col_split,
                children: Box::new([b0, b1]),
            })
        }
        _ => {
            let r_start = r_node.range.start;
            let c_start = c_node.range.start;
            let r_perm = row_tree.perm();
            let c_perm = col_tree.perm();
            let mut dense = Mat::try_zeros(m, n)?;

            for j in 0..n {
                let orig_j = c_perm[c_start + j];

                for i in 0..m {
                    let val = kernel(r_perm[r_start + i], orig_j);

                    if !val.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    dense[(i, j)] = val;
                }
            }

            Ok(HBlock::Dense(dense))
        }
    }
}

impl<T: KernelScalar> LinOp<T> for HMatrix<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.row_tree.len()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.col_tree.len()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        let max_dim = self.nrows().max(self.ncols());

        if max_dim == 0 {
            return StackReq::EMPTY;
        }

        let x_req = StackReq::new_aligned::<T>(max_dim, LANE_ALIGN);
        let y_req = StackReq::new_aligned::<T>(max_dim, LANE_ALIGN);
        let lr_req = StackReq::new_aligned::<T>(self.max_block_rank, LANE_ALIGN);

        x_req.and(y_req).and(lr_req)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let (out_rows, in_cols) = self.shape_for(trans);

        if x.len() != in_cols {
            return Err(SolveError::DimensionMismatch {
                expected: (in_cols, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != out_rows {
            return Err(SolveError::DimensionMismatch {
                expected: (out_rows, 1),
                actual: (y.len(), 1),
            });
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        let Some(root) = &self.root else {
            return Ok(());
        };

        if out_rows == 0 || in_cols == 0 || alpha == T::ZERO {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut x_perm, stack) = stack.make_aligned_with::<T>(in_cols, LANE_ALIGN, |_| T::ZERO);
        let (mut y_perm, stack) = stack.make_aligned_with::<T>(out_rows, LANE_ALIGN, |_| T::ZERO);
        let (mut lr_buf, _) =
            stack.make_aligned_with::<T>(self.max_block_rank, LANE_ALIGN, |_| T::ZERO);

        let (in_perm, out_perm) = match trans {
            ConjTrans::NoTrans => (self.col_tree.perm(), self.row_tree.perm()),
            ConjTrans::Trans | ConjTrans::ConjTrans => (self.row_tree.perm(), self.col_tree.perm()),
        };

        for (i, &orig) in in_perm.iter().enumerate() {
            x_perm[i] = x[orig];
        }

        root.matvec_add(
            trans,
            alpha,
            VectorView::from_slice(&x_perm),
            VectorViewMut::from_slice(&mut y_perm),
            &mut lr_buf,
        )?;

        for (i, &orig) in out_perm.iter().enumerate() {
            y[orig] += y_perm[i];
        }

        Ok(())
    }
}

// ============================================================================
// Approximate Recursive Block H-LU Factorization & Preconditioner
// ============================================================================

#[derive(Clone, Debug)]
enum HBlockLu<T: KernelScalar> {
    Dense(Lu<T>),
    Block2x2 {
        split: usize,
        lu11: Box<HBlockLu<T>>,
        u12: Box<HBlock<T>>,
        l21: Box<HBlock<T>>,
        lu22: Box<HBlockLu<T>>,
    },
}

impl<T: KernelScalar> HBlockLu<T> {
    fn nrows(&self) -> usize {
        match self {
            Self::Dense(lu) => lu.nrows(),
            Self::Block2x2 { lu11, lu22, .. } => lu11.nrows() + lu22.nrows(),
        }
    }

    fn max_leaf_dim(&self) -> usize {
        match self {
            Self::Dense(lu) => lu.nrows(),
            Self::Block2x2 { lu11, lu22, .. } => lu11.max_leaf_dim().max(lu22.max_leaf_dim()),
        }
    }

    fn max_offdiag_rank(&self) -> usize {
        match self {
            Self::Dense(_) => 0,
            Self::Block2x2 {
                lu11,
                u12,
                l21,
                lu22,
                ..
            } => lu11
                .max_offdiag_rank()
                .max(lu22.max_offdiag_rank())
                .max(u12.max_block_rank())
                .max(l21.max_block_rank()),
        }
    }

    fn factor(block: &HBlock<T>, tol: f64, max_rank: usize) -> Result<Self, SolveError> {
        match block {
            HBlock::Dense(d) => Ok(Self::Dense(Lu::new(d.view())?)),
            HBlock::LowRank(lr) => Ok(Self::Dense(Lu::new(lr.to_dense().view())?)),
            HBlock::Block2x2 {
                row_split,
                col_split,
                children,
                ..
            } if row_split == col_split => {
                let lu11 = Self::factor(&children[0][0], tol, max_rank)?;
                let u12 = solve_lower_left(&lu11, &children[0][1], tol, max_rank)?;
                let l21 = solve_upper_right(&lu11, &children[1][0], tol, max_rank)?;

                let mut schur = children[1][1].clone();
                formatted_mul_sub(&mut schur, &l21, &u12, tol, max_rank)?;

                let lu22 = Self::factor(&schur, tol, max_rank)?;

                Ok(Self::Block2x2 {
                    split: *row_split,
                    lu11: Box::new(lu11),
                    u12: Box::new(u12),
                    l21: Box::new(l21),
                    lu22: Box::new(lu22),
                })
            }
            other => Ok(Self::Dense(Lu::new(other.to_dense().view())?)),
        }
    }

    /// Solve `op(L) * X = B` in place for multi-RHS dense `rhs`.
    fn solve_l_mat_in_place(
        &self,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let nrhs = rhs.ncols();

        if nrhs == 0 || self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_l_mat(lu, rhs, trans),
            Self::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu11.solve_l_mat_in_place(top.reborrow(), ConjTrans::NoTrans)?;
                    l21.apply_mat_add(ConjTrans::NoTrans, -T::ONE, top.as_view(), bot.reborrow())?;
                    lu22.solve_l_mat_in_place(bot, ConjTrans::NoTrans)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu22.solve_l_mat_in_place(bot.reborrow(), trans)?;
                    l21.apply_mat_add(trans, -T::ONE, bot.as_view(), top.reborrow())?;
                    lu11.solve_l_mat_in_place(top, trans)
                }
            },
        }
    }

    /// Solve `op(U) * X = B` in place for multi-RHS dense `rhs`.
    fn solve_u_mat_in_place(
        &self,
        rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let nrhs = rhs.ncols();

        if nrhs == 0 || self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_u_mat(lu, rhs, trans),
            Self::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu22.solve_u_mat_in_place(bot.reborrow(), ConjTrans::NoTrans)?;
                    u12.apply_mat_add(ConjTrans::NoTrans, -T::ONE, bot.as_view(), top.reborrow())?;
                    lu11.solve_u_mat_in_place(top, ConjTrans::NoTrans)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at_rows(*split)?;
                    lu11.solve_u_mat_in_place(top.reborrow(), trans)?;
                    u12.apply_mat_add(trans, -T::ONE, top.as_view(), bot.reborrow())?;
                    lu22.solve_u_mat_in_place(bot, trans)
                }
            },
        }
    }

    /// Allocation-free single-vector solve `op(L) * x = b` in place using caller scratch.
    fn solve_l_vec_in_place(
        &self,
        rhs: VectorViewMut<'_, T>,
        trans: ConjTrans,
        leaf_buf: &mut [T],
        lr_buf: &mut [T],
        trsm_stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_l_vec(lu, rhs, trans, leaf_buf, trsm_stack),
            Self::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu11.solve_l_vec_in_place(
                        top.reborrow(),
                        ConjTrans::NoTrans,
                        leaf_buf,
                        lr_buf,
                        trsm_stack,
                    )?;
                    l21.matvec_add(
                        ConjTrans::NoTrans,
                        -T::ONE,
                        top.as_view(),
                        bot.reborrow(),
                        lr_buf,
                    )?;
                    lu22.solve_l_vec_in_place(bot, ConjTrans::NoTrans, leaf_buf, lr_buf, trsm_stack)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu22.solve_l_vec_in_place(bot.reborrow(), trans, leaf_buf, lr_buf, trsm_stack)?;
                    l21.matvec_add(trans, -T::ONE, bot.as_view(), top.reborrow(), lr_buf)?;
                    lu11.solve_l_vec_in_place(top, trans, leaf_buf, lr_buf, trsm_stack)
                }
            },
        }
    }

    /// Allocation-free single-vector solve `op(U) * x = b` in place using caller scratch.
    fn solve_u_vec_in_place(
        &self,
        rhs: VectorViewMut<'_, T>,
        trans: ConjTrans,
        lr_buf: &mut [T],
        trsm_stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if self.nrows() == 0 {
            return Ok(());
        }

        match self {
            Self::Dense(lu) => solve_dense_lu_u_vec(lu, rhs, trans, trsm_stack),
            Self::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } => match trans {
                ConjTrans::NoTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu22.solve_u_vec_in_place(
                        bot.reborrow(),
                        ConjTrans::NoTrans,
                        lr_buf,
                        trsm_stack,
                    )?;
                    u12.matvec_add(
                        ConjTrans::NoTrans,
                        -T::ONE,
                        bot.as_view(),
                        top.reborrow(),
                        lr_buf,
                    )?;
                    lu11.solve_u_vec_in_place(top, ConjTrans::NoTrans, lr_buf, trsm_stack)
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    let (mut top, mut bot) = rhs.split_at(*split)?;
                    lu11.solve_u_vec_in_place(top.reborrow(), trans, lr_buf, trsm_stack)?;
                    u12.matvec_add(trans, -T::ONE, top.as_view(), bot.reborrow(), lr_buf)?;
                    lu22.solve_u_vec_in_place(bot, trans, lr_buf, trsm_stack)
                }
            },
        }
    }
}

fn solve_dense_lu_l_mat<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let nrhs = rhs.ncols();
    let row_perm = lu.row_perm();
    let eq = lu.equilibration();

    let trsm_req = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, Executor::Seq);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    match trans {
        ConjTrans::NoTrans => {
            let mut work = Mat::try_zeros(n, nrhs)?;

            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let s = scales.row_scales[orig_row];

                    for j in 0..nrhs {
                        work[(i, j)] = checked_div_scale(rhs[(orig_row, j)], s)?;
                    }
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        work[(i, j)] = rhs[(orig_row, j)];
                    }
                }
            }

            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                lu.factors(),
                work.view_mut(),
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;
            rhs.copy_from(work.view())?;
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                trans,
                lu.factors(),
                rhs.reborrow(),
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;

            let mut out = Mat::try_zeros(n, nrhs)?;

            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    let s = scales.row_scales[orig_row];

                    for j in 0..nrhs {
                        out[(orig_row, j)] = checked_div_scale(rhs[(i, j)], s)?;
                    }
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    for j in 0..nrhs {
                        out[(orig_row, j)] = rhs[(i, j)];
                    }
                }
            }

            rhs.copy_from(out.view())?;
        }
    }

    Ok(())
}

fn solve_dense_lu_u_mat<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: MatrixViewMut<'_, T>,
    trans: ConjTrans,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let nrhs = rhs.ncols();
    let eq = lu.equilibration();

    let trsm_req = trsm_scratch_req::<T>(OpSide::Left, n, nrhs, Executor::Seq);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    match trans {
        ConjTrans::NoTrans => {
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                lu.factors(),
                rhs.reborrow(),
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;

            if let Some(scales) = eq {
                for i in 0..n {
                    let s = scales.col_scales[i];

                    for j in 0..nrhs {
                        rhs[(i, j)] = checked_div_scale(rhs[(i, j)], s)?;
                    }
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if let Some(scales) = eq {
                for i in 0..n {
                    let s = scales.col_scales[i];

                    for j in 0..nrhs {
                        rhs[(i, j)] = checked_div_scale(rhs[(i, j)], s)?;
                    }
                }
            }

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                trans,
                lu.factors(),
                rhs,
                Executor::Seq,
                MemStack::new(&mut trsm_buf),
            )?;
        }
    }

    Ok(())
}

fn solve_dense_lu_l_vec<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: VectorViewMut<'_, T>,
    trans: ConjTrans,
    leaf_buf: &mut [T],
    trsm_stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let row_perm = lu.row_perm();
    let eq = lu.equilibration();
    let work = &mut leaf_buf[..n];

    match trans {
        ConjTrans::NoTrans => {
            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[i] = checked_div_scale(rhs[orig_row], scales.row_scales[orig_row])?;
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[i] = rhs[orig_row];
                }
            }

            let mat_view = VectorViewMut::from_slice(work).into_matrix();
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                ConjTrans::NoTrans,
                lu.factors(),
                mat_view,
                Executor::Seq,
                trsm_stack,
            )?;

            for (i, &val) in work.iter().enumerate() {
                rhs[i] = val;
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            trsm(
                OpSide::Left,
                Side::Lower,
                Diag::Unit,
                trans,
                lu.factors(),
                rhs.reborrow().into_matrix(),
                Executor::Seq,
                trsm_stack,
            )?;

            if let Some(scales) = eq {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[orig_row] = checked_div_scale(rhs[i], scales.row_scales[orig_row])?;
                }
            } else {
                for (i, &orig_row) in row_perm.iter().enumerate() {
                    work[orig_row] = rhs[i];
                }
            }

            for (i, &val) in work.iter().enumerate() {
                rhs[i] = val;
            }
        }
    }

    Ok(())
}

fn solve_dense_lu_u_vec<T: KernelScalar>(
    lu: &Lu<T>,
    mut rhs: VectorViewMut<'_, T>,
    trans: ConjTrans,
    trsm_stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = lu.nrows();
    let eq = lu.equilibration();

    match trans {
        ConjTrans::NoTrans => {
            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                ConjTrans::NoTrans,
                lu.factors(),
                rhs.reborrow().into_matrix(),
                Executor::Seq,
                trsm_stack,
            )?;

            if let Some(scales) = eq {
                for i in 0..n {
                    rhs[i] = checked_div_scale(rhs[i], scales.col_scales[i])?;
                }
            }
        }
        ConjTrans::Trans | ConjTrans::ConjTrans => {
            if let Some(scales) = eq {
                for i in 0..n {
                    rhs[i] = checked_div_scale(rhs[i], scales.col_scales[i])?;
                }
            }

            trsm(
                OpSide::Left,
                Side::Upper,
                Diag::NonUnit,
                trans,
                lu.factors(),
                rhs.into_matrix(),
                Executor::Seq,
                trsm_stack,
            )?;
        }
    }

    Ok(())
}

/// Solve `L * X = B` preserving low-rank blocks on admissible regions.
fn solve_lower_left<T: KernelScalar>(
    lu: &HBlockLu<T>,
    rhs: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<HBlock<T>, SolveError> {
    match rhs {
        HBlock::LowRank(lr) => {
            if lr.rank() == 0 {
                return Ok(HBlock::LowRank(lr.clone()));
            }

            let mut u = Mat::try_from_view(lr.u())?;
            lu.solve_l_mat_in_place(u.view_mut(), ConjTrans::NoTrans)?;

            Ok(HBlock::LowRank(LowRankBlock::from_factors(
                u,
                Mat::try_from_view(lr.v())?,
            )?))
        }
        HBlock::Dense(d) => {
            let mut out = d.clone();
            lu.solve_l_mat_in_place(out.view_mut(), ConjTrans::NoTrans)?;

            Ok(HBlock::Dense(out))
        }
        HBlock::Block1x2 {
            nrows,
            ncols,
            col_split,
            children,
        } => {
            let left = solve_lower_left(lu, &children[0], tol, max_rank)?;
            let right = solve_lower_left(lu, &children[1], tol, max_rank)?;

            Ok(HBlock::Block1x2 {
                nrows: *nrows,
                ncols: *ncols,
                col_split: *col_split,
                children: Box::new([left, right]),
            })
        }
        HBlock::Block2x2 {
            nrows,
            ncols,
            row_split,
            col_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } if split == row_split => {
                let x00 = solve_lower_left(lu11, &children[0][0], tol, max_rank)?;
                let x01 = solve_lower_left(lu11, &children[0][1], tol, max_rank)?;

                let mut rhs10 = children[1][0].clone();
                formatted_mul_sub(&mut rhs10, l21, &x00, tol, max_rank)?;
                let x10 = solve_lower_left(lu22, &rhs10, tol, max_rank)?;

                let mut rhs11 = children[1][1].clone();
                formatted_mul_sub(&mut rhs11, l21, &x01, tol, max_rank)?;
                let x11 = solve_lower_left(lu22, &rhs11, tol, max_rank)?;

                Ok(HBlock::Block2x2 {
                    nrows: *nrows,
                    ncols: *ncols,
                    row_split: *row_split,
                    col_split: *col_split,
                    children: Box::new([[x00, x01], [x10, x11]]),
                })
            }
            _ => {
                let mut out = rhs.to_dense();
                lu.solve_l_mat_in_place(out.view_mut(), ConjTrans::NoTrans)?;
                Ok(HBlock::Dense(out))
            }
        },
        HBlock::Block2x1 {
            nrows,
            ncols,
            row_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                l21,
                lu22,
                ..
            } if split == row_split => {
                let x0 = solve_lower_left(lu11, &children[0], tol, max_rank)?;
                let mut rhs1 = children[1].clone();
                formatted_mul_sub(&mut rhs1, l21, &x0, tol, max_rank)?;
                let x1 = solve_lower_left(lu22, &rhs1, tol, max_rank)?;

                Ok(HBlock::Block2x1 {
                    nrows: *nrows,
                    ncols: *ncols,
                    row_split: *row_split,
                    children: Box::new([x0, x1]),
                })
            }
            _ => {
                let mut out = rhs.to_dense();
                lu.solve_l_mat_in_place(out.view_mut(), ConjTrans::NoTrans)?;
                Ok(HBlock::Dense(out))
            }
        },
    }
}

/// Solve `X * U = B` (equivalently `Uᴴ * Xᴴ = Bᴴ`) preserving low-rank blocks.
fn solve_upper_right<T: KernelScalar>(
    lu: &HBlockLu<T>,
    rhs: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<HBlock<T>, SolveError> {
    match rhs {
        HBlock::LowRank(lr) => {
            if lr.rank() == 0 {
                return Ok(HBlock::LowRank(lr.clone()));
            }

            let mut v = Mat::try_from_view(lr.v())?;
            lu.solve_u_mat_in_place(v.view_mut(), ConjTrans::ConjTrans)?;

            Ok(HBlock::LowRank(LowRankBlock::from_factors(
                Mat::try_from_view(lr.u())?,
                v,
            )?))
        }
        HBlock::Dense(d) => {
            let mut bh = adjoint_mat(d.view())?;
            lu.solve_u_mat_in_place(bh.view_mut(), ConjTrans::ConjTrans)?;

            Ok(HBlock::Dense(adjoint_mat(bh.view())?))
        }
        HBlock::Block2x1 {
            nrows,
            ncols,
            row_split,
            children,
        } => {
            let top = solve_upper_right(lu, &children[0], tol, max_rank)?;
            let bot = solve_upper_right(lu, &children[1], tol, max_rank)?;

            Ok(HBlock::Block2x1 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                children: Box::new([top, bot]),
            })
        }
        HBlock::Block2x2 {
            nrows,
            ncols,
            row_split,
            col_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } if split == col_split => {
                let x00 = solve_upper_right(lu11, &children[0][0], tol, max_rank)?;
                let x10 = solve_upper_right(lu11, &children[1][0], tol, max_rank)?;

                let mut rhs01 = children[0][1].clone();
                formatted_mul_sub(&mut rhs01, &x00, u12, tol, max_rank)?;
                let x01 = solve_upper_right(lu22, &rhs01, tol, max_rank)?;

                let mut rhs11 = children[1][1].clone();
                formatted_mul_sub(&mut rhs11, &x10, u12, tol, max_rank)?;
                let x11 = solve_upper_right(lu22, &rhs11, tol, max_rank)?;

                Ok(HBlock::Block2x2 {
                    nrows: *nrows,
                    ncols: *ncols,
                    row_split: *row_split,
                    col_split: *col_split,
                    children: Box::new([[x00, x01], [x10, x11]]),
                })
            }
            _ => {
                let mut bh = adjoint_mat(rhs.to_dense().view())?;
                lu.solve_u_mat_in_place(bh.view_mut(), ConjTrans::ConjTrans)?;
                Ok(HBlock::Dense(adjoint_mat(bh.view())?))
            }
        },
        HBlock::Block1x2 {
            nrows,
            ncols,
            col_split,
            children,
        } => match lu {
            HBlockLu::Block2x2 {
                split,
                lu11,
                u12,
                lu22,
                ..
            } if split == col_split => {
                let x0 = solve_upper_right(lu11, &children[0], tol, max_rank)?;
                let mut rhs1 = children[1].clone();
                formatted_mul_sub(&mut rhs1, &x0, u12, tol, max_rank)?;
                let x1 = solve_upper_right(lu22, &rhs1, tol, max_rank)?;

                Ok(HBlock::Block1x2 {
                    nrows: *nrows,
                    ncols: *ncols,
                    col_split: *col_split,
                    children: Box::new([x0, x1]),
                })
            }
            _ => {
                let mut bh = adjoint_mat(rhs.to_dense().view())?;
                lu.solve_u_mat_in_place(bh.view_mut(), ConjTrans::ConjTrans)?;
                Ok(HBlock::Dense(adjoint_mat(bh.view())?))
            }
        },
    }
}

/// Compute `A * B` directly into a compressed [`LowRankBlock`].
fn formatted_mul_to_low_rank<T: KernelScalar>(
    a: &HBlock<T>,
    b: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<LowRankBlock<T>, SolveError> {
    if let HBlock::LowRank(lr_a) = a {
        if lr_a.rank() == 0 {
            return Ok(LowRankBlock::zeros(a.nrows(), b.ncols()));
        }

        let w = b.apply_mat(ConjTrans::ConjTrans, lr_a.v())?;

        return LowRankBlock::from_factors(Mat::try_from_view(lr_a.u())?, w)?
            .recompress(tol, max_rank);
    }

    if let HBlock::LowRank(lr_b) = b {
        if lr_b.rank() == 0 {
            return Ok(LowRankBlock::zeros(a.nrows(), b.ncols()));
        }

        let w = a.apply_mat(ConjTrans::NoTrans, lr_b.u())?;

        return LowRankBlock::from_factors(w, Mat::try_from_view(lr_b.v())?)?
            .recompress(tol, max_rank);
    }

    match (a, b) {
        (HBlock::Dense(da), HBlock::Dense(db)) => {
            let prod = gemm_alloc(
                da.view(),
                ConjTrans::NoTrans,
                db.view(),
                ConjTrans::NoTrans,
                T::ONE,
            )?;
            LowRankBlock::from_dense_truncated(prod.view(), tol, max_rank)
        }
        (
            HBlock::Block2x2 {
                nrows,
                row_split,
                col_split: a_cs,
                children: ch_a,
                ..
            },
            HBlock::Block2x2 {
                ncols,
                row_split: b_rs,
                col_split,
                children: ch_b,
                ..
            },
        ) if a_cs == b_rs => {
            let p00 = formatted_mul_to_low_rank(&ch_a[0][0], &ch_b[0][0], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[0][1], &ch_b[1][0], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;
            let p01 = formatted_mul_to_low_rank(&ch_a[0][0], &ch_b[0][1], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[0][1], &ch_b[1][1], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;
            let p10 = formatted_mul_to_low_rank(&ch_a[1][0], &ch_b[0][0], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[1][1], &ch_b[1][0], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;
            let p11 = formatted_mul_to_low_rank(&ch_a[1][0], &ch_b[0][1], tol, max_rank)?
                .add_formatted(
                    &formatted_mul_to_low_rank(&ch_a[1][1], &ch_b[1][1], tol, max_rank)?,
                    tol,
                    max_rank,
                )?;

            let tmp_block = HBlock::Block2x2 {
                nrows: *nrows,
                ncols: *ncols,
                row_split: *row_split,
                col_split: *col_split,
                children: Box::new([
                    [HBlock::LowRank(p00), HBlock::LowRank(p01)],
                    [HBlock::LowRank(p10), HBlock::LowRank(p11)],
                ]),
            };

            tmp_block.to_low_rank(tol, max_rank)
        }
        _ => {
            let b_dense = b.to_dense();
            let prod = a.apply_mat(ConjTrans::NoTrans, b_dense.view())?;
            LowRankBlock::from_dense_truncated(prod.view(), tol, max_rank)
        }
    }
}

/// Formatted hierarchical multiply-subtract: `c <- c - a * b` with low-rank truncation at
/// `(tol, max_rank)`.
fn formatted_mul_sub<T: KernelScalar>(
    c: &mut HBlock<T>,
    a: &HBlock<T>,
    b: &HBlock<T>,
    tol: f64,
    max_rank: usize,
) -> Result<(), SolveError> {
    if let HBlock::LowRank(lr_a) = a {
        if lr_a.rank() == 0 {
            return Ok(());
        }

        let w = b.apply_mat(ConjTrans::ConjTrans, lr_a.v())?;
        let neg_u = Mat::try_from_fn(lr_a.nrows(), lr_a.rank(), |i, j| -lr_a.u()[(i, j)])?;
        let neg_lr = LowRankBlock::from_factors(neg_u, w)?;

        return c.add_low_rank_in_place(&neg_lr, tol, max_rank);
    }

    if let HBlock::LowRank(lr_b) = b {
        if lr_b.rank() == 0 {
            return Ok(());
        }

        let mut w = a.apply_mat(ConjTrans::NoTrans, lr_b.u())?;

        for col in 0..w.ncols() {
            for row in 0..w.nrows() {
                w[(row, col)] = -w[(row, col)];
            }
        }

        let neg_lr = LowRankBlock::from_factors(w, Mat::try_from_view(lr_b.v())?)?;

        return c.add_low_rank_in_place(&neg_lr, tol, max_rank);
    }

    if let (HBlock::Dense(da), HBlock::Dense(db)) = (a, b) {
        if let HBlock::Dense(dc) = c {
            return gemm_into(
                da.view(),
                ConjTrans::NoTrans,
                db.view(),
                ConjTrans::NoTrans,
                dc.view_mut(),
                Accum::Add,
                -T::ONE,
            );
        }

        let neg_prod = gemm_alloc(
            da.view(),
            ConjTrans::NoTrans,
            db.view(),
            ConjTrans::NoTrans,
            -T::ONE,
        )?;

        return c.add_dense_in_place(neg_prod.view(), tol, max_rank);
    }

    if let HBlock::LowRank(lr_c) = c {
        let prod_lr = formatted_mul_to_low_rank(a, b, tol, max_rank)?;
        let neg_prod = prod_lr.scale(-T::ONE);
        *lr_c = lr_c.add_formatted(&neg_prod, tol, max_rank)?;

        return Ok(());
    }

    if let (
        HBlock::Block2x2 {
            row_split: c_rs,
            col_split: c_cs,
            children: ch_c,
            ..
        },
        HBlock::Block2x2 {
            row_split: a_rs,
            col_split: a_cs,
            children: ch_a,
            ..
        },
        HBlock::Block2x2 {
            row_split: b_rs,
            col_split: b_cs,
            children: ch_b,
            ..
        },
    ) = (&mut *c, a, b)
        && c_rs == a_rs
        && c_cs == b_cs
        && a_cs == b_rs
    {
        formatted_mul_sub(&mut ch_c[0][0], &ch_a[0][0], &ch_b[0][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[0][0], &ch_a[0][1], &ch_b[1][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[0][1], &ch_a[0][0], &ch_b[0][1], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[0][1], &ch_a[0][1], &ch_b[1][1], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][0], &ch_a[1][0], &ch_b[0][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][0], &ch_a[1][1], &ch_b[1][0], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][1], &ch_a[1][0], &ch_b[0][1], tol, max_rank)?;
        formatted_mul_sub(&mut ch_c[1][1], &ch_a[1][1], &ch_b[1][1], tol, max_rank)?;

        return Ok(());
    }

    let b_dense = b.to_dense();
    let mut ab = a.apply_mat(ConjTrans::NoTrans, b_dense.view())?;

    for col in 0..ab.ncols() {
        for row in 0..ab.nrows() {
            ab[(row, col)] = -ab[(row, col)];
        }
    }

    c.add_dense_in_place(ab.view(), tol, max_rank)
}

/// Approximate recursive block $\mathcal{H}$-LU factorization of a square [`HMatrix<T>`],
/// usable both as a fast approximate direct solver and as a [`Preconditioner<T>`] for Krylov
/// methods (`GMRES`, `BiCGSTAB`, etc.).
#[derive(Clone, Debug)]
pub struct HMatrixLu<T: KernelScalar> {
    tree: ClusterTree,
    root: Option<HBlockLu<T>>,
    max_leaf_dim: usize,
    max_offdiag_rank: usize,
}

impl<T: KernelScalar> HMatrixLu<T> {
    /// Compute the approximate recursive block $\mathcal{H}$-LU factorization of a square
    /// [`HMatrix`] using low-rank truncation tolerance `tol` and maximum rank `max_rank`.
    ///
    /// # Errors
    /// Returns [`SolveError::NonSquare`] if `hmat` is not square, [`SolveError::SymbolicMismatch`]
    /// if row and column cluster permutations disagree, [`SolveError::InvalidOption`] if `tol` is
    /// negative or non-finite, or a numeric/allocation error if a diagonal block is singular.
    pub fn factor(hmat: &HMatrix<T>, tol: f64, max_rank: usize) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        if hmat.nrows() != hmat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if hmat.row_tree.perm() != hmat.col_tree.perm() {
            return Err(SolveError::SymbolicMismatch);
        }

        let Some(root_block) = &hmat.root else {
            return Ok(Self {
                tree: hmat.row_tree.clone(),
                root: None,
                max_leaf_dim: 0,
                max_offdiag_rank: 0,
            });
        };

        let root_lu = HBlockLu::factor(root_block, tol, max_rank)?;
        let max_leaf_dim = root_lu.max_leaf_dim();
        let max_offdiag_rank = root_lu.max_offdiag_rank();

        Ok(Self {
            tree: hmat.row_tree.clone(),
            root: Some(root_lu),
            max_leaf_dim,
            max_offdiag_rank,
        })
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.tree.len()
    }

    /// Number of rows `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.tree.len()
    }

    /// Number of columns `n`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.tree.len()
    }

    /// Solve `A * X ≈ rhs` and return the owned `n × nrhs` solution matrix in original index order.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`, or any numeric or
    /// allocation error encountered during triangular solves.
    pub fn solve(&self, rhs: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
        self.solve_trans(ConjTrans::NoTrans, rhs)
    }

    /// Solve `op(A) * X ≈ rhs` (`NoTrans`, `Trans`, or `ConjTrans`) and return the owned solution.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve`].
    pub fn solve_trans(
        &self,
        trans: ConjTrans,
        rhs: MatrixView<'_, T>,
    ) -> Result<Mat<T>, SolveError> {
        let mut out = Mat::try_from_view(rhs)?;
        self.solve_in_place(out.view_mut(), trans)?;

        Ok(out)
    }

    /// Solve `op(A) * X ≈ rhs` in place inside `rhs` (in original index order).
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows() != self.dim()`,
    /// [`SolveError::NonFinite`] if `rhs` contains non-finite values, or any triangular solve
    /// error.
    pub fn solve_in_place(
        &self,
        mut rhs: MatrixViewMut<'_, T>,
        trans: ConjTrans,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        let nrhs = rhs.ncols();

        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, nrhs),
                actual: rhs.shape(),
            });
        }

        let Some(root) = &self.root else {
            return Ok(());
        };

        if n == 0 || nrhs == 0 {
            return Ok(());
        }

        check_matrix_finite(rhs.as_view())?;

        let perm = self.tree.perm();
        let mut work = Mat::try_zeros(n, nrhs)?;

        for col in 0..nrhs {
            for (i, &orig) in perm.iter().enumerate() {
                work[(i, col)] = rhs[(orig, col)];
            }
        }

        match trans {
            ConjTrans::NoTrans => {
                root.solve_l_mat_in_place(work.view_mut(), ConjTrans::NoTrans)?;
                root.solve_u_mat_in_place(work.view_mut(), ConjTrans::NoTrans)?;
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                root.solve_u_mat_in_place(work.view_mut(), trans)?;
                root.solve_l_mat_in_place(work.view_mut(), trans)?;
            }
        }

        for col in 0..nrhs {
            for (i, &orig) in perm.iter().enumerate() {
                rhs[(orig, col)] = work[(i, col)];
            }
        }

        Ok(())
    }
}

impl<T: KernelScalar> Preconditioner<T> for HMatrixLu<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.tree.len()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let work_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let leaf_req = StackReq::new_aligned::<T>(self.max_leaf_dim, LANE_ALIGN);
        let lr_req = StackReq::new_aligned::<T>(self.max_offdiag_rank, LANE_ALIGN);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, self.max_leaf_dim, 1, exec);

        work_req.and(leaf_req).and(lr_req).and(trsm_req)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.dim();

        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }

        let Some(root) = &self.root else {
            return Ok(());
        };

        if n == 0 {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut leaf_buf, stack) =
            stack.make_aligned_with::<T>(self.max_leaf_dim, LANE_ALIGN, |_| T::ZERO);
        let (mut lr_buf, trsm_stack) =
            stack.make_aligned_with::<T>(self.max_offdiag_rank, LANE_ALIGN, |_| T::ZERO);

        let perm = self.tree.perm();

        for (i, &orig) in perm.iter().enumerate() {
            let v = r[orig];

            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }

            work[i] = v;
        }

        let mut work_view = VectorViewMut::from_slice(&mut work);

        match trans {
            ConjTrans::NoTrans => {
                root.solve_l_vec_in_place(
                    work_view.reborrow(),
                    ConjTrans::NoTrans,
                    &mut leaf_buf,
                    &mut lr_buf,
                    trsm_stack,
                )?;
                root.solve_u_vec_in_place(work_view, ConjTrans::NoTrans, &mut lr_buf, trsm_stack)?;
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                root.solve_u_vec_in_place(work_view.reborrow(), trans, &mut lr_buf, trsm_stack)?;
                root.solve_l_vec_in_place(
                    work_view,
                    trans,
                    &mut leaf_buf,
                    &mut lr_buf,
                    trsm_stack,
                )?;
            }
        }

        for (i, &orig) in perm.iter().enumerate() {
            z[orig] = work[i];
        }

        Ok(())
    }
}
