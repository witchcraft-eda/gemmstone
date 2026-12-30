//! Strong-admissibility $O(N)$ $\mathcal{H}^2$-matrix (`H2Matrix`), reusable zero-allocation
//! workspace (`H2MatvecWorkspace`), and parallel `LinOp<T>` implementation.
#![forbid(unsafe_code)]

use super::basis::{NestedBasisNode, ProxyIdParams, build_nested_basis_tree};
use super::cluster::{H2ClusterTree, StrongBlockPartition};
use crate::util::validate_tol;
use alloc::{vec, vec::Vec};
use core::ops::Range;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, KernelScalar, LANE_ALIGN, LinOp, MemStack, Scratch,
    ShapeError, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_matrix::Mat;

/// Configuration options for building an [`H2Matrix`] via proxy-surface Interpolative
/// Decomposition ([`H2Matrix::from_kernel_proxy`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H2Options {
    /// Maximum number of points per leaf cluster (default `32`).
    pub leaf_size: usize,
    /// Strong admissibility parameter `eta > 0` in
    /// `min(diam(tau), diam(sigma)) <= eta * dist(tau, sigma)` (default `0.85`).
    pub eta: f64,
    /// Target relative approximation tolerance `tol` (default `1e-9`).
    pub tol: f64,
    /// Upper cap on the skeleton rank `k_tau` at any cluster node (default `64`).
    pub max_rank: usize,
    /// Optional explicit number of proxy-surface points per cluster (`None` selects an optimal
    /// dimension-aware count: 40 in 1D, 64 in 2D, 144 in 3D, 160 in 4D+).
    pub proxy_points: Option<usize>,
    /// Whether the kernel is Hermitian symmetric (`K(x, y) == conj(K(y, x))`, default `true`),
    /// sharing a single nested cluster basis tree for rows and columns to halve build time and RAM.
    pub symmetric: bool,
}

impl Default for H2Options {
    fn default() -> Self {
        Self {
            leaf_size: 32,
            eta: 1.0,
            tol: 1e-9,
            max_rank: 64,
            proxy_points: None,
            symmetric: true,
        }
    }
}

impl H2Options {
    /// Return a copy with `leaf_size` updated.
    #[inline]
    pub const fn with_leaf_size(mut self, leaf_size: usize) -> Self {
        self.leaf_size = leaf_size;
        self
    }

    /// Return a copy with strong-admissibility parameter `eta` updated.
    #[inline]
    pub const fn with_eta(mut self, eta: f64) -> Self {
        self.eta = eta;
        self
    }

    /// Return a copy with approximation tolerance `tol` updated.
    #[inline]
    pub const fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Return a copy with maximum cluster skeleton rank `max_rank` updated.
    #[inline]
    pub const fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank;
        self
    }

    /// Return a copy with explicit `proxy_points` per cluster.
    #[inline]
    pub const fn with_proxy_points(mut self, proxy_points: usize) -> Self {
        self.proxy_points = Some(proxy_points);
        self
    }

    /// Return a copy with `symmetric` flag updated.
    #[inline]
    pub const fn with_symmetric(mut self, symmetric: bool) -> Self {
        self.symmetric = symmetric;
        self
    }

    fn validate(self) -> Result<(), SolveError> {
        if self.leaf_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "leaf_size",
                requirement: "at least 1",
            });
        }

        if !self.eta.is_finite() || self.eta <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "eta",
                requirement: "finite and strictly positive",
            });
        }

        validate_tol("tol", self.tol)?;

        if self.max_rank == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_rank",
                requirement: "at least 1",
            });
        }

        if let Some(p) = self.proxy_points
            && p == 0
        {
            return Err(SolveError::InvalidOption {
                name: "proxy_points",
                requirement: "at least 1",
            });
        }

        Ok(())
    }

    fn resolved_proxy_points(self, dim: usize) -> usize {
        if let Some(p) = self.proxy_points {
            return p;
        }

        let base = match dim {
            0 | 1 => 40,
            2 => 64,
            3 => 144,
            _ => 160,
        };

        base.max(self.max_rank.saturating_mul(2))
    }
}

/// Summary memory and rank statistics for an assembled [`H2Matrix`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H2Stats {
    /// Matrix row dimension `N`.
    pub nrows: usize,
    /// Matrix column dimension `N`.
    pub ncols: usize,
    /// Total cluster tree nodes.
    pub num_nodes: usize,
    /// Total leaf clusters.
    pub num_leaves: usize,
    /// Tree depth (number of levels).
    pub num_levels: usize,
    /// Number of admissible far-field coupling blocks `S_{tau, sigma}`.
    pub num_far_blocks: usize,
    /// Number of inadmissible near-field dense blocks `D_{tau, sigma}`.
    pub num_near_blocks: usize,
    /// Maximum skeleton rank across all cluster nodes.
    pub max_rank: usize,
    /// Average skeleton rank across all nodes with nonzero basis.
    pub avg_rank: f64,
    /// Scalar entries stored in leaf bases `U_tau` (and `V_tau` when unsymmetric).
    pub basis_entries: usize,
    /// Scalar entries stored in internal transfer matrices `E_tau`.
    pub transfer_entries: usize,
    /// Scalar entries stored in far-field coupling matrices `S_{tau, sigma}`.
    pub coupling_entries: usize,
    /// Scalar entries stored in near-field dense leaf blocks `D_{tau, sigma}`.
    pub near_entries: usize,
    /// Total scalar entries across all stored $\mathcal{H}^2$ blocks.
    pub total_entries: usize,
    /// Approximate memory footprint in bytes of all stored scalar matrices.
    pub estimated_bytes: usize,
}

#[derive(Clone, Debug)]
struct FarBlock<T: KernelScalar> {
    row_node: usize,
    col_node: usize,
    s: Mat<T>,
}

#[derive(Clone, Debug)]
pub(crate) struct NearBlock<T: KernelScalar> {
    pub(crate) row_leaf: usize,
    pub(crate) col_leaf: usize,
    pub(crate) row_node: usize,
    pub(crate) col_node: usize,
    pub(crate) d: Mat<T>,
}

/// Reusable pre-allocated workspace for [`H2Matrix::apply_into`] guaranteeing **zero warm-loop
/// heap allocations (`alloc_count == 0`)**.
#[derive(Clone, Debug)]
pub struct H2MatvecWorkspace<T: KernelScalar> {
    x_perm: Vec<T>,
    y_perm: Vec<T>,
    hat_x: Vec<T>,
    hat_y: Vec<T>,
}

impl<T: KernelScalar> H2MatvecWorkspace<T> {
    /// Allocate a workspace sized for `h2`, returning an error on OOM.
    ///
    /// # Errors
    /// Returns [`SolveError::Shape`] if memory allocation fails.
    pub fn try_for_matrix(h2: &H2Matrix<T>) -> Result<Self, SolveError> {
        let n = h2.nrows();
        let hat_cap = h2.total_row_hat.max(h2.total_col_hat);

        Ok(Self {
            x_perm: alloc_zero_vec(n)?,
            y_perm: alloc_zero_vec(n)?,
            hat_x: alloc_zero_vec(hat_cap)?,
            hat_y: alloc_zero_vec(hat_cap)?,
        })
    }

    /// Allocate a workspace sized for `h2`.
    #[inline]
    pub fn for_matrix(h2: &H2Matrix<T>) -> Self {
        let n = h2.nrows();
        let hat_cap = h2.total_row_hat.max(h2.total_col_hat);

        Self {
            x_perm: vec![T::ZERO; n],
            y_perm: vec![T::ZERO; n],
            hat_x: vec![T::ZERO; hat_cap],
            hat_y: vec![T::ZERO; hat_cap],
        }
    }

    /// Ensure the workspace buffers are at least large enough for `h2` (no-op when already sized).
    pub fn ensure_capacity(&mut self, h2: &H2Matrix<T>) {
        let n = h2.nrows();
        let hat_cap = h2.total_row_hat.max(h2.total_col_hat);

        if self.x_perm.len() < n {
            self.x_perm.resize(n, T::ZERO);
        }

        if self.y_perm.len() < n {
            self.y_perm.resize(n, T::ZERO);
        }

        if self.hat_x.len() < hat_cap {
            self.hat_x.resize(hat_cap, T::ZERO);
        }

        if self.hat_y.len() < hat_cap {
            self.hat_y.resize(hat_cap, T::ZERO);
        }
    }
}

/// Strong-admissibility $O(N)$ $\mathcal{H}^2$-matrix with nested cluster bases
/// ($U_\tau = \operatorname{diag}(U_{\tau_1}, U_{\tau_2}) E_\tau$), far-field skeleton coupling
/// blocks $S_{\tau\sigma}$, and near-field dense leaf blocks $D_{\tau\sigma}$.
///
/// Built matrix-free in $O(N)$ time and $O(N)$ memory via proxy-surface Interpolative
/// Decomposition ([`Self::from_kernel_proxy`]) and applied in parallel via [`Executor`] with
/// zero warm-loop heap allocations ([`Self::apply_into`] and [`LinOp<T>`]).
#[derive(Clone, Debug)]
pub struct H2Matrix<T: KernelScalar> {
    pub(crate) tree: H2ClusterTree,
    pub(crate) row_bases: Vec<NestedBasisNode<T>>,
    pub(crate) col_bases: Option<Vec<NestedBasisNode<T>>>,
    pub(crate) row_level_ranges: Vec<Range<usize>>,
    pub(crate) row_node_ranges: Vec<Range<usize>>,
    pub(crate) col_level_ranges: Vec<Range<usize>>,
    pub(crate) col_node_ranges: Vec<Range<usize>>,
    pub(crate) total_row_hat: usize,
    pub(crate) total_col_hat: usize,
    far_blocks: Vec<FarBlock<T>>,
    far_by_row_ptrs: Vec<usize>,
    far_by_row_idx: Vec<usize>,
    far_by_col_ptrs: Vec<usize>,
    far_by_col_idx: Vec<usize>,
    pub(crate) near_blocks: Vec<NearBlock<T>>,
    pub(crate) near_by_row_ptrs: Vec<usize>,
    pub(crate) near_by_row_idx: Vec<usize>,
    near_by_col_ptrs: Vec<usize>,
    near_by_col_idx: Vec<usize>,
    options: H2Options,
}

impl<T: KernelScalar> H2Matrix<T> {
    /// Construct an $O(N)$ strong-admissibility [`H2Matrix`] matrix-free from point coordinates
    /// and a kernel function `kernel(x, y) -> T` using proxy-surface Interpolative Decomposition.
    ///
    /// Never materializes the dense `N × N` matrix: both construction time and memory scale
    /// linearly as `O(N)` with constant rank per level. Parallelized across tree levels, far-field
    /// coupling blocks, and near-field blocks via `exec`.
    ///
    /// # Errors
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if `options`
    /// are invalid, [`SolveError::DimensionMismatch`] if point dimensions disagree,
    /// [`SolveError::NonFinite`] if any coordinate or kernel value is non-finite, or any
    /// allocation error.
    pub fn from_kernel_proxy<F>(
        points: &[&[f64]],
        kernel: F,
        options: H2Options,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError>
    where
        F: Fn(&[f64], &[f64]) -> T + Sync,
    {
        exec.check_cancelled()?;
        options.validate()?;

        let tree = H2ClusterTree::from_points(points, options.leaf_size)?;
        let n = tree.len();

        if n == 0 {
            return Ok(Self {
                tree,
                row_bases: Vec::new(),
                col_bases: None,
                row_level_ranges: Vec::new(),
                row_node_ranges: Vec::new(),
                col_level_ranges: Vec::new(),
                col_node_ranges: Vec::new(),
                total_row_hat: 0,
                total_col_hat: 0,
                far_blocks: Vec::new(),
                far_by_row_ptrs: Vec::new(),
                far_by_row_idx: Vec::new(),
                far_by_col_ptrs: Vec::new(),
                far_by_col_idx: Vec::new(),
                near_blocks: Vec::new(),
                near_by_row_ptrs: Vec::new(),
                near_by_row_idx: Vec::new(),
                near_by_col_ptrs: Vec::new(),
                near_by_col_idx: Vec::new(),
                options,
            });
        }

        // 1. Build strong-admissibility block cluster partition in O(N) time.
        let partition: StrongBlockPartition = tree.build_strong_block_partition(options.eta);
        let proxy_points = options.resolved_proxy_points(tree.dim());

        // 2. Build nested row basis tree bottom-up in parallel via proxy-surface ID.
        let row_params = ProxyIdParams {
            eta: options.eta,
            tol: options.tol,
            max_rank: options.max_rank,
            proxy_points,
            transpose_kernel: false,
        };
        let row_bases =
            build_nested_basis_tree(&tree, points, &partition, &kernel, row_params, exec)?;

        // Share basis tree when Hermitian symmetric; otherwise build separate column basis tree.
        let col_bases = if options.symmetric {
            None
        } else {
            let col_params = ProxyIdParams {
                transpose_kernel: true,
                ..row_params
            };
            Some(build_nested_basis_tree(
                &tree, points, &partition, &kernel, col_params, exec,
            )?)
        };

        let col_bases_ref = col_bases.as_deref().unwrap_or(&row_bases);

        // 3. Assign level-contiguous offset tables for zero-alloc lock-free parallel sweeps.
        let (row_level_ranges, row_node_ranges, total_row_hat) =
            compute_level_hat_layout(&tree, &row_bases);
        let (col_level_ranges, col_node_ranges, total_col_hat) = if col_bases.is_some() {
            compute_level_hat_layout(&tree, col_bases_ref)
        } else {
            (
                row_level_ranges.clone(),
                row_node_ranges.clone(),
                total_row_hat,
            )
        };

        // 4. Evaluate far-field skeleton coupling blocks `S_{tau, sigma} = K(sk_tau, sk_sigma)`
        //    in parallel via Executor (`O(k^2)` per block -> `O(N)` total!).
        let far_blocks = build_far_blocks_rec(
            &partition.far_pairs,
            points,
            &row_bases,
            col_bases_ref,
            &kernel,
            exec,
        )?;

        // 5. Evaluate near-field dense leaf blocks `D_{tau, sigma}` in parallel via Executor.
        let near_blocks =
            build_near_blocks_rec(&partition.near_pairs, &tree, points, &kernel, exec)?;

        // 6. Build row/col CSR adjacency lists over far and near blocks for lock-free matvecs.
        let num_nodes = tree.nodes().len();
        let num_leaves = tree.leaves().len();

        let (far_by_row_ptrs, far_by_row_idx) = build_group_csr(
            num_nodes,
            far_blocks.iter().enumerate().map(|(i, b)| (b.row_node, i)),
        );
        let (far_by_col_ptrs, far_by_col_idx) = build_group_csr(
            num_nodes,
            far_blocks.iter().enumerate().map(|(i, b)| (b.col_node, i)),
        );
        let (near_by_row_ptrs, near_by_row_idx) = build_group_csr(
            num_leaves,
            near_blocks.iter().enumerate().map(|(i, b)| (b.row_leaf, i)),
        );
        let (near_by_col_ptrs, near_by_col_idx) = build_group_csr(
            num_leaves,
            near_blocks.iter().enumerate().map(|(i, b)| (b.col_leaf, i)),
        );

        Ok(Self {
            tree,
            row_bases,
            col_bases,
            row_level_ranges,
            row_node_ranges,
            col_level_ranges,
            col_node_ranges,
            total_row_hat,
            total_col_hat,
            far_blocks,
            far_by_row_ptrs,
            far_by_row_idx,
            far_by_col_ptrs,
            far_by_col_idx,
            near_blocks,
            near_by_row_ptrs,
            near_by_row_idx,
            near_by_col_ptrs,
            near_by_col_idx,
            options,
        })
    }

    /// Convenience wrapper for 3D point clouds `&[[f64; 3]]`.
    ///
    /// # Errors
    /// Propagates [`SolveError`] from [`Self::from_kernel_proxy`].
    pub fn from_kernel_proxy_3d<F>(
        points: &[[f64; 3]],
        kernel: F,
        options: H2Options,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError>
    where
        F: Fn(&[f64; 3], &[f64; 3]) -> T + Sync,
    {
        let refs: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();

        Self::from_kernel_proxy(
            &refs,
            |a, b| kernel(&[a[0], a[1], a[2]], &[b[0], b[1], b[2]]),
            options,
            exec,
        )
    }

    /// Convenience wrapper for 2D point clouds `&[[f64; 2]]`.
    ///
    /// # Errors
    /// Propagates [`SolveError`] from [`Self::from_kernel_proxy`].
    pub fn from_kernel_proxy_2d<F>(
        points: &[[f64; 2]],
        kernel: F,
        options: H2Options,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError>
    where
        F: Fn(&[f64; 2], &[f64; 2]) -> T + Sync,
    {
        let refs: Vec<&[f64]> = points.iter().map(|p| p.as_slice()).collect();

        Self::from_kernel_proxy(
            &refs,
            |a, b| kernel(&[a[0], a[1]], &[b[0], b[1]]),
            options,
            exec,
        )
    }

    /// Convenience wrapper for 1D coordinates `&[f64]`.
    ///
    /// # Errors
    /// Propagates [`SolveError`] from [`Self::from_kernel_proxy`].
    pub fn from_kernel_proxy_1d<F>(
        points: &[f64],
        kernel: F,
        options: H2Options,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError>
    where
        F: Fn(f64, f64) -> T + Sync,
    {
        let refs: Vec<&[f64]> = points.iter().map(core::slice::from_ref).collect();

        Self::from_kernel_proxy(&refs, |a, b| kernel(a[0], b[0]), options, exec)
    }

    /// Matrix row dimension `N`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.tree.len()
    }

    /// Matrix column dimension `N`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.tree.len()
    }

    /// Underlying geometric cluster tree.
    #[inline]
    pub fn tree(&self) -> &H2ClusterTree {
        &self.tree
    }

    /// Construction options used to build this matrix.
    #[inline]
    pub fn options(&self) -> H2Options {
        self.options
    }

    /// Allocate a reusable [`H2MatvecWorkspace`] sized for zero-allocation [`Self::apply_into`]
    /// calls.
    #[inline]
    pub fn create_workspace(&self) -> H2MatvecWorkspace<T> {
        H2MatvecWorkspace::for_matrix(self)
    }

    /// Collect detailed rank, block-count, and memory-footprint statistics.
    pub fn stats(&self) -> H2Stats {
        let mut max_rank = 0usize;
        let mut rank_sum = 0usize;
        let mut active_nodes = 0usize;
        let mut basis_entries = 0usize;
        let mut transfer_entries = 0usize;

        for node in &self.row_bases {
            match node {
                NestedBasisNode::Empty => {}
                NestedBasisNode::Leaf { u, skeletons } => {
                    let k = skeletons.len();
                    max_rank = max_rank.max(k);
                    rank_sum += k;
                    active_nodes += 1;
                    basis_entries += u.len();
                }
                NestedBasisNode::Internal {
                    e_left,
                    e_right,
                    skeletons,
                } => {
                    let k = skeletons.len();
                    max_rank = max_rank.max(k);
                    rank_sum += k;
                    active_nodes += 1;
                    transfer_entries += e_left.len() + e_right.len();
                }
            }
        }

        if let Some(ref col_bases) = self.col_bases {
            for node in col_bases {
                match node {
                    NestedBasisNode::Empty => {}
                    NestedBasisNode::Leaf { u, skeletons } => {
                        max_rank = max_rank.max(skeletons.len());
                        basis_entries += u.len();
                    }
                    NestedBasisNode::Internal {
                        e_left,
                        e_right,
                        skeletons,
                    } => {
                        max_rank = max_rank.max(skeletons.len());
                        transfer_entries += e_left.len() + e_right.len();
                    }
                }
            }
        }

        let coupling_entries: usize = self.far_blocks.iter().map(|b| b.s.len()).sum();
        let near_entries: usize = self.near_blocks.iter().map(|b| b.d.len()).sum();
        let total_entries = basis_entries + transfer_entries + coupling_entries + near_entries;
        let avg_rank = if active_nodes > 0 {
            (rank_sum as f64) / (active_nodes as f64)
        } else {
            0.0
        };

        H2Stats {
            nrows: self.nrows(),
            ncols: self.ncols(),
            num_nodes: self.tree.nodes().len(),
            num_leaves: self.tree.leaves().len(),
            num_levels: self.tree.num_levels(),
            num_far_blocks: self.far_blocks.len(),
            num_near_blocks: self.near_blocks.len(),
            max_rank,
            avg_rank,
            basis_entries,
            transfer_entries,
            coupling_entries,
            near_entries,
            total_entries,
            estimated_bytes: total_entries.saturating_mul(core::mem::size_of::<T>()),
        }
    }

    /// Parallel $O(N)$ $\mathcal{H}^2$ matrix-vector product `y <- beta * y + alpha * op(H) * x`
    /// using reusable `workspace` with **zero heap allocations (`alloc_count == 0`)** once
    /// `workspace` has been sized via [`Self::create_workspace`] or
    /// [`H2MatvecWorkspace::ensure_capacity`].
    ///
    /// Executes four lock-free parallel phases over `exec`:
    /// 1. Upward pass (leaf basis projection + bottom-up transfer accumulation)
    /// 2. Far-field skeleton interaction (`S_{tau, sigma}`)
    /// 3. Downward pass (top-down transfer propagation + leaf basis reconstruction)
    /// 4. Near-field dense leaf block accumulation (`D_{tau, sigma}`)
    ///
    /// # Errors
    /// Returns [`SolveError::Cancelled`] if cancelled or [`SolveError::DimensionMismatch`] if
    /// `x.len() != self.ncols()` or `y.len() != self.nrows()`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_into(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        workspace: &mut H2MatvecWorkspace<T>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if n == 0 {
            return Ok(());
        }

        workspace.ensure_capacity(self);

        let hat_cap = self.total_row_hat.max(self.total_col_hat);

        self.apply_with_slices(
            trans,
            x,
            y,
            accum,
            alpha,
            &mut workspace.x_perm[..n],
            &mut workspace.y_perm[..n],
            &mut workspace.hat_x[..hat_cap],
            &mut workspace.hat_y[..hat_cap],
            exec,
        )
    }

    /// Convenience allocating matrix-vector product returning `H * x`.
    ///
    /// # Errors
    /// Propagates [`SolveError`] from [`Self::apply_into`] or allocation failure.
    pub fn apply_alloc(&self, x: &[T], exec: Executor<'_>) -> Result<Vec<T>, SolveError> {
        let mut ws = H2MatvecWorkspace::try_for_matrix(self)?;
        let mut y = alloc_zero_vec(self.nrows())?;

        self.apply_into(
            ConjTrans::NoTrans,
            VectorView::from_slice(x),
            VectorViewMut::from_slice(&mut y),
            Accum::Replace,
            T::ONE,
            &mut ws,
            exec,
        )?;

        Ok(y)
    }

    #[inline]
    pub(crate) fn col_bases_ref(&self) -> &[NestedBasisNode<T>] {
        self.col_bases.as_deref().unwrap_or(&self.row_bases)
    }

    /// Core zero-allocation parallel 4-phase $\mathcal{H}^2$ matvec shared by [`Self::apply_into`]
    /// and [`LinOp<T>`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_with_slices(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        x_perm: &mut [T],
        y_perm: &mut [T],
        hat_x: &mut [T],
        hat_y: &mut [T],
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.nrows();

        if alpha == T::ZERO {
            if accum == Accum::Replace {
                for i in 0..n {
                    y[i] = T::ZERO;
                }
            }

            return Ok(());
        }

        // Permute input x into cluster ordering.
        let perm = self.tree.perm();

        for (i, &orig) in perm.iter().enumerate() {
            x_perm[i] = x[orig];
        }

        let (
            up_bases,
            up_lvl_ranges,
            up_node_ranges,
            down_bases,
            down_lvl_ranges,
            down_node_ranges,
            up_trans,
            far_trans,
            down_conj,
            use_row_groups,
        ) = match trans {
            ConjTrans::NoTrans => (
                self.col_bases_ref(),
                &self.col_level_ranges,
                &self.col_node_ranges,
                self.row_bases.as_slice(),
                &self.row_level_ranges,
                &self.row_node_ranges,
                ConjTrans::ConjTrans,
                ConjTrans::NoTrans,
                false,
                true,
            ),
            ConjTrans::ConjTrans => (
                self.row_bases.as_slice(),
                &self.row_level_ranges,
                &self.row_node_ranges,
                self.col_bases_ref(),
                &self.col_level_ranges,
                &self.col_node_ranges,
                ConjTrans::ConjTrans,
                ConjTrans::ConjTrans,
                false,
                false,
            ),
            ConjTrans::Trans => (
                self.row_bases.as_slice(),
                &self.row_level_ranges,
                &self.row_node_ranges,
                self.col_bases_ref(),
                &self.col_level_ranges,
                &self.col_node_ranges,
                ConjTrans::Trans,
                ConjTrans::Trans,
                true,
                false,
            ),
        };

        let num_levels = self.tree.num_levels();

        // Phase 1: Upward pass (bottom-up across levels, lock-free parallel per level).
        for lvl in (0..num_levels).rev() {
            exec.check_cancelled()?;
            let lvl_range = up_lvl_ranges[lvl].clone();

            if lvl_range.is_empty() {
                continue;
            }

            let level_nodes = &self.tree.levels()[lvl];

            if lvl + 1 < num_levels {
                let (before_and_cur, child_tail) = hat_x.split_at_mut(lvl_range.end);
                let cur_slice = &mut before_and_cur[lvl_range.start..lvl_range.end];
                let child_base_off = lvl_range.end;

                upward_level_rec(
                    level_nodes,
                    &self.tree,
                    up_bases,
                    up_node_ranges,
                    lvl_range.start,
                    child_base_off,
                    x_perm,
                    child_tail,
                    cur_slice,
                    up_trans,
                    exec,
                );
            } else {
                let cur_slice = &mut hat_x[lvl_range.clone()];

                upward_level_rec(
                    level_nodes,
                    &self.tree,
                    up_bases,
                    up_node_ranges,
                    lvl_range.start,
                    lvl_range.end,
                    x_perm,
                    &[],
                    cur_slice,
                    up_trans,
                    exec,
                );
            }
        }

        // Phase 2: Far-field interaction `hat_y[tau] = sum_sigma op(S_{tau, sigma}) * hat_x[sigma]`
        //          (lock-free parallel across every level).
        let (far_ptrs, far_idx) = if use_row_groups {
            (&self.far_by_row_ptrs, &self.far_by_row_idx)
        } else {
            (&self.far_by_col_ptrs, &self.far_by_col_idx)
        };

        for (lvl, lvl_range_ref) in down_lvl_ranges.iter().enumerate().take(num_levels) {
            exec.check_cancelled()?;
            let lvl_range = lvl_range_ref.clone();

            if lvl_range.is_empty() {
                continue;
            }

            let level_nodes = &self.tree.levels()[lvl];
            let y_lvl_slice = &mut hat_y[lvl_range.clone()];
            y_lvl_slice.fill(T::ZERO);

            far_level_rec(
                level_nodes,
                down_node_ranges,
                up_node_ranges,
                lvl_range.start,
                &self.far_blocks,
                far_ptrs,
                far_idx,
                hat_x,
                y_lvl_slice,
                far_trans,
                use_row_groups,
                exec,
            );
        }

        // Phase 3: Downward pass (top-down across levels, lock-free parallel per child level).
        for lvl in 0..num_levels.saturating_sub(1) {
            exec.check_cancelled()?;
            let parent_range = down_lvl_ranges[lvl].clone();
            let child_range = down_lvl_ranges[lvl + 1].clone();

            if parent_range.is_empty() || child_range.is_empty() {
                continue;
            }

            let (parent_prefix, child_suffix) = hat_y.split_at_mut(child_range.start);
            let child_slice = &mut child_suffix[..child_range.len()];
            let child_nodes = &self.tree.levels()[lvl + 1];

            downward_level_rec(
                child_nodes,
                &self.tree,
                down_bases,
                down_node_ranges,
                child_range.start,
                parent_prefix,
                child_slice,
                down_conj,
                exec,
            );
        }

        // Phase 4: Leaf far-field expansion `U_tau * hat_y[tau]` + near-field dense blocks
        //          `sum_sigma op(D_{tau, sigma}) * x_perm[sigma]` (lock-free parallel over leaves).
        let (near_ptrs, near_idx) = if use_row_groups {
            (&self.near_by_row_ptrs, &self.near_by_row_idx)
        } else {
            (&self.near_by_col_ptrs, &self.near_by_col_idx)
        };

        leaves_finalize_rec(
            self.tree.leaves(),
            0,
            &self.tree,
            down_bases,
            down_node_ranges,
            &self.near_blocks,
            near_ptrs,
            near_idx,
            x_perm,
            hat_y,
            y_perm,
            down_conj,
            far_trans,
            use_row_groups,
            exec,
        );

        // Unpermute `y_perm` into caller's output vector `y`.
        match accum {
            Accum::Replace => {
                if alpha == T::ONE {
                    for (i, &orig) in perm.iter().enumerate() {
                        y[orig] = y_perm[i];
                    }
                } else {
                    for (i, &orig) in perm.iter().enumerate() {
                        y[orig] = alpha * y_perm[i];
                    }
                }
            }
            Accum::Add => {
                if alpha == T::ONE {
                    for (i, &orig) in perm.iter().enumerate() {
                        y[orig] += y_perm[i];
                    }
                } else {
                    for (i, &orig) in perm.iter().enumerate() {
                        y[orig] = Arithmetic::mul_add(alpha, y_perm[i], y[orig]);
                    }
                }
            }
        }

        Ok(())
    }

    /// Run ONLY the upward pass from cluster-ordered `r_perm` up to `target_level`, storing
    /// cluster weights into `hat_buf` (`row_bases`, `ConjTrans`, zero-alloc). Used by
    /// [`super::H2Preconditioner`] for matrix-free coarse restriction `Z^H r`.
    pub(crate) fn upward_to_level_into(
        &self,
        r_perm: &[T],
        target_level: usize,
        hat_buf: &mut [T],
        exec: Executor<'_>,
    ) {
        let num_levels = self.tree.num_levels();

        for lvl in (target_level..num_levels).rev() {
            let lvl_range = self.row_level_ranges[lvl].clone();

            if lvl_range.is_empty() {
                continue;
            }

            let level_nodes = &self.tree.levels()[lvl];

            if lvl + 1 < num_levels {
                let (before_and_cur, child_tail) = hat_buf.split_at_mut(lvl_range.end);
                let cur_slice = &mut before_and_cur[lvl_range.start..lvl_range.end];
                let child_base_off = lvl_range.end;

                upward_level_rec(
                    level_nodes,
                    &self.tree,
                    &self.row_bases,
                    &self.row_node_ranges,
                    lvl_range.start,
                    child_base_off,
                    r_perm,
                    child_tail,
                    cur_slice,
                    ConjTrans::ConjTrans,
                    exec,
                );
            } else {
                let cur_slice = &mut hat_buf[lvl_range.clone()];

                upward_level_rec(
                    level_nodes,
                    &self.tree,
                    &self.row_bases,
                    &self.row_node_ranges,
                    lvl_range.start,
                    lvl_range.end,
                    r_perm,
                    &[],
                    cur_slice,
                    ConjTrans::ConjTrans,
                    exec,
                );
            }
        }
    }

    /// Run ONLY the downward pass from `source_level` down to leaves, accumulating `Z u_c` into
    /// cluster-ordered `z_perm` (`row_bases`, zero-alloc). Used by [`super::H2Preconditioner`]
    /// for matrix-free coarse prolongation `z += Z u_c`.
    pub(crate) fn downward_from_level_add_into(
        &self,
        source_level: usize,
        hat_buf: &mut [T],
        z_perm: &mut [T],
        exec: Executor<'_>,
    ) {
        let num_levels = self.tree.num_levels();

        // Zero lower levels before propagating downward from `source_level`.
        for rng_ref in self
            .row_level_ranges
            .iter()
            .take(num_levels)
            .skip(source_level + 1)
        {
            if !rng_ref.is_empty() {
                hat_buf[rng_ref.clone()].fill(T::ZERO);
            }
        }

        for lvl in source_level..num_levels.saturating_sub(1) {
            let parent_range = self.row_level_ranges[lvl].clone();
            let child_range = self.row_level_ranges[lvl + 1].clone();

            if parent_range.is_empty() || child_range.is_empty() {
                continue;
            }

            let (parent_prefix, child_suffix) = hat_buf.split_at_mut(child_range.start);
            let child_slice = &mut child_suffix[..child_range.len()];
            let child_nodes = &self.tree.levels()[lvl + 1];

            downward_level_rec(
                child_nodes,
                &self.tree,
                &self.row_bases,
                &self.row_node_ranges,
                child_range.start,
                parent_prefix,
                child_slice,
                false,
                exec,
            );
        }

        // Accumulate leaf expansions `U_tau * hat_buf[tau]` into `z_perm`.
        leaves_expand_add_rec(
            self.tree.leaves(),
            0,
            &self.tree,
            &self.row_bases,
            &self.row_node_ranges,
            hat_buf,
            z_perm,
            exec,
        );
    }
}

impl<T: KernelScalar> LinOp<T> for H2Matrix<T> {
    #[inline]
    fn nrows(&self) -> usize {
        self.tree.len()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.tree.len()
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        let n = self.nrows();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let hat_cap = self.total_row_hat.max(self.total_col_hat);
        let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let h_req = StackReq::new_aligned::<T>(hat_cap, LANE_ALIGN);

        v_req.and(v_req).and(h_req).and(h_req)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.nrows();

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if y.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (y.len(), 1),
            });
        }

        if n == 0 {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let hat_cap = self.total_row_hat.max(self.total_col_hat);

        let (mut x_perm, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut y_perm, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut hat_x, stack) = stack.make_aligned_with::<T>(hat_cap, LANE_ALIGN, |_| T::ZERO);
        let (mut hat_y, _) = stack.make_aligned_with::<T>(hat_cap, LANE_ALIGN, |_| T::ZERO);

        self.apply_with_slices(
            trans,
            x,
            y,
            accum,
            alpha,
            &mut x_perm,
            &mut y_perm,
            &mut hat_x,
            &mut hat_y,
            exec,
        )
    }
}

fn alloc_zero_vec<T: KernelScalar>(len: usize) -> Result<Vec<T>, SolveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| ShapeError::AllocationFailed { elements: len })?;
    v.resize(len, T::ZERO);

    Ok(v)
}

fn compute_level_hat_layout<T: KernelScalar>(
    tree: &H2ClusterTree,
    bases: &[NestedBasisNode<T>],
) -> (Vec<Range<usize>>, Vec<Range<usize>>, usize) {
    let num_nodes = tree.nodes().len();
    let mut node_ranges = vec![0..0; num_nodes];
    let mut level_ranges = Vec::with_capacity(tree.num_levels());
    let mut cursor = 0usize;

    for level in tree.levels() {
        let lvl_start = cursor;

        for &node_idx in level {
            let k = bases[node_idx].rank();
            node_ranges[node_idx] = cursor..(cursor + k);
            cursor += k;
        }

        level_ranges.push(lvl_start..cursor);
    }

    (level_ranges, node_ranges, cursor)
}

fn build_group_csr(
    num_groups: usize,
    pairs: impl Iterator<Item = (usize, usize)>,
) -> (Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; num_groups];
    let mut raw = Vec::new();

    for (g, idx) in pairs {
        counts[g] += 1;
        raw.push((g, idx));
    }

    let mut ptrs = Vec::with_capacity(num_groups + 1);
    ptrs.push(0usize);

    for &c in &counts {
        ptrs.push(ptrs.last().copied().unwrap_or(0) + c);
    }

    let mut indices = vec![0usize; raw.len()];
    let mut cursor = ptrs[..num_groups].to_vec();

    for (g, idx) in raw {
        indices[cursor[g]] = idx;
        cursor[g] += 1;
    }

    (ptrs, indices)
}

fn build_far_blocks_rec<T, F>(
    pairs: &[(usize, usize)],
    points: &[&[f64]],
    row_bases: &[NestedBasisNode<T>],
    col_bases: &[NestedBasisNode<T>],
    kernel: &F,
    exec: Executor<'_>,
) -> Result<Vec<FarBlock<T>>, SolveError>
where
    T: KernelScalar,
    F: Fn(&[f64], &[f64]) -> T + Sync,
{
    let count = pairs.len();

    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count <= 32 {
        let mut out = Vec::with_capacity(count);

        for &(row_node, col_node) in pairs {
            exec.check_cancelled()?;
            let r_sk = row_bases[row_node].skeletons();
            let c_sk = col_bases[col_node].skeletons();
            let kr = r_sk.len();
            let kc = c_sk.len();
            let mut s = Mat::try_zeros(kr, kc)?;

            for (col, &orig_c) in c_sk.iter().enumerate() {
                let py = points[orig_c];

                for (row, &orig_r) in r_sk.iter().enumerate() {
                    let val = kernel(points[orig_r], py);

                    if !val.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    s[(row, col)] = val;
                }
            }

            out.push(FarBlock {
                row_node,
                col_node,
                s,
            });
        }

        return Ok(out);
    }

    let mid = count / 2;
    let (l_pairs, r_pairs) = pairs.split_at(mid);

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| build_far_blocks_rec(l_pairs, points, row_bases, col_bases, kernel, le),
        |re, _| build_far_blocks_rec(r_pairs, points, row_bases, col_bases, kernel, re),
    );

    let mut out = res_l?;
    out.extend(res_r?);

    Ok(out)
}

fn build_near_blocks_rec<T, F>(
    pairs: &[(usize, usize)],
    tree: &H2ClusterTree,
    points: &[&[f64]],
    kernel: &F,
    exec: Executor<'_>,
) -> Result<Vec<NearBlock<T>>, SolveError>
where
    T: KernelScalar,
    F: Fn(&[f64], &[f64]) -> T + Sync,
{
    let count = pairs.len();

    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count <= 16 {
        let perm = tree.perm();
        let nodes = tree.nodes();
        let mut out = Vec::with_capacity(count);

        for &(row_node, col_node) in pairs {
            exec.check_cancelled()?;
            let r_nd = &nodes[row_node];
            let c_nd = &nodes[col_node];
            let row_leaf = r_nd.leaf_id.unwrap_or(0);
            let col_leaf = c_nd.leaf_id.unwrap_or(0);
            let r_idx = &perm[r_nd.range.clone()];
            let c_idx = &perm[c_nd.range.clone()];

            let mut d = Mat::try_zeros(r_idx.len(), c_idx.len())?;

            for (col, &orig_c) in c_idx.iter().enumerate() {
                let py = points[orig_c];

                for (row, &orig_r) in r_idx.iter().enumerate() {
                    let val = kernel(points[orig_r], py);

                    if !val.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    d[(row, col)] = val;
                }
            }

            out.push(NearBlock {
                row_leaf,
                col_leaf,
                row_node,
                col_node,
                d,
            });
        }

        return Ok(out);
    }

    let mid = count / 2;
    let (l_pairs, r_pairs) = pairs.split_at(mid);

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| build_near_blocks_rec(l_pairs, tree, points, kernel, le),
        |re, _| build_near_blocks_rec(r_pairs, tree, points, kernel, re),
    );

    let mut out = res_l?;
    out.extend(res_r?);

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn upward_level_rec<T: KernelScalar>(
    level_nodes: &[usize],
    tree: &H2ClusterTree,
    bases: &[NestedBasisNode<T>],
    node_ranges: &[Range<usize>],
    slice_start: usize,
    child_base_off: usize,
    x_perm: &[T],
    child_hat: &[T],
    cur_hat: &mut [T],
    up_trans: ConjTrans,
    exec: Executor<'_>,
) {
    let count = level_nodes.len();

    if count == 0 {
        return;
    }

    if exec.lanes() <= 1 || count <= 8 {
        let nodes = tree.nodes();

        for &node_idx in level_nodes {
            let rng = &node_ranges[node_idx];

            if rng.is_empty() {
                continue;
            }

            let dst = &mut cur_hat[(rng.start - slice_start)..(rng.end - slice_start)];
            dst.fill(T::ZERO);

            match &bases[node_idx] {
                NestedBasisNode::Empty => {}
                NestedBasisNode::Leaf { u, .. } => {
                    let x_sub = &x_perm[nodes[node_idx].range.clone()];
                    mat_vec_mul_add(u, up_trans, x_sub, dst);
                }
                NestedBasisNode::Internal {
                    e_left, e_right, ..
                } => {
                    if let Some(l) = nodes[node_idx].left {
                        let lr = &node_ranges[l];

                        if !lr.is_empty() {
                            let xl =
                                &child_hat[(lr.start - child_base_off)..(lr.end - child_base_off)];
                            mat_vec_mul_add(e_left, up_trans, xl, dst);
                        }
                    }

                    if let Some(r) = nodes[node_idx].right {
                        let rr = &node_ranges[r];

                        if !rr.is_empty() {
                            let xr =
                                &child_hat[(rr.start - child_base_off)..(rr.end - child_base_off)];
                            mat_vec_mul_add(e_right, up_trans, xr, dst);
                        }
                    }
                }
            }
        }

        return;
    }

    let mid = count / 2;
    let (l_nodes, r_nodes) = level_nodes.split_at(mid);
    let split_off = node_ranges[r_nodes[0]].start - slice_start;
    let (l_hat, r_hat) = cur_hat.split_at_mut(split_off);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            upward_level_rec(
                l_nodes,
                tree,
                bases,
                node_ranges,
                slice_start,
                child_base_off,
                x_perm,
                child_hat,
                l_hat,
                up_trans,
                le,
            )
        },
        |re, _| {
            upward_level_rec(
                r_nodes,
                tree,
                bases,
                node_ranges,
                slice_start + split_off,
                child_base_off,
                x_perm,
                child_hat,
                r_hat,
                up_trans,
                re,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn far_level_rec<T: KernelScalar>(
    level_nodes: &[usize],
    out_node_ranges: &[Range<usize>],
    in_node_ranges: &[Range<usize>],
    slice_start: usize,
    far_blocks: &[FarBlock<T>],
    group_ptrs: &[usize],
    group_idx: &[usize],
    hat_x: &[T],
    hat_y_lvl: &mut [T],
    far_trans: ConjTrans,
    use_row_groups: bool,
    exec: Executor<'_>,
) {
    let count = level_nodes.len();

    if count == 0 {
        return;
    }

    if exec.lanes() <= 1 || count <= 8 {
        for &node_idx in level_nodes {
            let out_rng = &out_node_ranges[node_idx];

            if out_rng.is_empty() {
                continue;
            }

            let dst = &mut hat_y_lvl[(out_rng.start - slice_start)..(out_rng.end - slice_start)];

            for &b_id in &group_idx[group_ptrs[node_idx]..group_ptrs[node_idx + 1]] {
                let blk = &far_blocks[b_id];
                let src_node = if use_row_groups {
                    blk.col_node
                } else {
                    blk.row_node
                };
                let src_rng = &in_node_ranges[src_node];

                if src_rng.is_empty() {
                    continue;
                }

                mat_vec_mul_add(&blk.s, far_trans, &hat_x[src_rng.clone()], dst);
            }
        }

        return;
    }

    let mid = count / 2;
    let (l_nodes, r_nodes) = level_nodes.split_at(mid);
    let split_off = out_node_ranges[r_nodes[0]].start - slice_start;
    let (l_out, r_out) = hat_y_lvl.split_at_mut(split_off);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            far_level_rec(
                l_nodes,
                out_node_ranges,
                in_node_ranges,
                slice_start,
                far_blocks,
                group_ptrs,
                group_idx,
                hat_x,
                l_out,
                far_trans,
                use_row_groups,
                le,
            )
        },
        |re, _| {
            far_level_rec(
                r_nodes,
                out_node_ranges,
                in_node_ranges,
                slice_start + split_off,
                far_blocks,
                group_ptrs,
                group_idx,
                hat_x,
                r_out,
                far_trans,
                use_row_groups,
                re,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn downward_level_rec<T: KernelScalar>(
    child_nodes: &[usize],
    tree: &H2ClusterTree,
    bases: &[NestedBasisNode<T>],
    node_ranges: &[Range<usize>],
    child_slice_start: usize,
    parent_hat: &[T],
    child_hat: &mut [T],
    conj_notrans: bool,
    exec: Executor<'_>,
) {
    let count = child_nodes.len();

    if count == 0 {
        return;
    }

    if exec.lanes() <= 1 || count <= 8 {
        let nodes = tree.nodes();

        for &c_idx in child_nodes {
            let c_rng = &node_ranges[c_idx];

            if c_rng.is_empty() {
                continue;
            }

            let Some(p_idx) = nodes[c_idx].parent else {
                continue;
            };
            let p_rng = &node_ranges[p_idx];

            if p_rng.is_empty() {
                continue;
            }

            let p_src = &parent_hat[p_rng.clone()];
            let c_dst =
                &mut child_hat[(c_rng.start - child_slice_start)..(c_rng.end - child_slice_start)];

            if let NestedBasisNode::Internal {
                e_left, e_right, ..
            } = &bases[p_idx]
            {
                let e_mat = if nodes[p_idx].left == Some(c_idx) {
                    e_left
                } else {
                    e_right
                };

                if conj_notrans {
                    mat_conj_notrans_mul_add(e_mat, p_src, c_dst);
                } else {
                    mat_vec_mul_add(e_mat, ConjTrans::NoTrans, p_src, c_dst);
                }
            }
        }

        return;
    }

    let mid = count / 2;
    let (l_nodes, r_nodes) = child_nodes.split_at(mid);
    let split_off = node_ranges[r_nodes[0]].start - child_slice_start;
    let (l_child, r_child) = child_hat.split_at_mut(split_off);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            downward_level_rec(
                l_nodes,
                tree,
                bases,
                node_ranges,
                child_slice_start,
                parent_hat,
                l_child,
                conj_notrans,
                le,
            )
        },
        |re, _| {
            downward_level_rec(
                r_nodes,
                tree,
                bases,
                node_ranges,
                child_slice_start + split_off,
                parent_hat,
                r_child,
                conj_notrans,
                re,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn leaves_finalize_rec<T: KernelScalar>(
    leaf_nodes: &[usize],
    base_perm_off: usize,
    tree: &H2ClusterTree,
    down_bases: &[NestedBasisNode<T>],
    down_node_ranges: &[Range<usize>],
    near_blocks: &[NearBlock<T>],
    near_ptrs: &[usize],
    near_idx: &[usize],
    x_perm: &[T],
    hat_y: &[T],
    y_perm: &mut [T],
    down_conj: bool,
    near_trans: ConjTrans,
    use_row_groups: bool,
    exec: Executor<'_>,
) {
    let count = leaf_nodes.len();

    if count == 0 {
        return;
    }

    if exec.lanes() <= 1 || count <= 4 {
        let nodes = tree.nodes();

        for &leaf_node_idx in leaf_nodes {
            let nd = &nodes[leaf_node_idx];
            let dst = &mut y_perm[(nd.range.start - base_perm_off)..(nd.range.end - base_perm_off)];
            dst.fill(T::ZERO);

            // 1. Expand far-field leaf weights via leaf basis U_tau.
            let y_rng = &down_node_ranges[leaf_node_idx];

            if !y_rng.is_empty()
                && let NestedBasisNode::Leaf { u, .. } = &down_bases[leaf_node_idx]
            {
                if down_conj {
                    mat_conj_notrans_mul_add(u, &hat_y[y_rng.clone()], dst);
                } else {
                    mat_vec_mul_add(u, ConjTrans::NoTrans, &hat_y[y_rng.clone()], dst);
                }
            }

            // 2. Accumulate all near-field dense leaf blocks touching this leaf.
            let leaf_id = nd.leaf_id.unwrap_or(0);

            for &b_id in &near_idx[near_ptrs[leaf_id]..near_ptrs[leaf_id + 1]] {
                let blk = &near_blocks[b_id];
                let src_node = if use_row_groups {
                    blk.col_node
                } else {
                    blk.row_node
                };
                let x_sub = &x_perm[nodes[src_node].range.clone()];
                mat_vec_mul_add(&blk.d, near_trans, x_sub, dst);
            }
        }

        return;
    }

    let mid = count / 2;
    let (l_leaves, r_leaves) = leaf_nodes.split_at(mid);
    let split_off = tree.nodes()[r_leaves[0]].range.start - base_perm_off;
    let (l_y, r_y) = y_perm.split_at_mut(split_off);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            leaves_finalize_rec(
                l_leaves,
                base_perm_off,
                tree,
                down_bases,
                down_node_ranges,
                near_blocks,
                near_ptrs,
                near_idx,
                x_perm,
                hat_y,
                l_y,
                down_conj,
                near_trans,
                use_row_groups,
                le,
            )
        },
        |re, _| {
            leaves_finalize_rec(
                r_leaves,
                base_perm_off + split_off,
                tree,
                down_bases,
                down_node_ranges,
                near_blocks,
                near_ptrs,
                near_idx,
                x_perm,
                hat_y,
                r_y,
                down_conj,
                near_trans,
                use_row_groups,
                re,
            )
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn leaves_expand_add_rec<T: KernelScalar>(
    leaf_nodes: &[usize],
    base_perm_off: usize,
    tree: &H2ClusterTree,
    bases: &[NestedBasisNode<T>],
    node_ranges: &[Range<usize>],
    hat_y: &[T],
    z_perm: &mut [T],
    exec: Executor<'_>,
) {
    let count = leaf_nodes.len();

    if count == 0 {
        return;
    }

    if exec.lanes() <= 1 || count <= 8 {
        let nodes = tree.nodes();

        for &leaf_node_idx in leaf_nodes {
            let nd = &nodes[leaf_node_idx];
            let y_rng = &node_ranges[leaf_node_idx];

            if !y_rng.is_empty()
                && let NestedBasisNode::Leaf { u, .. } = &bases[leaf_node_idx]
            {
                let dst =
                    &mut z_perm[(nd.range.start - base_perm_off)..(nd.range.end - base_perm_off)];
                mat_vec_mul_add(u, ConjTrans::NoTrans, &hat_y[y_rng.clone()], dst);
            }
        }

        return;
    }

    let mid = count / 2;
    let (l_leaves, r_leaves) = leaf_nodes.split_at(mid);
    let split_off = tree.nodes()[r_leaves[0]].range.start - base_perm_off;
    let (l_z, r_z) = z_perm.split_at_mut(split_off);

    exec.join(
        MemStack::new(&mut []),
        |le, _| {
            leaves_expand_add_rec(
                l_leaves,
                base_perm_off,
                tree,
                bases,
                node_ranges,
                hat_y,
                l_z,
                le,
            )
        },
        |re, _| {
            leaves_expand_add_rec(
                r_leaves,
                base_perm_off + split_off,
                tree,
                bases,
                node_ranges,
                hat_y,
                r_z,
                re,
            )
        },
    );
}

/// Fast column-major small-block matrix-vector multiply-accumulate (`y += op(A) * x`).
#[inline]
fn mat_vec_mul_add<T: KernelScalar>(a: &Mat<T>, trans: ConjTrans, x: &[T], y: &mut [T]) {
    let m = a.nrows();
    let n = a.ncols();

    if m == 0 || n == 0 {
        return;
    }

    match trans {
        ConjTrans::NoTrans => {
            for (c, &xc) in x.iter().enumerate().take(n) {
                if xc == T::ZERO {
                    continue;
                }

                for (r, yr) in y.iter_mut().enumerate().take(m) {
                    *yr = Arithmetic::mul_add(a[(r, c)], xc, *yr);
                }
            }
        }
        ConjTrans::Trans => {
            for (c, yc) in y.iter_mut().enumerate().take(n) {
                let mut acc = *yc;

                for (r, &xr) in x.iter().enumerate().take(m) {
                    acc = Arithmetic::mul_add(a[(r, c)], xr, acc);
                }

                *yc = acc;
            }
        }
        ConjTrans::ConjTrans => {
            for (c, yc) in y.iter_mut().enumerate().take(n) {
                let mut acc = *yc;

                for (r, &xr) in x.iter().enumerate().take(m) {
                    acc = Arithmetic::mul_add(a[(r, c)].conj(), xr, acc);
                }

                *yc = acc;
            }
        }
    }
}

#[inline]
fn mat_conj_notrans_mul_add<T: KernelScalar>(a: &Mat<T>, x: &[T], y: &mut [T]) {
    let m = a.nrows();
    let n = a.ncols();

    if m == 0 || n == 0 {
        return;
    }

    if T::IS_REAL {
        mat_vec_mul_add(a, ConjTrans::NoTrans, x, y);
        return;
    }

    for (c, &xc) in x.iter().enumerate().take(n) {
        if xc == T::ZERO {
            continue;
        }

        for (r, yr) in y.iter_mut().enumerate().take(m) {
            *yr = Arithmetic::mul_add(a[(r, c)].conj(), xc, *yr);
        }
    }
}
