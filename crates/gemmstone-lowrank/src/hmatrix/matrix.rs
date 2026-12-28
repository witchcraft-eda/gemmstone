use super::block::HBlock;
use super::cluster::{Admissibility, ClusterTree};
#[cfg(doc)]
use crate::aca::LowRankBlock;
use crate::aca::{AcaOptions, aca_plus};
use crate::util::{check_matrix_finite, validate_tol};
use alloc::boxed::Box;
use gemmstone_core::{
    Accum, ConjTrans, Executor, KernelScalar, LANE_ALIGN, LinOp, MatrixView, MemStack, Scratch,
    SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_matrix::Mat;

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

/// Hierarchical matrix ($\mathcal{H}$-matrix) storing near-field blocks densely and admissible
/// far-field blocks in low-rank [`LowRankBlock`] form over geometric row and column
/// [`ClusterTree`]s.
///
/// [`LinOp`] application automatically permutes/unpermutes vectors so callers always work in the
/// original point ordering.
#[derive(Clone, Debug)]
pub struct HMatrix<T: KernelScalar> {
    pub(super) row_tree: ClusterTree,
    pub(super) col_tree: ClusterTree,
    pub(super) root: Option<HBlock<T>>,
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
