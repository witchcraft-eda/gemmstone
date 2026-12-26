//! Weak-admissibility Hierarchically Semi-Separable (`HssMatrix`) nested-basis compression
//! with exact `O(N r)` two-pass tree `LinOp` application.
#![forbid(unsafe_code)]

use crate::hmatrix::ClusterTree;
use crate::util::{
    adjoint_mat, check_matrix_finite, gemm_alloc, gemv_conj_notrans_add, truncated_left_basis,
    validate_tol,
};
use alloc::{boxed::Box, collections::BTreeMap, vec, vec::Vec};
use core::ops::Range;
use gemmstone_core::{
    Accum, ConjTrans, Executor, KernelScalar, LANE_ALIGN, LinOp, MatrixView, MemStack, Scratch,
    SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_kernels::gemv;
use gemmstone_matrix::Mat;

#[derive(Clone, Debug)]
struct HssLeaf<T: KernelScalar> {
    range: Range<usize>,
    diag: Mat<T>,
    u: Mat<T>,
    v: Mat<T>,
}

#[derive(Clone, Debug)]
struct HssInternal<T: KernelScalar> {
    left: usize,
    right: usize,
    b_lr: Mat<T>,
    b_rl: Mat<T>,
    r_left: Mat<T>,
    r_right: Mat<T>,
    w_left: Mat<T>,
    w_right: Mat<T>,
}

#[derive(Clone, Debug)]
enum HssNode<T: KernelScalar> {
    Leaf(Box<HssLeaf<T>>),
    Internal(Box<HssInternal<T>>),
}

struct DownwardState<'a, T> {
    trans: ConjTrans,
    alpha: T,
    x_perm: &'a [T],
    g_buf: &'a [T],
    f_buf: &'a mut [T],
    y_perm: &'a mut [T],
}

impl<T: KernelScalar> HssNode<T> {
    fn col_rank(&self) -> usize {
        match self {
            Self::Leaf(leaf) => leaf.u.ncols(),
            Self::Internal(node) => node.r_left.ncols(),
        }
    }

    fn row_rank(&self) -> usize {
        match self {
            Self::Leaf(leaf) => leaf.v.ncols(),
            Self::Internal(node) => node.w_left.ncols(),
        }
    }

    fn storage_entries(&self) -> usize {
        match self {
            Self::Leaf(leaf) => leaf.diag.len() + leaf.u.len() + leaf.v.len(),
            Self::Internal(node) => {
                node.b_lr.len()
                    + node.b_rl.len()
                    + node.r_left.len()
                    + node.r_right.len()
                    + node.w_left.len()
                    + node.w_right.len()
            }
        }
    }
}

/// Hierarchically Semi-Separable (`HSS`) nested-basis matrix over a binary [`ClusterTree`].
///
/// Off-diagonal blocks are represented via nested orthonormal column/row bases (`U`, `V`,
/// translation matrices `R`, `W`) and small sibling coupling generators (`B_lr`, `B_rl`).
/// Implementing [`LinOp<T>`], matvec costs `O(N r)` via an upward and downward tree sweep
/// with zero heap allocations.
#[derive(Clone, Debug)]
pub struct HssMatrix<T: KernelScalar> {
    tree: ClusterTree,
    nodes: Vec<HssNode<T>>,
    u_offsets: Vec<Range<usize>>,
    v_offsets: Vec<Range<usize>>,
    total_u_dim: usize,
    total_v_dim: usize,
    max_rank: usize,
}

impl<T: KernelScalar> HssMatrix<T> {
    /// Compress a square dense matrix `mat` into an [`HssMatrix`] over `tree` with relative
    /// tolerance `tol` and maximum basis rank `max_rank`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `mat.shape() != (tree.len(), tree.len())`,
    /// [`SolveError::InvalidOption`] if `tol` is negative or non-finite, [`SolveError::NonFinite`]
    /// if `mat` contains non-finite entries, or any allocation/SVD error.
    pub fn from_dense(
        mat: MatrixView<'_, T>,
        tree: ClusterTree,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError> {
        validate_tol("tol", tol)?;

        let n = tree.len();

        if mat.shape() != (n, n) {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: mat.shape(),
            });
        }

        check_matrix_finite(mat)?;

        if n == 0 {
            return Ok(Self::empty(tree));
        }

        let perm = tree.perm();
        let a_perm = Mat::try_from_fn(n, n, |r, c| mat[(perm[r], perm[c])])?;

        Self::compress_permuted(&a_perm, tree, tol, max_rank)
    }

    /// Assemble and compress an [`HssMatrix`] from a smooth kernel closure
    /// `kernel(orig_i, orig_j) -> T` over `tree`.
    ///
    /// # Errors
    /// Returns [`SolveError::InvalidOption`] if `tol` is invalid, [`SolveError::NonFinite`] if
    /// `kernel` returns a non-finite value, or any allocation/SVD error.
    pub fn from_kernel<F>(
        tree: ClusterTree,
        mut kernel: F,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError>
    where
        F: FnMut(usize, usize) -> T,
    {
        validate_tol("tol", tol)?;

        let n = tree.len();

        if n == 0 {
            return Ok(Self::empty(tree));
        }

        let perm = tree.perm();
        let mut a_perm = Mat::try_zeros(n, n)?;

        for c in 0..n {
            let orig_c = perm[c];

            for r in 0..n {
                let val = kernel(perm[r], orig_c);

                if !val.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                a_perm[(r, c)] = val;
            }
        }

        Self::compress_permuted(&a_perm, tree, tol, max_rank)
    }

    fn empty(tree: ClusterTree) -> Self {
        Self {
            tree,
            nodes: Vec::new(),
            u_offsets: Vec::new(),
            v_offsets: Vec::new(),
            total_u_dim: 0,
            total_v_dim: 0,
            max_rank: 0,
        }
    }

    fn compress_permuted(
        a_perm: &Mat<T>,
        tree: ClusterTree,
        tol: f64,
        max_rank: usize,
    ) -> Result<Self, SolveError> {
        let num_nodes = tree.nodes().len();

        if num_nodes == 0 {
            return Ok(Self::empty(tree));
        }

        let depth = tree.depth().max(1);
        let step_tol = tol / (depth as f64);

        let mut post_order = Vec::with_capacity(num_nodes);
        collect_post_order(&tree, 0, &mut post_order);

        let leaves: Vec<usize> = post_order
            .iter()
            .copied()
            .filter(|&id| tree.nodes()[id].is_leaf())
            .collect();

        if leaves.len() == 1 {
            let leaf_id = leaves[0];
            let range = tree.nodes()[leaf_id].range.clone();
            let n = range.len();
            let node = HssNode::Leaf(Box::new(HssLeaf {
                range,
                diag: a_perm.clone(),
                u: Mat::try_zeros(n, 0)?,
                v: Mat::try_zeros(n, 0)?,
            }));

            return Ok(Self::finalize(tree, vec![node]));
        }

        // Build initial off-diagonal blocks between distinct leaves.
        let mut off_diag: BTreeMap<(usize, usize), Mat<T>> = BTreeMap::new();

        for &t in &leaves {
            let rt = tree.nodes()[t].range.clone();

            for &s in &leaves {
                if s != t {
                    let rs = tree.nodes()[s].range.clone();
                    let blk = Mat::try_from_view(a_perm.slice(rt.clone(), rs)?)?;
                    off_diag.insert((t, s), blk);
                }
            }
        }

        let mut built: Vec<Option<HssNode<T>>> = vec![None; num_nodes];

        // Leaf column-basis compression U_t.
        let mut leaf_u: BTreeMap<usize, Mat<T>> = BTreeMap::new();

        for &t in &leaves {
            let views: Vec<MatrixView<'_, T>> = leaves
                .iter()
                .filter(|&&s| s != t)
                .map(|&s| off_diag[&(t, s)].view())
                .collect();
            let h_row = Mat::hstack(&views)?;
            let u_t = truncated_left_basis(h_row.view(), step_tol, max_rank)?;

            for &s in &leaves {
                if s != t {
                    let cur = off_diag.remove(&(t, s)).expect("leaf off-diagonal block");
                    let proj = gemm_alloc(
                        u_t.view(),
                        ConjTrans::ConjTrans,
                        cur.view(),
                        ConjTrans::NoTrans,
                        T::ONE,
                    )?;
                    off_diag.insert((t, s), proj);
                }
            }

            leaf_u.insert(t, u_t);
        }

        // Leaf row-basis compression V_t.
        for &t in &leaves {
            let views: Vec<MatrixView<'_, T>> = leaves
                .iter()
                .filter(|&&s| s != t)
                .map(|&s| off_diag[&(s, t)].view())
                .collect();
            let h_col = Mat::vstack(&views)?;
            let h_col_h = adjoint_mat(h_col.view())?;
            let v_t = truncated_left_basis(h_col_h.view(), step_tol, max_rank)?;

            for &s in &leaves {
                if s != t {
                    let cur = off_diag.remove(&(s, t)).expect("leaf off-diagonal block");
                    let proj = gemm_alloc(
                        cur.view(),
                        ConjTrans::NoTrans,
                        v_t.view(),
                        ConjTrans::NoTrans,
                        T::ONE,
                    )?;
                    off_diag.insert((s, t), proj);
                }
            }

            let range = tree.nodes()[t].range.clone();
            let diag = Mat::try_from_view(a_perm.slice(range.clone(), range.clone())?)?;
            let u_t = leaf_u.remove(&t).expect("leaf U basis");

            built[t] = Some(HssNode::Leaf(Box::new(HssLeaf {
                range,
                diag,
                u: u_t,
                v: v_t,
            })));
        }

        // Bottom-up merge of internal nodes in post-order.
        let mut active = leaves;

        for &t in &post_order {
            let node = &tree.nodes()[t];
            let (Some(left), Some(right)) = (node.left, node.right) else {
                continue;
            };

            let b_lr = off_diag.remove(&(left, right)).expect("sibling B_lr");
            let b_rl = off_diag.remove(&(right, left)).expect("sibling B_rl");

            let r_l = built[left].as_ref().expect("left child").col_rank();
            let r_r = built[right].as_ref().expect("right child").col_rank();
            let c_l = built[left].as_ref().expect("left child").row_rank();
            let c_r = built[right].as_ref().expect("right child").row_rank();

            let others: Vec<usize> = active
                .iter()
                .copied()
                .filter(|&s| s != left && s != right)
                .collect();

            if others.is_empty() {
                built[t] = Some(HssNode::Internal(Box::new(HssInternal {
                    left,
                    right,
                    b_lr,
                    b_rl,
                    r_left: Mat::try_zeros(r_l, 0)?,
                    r_right: Mat::try_zeros(r_r, 0)?,
                    w_left: Mat::try_zeros(c_l, 0)?,
                    w_right: Mat::try_zeros(c_r, 0)?,
                })));
                break;
            }

            // Merge row Hankel strips -> translation matrices (R_left, R_right).
            let mut row_strips: Vec<(usize, Mat<T>, Mat<T>)> = Vec::with_capacity(others.len());
            let mut total_cols = 0usize;

            for &s in &others {
                let top = off_diag.remove(&(left, s)).expect("left row strip");
                let bot = off_diag.remove(&(right, s)).expect("right row strip");
                total_cols += top.ncols();
                row_strips.push((s, top, bot));
            }

            let mut h_row = Mat::try_zeros(r_l + r_r, total_cols)?;
            let mut col_off = 0usize;

            for (_, top, bot) in &row_strips {
                let cs = top.ncols();

                if cs > 0 {
                    if r_l > 0 {
                        h_row
                            .slice_mut(0..r_l, col_off..col_off + cs)?
                            .copy_from(top.view())?;
                    }
                    if r_r > 0 {
                        h_row
                            .slice_mut(r_l..r_l + r_r, col_off..col_off + cs)?
                            .copy_from(bot.view())?;
                    }
                }

                col_off += cs;
            }

            let r_basis = truncated_left_basis(h_row.view(), step_tol, max_rank)?;
            let r_t = r_basis.ncols();
            let r_left = Mat::try_from_view(r_basis.slice(0..r_l, 0..r_t)?)?;
            let r_right = Mat::try_from_view(r_basis.slice(r_l..r_l + r_r, 0..r_t)?)?;

            for (s, top, bot) in row_strips {
                let mut merged = gemm_alloc(
                    r_left.view(),
                    ConjTrans::ConjTrans,
                    top.view(),
                    ConjTrans::NoTrans,
                    T::ONE,
                )?;
                let second = gemm_alloc(
                    r_right.view(),
                    ConjTrans::ConjTrans,
                    bot.view(),
                    ConjTrans::NoTrans,
                    T::ONE,
                )?;

                for col in 0..merged.ncols() {
                    for row in 0..merged.nrows() {
                        merged[(row, col)] += second[(row, col)];
                    }
                }

                off_diag.insert((t, s), merged);
            }

            // Merge column Hankel strips -> translation matrices (W_left, W_right).
            let mut col_strips: Vec<(usize, Mat<T>, Mat<T>)> = Vec::with_capacity(others.len());
            let mut total_rows = 0usize;

            for &s in &others {
                let lhs = off_diag.remove(&(s, left)).expect("left col strip");
                let rhs = off_diag.remove(&(s, right)).expect("right col strip");
                total_rows += lhs.nrows();
                col_strips.push((s, lhs, rhs));
            }

            let mut h_col = Mat::try_zeros(total_rows, c_l + c_r)?;
            let mut row_off = 0usize;

            for (_, lhs, rhs) in &col_strips {
                let rs = lhs.nrows();

                if rs > 0 {
                    if c_l > 0 {
                        h_col
                            .slice_mut(row_off..row_off + rs, 0..c_l)?
                            .copy_from(lhs.view())?;
                    }
                    if c_r > 0 {
                        h_col
                            .slice_mut(row_off..row_off + rs, c_l..c_l + c_r)?
                            .copy_from(rhs.view())?;
                    }
                }

                row_off += rs;
            }

            let h_col_h = adjoint_mat(h_col.view())?;
            let w_basis = truncated_left_basis(h_col_h.view(), step_tol, max_rank)?;
            let c_t = w_basis.ncols();
            let w_left = Mat::try_from_view(w_basis.slice(0..c_l, 0..c_t)?)?;
            let w_right = Mat::try_from_view(w_basis.slice(c_l..c_l + c_r, 0..c_t)?)?;

            for (s, lhs, rhs) in col_strips {
                let mut merged = gemm_alloc(
                    lhs.view(),
                    ConjTrans::NoTrans,
                    w_left.view(),
                    ConjTrans::NoTrans,
                    T::ONE,
                )?;
                let second = gemm_alloc(
                    rhs.view(),
                    ConjTrans::NoTrans,
                    w_right.view(),
                    ConjTrans::NoTrans,
                    T::ONE,
                )?;

                for col in 0..merged.ncols() {
                    for row in 0..merged.nrows() {
                        merged[(row, col)] += second[(row, col)];
                    }
                }

                off_diag.insert((s, t), merged);
            }

            built[t] = Some(HssNode::Internal(Box::new(HssInternal {
                left,
                right,
                b_lr,
                b_rl,
                r_left,
                r_right,
                w_left,
                w_right,
            })));

            active.retain(|&s| s != left && s != right);
            active.push(t);
        }

        let nodes: Vec<HssNode<T>> = built
            .into_iter()
            .map(|opt| opt.expect("every tree node built"))
            .collect();

        Ok(Self::finalize(tree, nodes))
    }

    fn finalize(tree: ClusterTree, nodes: Vec<HssNode<T>>) -> Self {
        let mut u_offsets = Vec::with_capacity(nodes.len());
        let mut v_offsets = Vec::with_capacity(nodes.len());
        let mut total_u_dim = 0usize;
        let mut total_v_dim = 0usize;
        let mut max_rank = 0usize;

        for node in &nodes {
            let ur = node.col_rank();
            let vr = node.row_rank();

            u_offsets.push(total_u_dim..total_u_dim + ur);
            v_offsets.push(total_v_dim..total_v_dim + vr);

            total_u_dim += ur;
            total_v_dim += vr;
            max_rank = max_rank.max(ur).max(vr);
        }

        Self {
            tree,
            nodes,
            u_offsets,
            v_offsets,
            total_u_dim,
            total_v_dim,
            max_rank,
        }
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

    /// Matrix dimensions `(n, n)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    /// Borrow the underlying [`ClusterTree`].
    #[inline]
    pub fn tree(&self) -> &ClusterTree {
        &self.tree
    }

    /// Maximum HSS basis rank across all tree nodes.
    #[inline]
    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Total scalar entries stored in diagonal leaves, bases, translations, and generators.
    pub fn storage_entries(&self) -> usize {
        self.nodes.iter().map(HssNode::storage_entries).sum()
    }

    /// Ratio `storage_entries() / (n * n)` (`0.0` for empty matrices).
    pub fn compression_ratio(&self) -> f64 {
        let dense_total = self.nrows().saturating_mul(self.ncols());

        if dense_total == 0 {
            return 0.0;
        }

        (self.storage_entries() as f64) / (dense_total as f64)
    }

    /// Materialize the dense `n × n` matrix represented by this HSS hierarchy in original index
    /// order.
    pub fn to_dense(&self) -> Mat<T> {
        let n = self.nrows();

        if n == 0 {
            return Mat::zeros(0, 0);
        }

        let eye = Mat::identity(n);
        let mut out = Mat::zeros(n, n);
        let req = self.apply_block_scratch_req(ConjTrans::NoTrans, n, Executor::Seq);
        let mut buf = gemmstone_core::MemBuffer::new(req);

        self.apply_block(
            ConjTrans::NoTrans,
            eye.view(),
            out.view_mut(),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("HSS to_dense apply_block");

        out
    }

    fn upward_sweep(
        &self,
        node_idx: usize,
        trans: ConjTrans,
        x_perm: &[T],
        g_buf: &mut [T],
    ) -> Result<(), SolveError> {
        match &self.nodes[node_idx] {
            HssNode::Leaf(leaf) => {
                let HssLeaf { range, u, v, .. } = leaf.as_ref();

                match trans {
                    ConjTrans::NoTrans => {
                        let g_range = self.v_offsets[node_idx].clone();

                        if !g_range.is_empty() {
                            gemv(
                                v.view(),
                                ConjTrans::ConjTrans,
                                VectorView::from_slice(&x_perm[range.clone()]),
                                VectorViewMut::from_slice(&mut g_buf[g_range]),
                                Accum::Replace,
                                T::ONE,
                            )?;
                        }
                    }
                    ConjTrans::ConjTrans => {
                        let g_range = self.u_offsets[node_idx].clone();

                        if !g_range.is_empty() {
                            gemv(
                                u.view(),
                                ConjTrans::ConjTrans,
                                VectorView::from_slice(&x_perm[range.clone()]),
                                VectorViewMut::from_slice(&mut g_buf[g_range]),
                                Accum::Replace,
                                T::ONE,
                            )?;
                        }
                    }
                    ConjTrans::Trans => {
                        let g_range = self.u_offsets[node_idx].clone();

                        if !g_range.is_empty() {
                            gemv(
                                u.view(),
                                ConjTrans::Trans,
                                VectorView::from_slice(&x_perm[range.clone()]),
                                VectorViewMut::from_slice(&mut g_buf[g_range]),
                                Accum::Replace,
                                T::ONE,
                            )?;
                        }
                    }
                }
            }
            HssNode::Internal(node) => {
                let HssInternal {
                    left,
                    right,
                    r_left,
                    r_right,
                    w_left,
                    w_right,
                    ..
                } = node.as_ref();

                self.upward_sweep(*left, trans, x_perm, g_buf)?;
                self.upward_sweep(*right, trans, x_perm, g_buf)?;

                let (g_parent, g_left, g_right, mat_l, mat_r, mode) = match trans {
                    ConjTrans::NoTrans => (
                        self.v_offsets[node_idx].clone(),
                        self.v_offsets[*left].clone(),
                        self.v_offsets[*right].clone(),
                        w_left.view(),
                        w_right.view(),
                        ConjTrans::ConjTrans,
                    ),
                    ConjTrans::ConjTrans => (
                        self.u_offsets[node_idx].clone(),
                        self.u_offsets[*left].clone(),
                        self.u_offsets[*right].clone(),
                        r_left.view(),
                        r_right.view(),
                        ConjTrans::ConjTrans,
                    ),
                    ConjTrans::Trans => (
                        self.u_offsets[node_idx].clone(),
                        self.u_offsets[*left].clone(),
                        self.u_offsets[*right].clone(),
                        r_left.view(),
                        r_right.view(),
                        ConjTrans::Trans,
                    ),
                };

                if g_parent.is_empty() {
                    return Ok(());
                }

                // Node indices are assigned in pre-order (parent < left < right), so `g_parent`
                // strictly precedes both `g_left` and `g_right`.
                let (head, tail) = g_buf.split_at_mut(g_parent.end);
                let dst = &mut head[g_parent.start..g_parent.end];
                dst.fill(T::ZERO);

                if !g_left.is_empty() {
                    let src_l = &tail[g_left.start - g_parent.end..g_left.end - g_parent.end];
                    gemv(
                        mat_l,
                        mode,
                        VectorView::from_slice(src_l),
                        VectorViewMut::from_slice(dst),
                        Accum::Add,
                        T::ONE,
                    )?;
                }

                if !g_right.is_empty() {
                    let src_r = &tail[g_right.start - g_parent.end..g_right.end - g_parent.end];
                    gemv(
                        mat_r,
                        mode,
                        VectorView::from_slice(src_r),
                        VectorViewMut::from_slice(dst),
                        Accum::Add,
                        T::ONE,
                    )?;
                }
            }
        }

        Ok(())
    }

    fn downward_sweep(
        &self,
        node_idx: usize,
        state: &mut DownwardState<'_, T>,
    ) -> Result<(), SolveError> {
        let trans = state.trans;
        let alpha = state.alpha;

        match &self.nodes[node_idx] {
            HssNode::Leaf(leaf) => {
                let HssLeaf { range, diag, u, v } = leaf.as_ref();
                let x_slice = VectorView::from_slice(&state.x_perm[range.clone()]);
                let mut y_slice = VectorViewMut::from_slice(&mut state.y_perm[range.clone()]);

                gemv(
                    diag.view(),
                    trans,
                    x_slice,
                    y_slice.reborrow(),
                    Accum::Add,
                    alpha,
                )?;

                match trans {
                    ConjTrans::NoTrans => {
                        let f_range = self.u_offsets[node_idx].clone();

                        if !f_range.is_empty() {
                            gemv(
                                u.view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&state.f_buf[f_range]),
                                y_slice,
                                Accum::Add,
                                alpha,
                            )?;
                        }
                    }
                    ConjTrans::ConjTrans => {
                        let f_range = self.v_offsets[node_idx].clone();

                        if !f_range.is_empty() {
                            gemv(
                                v.view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&state.f_buf[f_range]),
                                y_slice,
                                Accum::Add,
                                alpha,
                            )?;
                        }
                    }
                    ConjTrans::Trans => {
                        let f_range = self.v_offsets[node_idx].clone();

                        if !f_range.is_empty() {
                            gemv_conj_notrans_add(
                                v.view(),
                                VectorView::from_slice(&state.f_buf[f_range]),
                                y_slice,
                                alpha,
                            )?;
                        }
                    }
                }
            }
            HssNode::Internal(node) => {
                let HssInternal {
                    left,
                    right,
                    b_lr,
                    b_rl,
                    r_left,
                    r_right,
                    w_left,
                    w_right,
                } = node.as_ref();

                let (f_parent, f_left, f_right, g_left, g_right) = match trans {
                    ConjTrans::NoTrans => (
                        self.u_offsets[node_idx].clone(),
                        self.u_offsets[*left].clone(),
                        self.u_offsets[*right].clone(),
                        self.v_offsets[*left].clone(),
                        self.v_offsets[*right].clone(),
                    ),
                    ConjTrans::Trans | ConjTrans::ConjTrans => (
                        self.v_offsets[node_idx].clone(),
                        self.v_offsets[*left].clone(),
                        self.v_offsets[*right].clone(),
                        self.u_offsets[*left].clone(),
                        self.u_offsets[*right].clone(),
                    ),
                };

                // Pre-order guarantees `f_parent.end <= f_left.start <= f_left.end <= f_right.start`.
                let (head, tail) = state.f_buf.split_at_mut(f_parent.end);
                let src_parent = &head[f_parent.start..f_parent.end];
                let (left_part, right_part) = tail.split_at_mut(f_right.start - f_parent.end);
                let dst_l = &mut left_part[f_left.start - f_parent.end..f_left.end - f_parent.end];
                let dst_r = &mut right_part[0..f_right.len()];

                dst_l.fill(T::ZERO);
                dst_r.fill(T::ZERO);

                match trans {
                    ConjTrans::NoTrans => {
                        if !src_parent.is_empty() {
                            if !dst_l.is_empty() {
                                gemv(
                                    r_left.view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(src_parent),
                                    VectorViewMut::from_slice(dst_l),
                                    Accum::Add,
                                    T::ONE,
                                )?;
                            }
                            if !dst_r.is_empty() {
                                gemv(
                                    r_right.view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(src_parent),
                                    VectorViewMut::from_slice(dst_r),
                                    Accum::Add,
                                    T::ONE,
                                )?;
                            }
                        }

                        if !dst_l.is_empty() && !g_right.is_empty() {
                            gemv(
                                b_lr.view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&state.g_buf[g_right]),
                                VectorViewMut::from_slice(dst_l),
                                Accum::Add,
                                T::ONE,
                            )?;
                        }

                        if !dst_r.is_empty() && !g_left.is_empty() {
                            gemv(
                                b_rl.view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&state.g_buf[g_left]),
                                VectorViewMut::from_slice(dst_r),
                                Accum::Add,
                                T::ONE,
                            )?;
                        }
                    }
                    ConjTrans::ConjTrans => {
                        if !src_parent.is_empty() {
                            if !dst_l.is_empty() {
                                gemv(
                                    w_left.view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(src_parent),
                                    VectorViewMut::from_slice(dst_l),
                                    Accum::Add,
                                    T::ONE,
                                )?;
                            }
                            if !dst_r.is_empty() {
                                gemv(
                                    w_right.view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(src_parent),
                                    VectorViewMut::from_slice(dst_r),
                                    Accum::Add,
                                    T::ONE,
                                )?;
                            }
                        }

                        if !dst_l.is_empty() && !g_right.is_empty() {
                            gemv(
                                b_rl.view(),
                                ConjTrans::ConjTrans,
                                VectorView::from_slice(&state.g_buf[g_right]),
                                VectorViewMut::from_slice(dst_l),
                                Accum::Add,
                                T::ONE,
                            )?;
                        }

                        if !dst_r.is_empty() && !g_left.is_empty() {
                            gemv(
                                b_lr.view(),
                                ConjTrans::ConjTrans,
                                VectorView::from_slice(&state.g_buf[g_left]),
                                VectorViewMut::from_slice(dst_r),
                                Accum::Add,
                                T::ONE,
                            )?;
                        }
                    }
                    ConjTrans::Trans => {
                        if !src_parent.is_empty() {
                            if !dst_l.is_empty() {
                                gemv_conj_notrans_add(
                                    w_left.view(),
                                    VectorView::from_slice(src_parent),
                                    VectorViewMut::from_slice(dst_l),
                                    T::ONE,
                                )?;
                            }
                            if !dst_r.is_empty() {
                                gemv_conj_notrans_add(
                                    w_right.view(),
                                    VectorView::from_slice(src_parent),
                                    VectorViewMut::from_slice(dst_r),
                                    T::ONE,
                                )?;
                            }
                        }

                        if !dst_l.is_empty() && !g_right.is_empty() {
                            gemv(
                                b_rl.view(),
                                ConjTrans::Trans,
                                VectorView::from_slice(&state.g_buf[g_right]),
                                VectorViewMut::from_slice(dst_l),
                                Accum::Add,
                                T::ONE,
                            )?;
                        }

                        if !dst_r.is_empty() && !g_left.is_empty() {
                            gemv(
                                b_lr.view(),
                                ConjTrans::Trans,
                                VectorView::from_slice(&state.g_buf[g_left]),
                                VectorViewMut::from_slice(dst_r),
                                Accum::Add,
                                T::ONE,
                            )?;
                        }
                    }
                }

                self.downward_sweep(*left, state)?;
                self.downward_sweep(*right, state)?;
            }
        }

        Ok(())
    }
}

fn collect_post_order(tree: &ClusterTree, idx: usize, out: &mut Vec<usize>) {
    let node = &tree.nodes()[idx];

    if let (Some(left), Some(right)) = (node.left, node.right) {
        collect_post_order(tree, left, out);
        collect_post_order(tree, right, out);
    }

    out.push(idx);
}

impl<T: KernelScalar> LinOp<T> for HssMatrix<T> {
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

        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let u_req = StackReq::new_aligned::<T>(self.total_u_dim, LANE_ALIGN);
        let v_req = StackReq::new_aligned::<T>(self.total_v_dim, LANE_ALIGN);

        vec_req.and(vec_req).and(u_req).and(v_req)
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

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        if n == 0 || self.nodes.is_empty() || alpha == T::ZERO {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(scratch);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (mut x_perm, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut y_perm, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let (g_len, f_len) = match trans {
            ConjTrans::NoTrans => (self.total_v_dim, self.total_u_dim),
            ConjTrans::Trans | ConjTrans::ConjTrans => (self.total_u_dim, self.total_v_dim),
        };
        let (mut g_buf, stack) = stack.make_aligned_with::<T>(g_len, LANE_ALIGN, |_| T::ZERO);
        let (mut f_buf, _) = stack.make_aligned_with::<T>(f_len, LANE_ALIGN, |_| T::ZERO);

        let perm = self.tree.perm();

        for (i, &orig) in perm.iter().enumerate() {
            x_perm[i] = x[orig];
        }

        self.upward_sweep(0, trans, &x_perm, &mut g_buf)?;

        let mut state = DownwardState {
            trans,
            alpha,
            x_perm: &x_perm,
            g_buf: &g_buf,
            f_buf: &mut f_buf,
            y_perm: &mut y_perm,
        };
        self.downward_sweep(0, &mut state)?;

        for (i, &orig) in perm.iter().enumerate() {
            y[orig] += y_perm[i];
        }

        Ok(())
    }
}
