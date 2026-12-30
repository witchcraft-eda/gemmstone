//! Zero-allocation hierarchical preconditioners for [`H2Matrix`] implementing
//! [`Preconditioner<T>`] for `gemmstone-krylov` CG/GMRES/MINRES solvers.
#![forbid(unsafe_code)]

use super::matrix::H2Matrix;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, ConjTrans, Executor, Float, KernelScalar, LANE_ALIGN, MemStack, Preconditioner, Scratch,
    Side, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_dense::{Cholesky, Lu};
use gemmstone_matrix::Mat;

/// Preconditioner strategy for [`H2Preconditioner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum H2PrecondKind {
    /// Parallel leaf block-Jacobi preconditioner inverting each diagonal near-field leaf block
    /// `D_{ll}` via Cholesky (when HPD) or LU (general).
    BlockJacobi,
    /// Two-level hierarchical additive preconditioner `M^{-1} = M_leaf^{-1} + Z E_c^{-1} Z^H`,
    /// combining parallel leaf block-Jacobi with a matrix-free coarse Galerkin solve over a
    /// shallow $\mathcal{H}^2$ skeleton level (`Z` applied via nested $\mathcal{H}^2$ bases).
    ///
    /// Strictly Hermitian positive definite whenever the underlying [`H2Matrix`] is HPD, so it
    /// works seamlessly with both `Cg` and `Gmres`.
    TwoLevelHierarchical {
        /// Maximum coarse skeleton space dimension `N_c` (default `96`).
        max_coarse_dim: usize,
        /// Optional relative diagonal shift added to the coarse Galerkin matrix `E_c` for
        /// robustness (default `0.0`).
        coarse_shift: f64,
    },
}

impl Default for H2PrecondKind {
    #[inline]
    fn default() -> Self {
        Self::TwoLevelHierarchical {
            max_coarse_dim: 96,
            coarse_shift: 0.0,
        }
    }
}

/// Configuration options for [`H2Preconditioner::build`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H2PrecondOptions {
    /// Preconditioner family (`BlockJacobi` or `TwoLevelHierarchical`).
    pub kind: H2PrecondKind,
    /// Optional diagonal regularization added to leaf diagonal blocks `D_{ll}` before factoring
    /// (default `0.0`).
    pub diag_shift: f64,
    /// Force LU factorization even on Hermitian positive-definite blocks (default `false`).
    pub force_lu: bool,
}

impl Default for H2PrecondOptions {
    #[inline]
    fn default() -> Self {
        Self {
            kind: H2PrecondKind::default(),
            diag_shift: 0.0,
            force_lu: false,
        }
    }
}

impl H2PrecondOptions {
    /// Return a copy with `kind` updated.
    #[inline]
    pub const fn with_kind(mut self, kind: H2PrecondKind) -> Self {
        self.kind = kind;
        self
    }

    /// Return a copy with `diag_shift` updated.
    #[inline]
    pub const fn with_diag_shift(mut self, diag_shift: f64) -> Self {
        self.diag_shift = diag_shift;
        self
    }

    /// Return a copy with `force_lu` updated.
    #[inline]
    pub const fn with_force_lu(mut self, force_lu: bool) -> Self {
        self.force_lu = force_lu;
        self
    }
}

#[derive(Clone, Debug)]
enum DenseBlockFactor<T: KernelScalar> {
    Cholesky(Cholesky<T>),
    Lu(Lu<T>),
}

impl<T: KernelScalar> DenseBlockFactor<T> {
    fn factor(mut mat: Mat<T>, diag_shift: f64, force_lu: bool) -> Result<Self, SolveError> {
        let m = mat.nrows();

        if diag_shift != 0.0 {
            let shift = T::from_real(T::Real::from_f64(diag_shift));

            for i in 0..m {
                mat[(i, i)] += shift;
            }
        }

        if !force_lu && let Ok(chol) = Cholesky::new(mat.view(), Side::Lower) {
            return Ok(Self::Cholesky(chol));
        }

        let lu = Lu::new(mat.view())?;

        Ok(Self::Lu(lu))
    }

    fn solve_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        match self {
            Self::Cholesky(c) => c.solve_scratch_req(1, exec),
            Self::Lu(l) => l.solve_scratch_req(1, exec),
        }
    }

    fn solve_vec_in_place(
        &self,
        trans: ConjTrans,
        rhs: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match self {
            Self::Cholesky(c) => c.solve_in_place(rhs.into_matrix(), exec, stack),
            Self::Lu(l) => l.solve_in_place(rhs.into_matrix(), trans, exec, stack),
        }
    }
}

#[derive(Clone, Debug)]
enum CoarseBasisKind {
    /// Use the nested $\mathcal{H}^2$ skeleton basis at tree `level`.
    H2Level { level: usize },
    /// Piecewise-constant normalized cluster basis over all clusters at tree `level` (used when
    /// every skeleton-active level exceeds `max_coarse_dim`, still 100% matrix-free & zero-alloc).
    ClusterConstant {
        ranges: Vec<core::ops::Range<usize>>,
        inv_sqrt_len: Vec<f64>,
    },
}

#[derive(Clone, Debug)]
struct CoarseLevelSolver<T: KernelScalar> {
    basis: CoarseBasisKind,
    coarse_dim: usize,
    factor: DenseBlockFactor<T>,
}

/// Hierarchical preconditioner for an [`H2Matrix`] supporting both parallel leaf `BlockJacobi`
/// and `TwoLevelHierarchical` (leaf block-Jacobi + matrix-free $\mathcal{H}^2$ coarse Galerkin
/// skeleton solve).
///
/// Implements [`Preconditioner<T>`] with **zero warm-loop heap allocations (`alloc_count == 0`)**.
#[derive(Clone, Debug)]
pub struct H2Preconditioner<T: KernelScalar> {
    h2: H2Matrix<T>,
    leaf_factors: Vec<DenseBlockFactor<T>>,
    max_leaf_solve_req: StackReq,
    coarse: Option<CoarseLevelSolver<T>>,
    options: H2PrecondOptions,
}

impl<T: KernelScalar> H2Preconditioner<T> {
    /// Build an [`H2Preconditioner`] from an assembled [`H2Matrix`].
    ///
    /// # Errors
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if options
    /// are invalid, or propagates Cholesky/LU factorization or allocation errors.
    pub fn build(
        h2: &H2Matrix<T>,
        options: H2PrecondOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if !options.diag_shift.is_finite() {
            return Err(SolveError::InvalidOption {
                name: "diag_shift",
                requirement: "finite scalar",
            });
        }

        let n = h2.nrows();

        if n == 0 {
            return Ok(Self {
                h2: h2.clone(),
                leaf_factors: Vec::new(),
                max_leaf_solve_req: StackReq::EMPTY,
                coarse: None,
                options,
            });
        }

        // 1. Factor every diagonal leaf block D_{ll} in parallel via Executor.
        let num_leaves = h2.tree.leaves().len();
        let leaf_ids: Vec<usize> = (0..num_leaves).collect();
        let leaf_factors = factor_leaves_rec(&leaf_ids, h2, options, exec)?;

        let mut max_leaf_solve_req = StackReq::EMPTY;

        for fac in &leaf_factors {
            max_leaf_solve_req = max_leaf_solve_req.or(fac.solve_scratch_req(Executor::Seq));
        }

        // 2. Optionally assemble and factor the matrix-free coarse Galerkin operator
        //    `E_c = Z^H H Z` over the deepest coarse H^2 level with `rank_sum <= max_coarse_dim`.
        let coarse = match options.kind {
            H2PrecondKind::BlockJacobi => None,
            H2PrecondKind::TwoLevelHierarchical {
                max_coarse_dim,
                coarse_shift,
            } => {
                if !coarse_shift.is_finite() {
                    return Err(SolveError::InvalidOption {
                        name: "coarse_shift",
                        requirement: "finite scalar",
                    });
                }

                build_coarse_galerkin_solver(
                    h2,
                    max_coarse_dim,
                    coarse_shift,
                    options.force_lu,
                    exec,
                )?
            }
        };

        Ok(Self {
            h2: h2.clone(),
            leaf_factors,
            max_leaf_solve_req,
            coarse,
            options,
        })
    }

    /// Global operator dimension `N`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.h2.nrows()
    }

    /// Coarse Galerkin space dimension (`0` for `BlockJacobi`).
    #[inline]
    pub fn coarse_dim(&self) -> usize {
        self.coarse.as_ref().map_or(0, |c| c.coarse_dim)
    }

    /// Active preconditioner options.
    #[inline]
    pub fn options(&self) -> H2PrecondOptions {
        self.options
    }
}

impl<T: KernelScalar> Preconditioner<T> for H2Preconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.h2.nrows()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.h2.nrows();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let leaf_phase = if exec.lanes() <= 1 || self.leaf_factors.len() <= 1 {
            self.max_leaf_solve_req
        } else {
            exec.fission_scratch_req(self.max_leaf_solve_req)
        };

        let coarse_phase = if let Some(ref c) = self.coarse {
            let buf_len = match c.basis {
                CoarseBasisKind::H2Level { .. } => self.h2.total_row_hat,
                CoarseBasisKind::ClusterConstant { .. } => c.coarse_dim,
            };
            let hat_req = StackReq::new_aligned::<T>(buf_len, LANE_ALIGN);
            let c_solve = c.factor.solve_scratch_req(Executor::Seq);
            hat_req.and(c_solve)
        } else {
            StackReq::EMPTY
        };

        v_req.and(v_req).and(leaf_phase.or(coarse_phase))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.h2.nrows();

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

        if n == 0 {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;

        let perm = self.h2.tree.perm();
        let (r_perm, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r[perm[i]]);
        let (mut z_perm, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r_perm[i]);

        // 1. Parallel leaf diagonal block solves `z_perm = M_leaf^{-1} r_perm`.
        solve_leaves_rec(
            self.h2.tree.leaves(),
            &self.leaf_factors,
            0,
            &self.h2,
            trans,
            &mut z_perm,
            exec,
            stack,
        )?;

        // 2. Additive matrix-free coarse Galerkin correction `z_perm += Z E_c^{-1} Z^H r_perm`.
        if let Some(ref coarse) = self.coarse {
            match &coarse.basis {
                CoarseBasisKind::H2Level { level } => {
                    let hat_len = self.h2.total_row_hat;
                    let (mut hat_buf, stack) =
                        stack.make_aligned_with::<T>(hat_len, LANE_ALIGN, |_| T::ZERO);

                    self.h2
                        .upward_to_level_into(&r_perm, *level, &mut hat_buf, exec);

                    let c_range = self.h2.row_level_ranges[*level].clone();
                    coarse.factor.solve_vec_in_place(
                        trans,
                        VectorViewMut::from_slice(&mut hat_buf[c_range]),
                        Executor::Seq,
                        stack,
                    )?;

                    self.h2
                        .downward_from_level_add_into(*level, &mut hat_buf, &mut z_perm, exec);
                }
                CoarseBasisKind::ClusterConstant {
                    ranges,
                    inv_sqrt_len,
                } => {
                    let nc = coarse.coarse_dim;
                    let (mut c_vec, stack) =
                        stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);

                    for (k, (rng, &scale)) in ranges.iter().zip(inv_sqrt_len.iter()).enumerate() {
                        let mut sum = T::ZERO;

                        for &v in &r_perm[rng.clone()] {
                            sum += v;
                        }

                        c_vec[k] = sum.scale(T::Real::from_f64(scale));
                    }

                    coarse.factor.solve_vec_in_place(
                        trans,
                        VectorViewMut::from_slice(&mut c_vec),
                        Executor::Seq,
                        stack,
                    )?;

                    for (k, (rng, &scale)) in ranges.iter().zip(inv_sqrt_len.iter()).enumerate() {
                        let val = c_vec[k].scale(T::Real::from_f64(scale));

                        for slot in &mut z_perm[rng.clone()] {
                            *slot += val;
                        }
                    }
                }
            }
        }

        for (i, &orig) in perm.iter().enumerate() {
            z[orig] = z_perm[i];
        }

        Ok(())
    }
}

fn factor_leaves_rec<T: KernelScalar>(
    leaf_ids: &[usize],
    h2: &H2Matrix<T>,
    options: H2PrecondOptions,
    exec: Executor<'_>,
) -> Result<Vec<DenseBlockFactor<T>>, SolveError> {
    let count = leaf_ids.len();

    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count <= 4 {
        let mut out = Vec::with_capacity(count);

        for &leaf_id in leaf_ids {
            exec.check_cancelled()?;
            let diag_mat = find_diagonal_leaf_matrix(h2, leaf_id)?;
            out.push(DenseBlockFactor::factor(
                diag_mat,
                options.diag_shift,
                options.force_lu,
            )?);
        }

        return Ok(out);
    }

    let mid = count / 2;
    let (l_ids, r_ids) = leaf_ids.split_at(mid);

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| factor_leaves_rec(l_ids, h2, options, le),
        |re, _| factor_leaves_rec(r_ids, h2, options, re),
    );

    let mut out = res_l?;
    out.extend(res_r?);

    Ok(out)
}

fn find_diagonal_leaf_matrix<T: KernelScalar>(
    h2: &H2Matrix<T>,
    leaf_id: usize,
) -> Result<Mat<T>, SolveError> {
    let start = h2.near_by_row_ptrs[leaf_id];
    let end = h2.near_by_row_ptrs[leaf_id + 1];

    for &b_id in &h2.near_by_row_idx[start..end] {
        let blk = &h2.near_blocks[b_id];

        if blk.col_leaf == leaf_id {
            return Ok(blk.d.clone());
        }
    }

    let leaf_node = h2.tree.leaves()[leaf_id];
    let m = h2.tree.nodes()[leaf_node].len();
    let mut id = Mat::try_zeros(m, m)?;

    for i in 0..m {
        id[(i, i)] = T::ONE;
    }

    Ok(id)
}

fn build_coarse_galerkin_solver<T: KernelScalar>(
    h2: &H2Matrix<T>,
    max_coarse_dim: usize,
    coarse_shift: f64,
    force_lu: bool,
    exec: Executor<'_>,
) -> Result<Option<CoarseLevelSolver<T>>, SolveError> {
    if max_coarse_dim == 0 || h2.tree.num_levels() <= 1 {
        return Ok(None);
    }

    // Choose the deepest tree level whose total cluster rank is nonzero and <= max_coarse_dim.
    let mut chosen_h2: Option<(usize, usize)> = None;

    for (lvl, rng) in h2.row_level_ranges.iter().enumerate() {
        let dim = rng.len();

        if dim > 0 && dim <= max_coarse_dim {
            chosen_h2 = Some((lvl, dim));
        }
    }

    let n = h2.nrows();
    let perm = h2.tree.perm();

    if let Some((level, coarse_dim)) = chosen_h2 {
        let c_range = h2.row_level_ranges[level].clone();
        let mut e_coarse = Mat::try_zeros(coarse_dim, coarse_dim)?;
        let mut hat_buf = vec![T::ZERO; h2.total_row_hat];
        let mut z_perm = vec![T::ZERO; n];
        let mut z_orig = vec![T::ZERO; n];
        let mut hz_orig = vec![T::ZERO; n];
        let mut hz_perm = vec![T::ZERO; n];
        let mut ws = h2.create_workspace();

        for col in 0..coarse_dim {
            exec.check_cancelled()?;
            hat_buf.fill(T::ZERO);
            hat_buf[c_range.start + col] = T::ONE;

            z_perm.fill(T::ZERO);
            h2.downward_from_level_add_into(level, &mut hat_buf, &mut z_perm, exec);

            for (i, &orig) in perm.iter().enumerate() {
                z_orig[orig] = z_perm[i];
            }

            h2.apply_into(
                ConjTrans::NoTrans,
                VectorView::from_slice(&z_orig),
                VectorViewMut::from_slice(&mut hz_orig),
                Accum::Replace,
                T::ONE,
                &mut ws,
                exec,
            )?;

            for (i, &orig) in perm.iter().enumerate() {
                hz_perm[i] = hz_orig[orig];
            }

            hat_buf.fill(T::ZERO);
            h2.upward_to_level_into(&hz_perm, level, &mut hat_buf, exec);

            for row in 0..coarse_dim {
                e_coarse[(row, col)] = hat_buf[c_range.start + row];
            }
        }

        if h2.options().symmetric {
            symmetrize_hermitian(&mut e_coarse);
        }

        let factor = DenseBlockFactor::factor(e_coarse, coarse_shift, force_lu)?;

        return Ok(Some(CoarseLevelSolver {
            basis: CoarseBasisKind::H2Level { level },
            coarse_dim,
            factor,
        }));
    }

    // Fallback when every skeleton-active level exceeds `max_coarse_dim`: build piecewise-constant
    // cluster Galerkin coarse space at the deepest level with `num_clusters <= max_coarse_dim`.
    let mut chosen_lvl: Option<usize> = None;

    for (lvl, nodes_at_lvl) in h2.tree.levels().iter().enumerate() {
        if !nodes_at_lvl.is_empty() && nodes_at_lvl.len() <= max_coarse_dim {
            chosen_lvl = Some(lvl);
        }
    }

    let Some(lvl) = chosen_lvl else {
        return Ok(None);
    };

    let nodes = h2.tree.nodes();
    let ranges: Vec<core::ops::Range<usize>> = h2.tree.levels()[lvl]
        .iter()
        .map(|&idx| nodes[idx].range.clone())
        .collect();
    let inv_sqrt_len: Vec<f64> = ranges
        .iter()
        .map(|r| 1.0 / gemmstone_core::Elementary::sqrt((r.len().max(1)) as f64))
        .collect();
    let coarse_dim = ranges.len();

    let mut e_coarse = Mat::try_zeros(coarse_dim, coarse_dim)?;
    let mut z_orig = vec![T::ZERO; n];
    let mut hz_orig = vec![T::ZERO; n];
    let mut ws = h2.create_workspace();

    for col in 0..coarse_dim {
        exec.check_cancelled()?;
        z_orig.fill(T::ZERO);
        let col_scale = T::from_real(T::Real::from_f64(inv_sqrt_len[col]));

        for &orig in &perm[ranges[col].clone()] {
            z_orig[orig] = col_scale;
        }

        h2.apply_into(
            ConjTrans::NoTrans,
            VectorView::from_slice(&z_orig),
            VectorViewMut::from_slice(&mut hz_orig),
            Accum::Replace,
            T::ONE,
            &mut ws,
            exec,
        )?;

        for row in 0..coarse_dim {
            let mut sum = T::ZERO;

            for &orig in &perm[ranges[row].clone()] {
                sum += hz_orig[orig];
            }

            e_coarse[(row, col)] = sum.scale(T::Real::from_f64(inv_sqrt_len[row]));
        }
    }

    if h2.options().symmetric {
        symmetrize_hermitian(&mut e_coarse);
    }

    let factor = DenseBlockFactor::factor(e_coarse, coarse_shift, force_lu)?;

    Ok(Some(CoarseLevelSolver {
        basis: CoarseBasisKind::ClusterConstant {
            ranges,
            inv_sqrt_len,
        },
        coarse_dim,
        factor,
    }))
}

fn symmetrize_hermitian<T: KernelScalar>(mat: &mut Mat<T>) {
    let m = mat.nrows();
    let half = T::Real::from_f64(0.5);

    for c in 0..m {
        mat[(c, c)] = T::from_real(mat[(c, c)].real());

        for r in (c + 1)..m {
            let avg = (mat[(r, c)] + mat[(c, r)].conj()).scale(half);
            mat[(r, c)] = avg;
            mat[(c, r)] = avg.conj();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_leaves_rec<T: KernelScalar>(
    leaf_nodes: &[usize],
    leaf_factors: &[DenseBlockFactor<T>],
    base_perm_off: usize,
    h2: &H2Matrix<T>,
    trans: ConjTrans,
    z_perm: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let count = leaf_nodes.len();

    if count == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || count <= 2 {
        let nodes = h2.tree.nodes();

        for (&leaf_node_idx, fac) in leaf_nodes.iter().zip(leaf_factors.iter()) {
            exec.check_cancelled()?;
            let rng = &nodes[leaf_node_idx].range;
            let dst = &mut z_perm[(rng.start - base_perm_off)..(rng.end - base_perm_off)];
            fac.solve_vec_in_place(trans, VectorViewMut::from_slice(dst), Executor::Seq, stack)?;
        }

        return Ok(());
    }

    let mid = count / 2;
    let (l_leaves, r_leaves) = leaf_nodes.split_at(mid);
    let (l_facs, r_facs) = leaf_factors.split_at(mid);
    let split_off = h2.tree.nodes()[r_leaves[0]].range.start - base_perm_off;
    let (l_z, r_z) = z_perm.split_at_mut(split_off);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| solve_leaves_rec(l_leaves, l_facs, base_perm_off, h2, trans, l_z, le, ls),
        |re, rs| {
            solve_leaves_rec(
                r_leaves,
                r_facs,
                base_perm_off + split_off,
                h2,
                trans,
                r_z,
                re,
                rs,
            )
        },
    );

    res_l?;
    res_r
}
