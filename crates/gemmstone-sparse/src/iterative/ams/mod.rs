//! Hiptmair–Xu Auxiliary-Space Maxwell Preconditioner (`AMS`) for 3D `H(curl)` FEM systems.
//!
//! Preconditions symmetric positive (semi-)definite lowest-order Nédélec edge-element
//! curl-curl plus mass systems
//!
//! `A E = (∇ × μ⁻¹ ∇ × + β I) E = J`
//!
//! using the Hiptmair–Xu (SIAM J. Numer. Anal., 2007) regular decomposition
//! `V_h(curl) = V_h^high + G S_h + Π (S_h)³`, where `G ∈ ℝ^{n_edges × n_nodes}` is the
//! discrete gradient (edge-to-node incidence) matrix and `Π_x, Π_y, Π_z ∈ ℝ^{n_edges × n_nodes}`
//! are the componentwise Nédélec–nodal Piola interpolation matrices.
//!
//! All four auxiliary scalar Poisson operators (`A_φ = Gᵀ A G` and `A_{v,c} = Π_cᵀ A Π_c`)
//! are solved in `FP64` by either exact [`SparseCholesky`] (when active dimension is at most
//! [`AmsOptions::direct_coarse_limit`]) or a strictly symmetric `FP64` smoothed-aggregation
//! variational Galerkin AMG V-cycle. Both [`AmsCycle::SymmetricMultiplicative`] and
//! [`AmsCycle::Additive`] are unconditionally symmetric positive definite for any SPD `A`
//! and perform **zero per-apply heap allocations** using caller-supplied [`MemStack`] scratch.
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use crate::cholesky::SparseCholesky;
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::iterative::AmgOptions;
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, ConjTrans, Executor, Factorization, LANE_ALIGN, MemBuffer, MemStack, Preconditioner,
    Scratch, SolveError, StackReq, VectorView, VectorViewMut,
};

const UNASSIGNED: usize = usize::MAX;

/// Subspace composition schedule for [`AmsPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AmsCycle {
    /// Symmetric multiplicative Hiptmair–Xu cycle (`0-2(add)-1-2(add)-0ᵀ`):
    /// forward edge Gauss–Seidel pre-smoothing, damped parallel additive vector Poisson
    /// correction (`ω_v Σ_c Π_c B_{v,c} Π_cᵀ`), centered scalar potential correction (`φ`),
    /// mirrored damped parallel additive vector Poisson correction, and backward edge
    /// Gauss–Seidel post-smoothing.
    ///
    /// Performs only `3` fine-grid residual SpMVs (or `1` in zero-beta mode) while running
    /// all active vector Poisson solves concurrently via [`Executor`]. Automatic edge-axis
    /// overlap damping guarantees unconditional symmetric positive definiteness for any SPD
    /// matrix `A` on both axis-aligned Cartesian and arbitrary unstructured 3D meshes, while
    /// placing the `O(1/β)`-scaled scalar potential solve once at the center to minimize
    /// cancellation roundoff for small `β`.
    #[default]
    SymmetricMultiplicative,
    /// Additive Hiptmair–Xu cycle:
    /// `B_AMS = S_edge + G B_φ Gᵀ + Σ_{c ∈ {x, y, z}} Π_c B_{v,c} Π_cᵀ`.
    ///
    /// Unconditionally symmetric positive definite and parallelizable across auxiliary
    /// subspaces via [`Executor`].
    Additive,
}

/// Configuration options for [`AmsPreconditioner::build`],
/// [`AmsPreconditioner::build_with_executor`], [`AmsPreconditioner::build_with_pi`], and
/// [`AmsPreconditioner::build_with_pi_and_executor`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmsOptions {
    /// Subspace composition schedule (`SymmetricMultiplicative` or `Additive`, default
    /// [`AmsCycle::SymmetricMultiplicative`]).
    pub cycle: AmsCycle,
    /// Number of edge-space Gauss–Seidel smoothing sweeps on `A` (default `1`).
    ///
    /// In [`AmsCycle::SymmetricMultiplicative`], applies `smoother_sweeps` forward sweeps
    /// before and `smoother_sweeps` backward sweeps after the auxiliary subspace corrections.
    /// In [`AmsCycle::Additive`], applies `smoother_sweeps` symmetric (forward + backward)
    /// Gauss–Seidel sweeps.
    pub smoother_sweeps: usize,
    /// Algebraic multigrid parameters for the auxiliary scalar Poisson hierarchies
    /// `B_φ`, `B_{v,x}`, `B_{v,y}`, and `B_{v,z}` (default
    /// `AmgOptions::default().with_pre_post_sweeps(1)`, giving `1` forward pre-sweep +
    /// `1` backward post-sweep per auxiliary AMG level).
    pub amg_options: AmgOptions,
    /// Use exact `FP64` [`SparseCholesky`] directly (single-level) for any auxiliary subspace
    /// whose active dimension is at most `direct_coarse_limit` (default `256`).
    ///
    /// Set to `0` to always build the multi-level auxiliary AMG hierarchy configured by
    /// `amg_options`.
    pub direct_coarse_limit: usize,
    /// Skip constructing and solving the scalar potential subspace `A_φ = Gᵀ A G` when
    /// `β = 0` (default `false`; near-zero `A_φ` is also detected automatically).
    pub zero_beta_mode: bool,
}

impl Default for AmsOptions {
    fn default() -> Self {
        Self {
            cycle: AmsCycle::SymmetricMultiplicative,
            smoother_sweeps: 1,
            amg_options: AmgOptions::default().with_pre_post_sweeps(1),
            direct_coarse_limit: 256,
            zero_beta_mode: false,
        }
    }
}

impl AmsOptions {
    /// Return a copy with `cycle` updated.
    #[inline]
    pub fn with_cycle(mut self, cycle: AmsCycle) -> Self {
        self.cycle = cycle;
        self
    }

    /// Return a copy with `smoother_sweeps` updated.
    #[inline]
    pub fn with_smoother_sweeps(mut self, smoother_sweeps: usize) -> Self {
        self.smoother_sweeps = smoother_sweeps;
        self
    }

    /// Return a copy with `amg_options` updated.
    #[inline]
    pub fn with_amg_options(mut self, amg_options: AmgOptions) -> Self {
        self.amg_options = amg_options;
        self
    }

    /// Return a copy with `direct_coarse_limit` updated.
    #[inline]
    pub fn with_direct_coarse_limit(mut self, direct_coarse_limit: usize) -> Self {
        self.direct_coarse_limit = direct_coarse_limit;
        self
    }

    /// Return a copy with `zero_beta_mode` updated.
    #[inline]
    pub fn with_zero_beta_mode(mut self, zero_beta_mode: bool) -> Self {
        self.zero_beta_mode = zero_beta_mode;
        self
    }

    /// Validate all AMS configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `smoother_sweeps == 0` or if
    /// [`AmgOptions::validate`] rejects `amg_options`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.smoother_sweeps == 0 {
            return Err(SolveError::InvalidOption {
                name: "smoother_sweeps",
                requirement: "at least one",
            });
        }

        self.amg_options.validate()
    }
}

/// Structural diagnostics for a constructed [`AmsPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmsStats {
    /// Number of fine-grid `H(curl)` edge unknowns (`A.nrows()`).
    pub num_edges: usize,
    /// Number of auxiliary scalar nodal unknowns (`discrete_grad.ncols()`).
    pub num_nodes: usize,
    /// Whether the scalar potential subspace `G B_φ Gᵀ` is active.
    pub has_potential_subspace: bool,
    /// Number of multigrid levels in the scalar potential solver (`0` if inactive, `1` if direct).
    pub potential_amg_levels: usize,
    /// Number of multigrid levels in each vector Poisson solver `[x, y, z]` (`0` if inactive,
    /// `1` if direct).
    pub vector_amg_levels: [usize; 3],
}

#[derive(Clone, Debug)]
enum CoarseDirectSolver {
    Full(SparseCholesky<f64, usize>),
    Pinned {
        chol: SparseCholesky<f64, usize>,
        kept: Vec<usize>,
    },
    SgsFallback {
        a_csr: CompressedMat<f64, usize>,
        inv_diag: Vec<f64>,
        sweeps: usize,
    },
}

impl CoarseDirectSolver {
    fn build(
        mat: &CompressedMat<f64, usize>,
        allow_cholesky: bool,
        fallback_sweeps: usize,
    ) -> Result<Self, SolveError> {
        let n = mat.nrows();

        if n == 0 || !allow_cholesky {
            let inv_diag = compute_inv_diag(mat)?;
            return Ok(Self::SgsFallback {
                a_csr: mat.clone(),
                inv_diag,
                sweeps: fallback_sweeps,
            });
        }

        // Tier 1: Unshifted exact sparse Cholesky for strictly SPD auxiliary matrices.
        let csc = mat.to_csc()?;
        if let Ok(chol) = SparseCholesky::new(csc.as_view()) {
            return Ok(Self::Full(chol));
        }

        // Tier 2: Exact pinned-component Cholesky Q (Qᵀ A Q)⁻¹ Qᵀ for floating Neumann
        // components with constant nullspace (e.g. PMC natural boundary scalar Laplacian).
        if let Some(kept) = detect_pinned_kept_nodes(mat)
            && !kept.is_empty()
            && kept.len() < n
        {
            let sub_csc = extract_principal_submatrix_csc(mat, &kept)?;
            if let Ok(chol) = SparseCholesky::new(sub_csc.as_view()) {
                return Ok(Self::Pinned { chol, kept });
            }
        }

        // Tier 3: Progressive tiny diagonal shift ladder for semi-definite Galerkin spaces
        // (such as checkerboard nullspaces in Π_cᵀ A Π_c on natural-BC hexahedral meshes).
        for tau in [1e-8_f64, 1e-7, 1e-6] {
            let shifted_csc = add_relative_diagonal_shift_csc(mat, tau)?;
            if let Ok(chol) = SparseCholesky::new(shifted_csc.as_view()) {
                return Ok(Self::Full(chol));
            }
        }

        // Tier 4: Symmetric Gauss–Seidel fallback.
        let inv_diag = compute_inv_diag(mat)?;
        Ok(Self::SgsFallback {
            a_csr: mat.clone(),
            inv_diag,
            sweeps: fallback_sweeps,
        })
    }

    fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        match self {
            Self::Full(chol) => chol.solve_scratch_req(1, exec),
            Self::Pinned { chol, kept } => StackReq::new_aligned::<f64>(kept.len(), LANE_ALIGN)
                .and(chol.solve_scratch_req(1, exec)),
            Self::SgsFallback { .. } => StackReq::EMPTY,
        }
    }

    fn solve(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match self {
            Self::Full(chol) => {
                x.copy_from_slice(rhs);
                chol.solve_vec_in_place(VectorViewMut::from_slice(x), exec, Scratch::Fixed(stack))
            }
            Self::Pinned { chol, kept } => {
                x.fill(0.0);
                let (mut sub, stack) =
                    stack.make_aligned_with::<f64>(kept.len(), LANE_ALIGN, |k| rhs[kept[k]]);
                chol.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut sub),
                    exec,
                    Scratch::Fixed(stack),
                )?;

                for (k, &idx) in kept.iter().enumerate() {
                    x[idx] = sub[k];
                }

                Ok(())
            }
            Self::SgsFallback {
                a_csr,
                inv_diag,
                sweeps,
            } => {
                x.fill(0.0);
                sgs_smooth_csr(a_csr.as_view(), inv_diag, rhs, x, *sweeps, exec)
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Amg64Level {
    a_csr: CompressedMat<f64, usize>,
    inv_diag: Vec<f64>,
    p_csr: CompressedMat<f64, usize>,
    pt_csr: CompressedMat<f64, usize>,
    n_coarse: usize,
}

#[derive(Clone, Debug)]
struct ScalarAmg64 {
    levels: Vec<Amg64Level>,
    coarse_solver: CoarseDirectSolver,
    pre_post_sweeps: usize,
}

impl ScalarAmg64 {
    fn build(
        fine_csr: CompressedMat<f64, usize>,
        options: AmgOptions,
        effective_max_coarse: usize,
    ) -> Result<Self, SolveError> {
        let mut cur = fine_csr;
        let mut cur_inv_diag = compute_inv_diag(&cur)?;
        let mut levels = Vec::new();
        let theta = f64::from(options.strength_threshold);
        let coarse_scale = f64::from(options.coarse_scale);

        while cur.nrows() > effective_max_coarse && levels.len() < options.max_levels {
            let n = cur.nrows();
            let (agg_of, n_coarse) = build_ruge_stuben_aggregates(&cur, theta);

            if n_coarse == 0 || n_coarse >= n.saturating_sub(n / 5).max(1) {
                break;
            }

            let rho_est = estimate_d_inv_a_spectral_radius(&cur, &cur_inv_diag);
            let omega = if rho_est > 0.0 {
                (4.0 / (3.0 * rho_est)).min(1.0)
            } else {
                0.0
            };

            let Ok(p_csr) = build_sa_prolongator(&cur, &cur_inv_diag, &agg_of, n_coarse, omega)
            else {
                break;
            };
            let Ok(pt_csr) = transpose_csr(&p_csr) else {
                break;
            };
            let Ok((mut next, _)) = galerkin_triple_product(&p_csr, &pt_csr, &cur) else {
                break;
            };

            if (coarse_scale - 1.0).abs() > 0.0 {
                let Ok(scaled) = scale_csr(&next, coarse_scale) else {
                    break;
                };
                next = scaled;
            }

            let Ok(next_inv_diag) = compute_inv_diag(&next) else {
                break;
            };

            levels.push(Amg64Level {
                a_csr: cur,
                inv_diag: cur_inv_diag,
                p_csr,
                pt_csr,
                n_coarse,
            });
            cur = next;
            cur_inv_diag = next_inv_diag;
        }

        let allow_chol = cur.nrows() <= options.coarse_cholesky_limit;
        let coarse_solver =
            CoarseDirectSolver::build(&cur, allow_chol, options.coarse_smoother_sweeps)?;

        Ok(Self {
            levels,
            coarse_solver,
            pre_post_sweeps: options.pre_post_sweeps,
        })
    }

    #[inline]
    fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let mut req = self.coarse_solver.scratch_req(exec);

        for level in self.levels.iter().rev() {
            let coarse_vec = StackReq::new_aligned::<f64>(level.n_coarse, LANE_ALIGN);
            let fine_res = StackReq::new_aligned::<f64>(level.a_csr.nrows(), LANE_ALIGN);
            req = coarse_vec.and(coarse_vec).and(fine_res.or(req));
        }

        req
    }

    fn v_cycle(
        &self,
        lvl: usize,
        rhs: &[f64],
        x: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        x.fill(0.0);

        let Some(level) = self.levels.get(lvl) else {
            return self.coarse_solver.solve(rhs, x, exec, stack);
        };

        // Strictly symmetric V-cycle: forward GS pre-smoothing `M_L = (D + L)⁻¹` mirrored by
        // backward GS post-smoothing `M_U = (D + U)⁻¹ = M_Lᵀ` halves per-level smoothing sweeps
        // (`2 * pre_post_sweeps` total sweeps) while preserving exact SPD symmetry by induction.
        gs_forward_csr(
            level.a_csr.as_view(),
            &level.inv_diag,
            rhs,
            x,
            self.pre_post_sweeps,
            exec,
        )?;

        let nc = level.n_coarse;
        let (mut coarse_rhs, stack) = stack.make_aligned_with::<f64>(nc, LANE_ALIGN, |_| 0.0);
        let (mut coarse_sol, stack) = stack.make_aligned_with::<f64>(nc, LANE_ALIGN, |_| 0.0);

        {
            let (mut res, _) = stack.make_aligned_with::<f64>(rhs.len(), LANE_ALIGN, |i| rhs[i]);
            spmv_with_executor(
                level.a_csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x),
                VectorViewMut::from_slice(&mut res),
                Accum::Add,
                -1.0,
                exec,
            )?;
            spmv_with_executor(
                level.pt_csr.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&res),
                VectorViewMut::from_slice(&mut coarse_rhs),
                Accum::Replace,
                1.0,
                exec,
            )?;
        }

        self.v_cycle(lvl + 1, &coarse_rhs, &mut coarse_sol, exec, stack)?;

        spmv_with_executor(
            level.p_csr.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&coarse_sol),
            VectorViewMut::from_slice(x),
            Accum::Add,
            1.0,
            exec,
        )?;

        gs_backward_csr(
            level.a_csr.as_view(),
            &level.inv_diag,
            rhs,
            x,
            self.pre_post_sweeps,
            exec,
        )
    }
}

#[derive(Clone, Debug)]
enum AuxSolver {
    Direct(CoarseDirectSolver),
    Amg(ScalarAmg64),
}

impl AuxSolver {
    fn build(a_sub: CompressedMat<f64, usize>, options: AmsOptions) -> Result<Self, SolveError> {
        let n = a_sub.nrows();

        if n <= options.direct_coarse_limit {
            let direct = CoarseDirectSolver::build(
                &a_sub,
                true,
                options.amg_options.coarse_smoother_sweeps,
            )?;
            return Ok(Self::Direct(direct));
        }

        let effective_max_coarse = if options.direct_coarse_limit > 0 {
            options
                .amg_options
                .max_coarse_size
                .min(options.direct_coarse_limit)
        } else {
            options.amg_options.max_coarse_size
        };

        let amg = ScalarAmg64::build(a_sub, options.amg_options, effective_max_coarse)?;
        Ok(Self::Amg(amg))
    }

    #[inline]
    fn num_levels(&self) -> usize {
        match self {
            Self::Direct(_) => 1,
            Self::Amg(amg) => amg.num_levels(),
        }
    }

    fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        match self {
            Self::Direct(direct) => direct.scratch_req(exec),
            Self::Amg(amg) => amg.scratch_req(exec),
        }
    }

    fn solve(
        &self,
        rhs: &[f64],
        x: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match self {
            Self::Direct(direct) => direct.solve(rhs, x, exec, stack),
            Self::Amg(amg) => amg.v_cycle(0, rhs, x, exec, stack),
        }
    }
}

#[derive(Clone, Debug)]
struct AuxSubspace {
    p_csr: CompressedMat<f64, usize>,
    pt_csr: CompressedMat<f64, usize>,
    solver: AuxSolver,
}

impl AuxSubspace {
    fn build(
        a_csr: &CompressedMat<f64, usize>,
        p_csr: CompressedMat<f64, usize>,
        options: AmsOptions,
    ) -> Result<Option<Self>, SolveError> {
        let n_nodes = p_csr.ncols();

        if n_nodes == 0 || p_csr.nnz() == 0 {
            return Ok(None);
        }

        let pt_csr = transpose_csr(&p_csr)?;
        let (a_sub, max_abs_diag) = galerkin_triple_product(&p_csr, &pt_csr, a_csr)?;
        let diag = extract_diag(&a_sub);
        let d_max = diag.iter().copied().fold(0.0_f64, f64::max);

        if d_max <= 0.0 || d_max <= 1e-13 * max_abs_diag {
            return Ok(None);
        }

        let active_tol = 1e-15 * d_max;
        let active_nodes: Vec<usize> = diag
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d > active_tol).then_some(i))
            .collect();

        if active_nodes.is_empty() {
            return Ok(None);
        }

        let (p_act, pt_act, a_act) = if active_nodes.len() == n_nodes {
            (p_csr, pt_csr, a_sub)
        } else {
            let p_red = restrict_csr_columns(&p_csr, &active_nodes)?;
            let pt_red = transpose_csr(&p_red)?;
            let a_red = extract_principal_submatrix_csr(&a_sub, &active_nodes)?;
            (p_red, pt_red, a_red)
        };

        let solver = AuxSolver::build(a_act, options)?;
        Ok(Some(Self {
            p_csr: p_act,
            pt_csr: pt_act,
            solver,
        }))
    }

    #[inline]
    fn dim(&self) -> usize {
        self.pt_csr.nrows()
    }

    #[inline]
    fn num_levels(&self) -> usize {
        self.solver.num_levels()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let sub_vec = StackReq::new_aligned::<f64>(self.dim(), LANE_ALIGN);
        sub_vec.and(sub_vec).and(self.solver.scratch_req(exec))
    }

    fn solve_only_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        StackReq::new_aligned::<f64>(self.dim(), LANE_ALIGN).and(self.solver.scratch_req(exec))
    }

    /// Accumulate `x += P B Pᵀ res_edge` using caller scratch with zero heap allocations.
    fn apply_correction(
        &self,
        res_edge: &[f64],
        x: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_correction_scaled(res_edge, x, 1.0, exec, stack)
    }

    /// Accumulate `x += alpha * P B Pᵀ res_edge` using caller scratch with zero heap allocations.
    fn apply_correction_scaled(
        &self,
        res_edge: &[f64],
        x: &mut [f64],
        alpha: f64,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let m = self.dim();
        let (mut rhs_sub, stack) = stack.make_aligned_with::<f64>(m, LANE_ALIGN, |_| 0.0);
        let (mut sol_sub, stack) = stack.make_aligned_with::<f64>(m, LANE_ALIGN, |_| 0.0);

        spmv_with_executor(
            self.pt_csr.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(res_edge),
            VectorViewMut::from_slice(&mut rhs_sub),
            Accum::Replace,
            1.0,
            exec,
        )?;

        self.solver.solve(&rhs_sub, &mut sol_sub, exec, stack)?;

        spmv_with_executor(
            self.p_csr.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&sol_sub),
            VectorViewMut::from_slice(x),
            Accum::Add,
            alpha,
            exec,
        )
    }

    /// Compute `sol_sub = B Pᵀ r` without prolongating back to edge space.
    fn restrict_and_solve(
        &self,
        r_edge: &[f64],
        sol_sub: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let m = self.dim();
        let (mut rhs_sub, stack) = stack.make_aligned_with::<f64>(m, LANE_ALIGN, |_| 0.0);

        spmv_with_executor(
            self.pt_csr.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(r_edge),
            VectorViewMut::from_slice(&mut rhs_sub),
            Accum::Replace,
            1.0,
            exec,
        )?;

        self.solver.solve(&rhs_sub, sol_sub, exec, stack)
    }
}

mod ops;
mod preconditioner;

use ops::*;
pub use preconditioner::AmsPreconditioner;
