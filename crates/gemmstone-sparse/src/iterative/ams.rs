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

/// Hiptmair–Xu Auxiliary-Space Maxwell Preconditioner (`AMS`) for 3D `H(curl)` FEM operators.
///
/// Implements [`Preconditioner<f64>`] with exact symmetry (`apply` and `apply_trans` coincide
/// for `NoTrans`, `Trans`, and `ConjTrans`) and zero per-apply heap allocations.
#[derive(Clone, Debug)]
pub struct AmsPreconditioner {
    a_csr: CompressedMat<f64, usize>,
    a_inv_diag: Vec<f64>,
    potential: Option<AuxSubspace>,
    vector: [Option<AuxSubspace>; 3],
    vector_damping: f64,
    num_nodes: usize,
    options: AmsOptions,
}

impl AmsPreconditioner {
    /// Construct an [`AmsPreconditioner`] from the edge-space curl-curl + mass operator `a`,
    /// discrete gradient incidence matrix `discrete_grad`, and 3D mesh vertex coordinates
    /// `node_coords`.
    ///
    /// Automatically builds the componentwise Nédélec vector interpolation operators
    /// `Π_x`, `Π_y`, and `Π_z` from `discrete_grad` and `node_coords`. For meshes with
    /// eliminated homogeneous Dirichlet boundary nodes where edges touch boundary vertices
    /// absent from `node_coords`, prefer [`Self::build_with_pi`] with exact `Π_x, Π_y, Π_z`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
    /// `discrete_grad.nrows() != a.nrows()` or `node_coords.len() != discrete_grad.ncols()`,
    /// [`SolveError::NonFinite`] if `a`, `discrete_grad`, or `node_coords` contains a non-finite
    /// value, or [`SolveError::OutOfRange`] if diagonal inversion or Galerkin assembly overflows.
    pub fn build<I: SparseIndex>(
        a: CompressedView<'_, f64, I>,
        discrete_grad: CompressedView<'_, f64, I>,
        node_coords: &[[f64; 3]],
        options: AmsOptions,
    ) -> Result<Self, SolveError> {
        Self::build_with_executor(a, discrete_grad, node_coords, options, Executor::Seq)
    }

    /// Construct an [`AmsPreconditioner`] using an explicit [`Executor`] to assemble the four
    /// independent auxiliary scalar Poisson hierarchies (`A_φ`, `A_{v,x}`, `A_{v,y}`, `A_{v,z}`)
    /// concurrently when `exec.lanes() > 1`.
    ///
    /// Automatically builds the componentwise Nédélec vector interpolation operators
    /// `Π_x`, `Π_y`, and `Π_z` from `discrete_grad` and `node_coords`. Results are deterministic
    /// and bit-identical to [`Self::build`] on [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
    /// [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
    /// `discrete_grad.nrows() != a.nrows()` or `node_coords.len() != discrete_grad.ncols()`,
    /// [`SolveError::NonFinite`] if `a`, `discrete_grad`, or `node_coords` contains a non-finite
    /// value, or [`SolveError::OutOfRange`] if diagonal inversion or Galerkin assembly overflows.
    pub fn build_with_executor<I: SparseIndex>(
        a: CompressedView<'_, f64, I>,
        discrete_grad: CompressedView<'_, f64, I>,
        node_coords: &[[f64; 3]],
        options: AmsOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        validate_a_and_grad(a, discrete_grad)?;

        let n_nodes = discrete_grad.ncols();
        if node_coords.len() != n_nodes {
            return Err(SolveError::DimensionMismatch {
                expected: (n_nodes, 3),
                actual: (node_coords.len(), 3),
            });
        }

        if node_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        {
            return Err(SolveError::NonFinite);
        }

        let a_csr = to_usize_csr(a)?;
        let g_csr = to_usize_csr(discrete_grad)?;
        let pi_csr = build_pi_from_grad_and_coords(&g_csr, node_coords)?;

        Self::assemble_from_csr(a_csr, g_csr, pi_csr, options, exec)
    }

    /// Construct an [`AmsPreconditioner`] with caller-supplied componentwise vector
    /// interpolation matrices `pi = [Π_x, Π_y, Π_z]`.
    ///
    /// This constructor supports exact homogeneous PEC Dirichlet boundary eliminations where
    /// interior edges adjacent to `∂Ω` carry only their interior node column in `discrete_grad`
    /// and `pi`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
    /// `discrete_grad` or any `pi[c]` does not have shape `(a.nrows(), discrete_grad.ncols())`,
    /// [`SolveError::NonFinite`] if any matrix contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if diagonal inversion or Galerkin assembly overflows.
    pub fn build_with_pi<I: SparseIndex>(
        a: CompressedView<'_, f64, I>,
        discrete_grad: CompressedView<'_, f64, I>,
        pi: [CompressedView<'_, f64, I>; 3],
        options: AmsOptions,
    ) -> Result<Self, SolveError> {
        Self::build_with_pi_and_executor(a, discrete_grad, pi, options, Executor::Seq)
    }

    /// Construct an [`AmsPreconditioner`] with caller-supplied componentwise vector
    /// interpolation matrices `pi = [Π_x, Π_y, Π_z]` and an explicit [`Executor`] to assemble
    /// the four independent auxiliary scalar Poisson hierarchies (`A_φ`, `A_{v,x}`, `A_{v,y}`,
    /// `A_{v,z}`) concurrently when `exec.lanes() > 1`.
    ///
    /// Results are deterministic and bit-identical to [`Self::build_with_pi`] on
    /// [`Executor::Seq`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled via `exec`,
    /// [`SolveError::InvalidOption`] if `options` fails validation,
    /// [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`] if
    /// `discrete_grad` or any `pi[c]` does not have shape `(a.nrows(), discrete_grad.ncols())`,
    /// [`SolveError::NonFinite`] if any matrix contains a non-finite entry, or
    /// [`SolveError::OutOfRange`] if diagonal inversion or Galerkin assembly overflows.
    pub fn build_with_pi_and_executor<I: SparseIndex>(
        a: CompressedView<'_, f64, I>,
        discrete_grad: CompressedView<'_, f64, I>,
        pi: [CompressedView<'_, f64, I>; 3],
        options: AmsOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;
        validate_a_and_grad(a, discrete_grad)?;

        let n_edges = a.nrows();
        let n_nodes = discrete_grad.ncols();

        for p in &pi {
            if p.nrows() != n_edges || p.ncols() != n_nodes {
                return Err(SolveError::DimensionMismatch {
                    expected: (n_edges, n_nodes),
                    actual: (p.nrows(), p.ncols()),
                });
            }

            if p.values().iter().any(|v| !v.is_finite()) {
                return Err(SolveError::NonFinite);
            }
        }

        let a_csr = to_usize_csr(a)?;
        let g_csr = to_usize_csr(discrete_grad)?;
        let pi_csr = [
            to_usize_csr(pi[0])?,
            to_usize_csr(pi[1])?,
            to_usize_csr(pi[2])?,
        ];

        Self::assemble_from_csr(a_csr, g_csr, pi_csr, options, exec)
    }

    fn assemble_from_csr(
        a_csr: CompressedMat<f64, usize>,
        g_csr: CompressedMat<f64, usize>,
        pi_csr: [CompressedMat<f64, usize>; 3],
        options: AmsOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        let num_nodes = g_csr.ncols();
        let a_inv_diag = compute_inv_diag(&a_csr)?;
        let [px, py, pz] = pi_csr;

        let (potential, vector) = if exec.lanes() > 1 {
            let mut scratch = MemBuffer::new(exec.fission_scratch_req(StackReq::EMPTY));
            let stack = MemStack::new(&mut scratch);

            let ((res_pot, res_vx), (res_vy, res_vz)) = exec.join(
                stack,
                |le, ls| {
                    le.join(
                        ls,
                        |e, _| {
                            e.check_cancelled()?;

                            if options.zero_beta_mode {
                                Ok(None)
                            } else {
                                AuxSubspace::build(&a_csr, g_csr, options)
                            }
                        },
                        |e, _| {
                            e.check_cancelled()?;
                            AuxSubspace::build(&a_csr, px, options)
                        },
                    )
                },
                |re, rs| {
                    re.join(
                        rs,
                        |e, _| {
                            e.check_cancelled()?;
                            AuxSubspace::build(&a_csr, py, options)
                        },
                        |e, _| {
                            e.check_cancelled()?;
                            AuxSubspace::build(&a_csr, pz, options)
                        },
                    )
                },
            );

            (res_pot?, [res_vx?, res_vy?, res_vz?])
        } else {
            let potential = if options.zero_beta_mode {
                None
            } else {
                exec.check_cancelled()?;
                AuxSubspace::build(&a_csr, g_csr, options)?
            };

            exec.check_cancelled()?;
            let vx = AuxSubspace::build(&a_csr, px, options)?;

            exec.check_cancelled()?;
            let vy = AuxSubspace::build(&a_csr, py, options)?;

            exec.check_cancelled()?;
            let vz = AuxSubspace::build(&a_csr, pz, options)?;

            (potential, [vx, vy, vz])
        };

        // Detect maximum per-edge coordinate-axis overlap across active Π_x, Π_y, Π_z in O(nnz)
        // to select an unconditionally SPD damping factor `ω_v` for the parallel additive vector
        // Poisson stage `B_vec = ω_v Σ_c Π_c B_{v,c} Π_cᵀ`:
        // - `<= 1` active axis: `ω_v = 1.0` (`B_vec ⪯ A⁻¹`).
        // - Disjoint edge supports (`max_axis_overlap <= 1`, e.g. Cartesian/hexahedral meshes):
        //   active spectrum of `Σ_c Π_c A_{v,c}⁻¹ Π_cᵀ A` lies in `[1, 2]` with global upper bound
        //   `<= active_vec_count <= 3`; `ω_v = 2/3` is Chebyshev-optimal on `[1, 2]` and satisfies
        //   `3 * ω_v <= 2` so `0 ⪯ B_vec ⪯ 2 A⁻¹` unconditionally.
        // - Overlapping edge supports (`max_axis_overlap >= 2`, e.g. unstructured tetrahedral or
        //   rotated meshes): spectrum can reach `active_vec_count <= 3`, so `ω_v = 0.5` is
        //   Chebyshev-optimal on `[1, 3]` and guarantees `0 ⪯ B_vec ⪯ 1.5 A⁻¹ ≺ 2 A⁻¹`.
        let n_edges = a_csr.nrows();
        let mut edge_axis_count = vec![0u8; n_edges];
        let mut active_vec_count = 0usize;

        for sub in vector.iter().flatten() {
            active_vec_count += 1;
            let p_view = sub.p_csr.as_view();

            for (e, count_e) in edge_axis_count.iter_mut().enumerate() {
                let (_, vals) = p_view.lane(e);
                if vals.iter().any(|&v| v != 0.0) {
                    *count_e += 1;
                }
            }
        }

        let max_axis_overlap = edge_axis_count.into_iter().max().unwrap_or(0) as usize;
        let vector_damping = if active_vec_count <= 1 {
            1.0
        } else if max_axis_overlap <= 1 {
            2.0 / 3.0
        } else {
            0.5
        };

        Ok(Self {
            a_csr,
            a_inv_diag,
            potential,
            vector,
            vector_damping,
            num_nodes,
            options,
        })
    }

    /// Fine-grid `H(curl)` operator dimension (`num_edges`).
    #[inline]
    pub fn dim(&self) -> usize {
        self.a_csr.nrows()
    }

    /// Active options used to construct this preconditioner.
    #[inline]
    pub fn options(&self) -> AmsOptions {
        self.options
    }

    /// Structural and multigrid-level diagnostics for this preconditioner.
    pub fn stats(&self) -> AmsStats {
        let potential_amg_levels = self.potential.as_ref().map_or(0, AuxSubspace::num_levels);
        let vector_amg_levels = [
            self.vector[0].as_ref().map_or(0, AuxSubspace::num_levels),
            self.vector[1].as_ref().map_or(0, AuxSubspace::num_levels),
            self.vector[2].as_ref().map_or(0, AuxSubspace::num_levels),
        ];

        AmsStats {
            num_edges: self.dim(),
            num_nodes: self.num_nodes,
            has_potential_subspace: self.potential.is_some(),
            potential_amg_levels,
            vector_amg_levels,
        }
    }

    /// Transient scratch required by [`Preconditioner::apply`] and
    /// [`Preconditioner::apply_trans`].
    pub fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        <Self as Preconditioner<f64>>::apply_scratch_req(self, exec)
    }

    fn max_subspace_apply_req(&self, exec: Executor<'_>) -> StackReq {
        let mut req = self
            .potential
            .as_ref()
            .map_or(StackReq::EMPTY, |sub| sub.apply_scratch_req(exec));

        for sub in self.vector.iter().flatten() {
            req = req.or(sub.apply_scratch_req(exec));
        }

        req
    }

    fn vector_block_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let mut count = 0usize;
        let mut total_dim = 0usize;
        let mut max_seq = StackReq::EMPTY;
        let mut per_lane = StackReq::EMPTY;

        for sub in self.vector.iter().flatten() {
            count += 1;
            total_dim += sub.dim();
            max_seq = max_seq.or(sub.apply_scratch_req(exec));
            per_lane = per_lane.or(sub.solve_only_scratch_req(Executor::Seq));
        }

        if exec.lanes() > 1 && count > 1 && total_dim > 0 {
            StackReq::new_aligned::<f64>(total_dim, LANE_ALIGN)
                .and(exec.fission_scratch_req(per_lane))
        } else {
            max_seq
        }
    }

    fn apply_vector_block(
        &self,
        res_edge: &[f64],
        z: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let mut active: [Option<&AuxSubspace>; 3] = [None; 3];
        let mut count = 0usize;

        for sub in self.vector.iter().flatten() {
            active[count] = Some(sub);
            count += 1;
        }

        if count == 0 {
            return Ok(());
        }

        let omega = self.vector_damping;

        if exec.lanes() <= 1 || count == 1 {
            for sub in active[..count].iter().flatten() {
                exec.check_cancelled()?;
                sub.apply_correction_scaled(res_edge, z, omega, exec, stack)?;
            }

            return Ok(());
        }

        let mut offsets = [0usize; 4];
        for i in 0..count {
            offsets[i + 1] = offsets[i] + active[i].map_or(0, AuxSubspace::dim);
        }

        let total_dim = offsets[count];
        let (mut aux_sols, stack) = stack.make_aligned_with::<f64>(total_dim, LANE_ALIGN, |_| 0.0);

        solve_aux_subspaces_parallel(
            &active[..count],
            &offsets[..=count],
            0,
            res_edge,
            &mut aux_sols,
            exec,
            stack,
        )?;

        for i in 0..count {
            if let Some(sub) = active[i] {
                let sol_slice = &aux_sols[offsets[i]..offsets[i + 1]];
                spmv_with_executor(
                    sub.p_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(sol_slice),
                    VectorViewMut::from_slice(z),
                    Accum::Add,
                    omega,
                    exec,
                )?;
            }
        }

        Ok(())
    }

    fn apply_slices(
        &self,
        r: &[f64],
        z: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        match self.options.cycle {
            AmsCycle::SymmetricMultiplicative => {
                self.apply_symmetric_multiplicative(r, z, exec, stack)
            }
            AmsCycle::Additive => self.apply_additive(r, z, exec, stack),
        }
    }

    fn apply_symmetric_multiplicative(
        &self,
        r: &[f64],
        z: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        z.fill(0.0);

        // Step 0: Forward Gauss–Seidel pre-smoothing on A.
        gs_forward_csr(
            self.a_csr.as_view(),
            &self.a_inv_diag,
            r,
            z,
            self.options.smoother_sweeps,
            exec,
        )?;

        let has_vec = self.vector.iter().any(Option::is_some);
        let has_pot = self.potential.is_some();

        if has_vec || has_pot {
            let (mut res, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);

            // Step 1: Parallel damped additive vector Poisson block `ω_v Σ_c Π_c B_{v,c} Π_cᵀ`.
            if has_vec {
                exec.check_cancelled()?;
                res.copy_from_slice(r);
                spmv_with_executor(
                    self.a_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(z),
                    VectorViewMut::from_slice(&mut res),
                    Accum::Add,
                    -1.0,
                    exec,
                )?;
                self.apply_vector_block(&res, z, exec, stack)?;
            }

            // Step 2: Centered scalar potential solve `G B_φ Gᵀ` (applied once to avoid
            // amplifying `K_curl (G e_φ)` cancellation roundoff for tiny `β`), followed by
            // the mirrored Step 3 parallel vector Poisson block when both stages are active.
            if let Some(pot) = self.potential.as_ref() {
                exec.check_cancelled()?;
                res.copy_from_slice(r);
                spmv_with_executor(
                    self.a_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(z),
                    VectorViewMut::from_slice(&mut res),
                    Accum::Add,
                    -1.0,
                    exec,
                )?;
                pot.apply_correction(&res, z, exec, stack)?;

                if has_vec {
                    exec.check_cancelled()?;
                    res.copy_from_slice(r);
                    spmv_with_executor(
                        self.a_csr.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(z),
                        VectorViewMut::from_slice(&mut res),
                        Accum::Add,
                        -1.0,
                        exec,
                    )?;
                    self.apply_vector_block(&res, z, exec, stack)?;
                }
            }
        }

        // Step 0ᵀ: Backward Gauss–Seidel post-smoothing on A (computes `r - A z` inline).
        gs_backward_csr(
            self.a_csr.as_view(),
            &self.a_inv_diag,
            r,
            z,
            self.options.smoother_sweeps,
            exec,
        )
    }

    fn apply_additive(
        &self,
        r: &[f64],
        z: &mut [f64],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        z.fill(0.0);

        let mut active: [Option<&AuxSubspace>; 4] = [None; 4];
        let mut count = 0usize;

        if let Some(sub) = self.potential.as_ref() {
            active[count] = Some(sub);
            count += 1;
        }

        for sub in self.vector.iter().flatten() {
            active[count] = Some(sub);
            count += 1;
        }

        if exec.lanes() <= 1 || count == 0 {
            sgs_smooth_csr(
                self.a_csr.as_view(),
                &self.a_inv_diag,
                r,
                z,
                self.options.smoother_sweeps,
                exec,
            )?;

            for sub in active[..count].iter().flatten() {
                exec.check_cancelled()?;
                sub.apply_correction(r, z, exec, stack)?;
            }

            return Ok(());
        }

        // Parallel additive path: compute edge SGS smoother and all active auxiliary solves
        // concurrently via Executor binary fission, then prolongate deterministically into z.
        let mut offsets = [0usize; 5];
        for i in 0..count {
            offsets[i + 1] = offsets[i] + active[i].map_or(0, AuxSubspace::dim);
        }

        let total_aux_dim = offsets[count];
        let (mut aux_sols, stack) =
            stack.make_aligned_with::<f64>(total_aux_dim, LANE_ALIGN, |_| 0.0);

        let (res_smooth, res_aux) = exec.join(
            stack,
            |le, _| {
                sgs_smooth_csr(
                    self.a_csr.as_view(),
                    &self.a_inv_diag,
                    r,
                    z,
                    self.options.smoother_sweeps,
                    le,
                )
            },
            |re, rs| {
                solve_aux_subspaces_parallel(
                    &active[..count],
                    &offsets[..=count],
                    0,
                    r,
                    &mut aux_sols,
                    re,
                    rs,
                )
            },
        );

        res_smooth?;
        res_aux?;

        for i in 0..count {
            if let Some(sub) = active[i] {
                let sol_slice = &aux_sols[offsets[i]..offsets[i + 1]];
                spmv_with_executor(
                    sub.p_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(sol_slice),
                    VectorViewMut::from_slice(z),
                    Accum::Add,
                    1.0,
                    exec,
                )?;
            }
        }

        Ok(())
    }
}

impl Preconditioner<f64> for AmsPreconditioner {
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let edge_vec = StackReq::new_aligned::<f64>(n, LANE_ALIGN);
        let copy_req = edge_vec.and(edge_vec);
        let cycle_req = match self.options.cycle {
            AmsCycle::SymmetricMultiplicative => {
                let has_vec = self.vector.iter().any(Option::is_some);
                let has_pot = self.potential.is_some();

                if has_vec || has_pot {
                    let pot_req = self
                        .potential
                        .as_ref()
                        .map_or(StackReq::EMPTY, |sub| sub.apply_scratch_req(exec));
                    let vec_req = self.vector_block_scratch_req(exec);

                    StackReq::new_aligned::<f64>(n, LANE_ALIGN).and(vec_req.or(pot_req))
                } else {
                    StackReq::EMPTY
                }
            }
            AmsCycle::Additive => {
                let mut total_aux_dim = self.potential.as_ref().map_or(0, AuxSubspace::dim);
                let mut per_lane = self
                    .potential
                    .as_ref()
                    .map_or(StackReq::EMPTY, |s| s.solve_only_scratch_req(Executor::Seq));

                for sub in self.vector.iter().flatten() {
                    total_aux_dim += sub.dim();
                    per_lane = per_lane.or(sub.solve_only_scratch_req(Executor::Seq));
                }

                if exec.lanes() > 1 && total_aux_dim > 0 {
                    StackReq::new_aligned::<f64>(total_aux_dim, LANE_ALIGN)
                        .and(exec.fission_scratch_req(per_lane))
                } else {
                    self.max_subspace_apply_req(exec)
                }
            }
        };

        copy_req.and(cycle_req)
    }

    fn apply(
        &self,
        r: VectorView<'_, f64>,
        mut z: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
        stack: &mut MemStack,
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

        if n == 0 {
            return Ok(());
        }

        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;

        if let (Some(r_slice), Some(z_slice)) = (r.as_slice(), z.as_mut_slice()) {
            return self.apply_slices(r_slice, z_slice, exec, stack);
        }

        let (r_buf, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |i| r[i]);
        let (mut z_buf, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);

        self.apply_slices(&r_buf, &mut z_buf, exec, stack)?;

        for (dst, &val) in z.iter_mut().zip(z_buf.iter()) {
            *dst = val;
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        _trans: ConjTrans,
        r: VectorView<'_, f64>,
        z: VectorViewMut<'_, f64>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        // Real symmetric SPD preconditioner: NoTrans, Trans, and ConjTrans are identical.
        self.apply(r, z, exec, stack)
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_aux_subspaces_parallel(
    subs: &[Option<&AuxSubspace>],
    offsets: &[usize],
    base_idx: usize,
    r_edge: &[f64],
    aux_sols: &mut [f64],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let count = subs.len();

    if count == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || count == 1 {
        let base_off = offsets[base_idx];

        for (local_i, maybe_sub) in subs.iter().enumerate() {
            if let Some(sub) = maybe_sub {
                exec.check_cancelled()?;
                let start = offsets[base_idx + local_i] - base_off;
                let end = offsets[base_idx + local_i + 1] - base_off;
                sub.restrict_and_solve(r_edge, &mut aux_sols[start..end], Executor::Seq, stack)?;
            }
        }

        return Ok(());
    }

    let mid = count / 2;
    let (left_subs, right_subs) = subs.split_at(mid);
    let split = offsets[base_idx + mid] - offsets[base_idx];
    let (left_out, right_out) = aux_sols.split_at_mut(split);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| {
            solve_aux_subspaces_parallel(left_subs, offsets, base_idx, r_edge, left_out, le, ls)
        },
        |re, rs| {
            solve_aux_subspaces_parallel(
                right_subs,
                offsets,
                base_idx + mid,
                r_edge,
                right_out,
                re,
                rs,
            )
        },
    );

    res_l?;
    res_r
}

fn validate_a_and_grad<I: SparseIndex>(
    a: CompressedView<'_, f64, I>,
    discrete_grad: CompressedView<'_, f64, I>,
) -> Result<(), SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    if discrete_grad.nrows() != a.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (a.nrows(), discrete_grad.ncols()),
            actual: (discrete_grad.nrows(), discrete_grad.ncols()),
        });
    }

    if a.values().iter().any(|v| !v.is_finite())
        || discrete_grad.values().iter().any(|v| !v.is_finite())
    {
        return Err(SolveError::NonFinite);
    }

    Ok(())
}

fn to_usize_csr<I: SparseIndex>(
    view: CompressedView<'_, f64, I>,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let csr_i = view.to_csr()?;
    let ptrs: Vec<usize> = csr_i
        .pattern()
        .ptrs()
        .iter()
        .map(|p| p.to_usize())
        .collect();
    let indices: Vec<usize> = csr_i
        .pattern()
        .indices()
        .iter()
        .map(|idx| idx.to_usize())
        .collect();
    let pattern = CompressedPattern::new(Major::Row, view.nrows(), view.ncols(), ptrs, indices)?;

    Ok(CompressedMat::from_pattern_and_values(
        pattern,
        csr_i.values().to_vec(),
    )?)
}

fn transpose_csr(mat: &CompressedMat<f64, usize>) -> Result<CompressedMat<f64, usize>, SolveError> {
    Ok(mat.as_view().transpose().to_csr()?)
}

/// Build componentwise Hiptmair–Xu vector interpolation matrices `Π_x, Π_y, Π_z` from the discrete
/// gradient incidence matrix `G` and 3D node coordinates.
///
/// For each oriented edge `e = (i → j)` with `G_{e,i} < 0` and `G_{e,j} > 0`, the tangent vector
/// is `Δx_e = x_j - x_i` and `(Π_c)_{e,k} = 0.5 * |G_{e,k}| * (Δx_e)_c`. Single-endpoint edges
/// (eliminated boundary vertex) gracefully fall back to `0.5 * |G_{e,k}| * avg_edge_len`.
fn build_pi_from_grad_and_coords(
    g_csr: &CompressedMat<f64, usize>,
    node_coords: &[[f64; 3]],
) -> Result<[CompressedMat<f64, usize>; 3], SolveError> {
    let n_edges = g_csr.nrows();
    let n_nodes = g_csr.ncols();
    let g_view = g_csr.as_view();

    // Pass 1: compute mean edge length across two-endpoint edges for single-endpoint fallback.
    let mut sum_len = 0.0_f64;
    let mut two_sided_count = 0usize;

    for e in 0..n_edges {
        let (cols, vals) = g_view.lane(e);
        if let Some(dx) = edge_tangent_from_row(cols, vals, node_coords) {
            let len = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
            if len.is_finite() && len > 0.0 {
                sum_len += len;
                two_sided_count += 1;
            }
        }
    }

    let avg_edge_len = if two_sided_count > 0 {
        sum_len / (two_sided_count as f64)
    } else {
        1.0
    };

    // Pass 2: assemble Π_x, Π_y, Π_z in CSR preserving strictly sorted column order from G.
    let mut ptrs = [
        Vec::with_capacity(n_edges + 1),
        Vec::with_capacity(n_edges + 1),
        Vec::with_capacity(n_edges + 1),
    ];
    let mut indices = [
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
    ];
    let mut values = [
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
    ];

    for p in &mut ptrs {
        p.push(0);
    }

    for e in 0..n_edges {
        let (cols, vals) = g_view.lane(e);
        let dx = edge_tangent_from_row(cols, vals, node_coords).unwrap_or([
            avg_edge_len,
            avg_edge_len,
            avg_edge_len,
        ]);

        for (&col, &g_val) in cols.iter().zip(vals) {
            let weight = 0.5 * g_val.abs();

            if weight == 0.0 {
                continue;
            }

            for c in 0..3 {
                let entry = weight * dx[c];

                if !entry.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                if entry != 0.0 {
                    indices[c].push(col);
                    values[c].push(entry);
                }
            }
        }

        for c in 0..3 {
            ptrs[c].push(indices[c].len());
        }
    }

    let [p0, p1, p2] = ptrs;
    let [i0, i1, i2] = indices;
    let [v0, v1, v2] = values;

    let pat0 = CompressedPattern::new(Major::Row, n_edges, n_nodes, p0, i0)?;
    let pat1 = CompressedPattern::new(Major::Row, n_edges, n_nodes, p1, i1)?;
    let pat2 = CompressedPattern::new(Major::Row, n_edges, n_nodes, p2, i2)?;

    Ok([
        CompressedMat::from_pattern_and_values(pat0, v0)?,
        CompressedMat::from_pattern_and_values(pat1, v1)?,
        CompressedMat::from_pattern_and_values(pat2, v2)?,
    ])
}

/// Extract oriented edge displacement `x_+ - x_-` from a CSR row of `G`, returning `None` when
/// the row does not contain both positive and negative entries.
fn edge_tangent_from_row(
    cols: &[usize],
    vals: &[f64],
    node_coords: &[[f64; 3]],
) -> Option<[f64; 3]> {
    let mut pos_w = 0.0_f64;
    let mut neg_w = 0.0_f64;
    let mut pos_x = [0.0_f64; 3];
    let mut neg_x = [0.0_f64; 3];

    for (&col, &g) in cols.iter().zip(vals) {
        let coord = node_coords[col];

        if g > 0.0 {
            pos_w += g;
            pos_x[0] += g * coord[0];
            pos_x[1] += g * coord[1];
            pos_x[2] += g * coord[2];
        } else if g < 0.0 {
            let ag = -g;
            neg_w += ag;
            neg_x[0] += ag * coord[0];
            neg_x[1] += ag * coord[1];
            neg_x[2] += ag * coord[2];
        }
    }

    if pos_w > 0.0 && neg_w > 0.0 {
        Some([
            pos_x[0] / pos_w - neg_x[0] / neg_w,
            pos_x[1] / pos_w - neg_x[1] / neg_w,
            pos_x[2] / pos_w - neg_x[2] / neg_w,
        ])
    } else {
        None
    }
}

/// Compute exact sparse Galerkin product `Pᵀ A P` symmetrized to `0.5 * (M + Mᵀ)`, along with
/// the maximum diagonal cancellation bound `max_i (|P|ᵀ |A| |P|)_{ii}` for automatic zero-beta
/// detection.
fn galerkin_triple_product(
    p_csr: &CompressedMat<f64, usize>,
    pt_csr: &CompressedMat<f64, usize>,
    a_csr: &CompressedMat<f64, usize>,
) -> Result<(CompressedMat<f64, usize>, f64), SolveError> {
    let (ap_csr, ap_abs_vals) = spgemm_csr_with_abs(a_csr, p_csr)?;
    let (raw_csr, max_abs_diag) = spgemm_pt_ap_with_diag_bound(pt_csr, &ap_csr, &ap_abs_vals)?;
    let sym_csr = symmetrize_csr(&raw_csr)?;

    Ok((sym_csr, max_abs_diag))
}

/// Sparse CSR multiplication `C = A * B`, also returning entrywise `(|A| * |B|)` aligned to
/// `C`'s sparsity pattern (entries where `|A| * |B| > 0` are retained for cancellation tracking).
fn spgemm_csr_with_abs(
    a: &CompressedMat<f64, usize>,
    b: &CompressedMat<f64, usize>,
) -> Result<(CompressedMat<f64, usize>, Vec<f64>), SolveError> {
    let m = a.nrows();
    let n = b.ncols();
    let a_view = a.as_view();
    let b_view = b.as_view();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(a.nnz().max(b.nnz()));
    let mut values = Vec::with_capacity(a.nnz().max(b.nnz()));
    let mut abs_values = Vec::with_capacity(a.nnz().max(b.nnz()));
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n];
    let mut accum = vec![0.0_f64; n];
    let mut abs_accum = vec![0.0_f64; n];
    let mut touched = Vec::new();

    for i in 0..m {
        touched.clear();
        let (a_cols, a_vals) = a_view.lane(i);

        for (&k, &a_ik) in a_cols.iter().zip(a_vals) {
            if a_ik == 0.0 {
                continue;
            }

            let abs_a = a_ik.abs();
            let (b_cols, b_vals) = b_view.lane(k);

            for (&j, &b_kj) in b_cols.iter().zip(b_vals) {
                let prod = a_ik * b_kj;
                let abs_prod = abs_a * b_kj.abs();

                if marker[j] != i {
                    marker[j] = i;
                    touched.push(j);
                    accum[j] = prod;
                    abs_accum[j] = abs_prod;
                } else {
                    accum[j] += prod;
                    abs_accum[j] += abs_prod;
                }
            }
        }

        touched.sort_unstable();

        for &j in &touched {
            let v = accum[j];
            let av = abs_accum[j];

            if !v.is_finite() || !av.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if v != 0.0 || av != 0.0 {
                indices.push(j);
                values.push(v);
                abs_values.push(av);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, n, ptrs, indices)?;
    let mat = CompressedMat::from_pattern_and_values(pattern, values)?;

    Ok((mat, abs_values))
}

/// Compute `Pᵀ * (A P)` and `max_i (|P|ᵀ |A| |P|)_{ii}`.
fn spgemm_pt_ap_with_diag_bound(
    pt: &CompressedMat<f64, usize>,
    ap: &CompressedMat<f64, usize>,
    ap_abs_vals: &[f64],
) -> Result<(CompressedMat<f64, usize>, f64), SolveError> {
    let m = pt.nrows();
    let n = ap.ncols();
    let pt_view = pt.as_view();
    let ap_ptrs = ap.pattern().ptrs();
    let ap_indices = ap.pattern().indices();
    let ap_vals = ap.values();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(m * 16);
    let mut values = Vec::with_capacity(m * 16);
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n];
    let mut accum = vec![0.0_f64; n];
    let mut touched = Vec::new();
    let mut max_abs_diag = 0.0_f64;

    for i in 0..m {
        touched.clear();
        let mut diag_abs_sum = 0.0_f64;
        let (pt_cols, pt_vals) = pt_view.lane(i);

        for (&k, &pt_ik) in pt_cols.iter().zip(pt_vals) {
            if pt_ik == 0.0 {
                continue;
            }

            let abs_pt = pt_ik.abs();
            let start = ap_ptrs[k];
            let end = ap_ptrs[k + 1];

            for pos in start..end {
                let j = ap_indices[pos];
                let ap_kj = ap_vals[pos];

                if j == i {
                    diag_abs_sum += abs_pt * ap_abs_vals[pos];
                }

                if ap_kj == 0.0 {
                    continue;
                }

                if marker[j] != i {
                    marker[j] = i;
                    touched.push(j);
                    accum[j] = pt_ik * ap_kj;
                } else {
                    accum[j] += pt_ik * ap_kj;
                }
            }
        }

        if diag_abs_sum > max_abs_diag {
            max_abs_diag = diag_abs_sum;
        }

        touched.sort_unstable();

        for &j in &touched {
            let v = accum[j];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if v != 0.0 || j == i {
                indices.push(j);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, n, ptrs, indices)?;
    let mat = CompressedMat::from_pattern_and_values(pattern, values)?;

    Ok((mat, max_abs_diag))
}

/// Exactly symmetrize a square CSR matrix into `0.5 * (M + Mᵀ)`.
fn symmetrize_csr(
    mat: &CompressedMat<f64, usize>,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = mat.nrows();
    let mt = transpose_csr(mat)?;
    let v_a = mat.as_view();
    let v_t = mt.as_view();

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(mat.nnz());
    let mut values = Vec::with_capacity(mat.nnz());
    ptrs.push(0);

    for r in 0..n {
        let (ca, va) = v_a.lane(r);
        let (ct, vt) = v_t.lane(r);
        let mut ia = 0usize;
        let mut it = 0usize;

        while ia < ca.len() || it < ct.len() {
            let (col, val) = match (ca.get(ia), ct.get(it)) {
                (Some(&a_c), Some(&t_c)) if a_c == t_c => {
                    let avg = 0.5 * (va[ia] + vt[it]);
                    ia += 1;
                    it += 1;
                    (a_c, avg)
                }
                (Some(&a_c), Some(&t_c)) if a_c < t_c => {
                    let half = 0.5 * va[ia];
                    ia += 1;
                    (a_c, half)
                }
                (_, Some(&t_c)) => {
                    let half = 0.5 * vt[it];
                    it += 1;
                    (t_c, half)
                }
                (Some(&a_c), None) => {
                    let half = 0.5 * va[ia];
                    ia += 1;
                    (a_c, half)
                }
                (None, None) => break,
            };

            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if val != 0.0 || col == r {
                indices.push(col);
                values.push(val);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

fn scale_csr(
    mat: &CompressedMat<f64, usize>,
    factor: f64,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let mut vals = Vec::with_capacity(mat.nnz());

    for &v in mat.values() {
        let s = v * factor;
        if !s.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        vals.push(s);
    }

    Ok(CompressedMat::from_pattern_and_values(
        mat.pattern().clone(),
        vals,
    )?)
}

fn extract_diag(mat: &CompressedMat<f64, usize>) -> Vec<f64> {
    let n = mat.nrows();
    let mut diag = Vec::with_capacity(n);

    for r in 0..n {
        let d = mat
            .pattern()
            .find_offset(r, r)
            .map_or(0.0, |p| mat.values()[p]);
        diag.push(d);
    }

    diag
}

fn compute_inv_diag(mat: &CompressedMat<f64, usize>) -> Result<Vec<f64>, SolveError> {
    let n = mat.nrows();
    let mut inv_diag = Vec::with_capacity(n);

    for r in 0..n {
        let d = mat
            .pattern()
            .find_offset(r, r)
            .map_or(0.0, |p| mat.values()[p]);
        let inv = if d > 0.0 { d.recip() } else { 0.0 };

        if !inv.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        inv_diag.push(inv);
    }

    Ok(inv_diag)
}

fn restrict_csr_columns(
    mat: &CompressedMat<f64, usize>,
    active_cols: &[usize],
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n_rows = mat.nrows();
    let n_old_cols = mat.ncols();
    let n_new_cols = active_cols.len();
    let mut old_to_new = vec![UNASSIGNED; n_old_cols];

    for (new_c, &old_c) in active_cols.iter().enumerate() {
        old_to_new[old_c] = new_c;
    }

    let view = mat.as_view();
    let mut ptrs = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::with_capacity(mat.nnz());
    let mut values = Vec::with_capacity(mat.nnz());
    ptrs.push(0);

    for r in 0..n_rows {
        let (cols, vals) = view.lane(r);

        for (&c, &v) in cols.iter().zip(vals) {
            let mapped = old_to_new[c];
            if mapped != UNASSIGNED {
                indices.push(mapped);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n_rows, n_new_cols, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

fn extract_principal_submatrix_csr(
    mat: &CompressedMat<f64, usize>,
    kept: &[usize],
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = mat.nrows();
    let m = kept.len();
    let mut old_to_new = vec![UNASSIGNED; n];

    for (new_i, &old_i) in kept.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }

    let view = mat.as_view();
    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(mat.nnz());
    let mut values = Vec::with_capacity(mat.nnz());
    ptrs.push(0);

    for &old_r in kept {
        let (cols, vals) = view.lane(old_r);

        for (&old_c, &v) in cols.iter().zip(vals) {
            let new_c = old_to_new[old_c];
            if new_c != UNASSIGNED {
                indices.push(new_c);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, m, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

fn extract_principal_submatrix_csc(
    mat: &CompressedMat<f64, usize>,
    kept: &[usize],
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let sub_csr = extract_principal_submatrix_csr(mat, kept)?;
    Ok(sub_csr.to_csc()?)
}

/// Detect floating Neumann connected components (zero row sums) and return the sorted list of
/// unpinned nodes (pinning one node per floating component).
fn detect_pinned_kept_nodes(mat: &CompressedMat<f64, usize>) -> Option<Vec<usize>> {
    let n = mat.nrows();
    let view = mat.as_view();
    let mut visited = vec![false; n];
    let mut pinned = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut any_pinned = false;

    for start in 0..n {
        if visited[start] {
            continue;
        }

        visited[start] = true;
        queue.push_back(start);
        comp.clear();

        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let (cols, vals) = view.lane(u);

            for (&v, &val) in cols.iter().zip(vals) {
                if val != 0.0 && !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }

        if comp.len() < 2 {
            continue;
        }

        let mut max_diag = 0.0_f64;
        let mut max_row_sum = 0.0_f64;
        let mut pin_node = comp[0];

        for &u in &comp {
            let (cols, vals) = view.lane(u);
            let mut row_sum = 0.0_f64;

            for (&v, &val) in cols.iter().zip(vals) {
                row_sum += val;
                if v == u && val > max_diag {
                    max_diag = val;
                    pin_node = u;
                }
            }

            max_row_sum = max_row_sum.max(row_sum.abs());
        }

        if max_diag > 0.0 && max_row_sum <= 1e-10 * max_diag {
            pinned[pin_node] = true;
            any_pinned = true;
        }
    }

    if !any_pinned {
        return None;
    }

    let kept: Vec<usize> = (0..n).filter(|&i| !pinned[i]).collect();
    Some(kept)
}

fn add_relative_diagonal_shift_csc(
    mat: &CompressedMat<f64, usize>,
    tau: f64,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = mat.nrows();
    let view = mat.as_view();
    let diag = extract_diag(mat);
    let d_max = diag.iter().copied().fold(0.0_f64, f64::max);
    let floor_shift = if d_max > 0.0 { tau * d_max } else { tau };

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(mat.nnz() + n);
    let mut values = Vec::with_capacity(mat.nnz() + n);
    ptrs.push(0);

    for (r, &d) in diag.iter().enumerate() {
        let shift = (tau * d.abs()).max(floor_shift);
        let (cols, vals) = view.lane(r);
        let mut inserted = false;

        for (&c, &v) in cols.iter().zip(vals) {
            if !inserted && c > r {
                indices.push(r);
                values.push(shift);
                inserted = true;
            }

            if c == r {
                indices.push(c);
                values.push(v + shift);
                inserted = true;
            } else {
                indices.push(c);
                values.push(v);
            }
        }

        if !inserted {
            indices.push(r);
            values.push(shift);
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs, indices)?;
    let shifted_csr = CompressedMat::from_pattern_and_values(pattern, values)?;
    Ok(shifted_csr.to_csc()?)
}

/// Forward Gauss–Seidel sweeps on a symmetric CSR `FP64` matrix: `(D + L) Δx = rhs - A x`.
fn gs_forward_csr(
    a: CompressedView<'_, f64, usize>,
    inv_diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a.nrows();

    for _ in 0..sweeps {
        for r in 0..n {
            if r.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let w = inv_diag[r];
            if w == 0.0 {
                continue;
            }

            let (cols, vals) = a.lane(r);
            let mut sum = rhs[r];

            for (&c, &v) in cols.iter().zip(vals) {
                if c != r {
                    sum -= v * x[c];
                }
            }

            x[r] = sum * w;
        }
    }

    Ok(())
}

/// Backward Gauss–Seidel sweeps on a symmetric CSR `FP64` matrix: `(D + U) Δx = rhs - A x`.
fn gs_backward_csr(
    a: CompressedView<'_, f64, usize>,
    inv_diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a.nrows();

    for _ in 0..sweeps {
        for r in (0..n).rev() {
            if r.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let w = inv_diag[r];
            if w == 0.0 {
                continue;
            }

            let (cols, vals) = a.lane(r);
            let mut sum = rhs[r];

            for (&c, &v) in cols.iter().zip(vals) {
                if c != r {
                    sum -= v * x[c];
                }
            }

            x[r] = sum * w;
        }
    }

    Ok(())
}

/// Symmetric Gauss–Seidel sweeps (forward followed by backward) on a symmetric CSR `FP64` matrix.
fn sgs_smooth_csr(
    a: CompressedView<'_, f64, usize>,
    inv_diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    for _ in 0..sweeps {
        gs_forward_csr(a, inv_diag, rhs, x, 1, exec)?;
        gs_backward_csr(a, inv_diag, rhs, x, 1, exec)?;
    }

    Ok(())
}

/// Ruge–Stüben negative off-diagonal strong-connection greedy aggregation.
///
/// Edge `(u, v)` is strong when `-a_{uv} >= theta * max_{k != u} (-a_{uk})`. This handles
/// both 7-point FD stencils, 27-point 3D `Q_1` FEM stencils (where `-a_{uv} / a_{uu} = 1/16`),
/// and anisotropic vector-Poisson operators `Π_cᵀ A Π_c` (automatically semi-coarsening along
/// elliptic negative-coupling planes).
fn build_ruge_stuben_aggregates(a: &CompressedMat<f64, usize>, theta: f64) -> (Vec<usize>, usize) {
    let n = a.nrows();
    let view = a.as_view();
    let mut strong_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    for (u, adj_u) in strong_adj.iter_mut().enumerate() {
        let (cols, vals) = view.lane(u);
        let mut max_neg = 0.0_f64;

        for (&v, &val) in cols.iter().zip(vals) {
            if v != u {
                let neg = -val;
                if neg > max_neg {
                    max_neg = neg;
                }
            }
        }

        if max_neg <= 0.0 {
            continue;
        }

        let cutoff = theta * max_neg;
        for (&v, &val) in cols.iter().zip(vals) {
            if v != u {
                let neg = -val;
                if neg >= cutoff && neg > 0.0 {
                    adj_u.push((v, neg));
                }
            }
        }
    }

    let mut agg_of = vec![UNASSIGNED; n];
    let mut agg_sizes: Vec<usize> = Vec::new();

    // Pass 1: Seed aggregates at unassigned nodes whose strong neighbors are all unassigned.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED || strong_adj[u].is_empty() {
            continue;
        }

        let all_free = strong_adj[u].iter().all(|&(v, _)| agg_of[v] == UNASSIGNED);

        if all_free {
            let id = agg_sizes.len();
            agg_of[u] = id;
            let mut size = 1usize;

            for &(v, _) in &strong_adj[u] {
                if agg_of[v] == UNASSIGNED {
                    agg_of[v] = id;
                    size += 1;
                }
            }

            agg_sizes.push(size);
        }
    }

    // Pass 2: Attach remaining unassigned nodes to their strongest assigned neighbor,
    // balancing aggregate sizes on ties.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }

        let mut best_agg = UNASSIGNED;
        let mut best_score = -1.0_f64;

        for &(v, strength) in &strong_adj[u] {
            let av = agg_of[v];
            if av != UNASSIGNED {
                let score = strength / (agg_sizes[av] as f64);
                if score > best_score {
                    best_score = score;
                    best_agg = av;
                }
            }
        }

        if best_agg != UNASSIGNED {
            agg_of[u] = best_agg;
            agg_sizes[best_agg] += 1;
        }
    }

    // Pass 3: Group leftover unassigned nodes with their remaining unassigned strong neighbors.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }

        let id = agg_sizes.len();
        agg_of[u] = id;
        let mut size = 1usize;

        for &(v, _) in &strong_adj[u] {
            if agg_of[v] == UNASSIGNED {
                agg_of[v] = id;
                size += 1;
            }
        }

        agg_sizes.push(size);
    }

    (agg_of, agg_sizes.len())
}

/// Estimate an upper bound on `ρ(D⁻¹ A)` using 12 deterministic power iterations capped by
/// the Gershgorin bound.
fn estimate_d_inv_a_spectral_radius(a: &CompressedMat<f64, usize>, inv_diag: &[f64]) -> f64 {
    let n = a.nrows();

    if n == 0 {
        return 0.0;
    }

    let view = a.as_view();
    let mut gersh = 0.0_f64;

    for (i, &w) in inv_diag.iter().enumerate() {
        if w == 0.0 {
            continue;
        }

        let (_, vals) = view.lane(i);
        let row_abs: f64 = vals.iter().map(|v| v.abs()).sum();
        gersh = gersh.max(w * row_abs);
    }

    if !gersh.is_finite() || gersh <= 0.0 {
        return 0.0;
    }

    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            let h = i.wrapping_mul(2_654_435_761).wrapping_add(1_013_904_223);
            let frac = ((h >> 16) & 0xFFFF) as f64 / 32768.0 - 1.0;
            if frac == 0.0 { 0.5 } else { frac }
        })
        .collect();
    let mut w = vec![0.0_f64; n];

    let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm0 > 0.0 {
        for x in &mut v {
            *x /= norm0;
        }
    }

    let mut lambda = 0.0_f64;

    for _ in 0..12 {
        let mut norm_sq = 0.0_f64;

        for i in 0..n {
            let inv_d = inv_diag[i];
            if inv_d == 0.0 {
                w[i] = 0.0;
                continue;
            }

            let (cols, vals) = view.lane(i);
            let mut sum = 0.0_f64;

            for (&c, &val) in cols.iter().zip(vals) {
                sum += val * v[c];
            }

            let val_w = inv_d * sum;
            w[i] = val_w;
            norm_sq += val_w * val_w;
        }

        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 1e-30 {
            break;
        }

        lambda = norm;
        for i in 0..n {
            v[i] = w[i] / norm;
        }
    }

    (1.1 * lambda).min(gersh).max(1.0)
}

/// Build symmetric smoothed-aggregation prolongator `P = (I - ω D⁻¹ A) P_0` (`n × n_coarse` CSR),
/// where `P_0` is the piecewise-constant aggregate indicator (`P_0 1 = 1`).
fn build_sa_prolongator(
    a: &CompressedMat<f64, usize>,
    inv_diag: &[f64],
    agg_of: &[usize],
    n_coarse: usize,
    omega: f64,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = a.nrows();
    let view = a.as_view();

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(a.nnz());
    let mut values = Vec::with_capacity(a.nnz());
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n_coarse];
    let mut accum = vec![0.0_f64; n_coarse];
    let mut touched = Vec::new();

    for i in 0..n {
        touched.clear();

        let self_agg = agg_of[i];
        marker[self_agg] = i;
        touched.push(self_agg);
        accum[self_agg] = 1.0;

        let inv_d = inv_diag[i];
        if omega > 0.0 && inv_d > 0.0 {
            let scale = -omega * inv_d;
            let (cols, vals) = view.lane(i);

            for (&j, &a_ij) in cols.iter().zip(vals) {
                let cj = agg_of[j];
                let term = scale * a_ij;

                if marker[cj] != i {
                    marker[cj] = i;
                    touched.push(cj);
                    accum[cj] = term;
                } else {
                    accum[cj] += term;
                }
            }
        }

        touched.sort_unstable();

        for &c in &touched {
            let v = accum[c];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if v != 0.0 {
                indices.push(c);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, n_coarse, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}
