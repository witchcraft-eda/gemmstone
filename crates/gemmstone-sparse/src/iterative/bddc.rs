//! Balancing Domain Decomposition by Constraints (`BDDC`) preconditioner ([`BddcPreconditioner`])
//! for 2D/3D high-contrast elliptic PDEs and vector linear elasticity.
//!
//! Implements the Dohrmann (2003) / Mandel–Dohrmann (2003) non-overlapping primal-dual
//! preconditioner:
//! - Non-overlapping subdomains `Ω^(s)` with local Neumann stiffness matrices `K^(s)` satisfying
//!   `K = ∑_s R_sᵀ K^(s) R_s` (either provided directly via [`BddcPreconditioner::from_subdomains`]
//!   for FEM assemblies such as 2D/3D vector elasticity, or constructed algebraically via
//!   [`BddcPreconditioner::from_matrix`] using [`crate::order::partition_graph_kway`]).
//! - Automatic interface equivalence classification into **primal vertex (corner)** constraints
//!   and **primal edge/face average** continuity constraints with disjoint constraint-row support
//!   (guaranteeing full row rank of every local `C^(s)`).
//! - Stiffness-weighted (`ρ`-scaling) interface partition of unity `W^(s)` eliminating
//!   heterogeneous coefficient contrast jumps (`κ_coeff = 10^6+`) from the condition number bound.
//! - Local constrained subdomain saddle factorizations `[[K^(s), C^(s)ᵀ], [C^(s), 0]]` solved
//!   concurrently via [`Executor`] binary fission, energy-minimizing coarse basis `Ψ^(s)`, and
//!   exact Cholesky factorization of the global coarse primal Schur operator `K_Π`.
//! - Both [`BddcMode::Additive`] and [`BddcMode::Hybrid`] (symmetric pre-/post-interior static
//!   condensation) strictly SPD variants compatible with `Cg`, with zero warm-loop heap
//!   allocations (`alloc_count == 0`) over [`MemStack`].
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::cholesky::{CholeskyOptions, SparseCholesky, SymbolicCholesky};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, SparseLu, SymbolicLu};
use crate::order::{PartitionOptions, partition_graph_kway};
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, Factorization, KernelReal, LANE_ALIGN, MemBuffer,
    MemStack, Preconditioner, Scratch, Side, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_kernels::potrf;
use gemmstone_matrix::Mat;

const UNASSIGNED: usize = usize::MAX;

/// Variant of the symmetric SPD [`BddcPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BddcMode {
    /// Standard symmetric additive BDDC combining local constrained Neumann corrections with the
    /// global coarse primal Schur solve.
    #[default]
    Additive,
    /// Symmetric multiplicative/hybrid BDDC wrapping the additive BDDC operator with exact
    /// local interior Dirichlet pre- and post-corrections (static condensation onto the interface
    /// Schur complement).
    Hybrid,
}

/// Configuration options for [`BddcPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BddcOptions {
    /// Target number of non-overlapping subdomains for [`BddcPreconditioner::from_matrix`]
    /// (ignored by [`BddcPreconditioner::from_subdomains`], default `8`).
    pub num_subdomains: usize,
    /// Nodal DOF block size (`1` for scalar PDEs, `2`/`3` for 2D/3D vector elasticity; default `1`).
    /// Used to keep continuity constraints separated per displacement component.
    pub block_size: usize,
    /// Include primal edge/face average continuity constraints in addition to vertex (corner)
    /// continuity constraints (default `true`).
    pub enable_edge_averages: bool,
    /// Use stiffness-weighted (`ρ`-scaling) interface weights `W_gg^(s) = K_gg^(s) / ∑_q K_gg^(q)`
    /// (default `true`, essential for high-contrast heterogeneous coefficients).
    pub stiffness_scaling: bool,
    /// Minimum primal constraints enforced per floating subdomain per component (default `1` for
    /// scalar PDEs; for 2D/3D vector elasticity consider `2` or `3` to suppress rigid rotations).
    pub min_primal_per_component: usize,
    /// Additive vs. Hybrid (pre-/post-interior static condensation) BDDC variant.
    pub mode: BddcMode,
    /// Solver options for local constrained subdomain saddle factorizations (`SparseLu`).
    pub local_lu_options: LuOptions,
    /// Ordering options for coarse primal and interior Dirichlet `SparseCholesky` factors.
    pub cholesky_options: CholeskyOptions,
}

impl Default for BddcOptions {
    fn default() -> Self {
        Self {
            num_subdomains: 8,
            block_size: 1,
            enable_edge_averages: true,
            stiffness_scaling: true,
            min_primal_per_component: 1,
            mode: BddcMode::Additive,
            local_lu_options: LuOptions::default(),
            cholesky_options: CholeskyOptions::default(),
        }
    }
}

impl BddcOptions {
    /// Return a copy with `num_subdomains` updated.
    #[inline]
    pub fn with_num_subdomains(mut self, num_subdomains: usize) -> Self {
        self.num_subdomains = num_subdomains;
        self
    }

    /// Return a copy with `block_size` updated.
    #[inline]
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }

    /// Return a copy with `enable_edge_averages` updated.
    #[inline]
    pub fn with_enable_edge_averages(mut self, enable: bool) -> Self {
        self.enable_edge_averages = enable;
        self
    }

    /// Return a copy with `stiffness_scaling` updated.
    #[inline]
    pub fn with_stiffness_scaling(mut self, stiffness_scaling: bool) -> Self {
        self.stiffness_scaling = stiffness_scaling;
        self
    }

    /// Return a copy with `min_primal_per_component` updated.
    #[inline]
    pub fn with_min_primal_per_component(mut self, min_primal: usize) -> Self {
        self.min_primal_per_component = min_primal;
        self
    }

    /// Return a copy with `mode` updated.
    #[inline]
    pub fn with_mode(mut self, mode: BddcMode) -> Self {
        self.mode = mode;
        self
    }

    /// Validate all BDDC configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `num_subdomains == 0`, `block_size == 0`, or
    /// `local_lu_options.numeric` fails validation.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.num_subdomains == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_subdomains",
                requirement: "at least one",
            });
        }

        if self.block_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "block_size",
                requirement: "at least one",
            });
        }

        self.local_lu_options.numeric.validate()
    }
}

/// Non-overlapping finite-element subdomain descriptor for [`BddcPreconditioner::from_subdomains`].
#[derive(Clone, Debug)]
pub struct BddcSubdomain<T: KernelReal> {
    /// Sorted or unsorted global DOF indices belonging to this subdomain `Ω^(s)`.
    pub local_to_global: Vec<usize>,
    /// Assembled local symmetric positive semi-definite Neumann stiffness matrix `K^(s)`
    /// (`n_s × n_s`, CSR or CSC).
    pub matrix: CompressedMat<T, usize>,
}

/// Factored local subdomain state stored inside [`BddcPreconditioner`].
#[derive(Clone, Debug)]
struct BuiltBddcSubdomain<T: KernelReal> {
    local_to_global: Vec<usize>,
    /// Partition-of-unity scaling `W^(s)` (length `n_s`; `1.0` on interior DOFs, `ρ`-scaled on Γ).
    weights: Vec<T>,
    /// Factored augmented constrained saddle matrix `[[K^(s), C^(s)ᵀ], [C^(s), 0]]`.
    saddle_lu: SparseLu<T, usize>,
    saddle_dim: usize,
    /// Global primal indices corresponding to local constraints `0..n_primal_s`.
    primal_indices: Vec<usize>,
    /// Coarse energy-minimizing basis `Ψ^(s)` stored column-major (`n_s × n_primal_s`).
    psi: Mat<T>,
    /// Optional interior Dirichlet solver `K_II^(s)` used in [`BddcMode::Hybrid`].
    interior_globals: Vec<usize>,
    interior_chol: Option<SparseCholesky<T, usize>>,
}

/// Coarse primal solver backing `K_Π⁻¹` (dense `FP64` Cholesky for small coarse spaces, sparse
/// Cholesky for larger coarse spaces).
#[derive(Clone, Debug)]
enum CoarsePrimalSolver<T: KernelReal> {
    Empty,
    DenseChol(Mat<f64>),
    SparseChol(Box<SparseCholesky<T, usize>>),
}

/// Balancing Domain Decomposition by Constraints (`BDDC`) symmetric SPD preconditioner.
///
/// Generic over `f32` and `f64`, supporting both finite-element subdomain assemblies
/// ([`Self::from_subdomains`]) and automatic algebraic partitioning ([`Self::from_matrix`]),
/// parallel local subdomain solves via [`Executor`], and zero warm-loop heap allocations
/// (`alloc_count == 0`).
#[derive(Clone, Debug)]
pub struct BddcPreconditioner<T: KernelReal> {
    dim: usize,
    subdomains: Vec<BuiltBddcSubdomain<T>>,
    local_offsets: Vec<usize>,
    total_local_dofs: usize,
    max_saddle_dim: usize,
    max_interior_dim: usize,
    num_primal: usize,
    coarse_solver: CoarsePrimalSolver<T>,
    /// Global assembled matrix `K = ∑_s R_sᵀ K^(s) R_s` retained only for [`BddcMode::Hybrid`].
    global_csr: Option<CompressedMat<T, usize>>,
    options: BddcOptions,
}

impl<T: KernelReal> BddcPreconditioner<T> {
    /// Build a [`BddcPreconditioner`] directly from assembled non-overlapping subdomain Neumann
    /// matrices `K^(s)` satisfying `K = ∑_s R_sᵀ K^(s) R_s`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if `options`
    /// or subdomain definitions are invalid, [`SolveError::DimensionMismatch`] if any subdomain
    /// matrix does not match `local_to_global.len()`, [`SolveError::NonFinite`] if any entry is
    /// non-finite, or propagates factorization errors.
    pub fn from_subdomains(
        dim: usize,
        subdomains: &[BddcSubdomain<T>],
        options: BddcOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if dim == 0 || subdomains.is_empty() {
            return Ok(Self {
                dim,
                subdomains: Vec::new(),
                local_offsets: vec![0],
                total_local_dofs: 0,
                max_saddle_dim: 0,
                max_interior_dim: 0,
                num_primal: 0,
                coarse_solver: CoarsePrimalSolver::Empty,
                global_csr: None,
                options,
            });
        }

        // 1. Validate subdomains, normalize K^(s) to CSR, and collect global DOF ownership & diagonals.
        let n_subs = subdomains.len();
        let mut norm_csrs: Vec<CompressedMat<T, usize>> = Vec::with_capacity(n_subs);
        let mut dof_owners: Vec<Vec<usize>> = vec![Vec::new(); dim];
        let mut global_diag_sum = vec![0.0_f64; dim];
        let mut min_sub_diag = vec![f64::INFINITY; dim];
        let mut local_diags: Vec<Vec<f64>> = Vec::with_capacity(n_subs);

        for (s_idx, sub) in subdomains.iter().enumerate() {
            exec.check_cancelled()?;
            let ns = sub.local_to_global.len();

            if sub.matrix.nrows() != ns || sub.matrix.ncols() != ns {
                return Err(SolveError::DimensionMismatch {
                    expected: (ns, ns),
                    actual: (sub.matrix.nrows(), sub.matrix.ncols()),
                });
            }

            if sub.matrix.values().iter().any(|v| !v.is_finite()) {
                return Err(SolveError::NonFinite);
            }

            let csr = if sub.matrix.major() == Major::Row {
                sub.matrix.clone()
            } else {
                sub.matrix.to_csr()?
            };

            let mut diags = vec![0.0_f64; ns];

            for (loc, &g) in sub.local_to_global.iter().enumerate() {
                if g >= dim {
                    return Err(SolveError::InvalidOption {
                        name: "local_to_global",
                        requirement: "every global DOF index must satisfy g < dim",
                    });
                }

                dof_owners[g].push(s_idx);
                let d = csr
                    .get(loc, loc)
                    .copied()
                    .unwrap_or(T::ZERO)
                    .to_f64()
                    .max(0.0);
                diags[loc] = d;
                global_diag_sum[g] += d;

                if d < min_sub_diag[g] {
                    min_sub_diag[g] = d;
                }
            }

            local_diags.push(diags);
            norm_csrs.push(csr);
        }

        // 2. Compute partition-of-unity interface weights W^(s) (ρ-scaling or uniform multiplicity).
        let mut weights_per_sub: Vec<Vec<T>> = Vec::with_capacity(n_subs);

        for (s_idx, sub) in subdomains.iter().enumerate() {
            let ns = sub.local_to_global.len();
            let mut w = Vec::with_capacity(ns);

            for (loc, &g) in sub.local_to_global.iter().enumerate() {
                let mult = dof_owners[g].len();

                let wi = if mult <= 1 {
                    1.0
                } else if options.stiffness_scaling && global_diag_sum[g] > 0.0 {
                    local_diags[s_idx][loc] / global_diag_sum[g]
                } else {
                    1.0 / (mult as f64)
                };

                w.push(T::from_f64(wi));
            }

            weights_per_sub.push(w);
        }

        // 3. Classify interface DOFs into equivalence classes by (sorted owner set, component,
        //    harmonic/min-side stiffness cluster, strong-connectivity component) so disconnected
        //    high-contrast channels crossing the same interface each receive an independent primal
        //    continuity constraint while one-sided background nodes are handled cleanly by ρ-scaling.
        let (num_primal, sub_constraints) = build_primal_constraints(
            dim,
            subdomains,
            &norm_csrs,
            &dof_owners,
            &min_sub_diag,
            options,
        );

        // 4. Concurrently factor local constrained saddle systems M^(s), compute Ψ^(s) & K_Π^(s),
        //    and (for Hybrid mode) factor interior Dirichlet blocks K_II^(s).
        let build_inputs: Vec<SubdomainBuildInput<'_, T>> = (0..n_subs)
            .map(|s| SubdomainBuildInput {
                local_to_global: &subdomains[s].local_to_global,
                k_csr: &norm_csrs[s],
                weights: &weights_per_sub[s],
                constraints: &sub_constraints[s],
                dof_owners: &dof_owners,
            })
            .collect();

        let built_results = build_bddc_subdomains_rec(&build_inputs, options, exec)?;

        let mut built_subs = Vec::with_capacity(n_subs);
        let mut local_k_pi: Vec<(Vec<usize>, Mat<f64>)> = Vec::with_capacity(n_subs);
        let mut local_offsets = Vec::with_capacity(n_subs + 1);
        local_offsets.push(0usize);
        let mut max_saddle_dim = 0usize;
        let mut max_interior_dim = 0usize;

        for (built, k_pi_s) in built_results {
            max_saddle_dim = max_saddle_dim.max(built.saddle_dim);
            max_interior_dim = max_interior_dim.max(built.interior_globals.len());
            local_offsets
                .push(local_offsets.last().copied().unwrap_or(0) + built.local_to_global.len());
            local_k_pi.push((built.primal_indices.clone(), k_pi_s));
            built_subs.push(built);
        }

        let total_local_dofs = local_offsets.last().copied().unwrap_or(0);

        // 5. Assemble and factor the global coarse primal Schur matrix K_Π = ∑ R_{Π,s}ᵀ K_Π^(s) R_{Π,s}.
        let coarse_solver =
            assemble_and_factor_coarse_primal(num_primal, &local_k_pi, options.cholesky_options)?;

        // 6. For Hybrid mode, assemble the global CSR matrix K = ∑ R_sᵀ K^(s) R_s for exact
        //    interior residual updates.
        let global_csr = if options.mode == BddcMode::Hybrid {
            Some(assemble_global_csr(dim, subdomains, &norm_csrs)?)
        } else {
            None
        };

        Ok(Self {
            dim,
            subdomains: built_subs,
            local_offsets,
            total_local_dofs,
            max_saddle_dim,
            max_interior_dim,
            num_primal,
            coarse_solver,
            global_csr,
            options,
        })
    }

    /// Build a [`BddcPreconditioner`] algebraically from a single global sparse SPD matrix `mat`
    /// by partitioning its graph via [`partition_graph_kway`] and splitting edges into exact
    /// non-overlapping Neumann subdomain matrices `K^(s)` satisfying `∑_s R_sᵀ K^(s) R_s = mat`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if `options`
    /// is invalid, [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains non-finite values, or propagates partitioning / factorization errors.
    pub fn from_matrix<I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        options: BddcOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if mat.values().iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }

        let n = mat.nrows();

        if n == 0 {
            return Self::from_subdomains(0, &[], options, exec);
        }

        let a_csr = symmetrize_to_csr(mat)?;
        let bs = options.block_size;

        if !n.is_multiple_of(bs) {
            return Err(SolveError::InvalidOption {
                name: "block_size",
                requirement: "matrix dimension must be a multiple of block_size",
            });
        }

        let n_nodes = n / bs;
        let (node_ptrs, node_idx) = build_nodal_adjacency(&a_csr, bs);
        let p = options.num_subdomains.clamp(1, n_nodes);

        let node_owner = if p == 1 {
            vec![0usize; n_nodes]
        } else {
            let part = partition_graph_kway(
                n_nodes,
                &node_ptrs,
                &node_idx,
                None,
                PartitionOptions::new(p),
                exec,
            )?;
            part.part_of
        };

        let subdomains = split_matrix_into_neumann_subdomains(&a_csr, bs, &node_owner, p)?;

        Self::from_subdomains(n, &subdomains, options, exec)
    }

    /// Global operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of non-overlapping subdomains.
    #[inline]
    pub fn num_subdomains(&self) -> usize {
        self.subdomains.len()
    }

    /// Number of global primal continuity DOFs `dim(Π)`.
    #[inline]
    pub fn num_primal_dofs(&self) -> usize {
        self.num_primal
    }

    /// Active options used to construct this preconditioner.
    #[inline]
    pub fn options(&self) -> BddcOptions {
        self.options
    }

    /// Apply the additive BDDC operator `out = M_BDDC^{-1} rhs` into `out` (zero heap allocs).
    fn apply_additive_into(
        &self,
        rhs: &[T],
        out: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        out.fill(T::ZERO);

        if self.subdomains.is_empty() {
            return Ok(());
        }

        let np = self.num_primal;
        let (mut r_pi, stack) = stack.make_aligned_with::<f64>(np, LANE_ALIGN, |_| 0.0);

        // Step 1 & 2: Compute weighted local RHS r^(s) = W^(s) R_s rhs, accumulate coarse primal
        // RHS r_Π = ∑ R_{Π,s}ᵀ Ψ^(s)ᵀ r^(s), and solve local constrained saddle systems M^(s).
        if exec.lanes() <= 1 || self.subdomains.len() <= 1 {
            let (mut local_u, stack) =
                stack.make_aligned_with::<T>(self.total_local_dofs, LANE_ALIGN, |_| T::ZERO);

            {
                let (mut saddle_rhs, local_stack) =
                    stack.make_aligned_with::<T>(self.max_saddle_dim, LANE_ALIGN, |_| T::ZERO);

                for (s_idx, sub) in self.subdomains.iter().enumerate() {
                    exec.check_cancelled()?;
                    let ns = sub.local_to_global.len();
                    let off = self.local_offsets[s_idx];
                    let u_s = &mut local_u[off..off + ns];

                    for loc in 0..ns {
                        let g = sub.local_to_global[loc];
                        let wr = sub.weights[loc] * rhs[g];
                        u_s[loc] = wr;
                        saddle_rhs[loc] = wr;
                    }

                    // Accumulate r_Π += Ψ^(s)ᵀ r^(s).
                    for (c, &p_idx) in sub.primal_indices.iter().enumerate() {
                        let mut dot = 0.0_f64;

                        for loc in 0..ns {
                            dot += sub.psi[(loc, c)].to_f64() * u_s[loc].to_f64();
                        }

                        r_pi[p_idx] += dot;
                    }

                    // Local zero-primal solve: M^(s) [u_loc^(s); λ] = [r^(s); 0].
                    for slot in &mut saddle_rhs[ns..sub.saddle_dim] {
                        *slot = T::ZERO;
                    }

                    sub.saddle_lu.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut saddle_rhs[..sub.saddle_dim]),
                        ConjTrans::NoTrans,
                        Executor::Seq,
                        Scratch::Fixed(local_stack),
                    )?;

                    u_s.copy_from_slice(&saddle_rhs[..ns]);
                }
            }

            // Step 3: Solve global coarse primal system K_Π u_Π = r_Π.
            self.solve_coarse_primal_in_place(&mut r_pi, stack)?;

            // Step 4: Combine u^(s) = u_loc^(s) + Ψ^(s) R_{Π,s} u_Π and scatter via W^(s).
            for (s_idx, sub) in self.subdomains.iter().enumerate() {
                let ns = sub.local_to_global.len();
                let off = self.local_offsets[s_idx];
                let u_s = &mut local_u[off..off + ns];

                for (c, &p_idx) in sub.primal_indices.iter().enumerate() {
                    let u_p = T::from_f64(r_pi[p_idx]);

                    if u_p == T::ZERO {
                        continue;
                    }

                    for loc in 0..ns {
                        u_s[loc] = Arithmetic::mul_add(sub.psi[(loc, c)], u_p, u_s[loc]);
                    }
                }

                for loc in 0..ns {
                    let g = sub.local_to_global[loc];
                    out[g] = Arithmetic::mul_add(sub.weights[loc], u_s[loc], out[g]);
                }
            }

            return Ok(());
        }

        // Parallel path via Executor binary fission across subdomains.
        let (mut local_u, stack) =
            stack.make_aligned_with::<T>(self.total_local_dofs, LANE_ALIGN, |_| T::ZERO);

        // First accumulate r_Π deterministically from weighted RHS (cheap O(∑ n_s * n_{Π,s})).
        for sub in &self.subdomains {
            let ns = sub.local_to_global.len();

            for (c, &p_idx) in sub.primal_indices.iter().enumerate() {
                let mut dot = 0.0_f64;

                for loc in 0..ns {
                    let g = sub.local_to_global[loc];
                    dot += sub.psi[(loc, c)].to_f64() * (sub.weights[loc] * rhs[g]).to_f64();
                }

                r_pi[p_idx] += dot;
            }
        }

        solve_bddc_locals_parallel(
            &self.subdomains,
            &self.local_offsets,
            0,
            rhs,
            &mut local_u,
            exec,
            stack,
        )?;

        self.solve_coarse_primal_in_place(&mut r_pi, stack)?;

        for (s_idx, sub) in self.subdomains.iter().enumerate() {
            let ns = sub.local_to_global.len();
            let off = self.local_offsets[s_idx];
            let u_s = &mut local_u[off..off + ns];

            for (c, &p_idx) in sub.primal_indices.iter().enumerate() {
                let u_p = T::from_f64(r_pi[p_idx]);

                if u_p == T::ZERO {
                    continue;
                }

                for loc in 0..ns {
                    u_s[loc] = Arithmetic::mul_add(sub.psi[(loc, c)], u_p, u_s[loc]);
                }
            }

            for loc in 0..ns {
                let g = sub.local_to_global[loc];
                out[g] = Arithmetic::mul_add(sub.weights[loc], u_s[loc], out[g]);
            }
        }

        Ok(())
    }

    /// Apply exact local interior Dirichlet solves `out = ∑ R_{I,s}ᵀ (K_{II}^(s))⁻¹ R_{I,s} rhs`.
    fn apply_interior_dirichlet_into(
        &self,
        rhs: &[T],
        out: &mut [T],
        accum: bool,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if !accum {
            out.fill(T::ZERO);
        }

        if self.max_interior_dim == 0 {
            return Ok(());
        }

        let (mut buf, stack) =
            stack.make_aligned_with::<T>(self.max_interior_dim, LANE_ALIGN, |_| T::ZERO);

        for sub in &self.subdomains {
            let Some(ref chol) = sub.interior_chol else {
                continue;
            };

            let ni = sub.interior_globals.len();

            if ni == 0 {
                continue;
            }

            let slice = &mut buf[..ni];

            for (loc, &g) in sub.interior_globals.iter().enumerate() {
                slice[loc] = rhs[g];
            }

            chol.solve_vec_in_place(
                VectorViewMut::from_slice(slice),
                Executor::Seq,
                Scratch::Fixed(stack),
            )?;

            for (loc, &g) in sub.interior_globals.iter().enumerate() {
                out[g] += slice[loc];
            }
        }

        Ok(())
    }

    fn solve_coarse_primal_in_place(
        &self,
        r_pi: &mut [f64],
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let np = self.num_primal;

        if np == 0 {
            return Ok(());
        }

        match &self.coarse_solver {
            CoarsePrimalSolver::Empty => Ok(()),
            CoarsePrimalSolver::DenseChol(chol) => potrf::solve_with_cholesky_in_place(
                chol.view(),
                Side::Lower,
                VectorViewMut::from_slice(r_pi).into_matrix(),
                Executor::Seq,
                stack,
            ),
            CoarsePrimalSolver::SparseChol(chol) => {
                let (mut t_vec, stack) =
                    stack.make_aligned_with::<T>(np, LANE_ALIGN, |i| T::from_f64(r_pi[i]));

                chol.solve_vec_in_place(
                    VectorViewMut::from_slice(&mut t_vec),
                    Executor::Seq,
                    Scratch::Fixed(stack),
                )?;

                for i in 0..np {
                    r_pi[i] = t_vec[i].to_f64();
                }

                Ok(())
            }
        }
    }

    fn per_lane_local_req(&self) -> StackReq {
        let mut max_lu = StackReq::EMPTY;

        for sub in &self.subdomains {
            max_lu = max_lu.or(sub.saddle_lu.solve_scratch_req(1, Executor::Seq));
        }

        StackReq::new_aligned::<T>(self.max_saddle_dim, LANE_ALIGN).and(max_lu)
    }

    fn coarse_solve_req(&self) -> StackReq {
        let np = self.num_primal;

        match &self.coarse_solver {
            CoarsePrimalSolver::Empty => StackReq::EMPTY,
            CoarsePrimalSolver::DenseChol(_) => {
                potrf::solve_scratch_req::<f64>(np, 1, Executor::Seq)
            }
            CoarsePrimalSolver::SparseChol(chol) => StackReq::new_aligned::<T>(np, LANE_ALIGN)
                .and(chol.solve_scratch_req(1, Executor::Seq)),
        }
    }

    fn interior_solve_req(&self) -> StackReq {
        if self.max_interior_dim == 0 {
            return StackReq::EMPTY;
        }

        let mut max_chol = StackReq::EMPTY;

        for sub in &self.subdomains {
            if let Some(ref chol) = sub.interior_chol {
                max_chol = max_chol.or(chol.solve_scratch_req(1, Executor::Seq));
            }
        }

        StackReq::new_aligned::<T>(self.max_interior_dim, LANE_ALIGN).and(max_chol)
    }
}

impl<T: KernelReal> Preconditioner<T> for BddcPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim;

        if n == 0 {
            return StackReq::EMPTY;
        }

        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let outer_vecs = v.and(v).and(v).and(v);
        let r_pi_req = StackReq::new_aligned::<f64>(self.num_primal, LANE_ALIGN);
        let local_u_req = StackReq::new_aligned::<T>(self.total_local_dofs, LANE_ALIGN);

        let per_lane = self.per_lane_local_req();
        let local_phase = if exec.lanes() <= 1 || self.subdomains.len() <= 1 {
            per_lane
        } else {
            exec.fission_scratch_req(per_lane)
        };

        let additive_req = r_pi_req
            .and(local_u_req)
            .and(local_phase.or(self.coarse_solve_req()));
        let interior_req = self.interior_solve_req();

        outer_vecs.and(additive_req.or(interior_req))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.dim;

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

        let (r_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r[i]);
        let (mut z_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w1, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut w2, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        match self.options.mode {
            BddcMode::Additive => {
                self.apply_additive_into(&r_buf, &mut z_buf, exec, stack)?;
            }
            BddcMode::Hybrid => {
                // Symmetric pre-interior, additive BDDC, post-interior static condensation:
                // 1. z_1 = M_Dir^{-1} r
                self.apply_interior_dirichlet_into(&r_buf, &mut z_buf, false, stack)?;

                // 2. r_1 = r - K z_1
                w1.copy_from_slice(&r_buf);

                if let Some(ref k_csr) = self.global_csr {
                    spmv_with_executor(
                        k_csr.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(&z_buf),
                        VectorViewMut::from_slice(&mut w1),
                        Accum::Add,
                        -T::ONE,
                        exec,
                    )?;
                }

                // 3. z_2 = M_BDDC^{-1} r_1
                self.apply_additive_into(&w1, &mut w2, exec, stack)?;

                for i in 0..n {
                    z_buf[i] += w2[i];
                }

                // 4. r_2 = r_1 - K z_2
                if let Some(ref k_csr) = self.global_csr {
                    spmv_with_executor(
                        k_csr.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(&w2),
                        VectorViewMut::from_slice(&mut w1),
                        Accum::Add,
                        -T::ONE,
                        exec,
                    )?;
                }

                // 5. z = z_1 + z_2 + M_Dir^{-1} r_2
                self.apply_interior_dirichlet_into(&w1, &mut z_buf, true, stack)?;
            }
        }

        for i in 0..n {
            z[i] = z_buf[i];
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        _trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply(r, z, exec, stack)
    }
}

/// One local primal constraint row on a subdomain: global primal index + `(local_dof, weight)` pairs.
#[derive(Clone, Debug)]
struct LocalPrimalConstraint {
    global_primal_idx: usize,
    entries: Vec<(usize, f64)>,
}

struct SubdomainBuildInput<'a, T: KernelReal> {
    local_to_global: &'a [usize],
    k_csr: &'a CompressedMat<T, usize>,
    weights: &'a [T],
    constraints: &'a [LocalPrimalConstraint],
    dof_owners: &'a [Vec<usize>],
}

/// Classify interface DOFs into disjoint-support vertex and contrast-clustered connected-component
/// edge/face average constraints.
fn build_primal_constraints<T: KernelReal>(
    dim: usize,
    subdomains: &[BddcSubdomain<T>],
    norm_csrs: &[CompressedMat<T, usize>],
    dof_owners: &[Vec<usize>],
    global_diag_sum: &[f64],
    options: BddcOptions,
) -> (usize, Vec<Vec<LocalPrimalConstraint>>) {
    let n_subs = subdomains.len();
    let bs = options.block_size;

    // Build global strong-coupling adjacency among interface DOFs so disconnected high-contrast
    // channels crossing the same interface edge split into independent primal equivalence classes.
    let mut iface_adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (s_idx, sub) in subdomains.iter().enumerate() {
        let csr = &norm_csrs[s_idx];

        for (loc_r, &gr) in sub.local_to_global.iter().enumerate() {
            if dof_owners[gr].len() < 2 {
                continue;
            }

            let (rc, rv) = csr.as_view().lane(loc_r);

            for (&loc_c, &v) in rc.iter().zip(rv) {
                if loc_c == loc_r || v == T::ZERO {
                    continue;
                }

                let gc = sub.local_to_global[loc_c];

                if dof_owners[gc].len() >= 2 {
                    iface_adj.entry(gr).or_default().push(gc);
                }
            }
        }
    }

    // Group interface DOFs (multiplicity >= 2) by (owner_set, component, log-stiffness cluster).
    let mut raw_classes: BTreeMap<(Vec<usize>, usize, i32), Vec<usize>> = BTreeMap::new();

    for (g, owners) in dof_owners.iter().enumerate() {
        if owners.len() >= 2 {
            let bucket = if options.stiffness_scaling && global_diag_sum[g] > 0.0 {
                (global_diag_sum[g].log10() / 2.0).round() as i32
            } else {
                0
            };
            raw_classes
                .entry((owners.clone(), g % bs, bucket))
                .or_default()
                .push(g);
        }
    }

    // Split each raw class into connected components within the interface graph.
    let mut classes: Vec<(Vec<usize>, usize, Vec<usize>)> = Vec::new();
    let mut in_class = vec![false; dim];
    let mut visited = vec![false; dim];
    let mut queue = Vec::new();

    for ((owners, comp, _bucket), dofs) in raw_classes {
        if dofs.len() <= 1 {
            classes.push((owners, comp, dofs));
            continue;
        }

        for &g in &dofs {
            in_class[g] = true;
            visited[g] = false;
        }

        for &start in &dofs {
            if visited[start] {
                continue;
            }

            visited[start] = true;
            queue.clear();
            queue.push(start);
            let mut comp_dofs = Vec::new();
            let mut head = 0usize;

            while head < queue.len() {
                let u = queue[head];
                head += 1;
                comp_dofs.push(u);

                if let Some(nbrs) = iface_adj.get(&u) {
                    for &v in nbrs {
                        if in_class[v] && !visited[v] {
                            visited[v] = true;
                            queue.push(v);
                        }
                    }
                }
            }

            comp_dofs.sort_unstable();
            classes.push((owners.clone(), comp, comp_dofs));
        }

        for &g in &dofs {
            in_class[g] = false;
        }
    }

    let mut is_vertex_dof = vec![false; dim];
    let mut sub_comp_primal_count = vec![vec![0usize; bs]; n_subs];

    // All singleton equivalence classes (true corners/vertices and 1-node high-contrast channel
    // crossings) become pointwise primal vertices.
    for (owners, comp, dofs) in &classes {
        if dofs.len() == 1 {
            is_vertex_dof[dofs[0]] = true;

            for &s in owners {
                sub_comp_primal_count[s][*comp] += 1;
            }
        }
    }

    // Track connected edge/face classes (size >= 2) that will receive average constraints.
    let mut avg_classes: Vec<(Vec<usize>, usize, Vec<usize>)> = Vec::new();

    for (owners, comp, dofs) in classes {
        if dofs.len() > 1 {
            if options.enable_edge_averages {
                for &s in &owners {
                    sub_comp_primal_count[s][comp] += 1;
                }
            }

            avg_classes.push((owners, comp, dofs));
        }
    }

    // Ensure every subdomain & component has at least `min_primal_per_component` primal constraints
    // (promoting endpoints of shared edges/faces to pointwise vertices and removing them from the
    // average class to maintain strictly disjoint support!).
    for (owners, comp, dofs) in &mut avg_classes {
        let mut idx = 0usize;

        while !dofs.is_empty()
            && owners
                .iter()
                .any(|&s| sub_comp_primal_count[s][*comp] < options.min_primal_per_component)
        {
            // Pick alternating endpoints of the interface class for good geometric leverage.
            let pick_pos = if idx.is_multiple_of(2) {
                0
            } else {
                dofs.len() - 1
            };
            let g = dofs.remove(pick_pos);
            is_vertex_dof[g] = true;

            for &s in owners.iter() {
                sub_comp_primal_count[s][*comp] += 1;
            }

            idx += 1;
        }
    }

    // Build global-to-local index maps per subdomain for fast constraint assembly.
    let mut sub_g2l: Vec<BTreeMap<usize, usize>> = Vec::with_capacity(n_subs);

    for sub in subdomains {
        let mut map = BTreeMap::new();

        for (loc, &g) in sub.local_to_global.iter().enumerate() {
            map.insert(g, loc);
        }

        sub_g2l.push(map);
    }

    let mut sub_constraints: Vec<Vec<LocalPrimalConstraint>> = vec![Vec::new(); n_subs];
    let mut next_primal = 0usize;

    // 1. Pointwise primal vertex constraints: u_g^(s) = u_{Π, v}.
    for (g, &is_v) in is_vertex_dof.iter().enumerate() {
        if !is_v {
            continue;
        }

        let p_id = next_primal;
        next_primal += 1;

        for &s in &dof_owners[g] {
            if let Some(&loc) = sub_g2l[s].get(&g) {
                sub_constraints[s].push(LocalPrimalConstraint {
                    global_primal_idx: p_id,
                    entries: vec![(loc, 1.0)],
                });
            }
        }
    }

    // 2. Disjoint edge/face average constraints: (1 / |E|) ∑_{g ∈ E} u_g^(s) = u_{Π, E}.
    if options.enable_edge_averages {
        for (owners, _comp, dofs) in avg_classes {
            if dofs.is_empty() {
                continue;
            }

            let p_id = next_primal;
            next_primal += 1;
            let inv_len = 1.0 / (dofs.len() as f64);

            for &s in &owners {
                let mut entries = Vec::with_capacity(dofs.len());

                for &g in &dofs {
                    if let Some(&loc) = sub_g2l[s].get(&g) {
                        entries.push((loc, inv_len));
                    }
                }

                if !entries.is_empty() {
                    sub_constraints[s].push(LocalPrimalConstraint {
                        global_primal_idx: p_id,
                        entries,
                    });
                }
            }
        }
    }

    (next_primal, sub_constraints)
}

#[allow(clippy::type_complexity)]
fn build_bddc_subdomains_rec<T: KernelReal>(
    inputs: &[SubdomainBuildInput<'_, T>],
    options: BddcOptions,
    exec: Executor<'_>,
) -> Result<Vec<(BuiltBddcSubdomain<T>, Mat<f64>)>, SolveError> {
    let count = inputs.len();

    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count == 1 {
        let mut out = Vec::with_capacity(count);

        for inp in inputs {
            exec.check_cancelled()?;
            out.push(build_one_bddc_subdomain(inp, options)?);
        }

        return Ok(out);
    }

    let mid = count / 2;
    let (left, right) = inputs.split_at(mid);

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| build_bddc_subdomains_rec(left, options, le),
        |re, _| build_bddc_subdomains_rec(right, options, re),
    );

    let mut out = res_l?;
    out.extend(res_r?);

    Ok(out)
}

fn build_one_bddc_subdomain<T: KernelReal>(
    inp: &SubdomainBuildInput<'_, T>,
    options: BddcOptions,
) -> Result<(BuiltBddcSubdomain<T>, Mat<f64>), SolveError> {
    let ns = inp.local_to_global.len();
    let n_c = inp.constraints.len();
    let saddle_dim = ns + n_c;

    // 1. Assemble augmented saddle matrix M^(s) = [[K^(s), C^(s)ᵀ], [C^(s), 0]] in CSC for SparseLu.
    let saddle_csc = build_subdomain_saddle_csc(inp.k_csr, inp.constraints)?;
    let sym_req = SymbolicLu::<usize>::analyze_scratch_req(saddle_dim, Executor::Seq);
    let fac_req = SymbolicLu::<usize>::factor_scratch_req_for_dim::<T>(saddle_dim, Executor::Seq);
    let mut work_buf = MemBuffer::new(sym_req.or(fac_req));
    let sym = SymbolicLu::analyze(
        saddle_csc.pattern(),
        options.local_lu_options.symbolic,
        Executor::Seq,
        Scratch::Growable(&mut work_buf),
    )?;
    let saddle_lu = match SparseLu::factor(
        saddle_csc.as_view(),
        &sym,
        options.local_lu_options.numeric,
        Executor::Seq,
        Scratch::Growable(&mut work_buf),
    ) {
        Ok(lu) => lu,
        Err(SolveError::Numeric(_)) => {
            // If a floating subdomain still has an unconstrained rigid-body mode, add a tiny
            // relative regularization on K^(s) diagonals so the preconditioner remains nonsingular.
            let max_d = max_csr_diag(inp.k_csr).max(1.0);
            let shifted_k = inp.k_csr.add_diag(T::from_f64(max_d * 1e-10))?;
            let reg_csc = build_subdomain_saddle_csc(&shifted_k, inp.constraints)?;
            let reg_sym = SymbolicLu::analyze(
                reg_csc.pattern(),
                options.local_lu_options.symbolic,
                Executor::Seq,
                Scratch::Growable(&mut work_buf),
            )?;
            SparseLu::factor(
                reg_csc.as_view(),
                &reg_sym,
                options.local_lu_options.numeric,
                Executor::Seq,
                Scratch::Growable(&mut work_buf),
            )?
        }
        Err(other) => return Err(other),
    };

    // 2. Solve M^(s) [Ψ^(s); Λ^(s)] = [0; I_{n_c}] column by column for coarse basis Ψ^(s) and
    //    local coarse Schur contribution K_Π^(s) = -Λ^(s) = Ψ^(s)ᵀ K^(s) Ψ^(s).
    let mut psi = Mat::<T>::try_zeros(ns, n_c)?;
    let mut k_pi = Mat::<f64>::try_zeros(n_c, n_c)?;
    let mut rhs = vec![T::ZERO; saddle_dim];
    let mut solve_buf = MemBuffer::new(saddle_lu.solve_scratch_req(1, Executor::Seq));

    for col in 0..n_c {
        rhs.fill(T::ZERO);
        rhs[ns + col] = T::ONE;

        saddle_lu.solve_vec_in_place(
            VectorViewMut::from_slice(&mut rhs),
            ConjTrans::NoTrans,
            Executor::Seq,
            Scratch::Growable(&mut solve_buf),
        )?;

        for r in 0..ns {
            psi[(r, col)] = rhs[r];
        }

        for r in 0..n_c {
            k_pi[(r, col)] = -rhs[ns + r].to_f64();
        }
    }

    // Symmetrize K_Π^(s) numerically.
    for c in 0..n_c {
        for r in (c + 1)..n_c {
            let avg = 0.5 * (k_pi[(r, c)] + k_pi[(c, r)]);
            k_pi[(r, c)] = avg;
            k_pi[(c, r)] = avg;
        }
    }

    let primal_indices: Vec<usize> = inp
        .constraints
        .iter()
        .map(|c| c.global_primal_idx)
        .collect();

    // 3. For Hybrid mode, factor the local interior Dirichlet block K_{II}^(s) via SparseCholesky.
    let (interior_globals, interior_chol) = if options.mode == BddcMode::Hybrid {
        build_interior_cholesky(
            inp.local_to_global,
            inp.k_csr,
            inp.dof_owners,
            options.cholesky_options,
        )?
    } else {
        (Vec::new(), None)
    };

    Ok((
        BuiltBddcSubdomain {
            local_to_global: inp.local_to_global.to_vec(),
            weights: inp.weights.to_vec(),
            saddle_lu,
            saddle_dim,
            primal_indices,
            psi,
            interior_globals,
            interior_chol,
        },
        k_pi,
    ))
}

type InteriorCholeskyResult<T> = (Vec<usize>, Option<SparseCholesky<T, usize>>);

fn build_interior_cholesky<T: KernelReal>(
    local_to_global: &[usize],
    k_csr: &CompressedMat<T, usize>,
    dof_owners: &[Vec<usize>],
    chol_opts: CholeskyOptions,
) -> Result<InteriorCholeskyResult<T>, SolveError> {
    let ns = local_to_global.len();
    let mut local_to_int = vec![UNASSIGNED; ns];
    let mut int_locals = Vec::new();
    let mut int_globals = Vec::new();

    for (loc, &g) in local_to_global.iter().enumerate() {
        if dof_owners[g].len() == 1 {
            local_to_int[loc] = int_locals.len();
            int_locals.push(loc);
            int_globals.push(g);
        }
    }

    let ni = int_locals.len();

    if ni == 0 {
        return Ok((int_globals, None));
    }

    // Extract lower-triangular CSC submatrix K_{II}^(s).
    let mut ptrs = Vec::with_capacity(ni + 1);
    let mut rows = Vec::with_capacity(ni.saturating_mul(6));
    let mut vals = Vec::with_capacity(ni.saturating_mul(6));
    ptrs.push(0usize);
    let mut col_entries: Vec<(usize, T)> = Vec::new();

    for (int_c, &loc_c) in int_locals.iter().enumerate() {
        col_entries.clear();
        let (rc, rv) = k_csr.as_view().lane(loc_c);

        for (&loc_r, &v) in rc.iter().zip(rv) {
            let int_r = local_to_int[loc_r];

            if int_r != UNASSIGNED && int_r >= int_c {
                col_entries.push((int_r, v));
            }
        }

        col_entries.sort_unstable_by_key(|&(r, _)| r);

        for (r, v) in col_entries.drain(..) {
            rows.push(r);
            vals.push(v);
        }

        ptrs.push(vals.len());
    }

    let pat = CompressedPattern::new(Major::Col, ni, ni, ptrs, rows)?;
    let k_ii = CompressedMat::from_pattern_and_values(pat, vals)?;
    let sym = SymbolicCholesky::analyze(
        k_ii.pattern(),
        chol_opts,
        Executor::Seq,
        MemStack::new(&mut []),
    )?;
    let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(Executor::Seq));
    let chol = SparseCholesky::factor(k_ii.as_view(), &sym, Executor::Seq, &mut buf).ok();

    Ok((int_globals, chol))
}

fn build_subdomain_saddle_csc<T: KernelReal>(
    k_csr: &CompressedMat<T, usize>,
    constraints: &[LocalPrimalConstraint],
) -> Result<CompressedMat<T, usize>, SolveError> {
    let ns = k_csr.nrows();
    let nc = constraints.len();
    let dim = ns + nc;

    // Build column lists for K^(s) (symmetric: row r == col r), C^(s) (bottom-left), and C^(s)ᵀ (top-right).
    let mut col_buckets: Vec<Vec<(usize, T)>> = vec![Vec::new(); dim];

    for r in 0..ns {
        let (rc, rv) = k_csr.as_view().lane(r);

        for (&c, &v) in rc.iter().zip(rv) {
            col_buckets[c].push((r, v));
        }
    }

    for (ci, con) in constraints.iter().enumerate() {
        let c_row = ns + ci;

        for &(loc, w) in &con.entries {
            let wt = T::from_f64(w);
            // Bottom-left C[ci, loc] -> row (ns + ci), col loc.
            col_buckets[loc].push((c_row, wt));
            // Top-right C^T[loc, ci] -> row loc, col (ns + ci).
            col_buckets[c_row].push((loc, wt));
        }
    }

    let mut ptrs = Vec::with_capacity(dim + 1);
    let mut rows = Vec::with_capacity(k_csr.nnz() + nc * 8);
    let mut vals = Vec::with_capacity(k_csr.nnz() + nc * 8);
    ptrs.push(0usize);

    for bucket in &mut col_buckets {
        bucket.sort_unstable_by_key(|&(r, _)| r);

        let mut i = 0usize;

        while i < bucket.len() {
            let r = bucket[i].0;
            let mut sum = bucket[i].1;
            i += 1;

            while i < bucket.len() && bucket[i].0 == r {
                sum += bucket[i].1;
                i += 1;
            }

            if sum != T::ZERO {
                rows.push(r);
                vals.push(sum);
            }
        }

        ptrs.push(vals.len());
    }

    let pat = CompressedPattern::new(Major::Col, dim, dim, ptrs, rows)?;

    Ok(CompressedMat::from_pattern_and_values(pat, vals)?)
}

fn assemble_and_factor_coarse_primal<T: KernelReal>(
    num_primal: usize,
    local_k_pi: &[(Vec<usize>, Mat<f64>)],
    chol_opts: CholeskyOptions,
) -> Result<CoarsePrimalSolver<T>, SolveError> {
    if num_primal == 0 {
        return Ok(CoarsePrimalSolver::Empty);
    }

    if num_primal <= 512 {
        let mut dense = Mat::<f64>::try_zeros(num_primal, num_primal)?;

        for (p_idx, k_s) in local_k_pi {
            for (lc, &gc) in p_idx.iter().enumerate() {
                for (lr, &gr) in p_idx.iter().enumerate() {
                    dense[(gr, gc)] += k_s[(lr, lc)];
                }
            }
        }

        for c in 0..num_primal {
            for r in (c + 1)..num_primal {
                let avg = 0.5 * (dense[(r, c)] + dense[(c, r)]);
                dense[(r, c)] = avg;
                dense[(c, r)] = avg;
            }
        }

        let mut work = dense.clone();
        let mut buf = MemBuffer::new(potrf::factor_scratch_req::<f64>(num_primal, Executor::Seq));

        if potrf::factor_in_place(
            work.view_mut(),
            Side::Lower,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .is_ok()
        {
            return Ok(CoarsePrimalSolver::DenseChol(work));
        }

        let mut max_d = 0.0_f64;

        for i in 0..num_primal {
            max_d = max_d.max(dense[(i, i)].abs());
        }

        let scale = max_d.max(1.0);

        for &rel in &[1e-12, 1e-10, 1e-8, 1e-6, 1e-4] {
            work = dense.clone();

            for i in 0..num_primal {
                work[(i, i)] += scale * rel;
            }

            if potrf::factor_in_place(
                work.view_mut(),
                Side::Lower,
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .is_ok()
            {
                return Ok(CoarsePrimalSolver::DenseChol(work));
            }
        }

        return Err(SolveError::not_positive_definite(0));
    }

    // Large coarse space (> 512 primal DOFs): assemble lower-triangular CSC and factor via SparseCholesky.
    let mut cols_acc: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); num_primal];

    for (p_idx, k_s) in local_k_pi {
        for (lc, &gc) in p_idx.iter().enumerate() {
            for (lr, &gr) in p_idx.iter().enumerate() {
                if gr >= gc {
                    *cols_acc[gc].entry(gr).or_insert(0.0) += k_s[(lr, lc)];
                }
            }
        }
    }

    let mut ptrs = Vec::with_capacity(num_primal + 1);
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    ptrs.push(0usize);

    for (c, map) in cols_acc.into_iter().enumerate() {
        for (r, v) in map {
            if v != 0.0 || r == c {
                rows.push(r);
                vals.push(T::from_f64(v));
            }
        }

        ptrs.push(vals.len());
    }

    let pat = CompressedPattern::new(Major::Col, num_primal, num_primal, ptrs, rows)?;
    let k_pi_csc = CompressedMat::from_pattern_and_values(pat, vals)?;
    let sym = SymbolicCholesky::analyze(
        k_pi_csc.pattern(),
        chol_opts,
        Executor::Seq,
        MemStack::new(&mut []),
    )?;
    let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(Executor::Seq));
    let chol = SparseCholesky::factor(k_pi_csc.as_view(), &sym, Executor::Seq, &mut buf)?;

    Ok(CoarsePrimalSolver::SparseChol(Box::new(chol)))
}

fn assemble_global_csr<T: KernelReal>(
    dim: usize,
    subdomains: &[BddcSubdomain<T>],
    norm_csrs: &[CompressedMat<T, usize>],
) -> Result<CompressedMat<T, usize>, SolveError> {
    let mut row_maps: Vec<BTreeMap<usize, T>> = vec![BTreeMap::new(); dim];

    for (sub, csr) in subdomains.iter().zip(norm_csrs.iter()) {
        for (loc_r, &gr) in sub.local_to_global.iter().enumerate() {
            let (rc, rv) = csr.as_view().lane(loc_r);

            for (&loc_c, &v) in rc.iter().zip(rv) {
                let gc = sub.local_to_global[loc_c];
                *row_maps[gr].entry(gc).or_insert(T::ZERO) += v;
            }
        }
    }

    let mut ptrs = Vec::with_capacity(dim + 1);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    ptrs.push(0usize);

    for (r, map) in row_maps.into_iter().enumerate() {
        for (c, v) in map {
            if v != T::ZERO || c == r {
                cols.push(c);
                vals.push(v);
            }
        }

        ptrs.push(vals.len());
    }

    let pat = CompressedPattern::new(Major::Row, dim, dim, ptrs, cols)?;

    Ok(CompressedMat::from_pattern_and_values(pat, vals)?)
}

#[allow(clippy::too_many_arguments)]
fn solve_bddc_locals_parallel<T: KernelReal>(
    subdomains: &[BuiltBddcSubdomain<T>],
    offsets: &[usize],
    base_idx: usize,
    rhs: &[T],
    local_u: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let count = subdomains.len();

    if count == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || count == 1 {
        let max_s = subdomains.iter().map(|s| s.saddle_dim).max().unwrap_or(0);
        let (mut saddle_rhs, stack) = stack.make_aligned_with::<T>(max_s, LANE_ALIGN, |_| T::ZERO);
        let base_off = offsets[base_idx];

        for (loc_k, sub) in subdomains.iter().enumerate() {
            exec.check_cancelled()?;
            let ns = sub.local_to_global.len();

            for loc in 0..ns {
                let g = sub.local_to_global[loc];
                saddle_rhs[loc] = sub.weights[loc] * rhs[g];
            }

            for slot in &mut saddle_rhs[ns..sub.saddle_dim] {
                *slot = T::ZERO;
            }

            sub.saddle_lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut saddle_rhs[..sub.saddle_dim]),
                ConjTrans::NoTrans,
                Executor::Seq,
                Scratch::Fixed(stack),
            )?;

            let dst_off = offsets[base_idx + loc_k] - base_off;
            local_u[dst_off..dst_off + ns].copy_from_slice(&saddle_rhs[..ns]);
        }

        return Ok(());
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((count * left_lanes) / exec.lanes()).clamp(1, count - 1);
    let (l_subs, r_subs) = subdomains.split_at(mid);
    let split = offsets[base_idx + mid] - offsets[base_idx];
    let (l_out, r_out) = local_u.split_at_mut(split);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| solve_bddc_locals_parallel(l_subs, offsets, base_idx, rhs, l_out, le, ls),
        |re, rs| solve_bddc_locals_parallel(r_subs, offsets, base_idx + mid, rhs, r_out, re, rs),
    );

    res_l?;
    res_r
}

/// Split a global symmetric CSR matrix `a_csr` into non-overlapping Neumann subdomains whose sum
/// equals `a_csr` exactly (`∑_s R_sᵀ K^(s) R_s = a_csr`).
fn split_matrix_into_neumann_subdomains<T: KernelReal>(
    a_csr: &CompressedMat<T, usize>,
    bs: usize,
    node_owner: &[usize],
    num_parts: usize,
) -> Result<Vec<BddcSubdomain<T>>, SolveError> {
    let n = a_csr.nrows();
    let mut sub_entries: Vec<BTreeMap<(usize, usize), T>> = vec![BTreeMap::new(); num_parts];
    let mut sub_dofs: Vec<Vec<usize>> = vec![Vec::new(); num_parts];

    // Every DOF belongs at least to its owning partition.
    for (g, _) in (0..n).enumerate() {
        let s = node_owner[g / bs].min(num_parts - 1);
        sub_dofs[s].push(g);
    }

    // Track total diagonal mass absorbed by edges at each global DOF.
    let mut edge_diag_sum = vec![T::ZERO; n];

    for r in 0..n {
        let (rc, rv) = a_csr.as_view().lane(r);

        for (&c, &v) in rc.iter().zip(rv) {
            if c <= r || v == T::ZERO {
                continue;
            }

            let sr = node_owner[r / bs].min(num_parts - 1);
            let sc = node_owner[c / bs].min(num_parts - 1);

            let owner = sr.min(sc);

            sub_dofs[owner].push(r);
            sub_dofs[owner].push(c);

            // Elementary 2x2 SPSD edge stiffness matrix:
            // - For negative off-diagonal `v = -k < 0`: `k * [[1, -1], [-1, 1]]`
            // - For positive off-diagonal `v = +k > 0`: `k * [[1, +1], [+1, 1]]`
            let diag_contrib = v.abs();
            edge_diag_sum[r] += diag_contrib;
            edge_diag_sum[c] += diag_contrib;

            let map = &mut sub_entries[owner];
            *map.entry((r, r)).or_insert(T::ZERO) += diag_contrib;
            *map.entry((c, c)).or_insert(T::ZERO) += diag_contrib;
            *map.entry((r, c)).or_insert(T::ZERO) += v;
            *map.entry((c, r)).or_insert(T::ZERO) += v;
        }
    }

    // Add remaining global diagonal (Dirichlet BC / reaction / mass term) to each DOF's owner.
    for r in 0..n {
        let a_rr = a_csr.get(r, r).copied().unwrap_or(T::ZERO);
        let rem = a_rr - edge_diag_sum[r];

        if rem != T::ZERO {
            let s = node_owner[r / bs].min(num_parts - 1);
            *sub_entries[s].entry((r, r)).or_insert(T::ZERO) += rem;
        }
    }

    let mut out = Vec::new();

    for (s, dofs) in sub_dofs.iter_mut().enumerate() {
        dofs.sort_unstable();
        dofs.dedup();

        if dofs.is_empty() {
            continue;
        }

        let ns = dofs.len();
        let mut g2l = BTreeMap::new();

        for (loc, &g) in dofs.iter().enumerate() {
            g2l.insert(g, loc);
        }

        let mut row_buckets: Vec<Vec<(usize, T)>> = vec![Vec::new(); ns];

        for (&(gr, gc), &v) in &sub_entries[s] {
            if v == T::ZERO && gr != gc {
                continue;
            }

            if let (Some(&lr), Some(&lc)) = (g2l.get(&gr), g2l.get(&gc)) {
                row_buckets[lr].push((lc, v));
            }
        }

        let mut ptrs = Vec::with_capacity(ns + 1);
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        ptrs.push(0usize);

        for (lr, bucket) in row_buckets.iter_mut().enumerate() {
            bucket.sort_unstable_by_key(|&(c, _)| c);

            for &(c, v) in bucket.iter() {
                if v != T::ZERO || c == lr {
                    cols.push(c);
                    vals.push(v);
                }
            }

            ptrs.push(vals.len());
        }

        let pat = CompressedPattern::new(Major::Row, ns, ns, ptrs, cols)?;
        let mat = CompressedMat::from_pattern_and_values(pat, vals)?;

        out.push(BddcSubdomain {
            local_to_global: dofs.clone(),
            matrix: mat,
        });
    }

    Ok(out)
}

fn symmetrize_to_csr<T: KernelReal, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = view.nrows();
    let owned_csr;
    let csr = if view.major() == Major::Row {
        view
    } else {
        owned_csr = view.to_csr()?;
        owned_csr.as_view()
    };

    let csc = csr.to_csc()?;
    let half = T::from_f64(0.5);

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut cols = Vec::with_capacity(csr.values().len());
    let mut vals = Vec::with_capacity(csr.values().len());
    ptrs.push(0usize);

    let mut marker = vec![UNASSIGNED; n];
    let mut acc = vec![T::ZERO; n];
    let mut active = Vec::new();

    for row in 0..n {
        active.clear();
        let (rc, rv) = csr.lane(row);

        for (&c_i, &v) in rc.iter().zip(rv) {
            let c = c_i.to_usize();
            marker[c] = row;
            active.push(c);
            acc[c] = if c == row { v } else { half * v };
        }

        let (cc, cv) = csc.as_view().lane(row);

        for (&c_i, &v) in cc.iter().zip(cv) {
            let c = c_i.to_usize();

            if c == row {
                continue;
            }

            if marker[c] != row {
                marker[c] = row;
                active.push(c);
                acc[c] = half * v;
            } else {
                acc[c] += half * v;
            }
        }

        active.sort_unstable();

        for &c in &active {
            let v = acc[c];
            acc[c] = T::ZERO;

            if v != T::ZERO || c == row {
                cols.push(c);
                vals.push(v);
            }
        }

        ptrs.push(cols.len());
    }

    let pat = CompressedPattern::new(Major::Row, n, n, ptrs, cols)?;

    Ok(CompressedMat::from_pattern_and_values(pat, vals)?)
}

fn build_nodal_adjacency<T: KernelReal>(
    csr: &CompressedMat<T, usize>,
    bs: usize,
) -> (Vec<usize>, Vec<usize>) {
    let n_nodes = csr.nrows() / bs;
    let mut ptrs = Vec::with_capacity(n_nodes + 1);
    let mut idx = Vec::new();
    ptrs.push(0usize);

    let mut nbrs = Vec::new();

    for node in 0..n_nodes {
        nbrs.clear();

        for lr in 0..bs {
            let row = node * bs + lr;

            for &c in csr.pattern().lane_indices(row) {
                let nb = c / bs;

                if nb != node {
                    nbrs.push(nb);
                }
            }
        }

        nbrs.sort_unstable();
        nbrs.dedup();
        idx.extend_from_slice(&nbrs);
        ptrs.push(idx.len());
    }

    (ptrs, idx)
}

fn max_csr_diag<T: KernelReal>(csr: &CompressedMat<T, usize>) -> f64 {
    let mut m = 0.0_f64;

    for i in 0..csr.nrows() {
        if let Some(&v) = csr.get(i, i) {
            m = m.max(v.to_f64().abs());
        }
    }

    m
}
