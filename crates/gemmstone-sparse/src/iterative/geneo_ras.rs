//! Two-level **GenEO** (*Generalized Eigenproblems in the Overlaps*) overlapping domain
//! decomposition preconditioner ([`GeneoRasPreconditioner`]) for high-contrast heterogeneous
//! elliptic PDEs.
//!
//! Combines:
//! - Multilevel `k`-way graph partitioning ([`crate::order::partition_graph_kway`]) into minimal-cut
//!   subdomains `Ω_i^0` expanded by `overlap` graph hops into `Ω_i`.
//! - Local generalized overlap eigenproblems `Ã_i p = λ (D_i A_i D_i) p` solved concurrently via
//!   [`gemmstone_dense::GeneralizedHermitianEigen`] (`Ã_i` = local Neumann stiffness,
//!   `A_i = R_i A R_iᵀ` = local Dirichlet stiffness, `D_i` = overlap partition of unity).
//! - Spectral coarse space `Z = [R_iᵀ D_i p_{i,k}]` over all modes with `λ_{i,k} < τ`, coupled
//!   with exact `FP64` Cholesky factorization of the Galerkin coarse matrix `E = Zᵀ A Z`.
//! - Parallel local subdomain solves via [`Executor`] binary fission and zero warm-loop heap
//!   allocations (`alloc_count == 0`) over [`MemStack`].
//!
//! Because the GenEO coarse space explicitly captures every low-energy high-contrast island or
//! channel crossing subdomain overlaps, the two-level condition number is bounded independently of
//! both mesh size `h` and coefficient jumps (`κ_coeff = 10^6+`).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use crate::cholesky::{CholeskyOptions, SparseCholesky, SymbolicCholesky};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::order::{PartitionOptions, partition_graph_kway};
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, Factorization, KernelReal, LANE_ALIGN, MemBuffer,
    MemStack, Preconditioner, Scratch, Side, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_dense::GeneralizedHermitianEigen;
use gemmstone_kernels::potrf;
use gemmstone_matrix::Mat;

const UNASSIGNED: usize = usize::MAX;

/// Two-level coarse/fine coupling strategy for [`GeneoRasPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GeneoMode {
    /// Symmetric Additive Schwarz with GenEO coarse space:
    /// `M⁻¹ = Z E⁻¹ Zᵀ + ∑_i R_iᵀ A_i⁻¹ R_i` (strictly SPD, compatible with `Cg`).
    AdditiveSymmetric,
    /// Symmetric Balancing / Hybrid two-level Schwarz with GenEO coarse space:
    /// `M⁻¹ = Q_0 + (I - Q_0 A) (∑_i R_iᵀ A_i⁻¹ R_i) (I - A Q_0)` where `Q_0 = Z E⁻¹ Zᵀ`
    /// (strictly SPD, maps every GenEO coarse mode to exact eigenvalue `1`, ideal for `Cg`).
    #[default]
    HybridSymmetric,
    /// Two-level Restricted Additive Schwarz with multiplicative GenEO coarse correction:
    /// `z_0 = Z E⁻¹ Zᵀ r`, `z = z_0 + M_RAS⁻¹ (r - A z_0)` (non-symmetric, ideal for `Gmres`).
    RestrictedAdditive,
}

/// Configuration options for [`GeneoRasPreconditioner::setup`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeneoRasOptions {
    /// Target number of subdomains `p` (default `8`; clamped to `[1, n]`).
    pub num_subdomains: usize,
    /// Number of graph-adjacency overlap hops around each owned subdomain (default `1`).
    pub overlap: usize,
    /// GenEO eigenvalue inclusion threshold `τ > 0` (`λ_{i,k} < τ` included in coarse space,
    /// default `0.15`).
    pub eig_threshold: f64,
    /// Minimum number of smallest GenEO eigenvectors kept per subdomain (default `1`).
    pub min_modes_per_subdomain: usize,
    /// Maximum number of GenEO eigenvectors kept per subdomain (default `16`).
    pub max_modes_per_subdomain: usize,
    /// Two-level coupling mode (default [`GeneoMode::HybridSymmetric`]).
    pub mode: GeneoMode,
    /// Fill-reducing ordering for local subdomain Cholesky factors.
    pub cholesky_options: CholeskyOptions,
}

impl Default for GeneoRasOptions {
    fn default() -> Self {
        Self {
            num_subdomains: 8,
            overlap: 1,
            eig_threshold: 0.15,
            min_modes_per_subdomain: 1,
            max_modes_per_subdomain: 16,
            mode: GeneoMode::HybridSymmetric,
            cholesky_options: CholeskyOptions::default(),
        }
    }
}

impl GeneoRasOptions {
    /// Return a copy with `num_subdomains` updated.
    #[inline]
    pub fn with_num_subdomains(mut self, num_subdomains: usize) -> Self {
        self.num_subdomains = num_subdomains;
        self
    }

    /// Return a copy with `overlap` updated.
    #[inline]
    pub fn with_overlap(mut self, overlap: usize) -> Self {
        self.overlap = overlap;
        self
    }

    /// Return a copy with `eig_threshold` (`τ`) updated.
    #[inline]
    pub fn with_eig_threshold(mut self, eig_threshold: f64) -> Self {
        self.eig_threshold = eig_threshold;
        self
    }

    /// Return a copy with `min_modes_per_subdomain` updated.
    #[inline]
    pub fn with_min_modes_per_subdomain(mut self, min_modes: usize) -> Self {
        self.min_modes_per_subdomain = min_modes;
        self
    }

    /// Return a copy with `max_modes_per_subdomain` updated.
    #[inline]
    pub fn with_max_modes_per_subdomain(mut self, max_modes: usize) -> Self {
        self.max_modes_per_subdomain = max_modes;
        self
    }

    /// Return a copy with `mode` updated.
    #[inline]
    pub fn with_mode(mut self, mode: GeneoMode) -> Self {
        self.mode = mode;
        self
    }

    /// Validate all GenEO-RAS options.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `num_subdomains == 0`, `overlap == 0`,
    /// `eig_threshold` is not finite and strictly positive, or
    /// `min_modes_per_subdomain > max_modes_per_subdomain`.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.num_subdomains == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_subdomains",
                requirement: "at least one",
            });
        }

        if self.overlap == 0 {
            return Err(SolveError::InvalidOption {
                name: "overlap",
                requirement: "at least one hop for GenEO overlap eigenproblems",
            });
        }

        if !self.eig_threshold.is_finite() || self.eig_threshold <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "eig_threshold",
                requirement: "finite and strictly positive",
            });
        }

        if self.max_modes_per_subdomain == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_modes_per_subdomain",
                requirement: "at least one",
            });
        }

        if self.min_modes_per_subdomain > self.max_modes_per_subdomain {
            return Err(SolveError::InvalidOption {
                name: "min_modes_per_subdomain",
                requirement: "must not exceed max_modes_per_subdomain",
            });
        }

        Ok(())
    }
}

/// Extracted local subdomain data used during parallel setup.
struct RawGeneoSubdomain<T: KernelReal> {
    global_nodes: Vec<usize>,
    owned_pairs: Vec<(usize, usize)>,
    pou_weights: Vec<f64>,
    dir_submat: CompressedMat<T, usize>,
    neu_dense: Mat<f64>,
    dir_dense: Mat<f64>,
}

/// Factored local subdomain paired with its selected sparse GenEO coarse basis columns (supported
/// exclusively on `global_nodes`).
#[derive(Clone, Debug)]
struct GeneoSubdomain<T: KernelReal> {
    global_nodes: Vec<usize>,
    owned_pairs: Vec<(usize, usize)>,
    chol: SparseCholesky<T, usize>,
    /// Local coarse basis columns `Z_i` (`global_nodes.len() × num_modes`), already scaled by the
    /// partition of unity `D_i` and unit-normalized.
    coarse_basis: Vec<Vec<T>>,
    /// Starting global coarse-column index for this subdomain in `0..coarse_dim`.
    coarse_col_start: usize,
}

/// Two-level **GenEO** (*Generalized Eigenproblems in the Overlaps*) domain-decomposition
/// preconditioner (`AdditiveSymmetric`, `HybridSymmetric`, and `RestrictedAdditive`).
///
/// Generic over `f32` and `f64`, using [`crate::order::partition_graph_kway`] +
/// [`gemmstone_dense::GeneralizedHermitianEigen`] + parallel local [`SparseCholesky`] solves with
/// zero warm-loop heap allocations (`alloc_count == 0`).
#[derive(Clone, Debug)]
pub struct GeneoRasPreconditioner<T: KernelReal> {
    dim: usize,
    a_csr: CompressedMat<T, usize>,
    subdomains: Vec<GeneoSubdomain<T>>,
    /// Starting offsets of each subdomain's full overlapping slice in a flat parallel scratch buffer.
    overlap_offsets: Vec<usize>,
    total_overlap_entries: usize,
    max_subdomain_size: usize,
    coarse_dim: usize,
    /// Dense `FP64` lower Cholesky factor of `E = Zᵀ A Z` (`coarse_dim × coarse_dim`).
    coarse_chol: Mat<f64>,
    options: GeneoRasOptions,
}

impl<T: KernelReal> GeneoRasPreconditioner<T> {
    /// Build a two-level [`GeneoRasPreconditioner`] purely algebraically from a square SPD matrix
    /// `mat` (CSR or CSC), constructing exact algebraic Neumann subdomain matrices for scalar
    /// elliptic / high-contrast diffusion PDEs.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if `options`
    /// fails validation, [`SolveError::NonSquare`] if `mat` is not square,
    /// [`SolveError::NonFinite`] if `mat` contains non-finite values, or propagates local
    /// Cholesky / generalized eigensolve errors.
    pub fn setup<I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        options: GeneoRasOptions,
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
            return Ok(Self {
                dim: 0,
                a_csr: CompressedMat::new(Major::Row, 0, 0, vec![0], Vec::new(), Vec::new())?,
                subdomains: Vec::new(),
                overlap_offsets: vec![0],
                total_overlap_entries: 0,
                max_subdomain_size: 0,
                coarse_dim: 0,
                coarse_chol: Mat::zeros(0, 0),
                options,
            });
        }

        let a_csr = to_symmetrized_csr(mat)?;
        let (adj_ptrs, adj_idx) = build_adjacency_from_csr(&a_csr);
        let p = options.num_subdomains.clamp(1, n);

        // 1. Partition 0..n into p minimal-cut non-overlapping subdomains via multilevel k-way.
        let owned_sets = if p == 1 {
            vec![(0..n).collect()]
        } else {
            let part =
                partition_graph_kway(n, &adj_ptrs, &adj_idx, None, PartitionOptions::new(p), exec)?;
            let mut sets: Vec<Vec<usize>> = vec![Vec::new(); p];

            for (node, &owner) in part.part_of.iter().enumerate() {
                sets[owner.min(p - 1)].push(node);
            }

            sets.retain(|s| !s.is_empty());

            if sets.is_empty() {
                vec![(0..n).collect()]
            } else {
                sets
            }
        };

        let active_p = owned_sets.len();

        // 2. Expand each owned subdomain by `options.overlap` hops. Nodes in the interior
        //    `overlap - 1` hops (always including all owned nodes `Ω_k^0`) carry the partition of
        //    unity `D_i`, while the outermost artificial boundary ring `∂Ω_i` has `D_i = 0`
        //    (exact Spillane et al. GenEO PoU, eliminating artificial cut-edge boundary spikes!).
        let mut visited_stamp = vec![UNASSIGNED; n];
        let mut inner_sets: Vec<Vec<usize>> = Vec::with_capacity(active_p);
        let mut overlap_sets: Vec<Vec<usize>> = Vec::with_capacity(active_p);
        let mut inner_multiplicity = vec![0usize; n];

        for (k, owned) in owned_sets.iter().enumerate() {
            exec.check_cancelled()?;
            let inner = if options.overlap > 1 {
                expand_subdomain(
                    owned,
                    options.overlap - 1,
                    &adj_ptrs,
                    &adj_idx,
                    k * 2,
                    &mut visited_stamp,
                )
            } else {
                let mut v = owned.clone();
                v.sort_unstable();
                v
            };

            for &g in &inner {
                inner_multiplicity[g] += 1;
            }

            let expanded = expand_subdomain(
                owned,
                options.overlap,
                &adj_ptrs,
                &adj_idx,
                k * 2 + 1,
                &mut visited_stamp,
            );

            inner_sets.push(inner);
            overlap_sets.push(expanded);
        }

        // 3. Extract local Dirichlet sparse submatrices A_i and algebraic Neumann dense matrices Ã_i.
        let mut global_to_local = vec![UNASSIGNED; n];
        let mut raw_subs: Vec<RawGeneoSubdomain<T>> = Vec::with_capacity(active_p);
        let mut overlap_offsets = Vec::with_capacity(active_p + 1);
        overlap_offsets.push(0usize);
        let mut max_subdomain_size = 0usize;

        for ((owned, inner), global_nodes) in
            owned_sets.iter().zip(inner_sets.iter()).zip(overlap_sets)
        {
            exec.check_cancelled()?;
            let m = global_nodes.len();
            max_subdomain_size = max_subdomain_size.max(m);
            overlap_offsets.push(overlap_offsets.last().copied().unwrap_or(0) + m);

            for (loc, &g) in global_nodes.iter().enumerate() {
                global_to_local[g] = loc;
            }

            let owned_pairs: Vec<(usize, usize)> =
                owned.iter().map(|&g| (global_to_local[g], g)).collect();
            let mut pou_weights = vec![0.0_f64; m];

            for &g in inner {
                let loc = global_to_local[g];

                if loc != UNASSIGNED {
                    pou_weights[loc] = 1.0 / (inner_multiplicity[g].max(1) as f64);
                }
            }

            let (dir_submat, dir_dense, neu_dense) =
                extract_dirichlet_and_algebraic_neumann(&a_csr, &global_nodes, &global_to_local)?;

            for &g in &global_nodes {
                global_to_local[g] = UNASSIGNED;
            }

            raw_subs.push(RawGeneoSubdomain {
                global_nodes,
                owned_pairs,
                pou_weights,
                dir_submat,
                neu_dense,
                dir_dense,
            });
        }

        let total_overlap_entries = overlap_offsets.last().copied().unwrap_or(0);

        // 4. Concurrently factor A_i via SparseCholesky and solve local GenEO generalized
        //    eigenproblems `Ã_i p = λ (D_i A_i D_i) p` via `gemmstone-dense`.
        let mut subdomains = factor_and_solve_geneo_rec(&raw_subs, options, exec)?;

        // Assign contiguous global coarse indices 0..coarse_dim.
        let mut coarse_dim = 0usize;

        for sub in &mut subdomains {
            sub.coarse_col_start = coarse_dim;
            coarse_dim += sub.coarse_basis.len();
        }

        // 5. Assemble and Cholesky-factor the global coarse Galerkin matrix `E = Zᵀ A Z`.
        let coarse_chol = build_coarse_galerkin_cholesky(&a_csr, &subdomains, coarse_dim)?;

        Ok(Self {
            dim: n,
            a_csr,
            subdomains,
            overlap_offsets,
            total_overlap_entries,
            max_subdomain_size,
            coarse_dim,
            coarse_chol,
            options,
        })
    }

    /// Global operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Active number of overlapping subdomains.
    #[inline]
    pub fn num_subdomains(&self) -> usize {
        self.subdomains.len()
    }

    /// Total dimension of the GenEO spectral coarse space `Z`.
    #[inline]
    pub fn coarse_dim(&self) -> usize {
        self.coarse_dim
    }

    /// Active configuration used to build this preconditioner.
    #[inline]
    pub fn options(&self) -> GeneoRasOptions {
        self.options
    }

    /// Apply coarse correction `out = Z E⁻¹ Zᵀ rhs` using pre-allocated stack scratch.
    fn apply_coarse_into(
        &self,
        rhs: &[T],
        out: &mut [T],
        accum: bool,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let nc = self.coarse_dim;

        if !accum {
            out.fill(T::ZERO);
        }

        if nc == 0 {
            return Ok(());
        }

        let (mut zt_r, stack) = stack.make_aligned_with::<f64>(nc, LANE_ALIGN, |_| 0.0);

        for sub in &self.subdomains {
            for (local_m, col) in sub.coarse_basis.iter().enumerate() {
                let mut dot = 0.0_f64;

                for (&val, &g) in col.iter().zip(&sub.global_nodes) {
                    dot += val.to_f64() * rhs[g].to_f64();
                }

                zt_r[sub.coarse_col_start + local_m] = dot;
            }
        }

        potrf::solve_with_cholesky_in_place(
            self.coarse_chol.view(),
            Side::Lower,
            VectorViewMut::from_slice(&mut zt_r).into_matrix(),
            Executor::Seq,
            stack,
        )?;

        for sub in &self.subdomains {
            for (local_m, col) in sub.coarse_basis.iter().enumerate() {
                let coeff = T::from_f64(zt_r[sub.coarse_col_start + local_m]);

                if coeff == T::ZERO {
                    continue;
                }

                for (&val, &g) in col.iter().zip(&sub.global_nodes) {
                    out[g] = Arithmetic::mul_add(coeff, val, out[g]);
                }
            }
        }

        Ok(())
    }

    /// Apply fine-level local subdomain solves (`restricted == false` -> Additive Schwarz
    /// `∑ R_iᵀ A_i⁻¹ R_i`, `restricted == true` -> RAS `∑ R_iᵀ R̃_i A_i⁻¹ R_i`) into `out`.
    fn apply_local_into(
        &self,
        rhs: &[T],
        out: &mut [T],
        accum: bool,
        restricted: bool,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if !accum {
            out.fill(T::ZERO);
        }

        if self.subdomains.is_empty() {
            return Ok(());
        }

        if exec.lanes() <= 1 || self.subdomains.len() <= 1 {
            let (mut local_buf, stack) =
                stack.make_aligned_with::<T>(self.max_subdomain_size, LANE_ALIGN, |_| T::ZERO);

            for sub in &self.subdomains {
                exec.check_cancelled()?;
                let m = sub.global_nodes.len();
                let buf = &mut local_buf[..m];

                for (dst, &g) in buf.iter_mut().zip(&sub.global_nodes) {
                    *dst = rhs[g];
                }

                sub.chol.solve_vec_in_place(
                    VectorViewMut::from_slice(buf),
                    Executor::Seq,
                    Scratch::Fixed(stack),
                )?;

                if restricted {
                    for &(loc, g) in &sub.owned_pairs {
                        out[g] += buf[loc];
                    }
                } else {
                    for (&v, &g) in buf.iter().zip(&sub.global_nodes) {
                        out[g] += v;
                    }
                }
            }

            return Ok(());
        }

        // Parallel solve into disjoint overlap slots, then deterministic scatter-accumulate.
        let (mut all_local, stack) =
            stack.make_aligned_with::<T>(self.total_overlap_entries, LANE_ALIGN, |_| T::ZERO);

        solve_subdomains_parallel(
            &self.subdomains,
            &self.overlap_offsets,
            0,
            rhs,
            &mut all_local,
            exec,
            stack,
        )?;

        for (k, sub) in self.subdomains.iter().enumerate() {
            let start = self.overlap_offsets[k];
            let slice = &all_local[start..start + sub.global_nodes.len()];

            if restricted {
                for &(loc, g) in &sub.owned_pairs {
                    out[g] += slice[loc];
                }
            } else {
                for (&v, &g) in slice.iter().zip(&sub.global_nodes) {
                    out[g] += v;
                }
            }
        }

        Ok(())
    }

    fn per_lane_local_req(&self) -> StackReq {
        let mut max_chol = StackReq::EMPTY;

        for sub in &self.subdomains {
            max_chol = max_chol.or(sub.chol.solve_scratch_req(1, Executor::Seq));
        }

        StackReq::new_aligned::<T>(self.max_subdomain_size, LANE_ALIGN).and(max_chol)
    }
}

impl<T: KernelReal> Preconditioner<T> for GeneoRasPreconditioner<T> {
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
        let vec_req = v.and(v).and(v).and(v);
        let coarse_req = StackReq::new_aligned::<f64>(self.coarse_dim, LANE_ALIGN).and(
            potrf::solve_scratch_req::<f64>(self.coarse_dim, 1, Executor::Seq),
        );
        let per_lane = self.per_lane_local_req();
        let local_req = if exec.lanes() <= 1 || self.subdomains.len() <= 1 {
            per_lane
        } else {
            StackReq::new_aligned::<T>(self.total_overlap_entries, LANE_ALIGN)
                .and(exec.fission_scratch_req(per_lane))
        };

        vec_req.and(coarse_req.or(local_req))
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
            GeneoMode::AdditiveSymmetric => {
                self.apply_coarse_into(&r_buf, &mut z_buf, false, stack)?;
                self.apply_local_into(&r_buf, &mut z_buf, true, false, exec, stack)?;
            }
            GeneoMode::HybridSymmetric => {
                // 1. z_0 = Q_0 r
                self.apply_coarse_into(&r_buf, &mut z_buf, false, stack)?;

                // 2. r_1 = r - A z_0 = (I - A Q_0) r
                w1.copy_from_slice(&r_buf);
                spmv_with_executor(
                    self.a_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&z_buf),
                    VectorViewMut::from_slice(&mut w1),
                    Accum::Add,
                    -T::ONE,
                    exec,
                )?;

                // 3. y = M_1^{-1} r_1
                self.apply_local_into(&w1, &mut w2, false, false, exec, stack)?;

                // 4. w1 = A y, then corr = Q_0 (A y) so (I - Q_0 A) y = y - corr
                spmv_with_executor(
                    self.a_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&w2),
                    VectorViewMut::from_slice(&mut w1),
                    Accum::Replace,
                    T::ONE,
                    exec,
                )?;

                // Reuse z_buf += w2, then subtract Q_0 (A y) via negative scaling into w1.
                for i in 0..n {
                    z_buf[i] += w2[i];
                }

                self.apply_coarse_into(&w1, &mut w2, false, stack)?;

                for i in 0..n {
                    z_buf[i] -= w2[i];
                }
            }
            GeneoMode::RestrictedAdditive => {
                // Multiplicative GenEO coarse + 1-level RAS:
                // z_0 = Q_0 r, r_1 = r - A z_0, z = z_0 + M_RAS^{-1} r_1.
                self.apply_coarse_into(&r_buf, &mut z_buf, false, stack)?;
                w1.copy_from_slice(&r_buf);
                spmv_with_executor(
                    self.a_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&z_buf),
                    VectorViewMut::from_slice(&mut w1),
                    Accum::Add,
                    -T::ONE,
                    exec,
                )?;
                self.apply_local_into(&w1, &mut z_buf, true, true, exec, stack)?;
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

fn solve_subdomains_parallel<T: KernelReal>(
    subdomains: &[GeneoSubdomain<T>],
    offsets: &[usize],
    base_idx: usize,
    rhs: &[T],
    out_flat: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let count = subdomains.len();

    if count == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || count == 1 {
        let base_off = offsets[base_idx];

        for (loc, sub) in subdomains.iter().enumerate() {
            exec.check_cancelled()?;
            let start = offsets[base_idx + loc] - base_off;
            let m = sub.global_nodes.len();
            let buf = &mut out_flat[start..start + m];

            for (dst, &g) in buf.iter_mut().zip(&sub.global_nodes) {
                *dst = rhs[g];
            }

            sub.chol.solve_vec_in_place(
                VectorViewMut::from_slice(buf),
                Executor::Seq,
                Scratch::Fixed(stack),
            )?;
        }

        return Ok(());
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((count * left_lanes) / exec.lanes()).clamp(1, count - 1);
    let (l_subs, r_subs) = subdomains.split_at(mid);
    let split = offsets[base_idx + mid] - offsets[base_idx];
    let (l_out, r_out) = out_flat.split_at_mut(split);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| solve_subdomains_parallel(l_subs, offsets, base_idx, rhs, l_out, le, ls),
        |re, rs| solve_subdomains_parallel(r_subs, offsets, base_idx + mid, rhs, r_out, re, rs),
    );

    res_l?;
    res_r
}

fn factor_and_solve_geneo_rec<T: KernelReal>(
    raw: &[RawGeneoSubdomain<T>],
    options: GeneoRasOptions,
    exec: Executor<'_>,
) -> Result<Vec<GeneoSubdomain<T>>, SolveError> {
    let count = raw.len();

    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count == 1 {
        let mut out = Vec::with_capacity(count);

        for sub in raw {
            exec.check_cancelled()?;
            out.push(build_one_geneo_subdomain(sub, options)?);
        }

        return Ok(out);
    }

    let mid = count / 2;
    let (left_raw, right_raw) = raw.split_at(mid);

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| factor_and_solve_geneo_rec(left_raw, options, le),
        |re, _| factor_and_solve_geneo_rec(right_raw, options, re),
    );

    let mut left = res_l?;
    left.extend(res_r?);

    Ok(left)
}

fn build_one_geneo_subdomain<T: KernelReal>(
    raw: &RawGeneoSubdomain<T>,
    options: GeneoRasOptions,
) -> Result<GeneoSubdomain<T>, SolveError> {
    let m = raw.global_nodes.len();

    // 1. Factor local Dirichlet submatrix A_i via SparseCholesky.
    let sym = SymbolicCholesky::analyze(
        raw.dir_submat.pattern(),
        options.cholesky_options,
        Executor::Seq,
        MemStack::new(&mut []),
    )?;
    let mut fac_buf = MemBuffer::new(sym.factor_scratch_req::<T>(Executor::Seq));
    let chol = SparseCholesky::factor(raw.dir_submat.as_view(), &sym, Executor::Seq, &mut fac_buf)?;

    // 2. Form exact shift-and-invert GenEO pencil:
    //      (D_i A_i D_i) p = μ (Ã_i + D_i A_i D_i) p
    //    where μ = 1 / (1 + λ) ∈ [0, 1]. The RHS `M_i = Ã_i + D_i A_i D_i` is strictly SPD even
    //    when D_i = 0 on the outer artificial boundary ring and Ã_i is a floating Neumann matrix,
    //    and the LARGEST μ > 1 / (1 + τ) correspond to exact GenEO modes λ < τ with zero
    //    boundary-spike pollution!
    let mut dad = Mat::<f64>::try_zeros(m, m)?;
    let mut rhs_spd = Mat::<f64>::try_zeros(m, m)?;

    for c in 0..m {
        let dc = raw.pou_weights[c];

        for r in c..m {
            let v_dad = raw.pou_weights[r] * raw.dir_dense[(r, c)] * dc;
            let v_rhs = raw.neu_dense[(r, c)] + v_dad;
            dad[(r, c)] = v_dad;
            dad[(c, r)] = v_dad;
            rhs_spd[(r, c)] = v_rhs;
            rhs_spd[(c, r)] = v_rhs;
        }
    }

    let eig_req = GeneralizedHermitianEigen::<f64>::compute_scratch_req(m, Executor::Seq);
    let mut eig_buf = MemBuffer::new(eig_req);
    let geig = GeneralizedHermitianEigen::compute(
        dad.view(),
        rhs_spd.view(),
        Side::Lower,
        Executor::Seq,
        &mut eig_buf,
    )?;

    let evals = geig.eigenvalues();
    let evecs = geig.eigenvectors();
    let mu_cutoff = 1.0 / (1.0 + options.eig_threshold);

    // Eigenvalues are ascending; largest μ (smallest λ = (1 - μ) / μ) sit at the end.
    let mut num_keep = 0usize;

    for &mu in evals.iter().rev() {
        if mu > mu_cutoff {
            num_keep += 1;
        } else {
            break;
        }
    }

    num_keep = num_keep
        .clamp(
            options.min_modes_per_subdomain,
            options.max_modes_per_subdomain,
        )
        .min(m);

    // 3. Construct PoU-weighted local coarse basis columns `z_{i,k} = D_i p_{i,k}` (unit-normalized).
    let mut coarse_basis = Vec::with_capacity(num_keep);

    for offset in 0..num_keep {
        let col_idx = m - 1 - offset;
        let mut sq = 0.0_f64;

        for r in 0..m {
            let v = raw.pou_weights[r] * evecs[(r, col_idx)];
            sq += v * v;
        }

        if sq <= 1e-30 || !sq.is_finite() {
            continue;
        }

        let inv_nrm = sq.sqrt().recip();
        let mut mode = Vec::with_capacity(m);

        for r in 0..m {
            mode.push(T::from_f64(
                raw.pou_weights[r] * evecs[(r, col_idx)] * inv_nrm,
            ));
        }

        coarse_basis.push(mode);
    }

    Ok(GeneoSubdomain {
        global_nodes: raw.global_nodes.clone(),
        owned_pairs: raw.owned_pairs.clone(),
        chol,
        coarse_basis,
        coarse_col_start: 0,
    })
}

/// Assemble the exact global coarse Galerkin matrix `E = Zᵀ A Z` (`coarse_dim × coarse_dim`) and
/// compute its dense `FP64` lower Cholesky factor.
fn build_coarse_galerkin_cholesky<T: KernelReal>(
    a_csr: &CompressedMat<T, usize>,
    subdomains: &[GeneoSubdomain<T>],
    coarse_dim: usize,
) -> Result<Mat<f64>, SolveError> {
    if coarse_dim == 0 {
        return Ok(Mat::zeros(0, 0));
    }

    let n = a_csr.nrows();
    let mut e_mat = Mat::<f64>::try_zeros(coarse_dim, coarse_dim)?;

    // Build sparse columns of A * z_k exploiting the local support of each z_k on Ω_i.
    let mut az_vec = vec![0.0_f64; n];
    let mut touched = Vec::new();
    let mut touched_mark = vec![UNASSIGNED; n];
    let mut stamp = 0usize;

    for sub_c in subdomains {
        for (mc, col_c) in sub_c.coarse_basis.iter().enumerate() {
            let global_c = sub_c.coarse_col_start + mc;
            stamp += 1;
            touched.clear();

            // Compute az = A * z_{global_c} (symmetric A: column g of A == row g of A).
            for (&val_g, &g) in col_c.iter().zip(&sub_c.global_nodes) {
                let vg = val_g.to_f64();

                if vg == 0.0 {
                    continue;
                }

                let (row_cols, row_vals) = a_csr.as_view().lane(g);

                for (&nbr, &a_gn) in row_cols.iter().zip(row_vals) {
                    if touched_mark[nbr] != stamp {
                        touched_mark[nbr] = stamp;
                        touched.push(nbr);
                        az_vec[nbr] = a_gn.to_f64() * vg;
                    } else {
                        az_vec[nbr] += a_gn.to_f64() * vg;
                    }
                }
            }

            // Inner products against all coarse basis columns `global_r >= global_c`.
            for sub_r in subdomains {
                if sub_r.coarse_col_start + sub_r.coarse_basis.len() <= global_c {
                    continue;
                }

                for (mr, col_r) in sub_r.coarse_basis.iter().enumerate() {
                    let global_r = sub_r.coarse_col_start + mr;

                    if global_r < global_c {
                        continue;
                    }

                    let mut dot = 0.0_f64;

                    for (&val_r, &g) in col_r.iter().zip(&sub_r.global_nodes) {
                        if touched_mark[g] == stamp {
                            dot += val_r.to_f64() * az_vec[g];
                        }
                    }

                    e_mat[(global_r, global_c)] = dot;
                    e_mat[(global_c, global_r)] = dot;
                }
            }

            for &idx in &touched {
                az_vec[idx] = 0.0;
            }
        }
    }

    // Factor E via dense FP64 Cholesky (adding tiny relative shift only if numerically rank-deficient).
    let mut work = e_mat.clone();
    let mut buf = MemBuffer::new(potrf::factor_scratch_req::<f64>(coarse_dim, Executor::Seq));

    if potrf::factor_in_place(
        work.view_mut(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .is_ok()
    {
        return Ok(work);
    }

    let mut max_diag = 0.0_f64;

    for i in 0..coarse_dim {
        max_diag = max_diag.max(e_mat[(i, i)].abs());
    }

    let scale = max_diag.max(1.0);

    for &rel in &[1e-12, 1e-10, 1e-8, 1e-6, 1e-4] {
        work = e_mat.clone();

        for i in 0..coarse_dim {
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
            return Ok(work);
        }
    }

    Err(SolveError::not_positive_definite(0))
}

/// Extract lower-triangle sparse Dirichlet submatrix `A_i` (CSC for `SparseCholesky`), dense
/// Dirichlet `A_i`, and exact algebraic Neumann matrix `Ã_i` on `global_nodes`.
#[allow(clippy::type_complexity)]
fn extract_dirichlet_and_algebraic_neumann<T: KernelReal>(
    a_csr: &CompressedMat<T, usize>,
    global_nodes: &[usize],
    global_to_local: &[usize],
) -> Result<(CompressedMat<T, usize>, Mat<f64>, Mat<f64>), SolveError> {
    let m = global_nodes.len();
    let mut dir_dense = Mat::<f64>::try_zeros(m, m)?;
    let mut neu_dense = Mat::<f64>::try_zeros(m, m)?;

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(m.saturating_mul(6));
    let mut values = Vec::with_capacity(m.saturating_mul(6));
    ptrs.push(0usize);

    let mut col_entries: Vec<(usize, T)> = Vec::new();

    for (loc_i, &g_i) in global_nodes.iter().enumerate() {
        col_entries.clear();
        let (row_cols, row_vals) = a_csr.as_view().lane(g_i);
        let mut diag_val = 0.0_f64;
        let mut cut_off_sum = 0.0_f64;
        let mut in_abs_off_sum = 0.0_f64;

        for (&g_j, &v) in row_cols.iter().zip(row_vals) {
            let vf = v.to_f64();

            if g_j == g_i {
                diag_val += vf;
                col_entries.push((loc_i, v));
            } else {
                let loc_j = global_to_local[g_j];

                if loc_j != UNASSIGNED {
                    dir_dense[(loc_i, loc_j)] = vf;
                    neu_dense[(loc_i, loc_j)] = vf;
                    in_abs_off_sum += vf.abs();

                    if loc_j >= loc_i {
                        col_entries.push((loc_j, v));
                    }
                } else {
                    cut_off_sum += vf;
                }
            }
        }

        dir_dense[(loc_i, loc_i)] = diag_val;

        // For diffusion / M-matrix PDEs (negative off-diagonals), adding the cut off-diagonals
        // removes exactly the stiffness of cut edges leaving Ω_i, yielding the exact FEM Neumann
        // matrix Ã_i (preserving global Dirichlet BC on ∂Ω ∩ Ω_i). Clamp safely if positive
        // off-diagonals appear so Ã_i stays positive semi-definite.
        let neu_diag = (diag_val + cut_off_sum).max(in_abs_off_sum);
        neu_dense[(loc_i, loc_i)] = neu_diag;

        col_entries.sort_unstable_by_key(|&(r, _)| r);

        for (r, v) in col_entries.drain(..) {
            indices.push(r);
            values.push(v);
        }

        ptrs.push(values.len());
    }

    // Symmetrize dense matrices numerically.
    for c in 0..m {
        for r in (c + 1)..m {
            let da = 0.5 * (dir_dense[(r, c)] + dir_dense[(c, r)]);
            dir_dense[(r, c)] = da;
            dir_dense[(c, r)] = da;

            let na = 0.5 * (neu_dense[(r, c)] + neu_dense[(c, r)]);
            neu_dense[(r, c)] = na;
            neu_dense[(c, r)] = na;
        }
    }

    let pat = CompressedPattern::new(Major::Col, m, m, ptrs, indices)?;
    let dir_submat = CompressedMat::from_pattern_and_values(pat, values)?;

    Ok((dir_submat, dir_dense, neu_dense))
}

fn to_symmetrized_csr<T: KernelReal, I: SparseIndex>(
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

fn build_adjacency_from_csr<T: KernelReal>(
    csr: &CompressedMat<T, usize>,
) -> (Vec<usize>, Vec<usize>) {
    let n = csr.nrows();
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut idx = Vec::with_capacity(csr.nnz());
    ptrs.push(0usize);

    for row in 0..n {
        for &c in csr.pattern().lane_indices(row) {
            if c != row {
                idx.push(c);
            }
        }

        ptrs.push(idx.len());
    }

    (ptrs, idx)
}

fn expand_subdomain(
    owned_nodes: &[usize],
    overlap: usize,
    adj_ptrs: &[usize],
    adj_idx: &[usize],
    stamp: usize,
    visited_stamp: &mut [usize],
) -> Vec<usize> {
    let mut nodes = Vec::with_capacity(owned_nodes.len().saturating_mul(2));
    let mut queue: VecDeque<(usize, usize)> = VecDeque::with_capacity(owned_nodes.len());

    for &u in owned_nodes {
        if visited_stamp[u] != stamp {
            visited_stamp[u] = stamp;
            nodes.push(u);
            queue.push_back((u, 0));
        }
    }

    while let Some((u, dist)) = queue.pop_front() {
        if dist >= overlap {
            continue;
        }

        for &v in &adj_idx[adj_ptrs[u]..adj_ptrs[u + 1]] {
            if visited_stamp[v] != stamp {
                visited_stamp[v] = stamp;
                nodes.push(v);
                queue.push_back((v, dist + 1));
            }
        }
    }

    nodes.sort_unstable();
    nodes
}
