//! Restricted Additive Schwarz (`RAS`) overlapping domain-decomposition preconditioner.
//!
//! Partitions the symmetrized graph `A + A^T` into balanced non-overlapping owned subdomains
//! `\Omega_k^0`, expands each subdomain by `overlap` graph hops to obtain `\Omega_k >= \Omega_k^0`,
//! and factors every local submatrix `A_{\Omega_k}` concurrently with [`SparseLu`] via
//! [`Executor`] binary fission.
//!
//! During [`Preconditioner::apply`] / [`Preconditioner::apply_trans`] (`NoTrans`, `Trans`,
//! `ConjTrans`), each subdomain gathers the input vector onto `\Omega_k`, solves
//! `op(A_{\Omega_k}) y_k = r_{\Omega_k}`, and writes **only** the owned entries `\Omega_k^0` into
//! the output vector (Cai–Sarkis Restricted Additive Schwarz — zero overlap double-counting).
#![forbid(unsafe_code)]

use std::collections::VecDeque;

use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, SparseLu, SymbolicLu};
use crate::order::{PartitionOptions, partition_graph_kway};
use gemmstone_core::{
    ConjTrans, Executor, Factorization, KernelScalar, LANE_ALIGN, MemBuffer, MemStack,
    Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
};

const UNASSIGNED: usize = usize::MAX;

/// Graph partitioning strategy used by [`RasPreconditioner`] to form non-overlapping owned
/// subdomains `Ω_k^0`.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RasPartitioner {
    /// Fast multi-seed BFS balanced graph growing (default for backward compatibility).
    #[default]
    BalancedBfs,
    /// Multilevel `k`-way hypergraph/graph partitioner ([`partition_graph_kway`]) minimizing
    /// interface cut across subdomains.
    MultilevelKway,
}

/// Configuration options for [`RasPreconditioner::setup`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasOptions {
    /// Target number of subdomains `p` (default `4`; automatically clamped to `[1, n]`).
    pub num_subdomains: usize,
    /// Number of graph-adjacency expansion hops around each owned subdomain (default `1`).
    pub overlap: usize,
    /// Symbolic ordering and numeric pivot policy for each local subdomain [`SparseLu`] solver.
    pub subdomain_lu_options: LuOptions,
    /// Graph partitioning algorithm used to construct owned subdomains (default
    /// [`RasPartitioner::BalancedBfs`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub partitioner: RasPartitioner,
}

impl Default for RasOptions {
    fn default() -> Self {
        Self {
            num_subdomains: 4,
            overlap: 1,
            subdomain_lu_options: LuOptions::default(),
            partitioner: RasPartitioner::default(),
        }
    }
}

impl RasOptions {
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

    /// Return a copy with `subdomain_lu_options` updated.
    #[inline]
    pub fn with_subdomain_lu_options(mut self, subdomain_lu_options: LuOptions) -> Self {
        self.subdomain_lu_options = subdomain_lu_options;
        self
    }

    /// Return a copy with `partitioner` updated.
    #[inline]
    pub fn with_partitioner(mut self, partitioner: RasPartitioner) -> Self {
        self.partitioner = partitioner;
        self
    }

    /// Validate all Restricted Additive Schwarz configuration fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `num_subdomains == 0` or
    /// `subdomain_lu_options.numeric` fails validation.
    pub fn validate(&self) -> Result<(), SolveError> {
        if self.num_subdomains == 0 {
            return Err(SolveError::InvalidOption {
                name: "num_subdomains",
                requirement: "at least one",
            });
        }

        self.subdomain_lu_options.numeric.validate()
    }
}

struct ExtractedSubdomain<T: KernelScalar> {
    global_nodes: Vec<usize>,
    owned_pairs: Vec<(usize, usize)>,
    submat: CompressedMat<T, usize>,
}

#[derive(Clone, Debug)]
struct RasSubdomain<T: KernelScalar> {
    // Sorted global node indices belonging to overlapping subdomain \Omega_k.
    global_nodes: Vec<usize>,
    // Pairs (local_idx_in_omega_k, global_idx) for owned nodes \Omega_k^0.
    owned_pairs: Vec<(usize, usize)>,
    lu: SparseLu<T, usize>,
}

/// Cai–Sarkis Restricted Additive Schwarz (`RAS`) overlapping domain-decomposition preconditioner.
///
/// Generic over `f32`, `f64`, `Complex32`, and `Complex64`, supporting parallel subdomain
/// factorization and application via [`Executor`] binary fission and zero-allocation
/// [`Preconditioner::apply`] / [`Preconditioner::apply_trans`] in `NoTrans`, `Trans`, and
/// `ConjTrans` modes.
#[derive(Clone, Debug)]
pub struct RasPreconditioner<T: KernelScalar> {
    dim: usize,
    subdomains: Vec<RasSubdomain<T>>,
    owned_offsets: Vec<usize>,
    max_subdomain_size: usize,
    options: RasOptions,
}

impl<T: KernelScalar> RasPreconditioner<T> {
    /// Partition a decoupled `(P, I)` CSR matrix [`CsrView`](crate::CsrView) into balanced
    /// overlapping subdomains and factor every local submatrix concurrently via `exec`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if validation, index conversion, or subdomain LU factorization fails.
    pub fn setup_csr_decoupled<P: SparseIndex, I: SparseIndex>(
        mat: crate::decoupled::CsrView<'_, T, P, I>,
        options: RasOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let ptrs: Vec<usize> = mat.ptrs().iter().map(|p| p.to_usize()).collect();
        let indices: Vec<usize> = mat.indices().iter().map(|c| c.to_usize()).collect();
        let pattern = CompressedPattern::new(Major::Row, mat.nrows(), mat.ncols(), ptrs, indices)?;
        let owned = CompressedMat::from_pattern_and_values(pattern, mat.values().to_vec())?;
        Self::setup(owned.as_view(), options, exec)
    }

    /// Partition `mat` into balanced overlapping subdomains and factor every local submatrix
    /// concurrently via `exec`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled, [`SolveError::InvalidOption`]
    /// if `options` is invalid, [`SolveError::NonSquare`] if `mat` is not square,
    /// [`SolveError::NonFinite`] if `mat` contains NaN or infinity, [`SolveError::singular`] if
    /// any local subdomain matrix `A_{\Omega_k}` is singular, or propagates [`SolveError`] from
    /// local [`SparseLu`] factorization.
    pub fn setup<I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        options: RasOptions,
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
                subdomains: Vec::new(),
                owned_offsets: vec![0],
                max_subdomain_size: 0,
                options,
            });
        }

        let csc = to_usize_csc(mat)?;
        let (adj_ptrs, adj_idx) = build_symmetrized_adjacency(&csc);
        let p = options.num_subdomains.clamp(1, n);

        // 1. Partition 0..n into p balanced non-overlapping owned subdomains \Omega_k^0.
        let owned_sets = match options.partitioner {
            RasPartitioner::BalancedBfs => partition_graph_balanced(n, &adj_ptrs, &adj_idx, p),
            RasPartitioner::MultilevelKway => {
                let part = partition_graph_kway(
                    n,
                    &adj_ptrs,
                    &adj_idx,
                    None,
                    PartitionOptions::new(p),
                    exec,
                )?;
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
            }
        };

        // 2. Expand each owned subdomain by `options.overlap` graph hops and extract CSC A_{\Omega_k}.
        let mut extracted: Vec<ExtractedSubdomain<T>> = Vec::with_capacity(p);
        let mut global_to_local = vec![UNASSIGNED; n];
        let mut visited_stamp = vec![UNASSIGNED; n];
        let mut owned_offsets = Vec::with_capacity(p + 1);
        let mut total_owned = 0usize;
        let mut max_subdomain_size = 0usize;
        owned_offsets.push(0);

        for (k, owned_nodes) in owned_sets.iter().enumerate() {
            exec.check_cancelled()?;

            let global_nodes = expand_subdomain(
                owned_nodes,
                options.overlap,
                &adj_ptrs,
                &adj_idx,
                k,
                &mut visited_stamp,
            );
            let m = global_nodes.len();
            if m > max_subdomain_size {
                max_subdomain_size = m;
            }

            for (local_i, &global_i) in global_nodes.iter().enumerate() {
                global_to_local[global_i] = local_i;
            }

            let mut owned_pairs = Vec::with_capacity(owned_nodes.len());
            for &g in owned_nodes {
                owned_pairs.push((global_to_local[g], g));
            }
            total_owned += owned_pairs.len();
            owned_offsets.push(total_owned);

            let submat = extract_csc_submatrix(&csc, &global_nodes, &global_to_local)?;

            for &global_i in &global_nodes {
                global_to_local[global_i] = UNASSIGNED;
            }

            extracted.push(ExtractedSubdomain {
                global_nodes,
                owned_pairs,
                submat,
            });
        }

        debug_assert_eq!(total_owned, n);

        // 3. Factor all local subdomain matrices concurrently via Executor binary fission.
        let sym_req = SymbolicLu::<usize>::analyze_scratch_req(max_subdomain_size, Executor::Seq);
        let fac_req =
            SymbolicLu::<usize>::factor_scratch_req_for_dim::<T>(max_subdomain_size, Executor::Seq);
        let per_lane_req = sym_req.or(fac_req);
        let total_req = if p <= 1 || exec.lanes() <= 1 {
            per_lane_req
        } else {
            exec.fission_scratch_req(per_lane_req)
        };

        let mut scratch_buf = MemBuffer::new(total_req);
        let stack = MemStack::new(&mut scratch_buf);
        let subdomains =
            factor_subdomains_rec(&extracted, options.subdomain_lu_options, exec, stack)?;

        Ok(Self {
            dim: n,
            subdomains,
            owned_offsets,
            max_subdomain_size,
            options,
        })
    }

    /// Global operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Active number of subdomains `p`.
    #[inline]
    pub fn num_subdomains(&self) -> usize {
        self.subdomains.len()
    }

    /// Mean overlapping subdomain dimension `sum_k |\Omega_k| / p`.
    pub fn avg_subdomain_size(&self) -> f64 {
        if self.subdomains.is_empty() {
            return 0.0;
        }

        let total: usize = self.subdomains.iter().map(|s| s.global_nodes.len()).sum();
        total as f64 / self.subdomains.len() as f64
    }

    /// Maximum overlapping subdomain dimension `max_k |\Omega_k|`.
    #[inline]
    pub fn max_subdomain_size(&self) -> usize {
        self.max_subdomain_size
    }

    /// Active options used to construct this preconditioner.
    #[inline]
    pub fn options(&self) -> RasOptions {
        self.options
    }

    /// Transient scratch required by [`Preconditioner::apply`] and [`Preconditioner::apply_trans`].
    pub fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.apply_scratch_req(exec)
    }

    fn per_lane_solve_req(&self) -> StackReq {
        if self.subdomains.is_empty() {
            return StackReq::EMPTY;
        }

        let mut max_lu_req = StackReq::EMPTY;
        for sub in &self.subdomains {
            max_lu_req = max_lu_req.or(sub.lu.solve_scratch_req(1, Executor::Seq));
        }

        StackReq::new_aligned::<T>(self.max_subdomain_size, LANE_ALIGN).and(max_lu_req)
    }
}

impl<T: KernelScalar> Preconditioner<T> for RasPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        if self.dim == 0 || self.subdomains.is_empty() {
            return StackReq::EMPTY;
        }

        let per_lane = self.per_lane_solve_req();

        if exec.lanes() <= 1 || self.subdomains.len() <= 1 {
            per_lane
        } else {
            let owned_out = StackReq::new_aligned::<T>(self.dim, LANE_ALIGN);
            let r_copy = StackReq::new_aligned::<T>(self.dim, LANE_ALIGN);
            owned_out
                .and(r_copy)
                .and(exec.fission_scratch_req(per_lane))
        }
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

        // Sequential path: solve subdomains one by one and scatter owned entries directly into z.
        if exec.lanes() <= 1 || self.subdomains.len() <= 1 {
            let (mut local_buf, stack) =
                stack.make_aligned_with::<T>(self.max_subdomain_size, LANE_ALIGN, |_| T::ZERO);

            for sub in &self.subdomains {
                exec.check_cancelled()?;
                let m = sub.global_nodes.len();
                let buf = &mut local_buf[..m];

                for (dst, &g) in buf.iter_mut().zip(&sub.global_nodes) {
                    *dst = r[g];
                }

                sub.lu.solve_vec_in_place(
                    VectorViewMut::from_slice(buf),
                    trans,
                    Executor::Seq,
                    Scratch::Fixed(stack),
                )?;

                for &(local_idx, global_idx) in &sub.owned_pairs {
                    z[global_idx] = buf[local_idx];
                }
            }

            return Ok(());
        }

        // Parallel path: copy r once if strided, solve subdomains concurrently into disjoint
        // owned-output slices, then scatter into z without unsafe code.
        let (mut owned_out, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        if let Some(rs) = r.as_slice() {
            apply_subdomains_parallel(
                &self.subdomains,
                &self.owned_offsets,
                0,
                rs,
                &mut owned_out,
                trans,
                exec,
                stack,
            )?;
        } else {
            let (r_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r[i]);
            apply_subdomains_parallel(
                &self.subdomains,
                &self.owned_offsets,
                0,
                &r_buf,
                &mut owned_out,
                trans,
                exec,
                stack,
            )?;
        }

        let mut pos = 0usize;
        for sub in &self.subdomains {
            for &(_, global_idx) in &sub.owned_pairs {
                z[global_idx] = owned_out[pos];
                pos += 1;
            }
        }

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_subdomains_parallel<T: KernelScalar>(
    subdomains: &[RasSubdomain<T>],
    owned_offsets: &[usize],
    base_idx: usize,
    r: &[T],
    owned_out: &mut [T],
    trans: ConjTrans,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let count = subdomains.len();
    if count == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || count == 1 {
        let max_m = subdomains
            .iter()
            .map(|s| s.global_nodes.len())
            .max()
            .unwrap_or(0);
        let (mut local_buf, stack) = stack.make_aligned_with::<T>(max_m, LANE_ALIGN, |_| T::ZERO);
        let base_off = owned_offsets[base_idx];

        for (local_k, sub) in subdomains.iter().enumerate() {
            exec.check_cancelled()?;
            let m = sub.global_nodes.len();
            let buf = &mut local_buf[..m];

            for (dst, &g) in buf.iter_mut().zip(&sub.global_nodes) {
                *dst = r[g];
            }

            sub.lu.solve_vec_in_place(
                VectorViewMut::from_slice(buf),
                trans,
                Executor::Seq,
                Scratch::Fixed(stack),
            )?;

            let out_start = owned_offsets[base_idx + local_k] - base_off;
            for (slot, &(local_idx, _)) in owned_out[out_start..out_start + sub.owned_pairs.len()]
                .iter_mut()
                .zip(&sub.owned_pairs)
            {
                *slot = buf[local_idx];
            }
        }

        return Ok(());
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((count * left_lanes) / exec.lanes()).clamp(1, count - 1);
    let (left_subs, right_subs) = subdomains.split_at(mid);
    let split_out = owned_offsets[base_idx + mid] - owned_offsets[base_idx];
    let (left_out, right_out) = owned_out.split_at_mut(split_out);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| {
            apply_subdomains_parallel(
                left_subs,
                owned_offsets,
                base_idx,
                r,
                left_out,
                trans,
                le,
                ls,
            )
        },
        |re, rs| {
            apply_subdomains_parallel(
                right_subs,
                owned_offsets,
                base_idx + mid,
                r,
                right_out,
                trans,
                re,
                rs,
            )
        },
    );

    res_l?;
    res_r
}

fn factor_subdomains_rec<T: KernelScalar>(
    extracted: &[ExtractedSubdomain<T>],
    lu_options: LuOptions,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<Vec<RasSubdomain<T>>, SolveError> {
    let count = extracted.len();
    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count == 1 {
        let mut out = Vec::with_capacity(count);

        for sub in extracted {
            exec.check_cancelled()?;
            let sym = SymbolicLu::analyze(
                sub.submat.pattern(),
                lu_options.symbolic,
                Executor::Seq,
                Scratch::Fixed(stack),
            )?;
            let lu = SparseLu::factor(
                sub.submat.as_view(),
                &sym,
                lu_options.numeric,
                Executor::Seq,
                Scratch::Fixed(stack),
            )
            .map_err(|err| err.map_pivot(|p| sub.global_nodes[p]))?;

            out.push(RasSubdomain {
                global_nodes: sub.global_nodes.clone(),
                owned_pairs: sub.owned_pairs.clone(),
                lu,
            });
        }

        return Ok(out);
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((count * left_lanes) / exec.lanes()).clamp(1, count - 1);
    let (left_ext, right_ext) = extracted.split_at(mid);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| factor_subdomains_rec(left_ext, lu_options, le, ls),
        |re, rs| factor_subdomains_rec(right_ext, lu_options, re, rs),
    );

    let mut left = res_l?;
    left.extend(res_r?);
    Ok(left)
}

fn to_usize_csc<T: KernelScalar, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = view.nrows();
    let csc_i = view.to_csc()?;
    let ptrs: Vec<usize> = csc_i
        .pattern()
        .ptrs()
        .iter()
        .map(|p| p.to_usize())
        .collect();
    let indices: Vec<usize> = csc_i
        .pattern()
        .indices()
        .iter()
        .map(|idx| idx.to_usize())
        .collect();
    let pattern = CompressedPattern::new(Major::Col, n, n, ptrs, indices)?;

    Ok(CompressedMat::from_pattern_and_values(
        pattern,
        csc_i.values().to_vec(),
    )?)
}

/// Build sorted, deduplicated off-diagonal adjacency lists of the undirected graph `A + A^T`.
fn build_symmetrized_adjacency<T: KernelScalar>(
    csc: &CompressedMat<T, usize>,
) -> (Vec<usize>, Vec<usize>) {
    let n = csc.nrows();
    let mut counts = vec![0usize; n];

    for col in 0..n {
        for &row in csc.pattern().lane_indices(col) {
            if row != col {
                counts[row] += 1;
                counts[col] += 1;
            }
        }
    }

    let mut raw_ptrs = vec![0usize; n + 1];
    for i in 0..n {
        raw_ptrs[i + 1] = raw_ptrs[i] + counts[i];
    }

    let mut raw_idx = vec![0usize; raw_ptrs[n]];
    let mut cursor = raw_ptrs[..n].to_vec();

    for col in 0..n {
        for &row in csc.pattern().lane_indices(col) {
            if row != col {
                raw_idx[cursor[row]] = col;
                cursor[row] += 1;
                raw_idx[cursor[col]] = row;
                cursor[col] += 1;
            }
        }
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut idx = Vec::with_capacity(raw_idx.len());
    ptrs.push(0);

    for u in 0..n {
        let slice = &mut raw_idx[raw_ptrs[u]..raw_ptrs[u + 1]];
        slice.sort_unstable();
        let mut prev = UNASSIGNED;

        for &v in slice.iter() {
            if v != prev {
                idx.push(v);
                prev = v;
            }
        }

        ptrs.push(idx.len());
    }

    (ptrs, idx)
}

/// Partition `0..n` into `p` balanced, connected non-overlapping owned subdomains via
/// farthest-point seed selection and balanced multi-seed BFS graph growing on `A + A^T`.
fn partition_graph_balanced(
    n: usize,
    adj_ptrs: &[usize],
    adj_idx: &[usize],
    p: usize,
) -> Vec<Vec<usize>> {
    if p <= 1 {
        return vec![(0..n).collect()];
    }

    // 1. Choose p well-separated seeds via farthest-point graph BFS.
    let mut min_dist = vec![usize::MAX; n];
    let mut bfs_queue = VecDeque::with_capacity(n);

    // Find a peripheral starting seed by running one BFS from node 0.
    let first_seed = {
        let mut d = vec![usize::MAX; n];
        d[0] = 0;
        bfs_queue.push_back(0);
        let mut farthest = 0usize;

        while let Some(u) = bfs_queue.pop_front() {
            farthest = u;
            let next_d = d[u] + 1;
            for &v in &adj_idx[adj_ptrs[u]..adj_ptrs[u + 1]] {
                if d[v] == usize::MAX {
                    d[v] = next_d;
                    bfs_queue.push_back(v);
                }
            }
        }

        farthest
    };

    let mut seeds = Vec::with_capacity(p);
    let mut is_seed = vec![false; n];
    seeds.push(first_seed);
    is_seed[first_seed] = true;
    update_min_distances(first_seed, adj_ptrs, adj_idx, &mut min_dist, &mut bfs_queue);

    while seeds.len() < p {
        let mut best_node = UNASSIGNED;
        let mut best_dist = 0usize;

        for node in 0..n {
            if is_seed[node] {
                continue;
            }

            let d = min_dist[node];
            if d == usize::MAX {
                best_node = node;
                break;
            }

            if best_node == UNASSIGNED || d > best_dist {
                best_dist = d;
                best_node = node;
            }
        }

        seeds.push(best_node);
        is_seed[best_node] = true;
        update_min_distances(best_node, adj_ptrs, adj_idx, &mut min_dist, &mut bfs_queue);
    }

    // 2. Simultaneous balanced BFS growth from all p seeds.
    let base_cap = n / p;
    let rem = n % p;
    let caps: Vec<usize> = (0..p).map(|k| base_cap + usize::from(k < rem)).collect();

    let mut owner = vec![UNASSIGNED; n];
    let mut owned: Vec<Vec<usize>> = (0..p)
        .map(|k| {
            let mut v = Vec::with_capacity(caps[k]);
            v.push(seeds[k]);
            v
        })
        .collect();
    let mut queues: Vec<VecDeque<usize>> = seeds
        .iter()
        .map(|&s| {
            let mut q = VecDeque::new();
            for &nbr in &adj_idx[adj_ptrs[s]..adj_ptrs[s + 1]] {
                q.push_back(nbr);
            }
            q
        })
        .collect();

    for (k, &s) in seeds.iter().enumerate() {
        owner[s] = k;
    }

    let mut assigned = p;
    let mut fallback_cursor = 0usize;

    while assigned < n {
        let mut made_progress = false;

        // Grow the smallest under-capacity subdomain that has an unassigned frontier node.
        let mut order: Vec<usize> = (0..p).filter(|&k| owned[k].len() < caps[k]).collect();
        order.sort_unstable_by_key(|&k| (owned[k].len(), k));

        for k in order {
            if owned[k].len() >= caps[k] {
                continue;
            }

            while let Some(cand) = queues[k].pop_front() {
                if owner[cand] == UNASSIGNED {
                    owner[cand] = k;
                    owned[k].push(cand);
                    assigned += 1;
                    made_progress = true;

                    for &nbr in &adj_idx[adj_ptrs[cand]..adj_ptrs[cand + 1]] {
                        if owner[nbr] == UNASSIGNED {
                            queues[k].push_back(nbr);
                        }
                    }
                    break;
                }
            }
        }

        if !made_progress {
            // Re-seed an under-capacity subdomain whose frontier was blocked or disconnected.
            while fallback_cursor < n && owner[fallback_cursor] != UNASSIGNED {
                fallback_cursor += 1;
            }

            if fallback_cursor >= n {
                break;
            }

            let target_k = (0..p)
                .filter(|&k| owned[k].len() < caps[k])
                .min_by_key(|&k| (owned[k].len(), k))
                .expect("unassigned node implies an under-capacity subdomain exists");

            let node = fallback_cursor;
            owner[node] = target_k;
            owned[target_k].push(node);
            assigned += 1;

            for &nbr in &adj_idx[adj_ptrs[node]..adj_ptrs[node + 1]] {
                if owner[nbr] == UNASSIGNED {
                    queues[target_k].push_back(nbr);
                }
            }
        }
    }

    for sub in &mut owned {
        sub.sort_unstable();
    }

    owned
}

fn update_min_distances(
    seed: usize,
    adj_ptrs: &[usize],
    adj_idx: &[usize],
    min_dist: &mut [usize],
    queue: &mut VecDeque<usize>,
) {
    queue.clear();
    min_dist[seed] = 0;
    queue.push_back(seed);

    while let Some(u) = queue.pop_front() {
        let next_d = min_dist[u] + 1;
        for &v in &adj_idx[adj_ptrs[u]..adj_ptrs[u + 1]] {
            if next_d < min_dist[v] {
                min_dist[v] = next_d;
                queue.push_back(v);
            }
        }
    }
}

/// Expand owned subdomain `\Omega_k^0` by `overlap` hops in `A + A^T`, returning sorted `\Omega_k`.
fn expand_subdomain(
    owned_nodes: &[usize],
    overlap: usize,
    adj_ptrs: &[usize],
    adj_idx: &[usize],
    stamp: usize,
    visited_stamp: &mut [usize],
) -> Vec<usize> {
    let mut nodes = owned_nodes.to_vec();
    for &u in owned_nodes {
        visited_stamp[u] = stamp;
    }

    if overlap == 0 {
        return nodes;
    }

    let mut frontier_start = 0usize;
    for _ in 0..overlap {
        let frontier_end = nodes.len();
        if frontier_start == frontier_end {
            break;
        }

        for idx in frontier_start..frontier_end {
            let u = nodes[idx];
            for &v in &adj_idx[adj_ptrs[u]..adj_ptrs[u + 1]] {
                if visited_stamp[v] != stamp {
                    visited_stamp[v] = stamp;
                    nodes.push(v);
                }
            }
        }

        frontier_start = frontier_end;
    }

    nodes.sort_unstable();
    nodes
}

/// Extract principal CSC submatrix `A[\Omega_k, \Omega_k]` for sorted `global_nodes`.
fn extract_csc_submatrix<T: KernelScalar>(
    csc: &CompressedMat<T, usize>,
    global_nodes: &[usize],
    global_to_local: &[usize],
) -> Result<CompressedMat<T, usize>, SolveError> {
    let m = global_nodes.len();
    let view = csc.as_view();
    let mut ptrs = Vec::with_capacity(m + 1);
    let mut rows = Vec::new();
    let mut vals = Vec::new();
    ptrs.push(0);

    for &col_global in global_nodes {
        let (col_rows, col_vals) = view.lane(col_global);
        for (&r_global, &val) in col_rows.iter().zip(col_vals) {
            let r_local = global_to_local[r_global];
            if r_local != UNASSIGNED {
                rows.push(r_local);
                vals.push(val);
            }
        }
        ptrs.push(rows.len());
    }

    let pattern = CompressedPattern::new(Major::Col, m, m, ptrs, rows)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, vals)?)
}
