//! H(curl) Auxiliary-Space Maxwell Solver (`AmsPreconditioner`) setup and V-cycle application.

use super::*;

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
