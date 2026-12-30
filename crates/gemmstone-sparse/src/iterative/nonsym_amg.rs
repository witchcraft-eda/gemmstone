//! Non-symmetric smoothed-aggregation / Petrov–Galerkin Algebraic Multigrid preconditioner.
//!
//! Constructs a multi-level Petrov–Galerkin hierarchy generic over real (`f32`, `f64`) and
//! complex (`Complex32`, `Complex64`) non-symmetric / non-Hermitian sparse operators:
//! - Magnitude-based directed strength-of-connection graph (`|a_ij| >= theta * max_{k != i} |a_ik|`).
//! - Greedy neighborhood aggregation yielding column-normalized tentative prolongator `P_0` and
//!   `R_0 = P_0^H`.
//! - Separate right and left smoothed transfer operators:
//!   `P = (I - omega D^{-1} A) P_0` and `R = P_0^H (I - omega A D^{-1})`, so `R != P^H` when
//!   `A != A^H`.
//! - Sparse Galerkin coarse operators `A_c = R A P` with exact [`SparseLu`] coarse solve.
//! - Forward/backward damped Gauss–Seidel smoothing (gracefully falling back to diagonal damping
//!   on zero-diagonal rows), plus exact dual cycles for `Trans` and `ConjTrans` application.
#![forbid(unsafe_code)]

use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::{LuOptions, NumericLuOptions, Ordering, SparseLu, SymbolicLu};
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, Factorization, Float, KernelReal, KernelScalar,
    LANE_ALIGN, Magnitude, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError, StackReq,
    VectorView, VectorViewMut, Zero,
};

const UNASSIGNED: usize = usize::MAX;

/// Multigrid cycle schedule for [`NonsymAmgPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NonsymAmgCycle {
    /// Standard V-cycle (one recursive coarse-grid visit per level).
    #[default]
    VCycle,
    /// W-cycle (two recursive coarse-grid visits per intermediate level).
    WCycle,
}

/// Configuration parameters for [`NonsymAmgPreconditioner::setup`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NonsymAmgOptions {
    /// Magnitude-based strong-connection threshold `theta` in `[0.0, 1.0]` (default `0.25`).
    pub strength_threshold: f64,
    /// Smoothed-aggregation damping parameter `omega` for `P` and `R` (default `0.67`).
    pub prolongator_damping: f64,
    /// Relaxation parameter for damped Gauss–Seidel smoothing in `(0.0, 2.0)` (default `0.67`).
    pub smoother_damping: f64,
    /// Number of forward pre-smoothing sweeps per level (default `2`).
    pub pre_smooth_sweeps: usize,
    /// Number of backward post-smoothing sweeps per level (default `2`).
    pub post_smooth_sweeps: usize,
    /// Maximum total number of hierarchy levels, including the coarsest level (default `8`).
    pub max_levels: usize,
    /// Stop coarsening once the active grid dimension is `<= coarse_threshold` (default `64`).
    pub coarse_threshold: usize,
    /// Multigrid cycle type (`VCycle` or `WCycle`, default `VCycle`).
    pub cycle: NonsymAmgCycle,
}

impl Default for NonsymAmgOptions {
    fn default() -> Self {
        Self {
            strength_threshold: 0.25,
            prolongator_damping: 0.67,
            smoother_damping: 0.67,
            pre_smooth_sweeps: 2,
            post_smooth_sweeps: 2,
            max_levels: 8,
            coarse_threshold: 64,
            cycle: NonsymAmgCycle::VCycle,
        }
    }
}

impl NonsymAmgOptions {
    /// Return a copy with `strength_threshold` updated.
    #[inline]
    pub fn with_strength_threshold(mut self, strength_threshold: f64) -> Self {
        self.strength_threshold = strength_threshold;
        self
    }

    /// Return a copy with `prolongator_damping` updated.
    #[inline]
    pub fn with_prolongator_damping(mut self, prolongator_damping: f64) -> Self {
        self.prolongator_damping = prolongator_damping;
        self
    }

    /// Return a copy with `smoother_damping` updated.
    #[inline]
    pub fn with_smoother_damping(mut self, smoother_damping: f64) -> Self {
        self.smoother_damping = smoother_damping;
        self
    }

    /// Return a copy with `pre_smooth_sweeps` updated.
    #[inline]
    pub fn with_pre_smooth_sweeps(mut self, pre_smooth_sweeps: usize) -> Self {
        self.pre_smooth_sweeps = pre_smooth_sweeps;
        self
    }

    /// Return a copy with `post_smooth_sweeps` updated.
    #[inline]
    pub fn with_post_smooth_sweeps(mut self, post_smooth_sweeps: usize) -> Self {
        self.post_smooth_sweeps = post_smooth_sweeps;
        self
    }

    /// Return a copy with `max_levels` updated.
    #[inline]
    pub fn with_max_levels(mut self, max_levels: usize) -> Self {
        self.max_levels = max_levels;
        self
    }

    /// Return a copy with `coarse_threshold` updated.
    #[inline]
    pub fn with_coarse_threshold(mut self, coarse_threshold: usize) -> Self {
        self.coarse_threshold = coarse_threshold;
        self
    }

    /// Return a copy with `cycle` updated.
    #[inline]
    pub fn with_cycle(mut self, cycle: NonsymAmgCycle) -> Self {
        self.cycle = cycle;
        self
    }

    /// Validate all non-symmetric AMG options.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any threshold, damping factor, level bound, or
    /// sweep count is outside its valid domain.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.strength_threshold.is_finite()
            || self.strength_threshold < 0.0
            || self.strength_threshold > 1.0
        {
            return Err(SolveError::InvalidOption {
                name: "strength_threshold",
                requirement: "finite and in [0.0, 1.0]",
            });
        }

        if !self.prolongator_damping.is_finite()
            || self.prolongator_damping < 0.0
            || self.prolongator_damping > 2.0
        {
            return Err(SolveError::InvalidOption {
                name: "prolongator_damping",
                requirement: "finite and in [0.0, 2.0]",
            });
        }

        if !self.smoother_damping.is_finite()
            || self.smoother_damping <= 0.0
            || self.smoother_damping >= 2.0
        {
            return Err(SolveError::InvalidOption {
                name: "smoother_damping",
                requirement: "finite and in (0.0, 2.0)",
            });
        }

        if self.pre_smooth_sweeps == 0 && self.post_smooth_sweeps == 0 {
            return Err(SolveError::InvalidOption {
                name: "pre_smooth_sweeps / post_smooth_sweeps",
                requirement: "at least one smoothing sweep",
            });
        }

        if self.max_levels == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_levels",
                requirement: "at least one",
            });
        }

        if self.coarse_threshold == 0 {
            return Err(SolveError::InvalidOption {
                name: "coarse_threshold",
                requirement: "at least one",
            });
        }

        Ok(())
    }
}

#[derive(Clone, Debug)]
struct NonsymAmgLevel<T: KernelScalar> {
    a_csr: CompressedMat<T, usize>,
    // CSC view of A_l; column r of a_csc is row r of A_l^T for O(nnz) transpose/adjoint smoothing.
    a_csc: CompressedMat<T, usize>,
    // Pre-multiplied damped reciprocal diagonal: omega * D_eff^{-1}.
    omega_inv_diag: Vec<T>,
    // Smoothed right prolongator P = (I - omega D^{-1} A) P_0  (n x n_coarse, CSR).
    p_csr: CompressedMat<T, usize>,
    // Smoothed left restriction R = P_0^H (I - omega A D^{-1}) (n_coarse x n, CSR).
    r_csr: CompressedMat<T, usize>,
    n_coarse: usize,
}

/// Non-symmetric Petrov–Galerkin smoothed-aggregation Algebraic Multigrid preconditioner.
///
/// Generic over `f32`, `f64`, `Complex32`, and `Complex64`, supporting zero-allocation
/// [`Preconditioner::apply`] and exact dual [`Preconditioner::apply_trans`] (`NoTrans`, `Trans`,
/// `ConjTrans`).
#[derive(Clone, Debug)]
pub struct NonsymAmgPreconditioner<T: KernelScalar> {
    levels: Vec<NonsymAmgLevel<T>>,
    coarse_csr: CompressedMat<T, usize>,
    coarse_csc: CompressedMat<T, usize>,
    coarse_omega_inv_diag: Vec<T>,
    coarse_lu: Option<SparseLu<T, usize>>,
    options: NonsymAmgOptions,
}

impl<T: KernelScalar> NonsymAmgPreconditioner<T> {
    /// Build a non-symmetric Petrov–Galerkin AMG hierarchy from a decoupled `(P, I)` CSR view
    /// [`CsrView`](crate::CsrView).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if validation, index conversion, or hierarchy setup fails.
    pub fn setup_csr_decoupled<P: SparseIndex, I: SparseIndex>(
        mat: crate::decoupled::CsrView<'_, T, P, I>,
        options: NonsymAmgOptions,
    ) -> Result<Self, SolveError> {
        let ptrs: Vec<usize> = mat.ptrs().iter().map(|p| p.to_usize()).collect();
        let indices: Vec<usize> = mat.indices().iter().map(|c| c.to_usize()).collect();
        let pattern = CompressedPattern::new(Major::Row, mat.nrows(), mat.ncols(), ptrs, indices)?;
        let owned = CompressedMat::from_pattern_and_values(pattern, mat.values().to_vec())?;
        Self::setup(owned.as_view(), options)
    }

    /// Build a non-symmetric Petrov–Galerkin AMG hierarchy using [`NonsymAmgOptions::default`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains NaN or infinity, or [`SolveError::OutOfRange`] on reciprocal overflow.
    pub fn new<I: SparseIndex>(mat: CompressedView<'_, T, I>) -> Result<Self, SolveError> {
        Self::setup(mat, NonsymAmgOptions::default())
    }

    /// Build a non-symmetric Petrov–Galerkin AMG hierarchy with explicit [`NonsymAmgOptions`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` is invalid, [`SolveError::NonSquare`]
    /// if `mat` is not square, [`SolveError::NonFinite`] if `mat` contains NaN or infinity, or
    /// [`SolveError::OutOfRange`] if scaling or diagonal inversion overflows.
    pub fn setup<I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        options: NonsymAmgOptions,
    ) -> Result<Self, SolveError> {
        options.validate()?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if mat.values().iter().any(|v| !v.is_finite()) {
            return Err(SolveError::NonFinite);
        }

        let mut cur_csr = to_usize_csr(mat)?;
        let mut cur_csc = cur_csr.to_csc()?;
        let mut levels = Vec::new();
        let drop_tol = if T::Real::IS_F32 { 1e-6 } else { 1e-13 };

        while cur_csr.nrows() > options.coarse_threshold && levels.len() + 1 < options.max_levels {
            let n = cur_csr.nrows();
            let (inv_diag_smooth, inv_diag_prolong) =
                compute_diagonal_inverses(&cur_csr, &cur_csc)?;
            let omega_s = T::Real::from_f64(options.smoother_damping);
            let omega_inv_diag: Vec<T> =
                inv_diag_smooth.iter().map(|&d| d.scale(omega_s)).collect();

            let (agg_of, agg_sizes) = build_nonsym_aggregates(&cur_csr, options.strength_threshold);
            let n_coarse = agg_sizes.len();

            if n_coarse == 0 || n_coarse >= n.saturating_sub(n / 10).max(1) {
                break;
            }

            let rho_bound = estimate_d_inv_a_bound(&cur_csr, &inv_diag_prolong);
            let omega_p = if rho_bound > 2.0 {
                options.prolongator_damping * (2.0 / rho_bound)
            } else {
                options.prolongator_damping
            };

            let Ok(p_csr) = build_smoothed_prolongator(
                &cur_csr,
                &inv_diag_prolong,
                &agg_of,
                &agg_sizes,
                omega_p,
            ) else {
                break;
            };

            let Ok(r_csr) = build_smoothed_restriction(
                &cur_csr,
                &inv_diag_prolong,
                &agg_of,
                &agg_sizes,
                omega_p,
            ) else {
                break;
            };

            let Ok(ap) = spgemm_csr(&cur_csr, &p_csr, 0.0) else {
                break;
            };

            let Ok(next_csr) = spgemm_csr(&r_csr, &ap, drop_tol) else {
                break;
            };

            let Ok(next_csc) = next_csr.to_csc() else {
                break;
            };

            levels.push(NonsymAmgLevel {
                a_csr: cur_csr,
                a_csc: cur_csc,
                omega_inv_diag,
                p_csr,
                r_csr,
                n_coarse,
            });

            cur_csr = next_csr;
            cur_csc = next_csc;
        }

        let (coarse_inv_diag, _) = compute_diagonal_inverses(&cur_csr, &cur_csc)?;
        let omega_s = T::Real::from_f64(options.smoother_damping);
        let coarse_omega_inv_diag: Vec<T> =
            coarse_inv_diag.iter().map(|&d| d.scale(omega_s)).collect();

        let coarse_lu = if cur_csc.nrows() > 0 {
            let lu_opts = LuOptions::new(Ordering::Amd, true);
            let mut buf = MemBuffer::new(StackReq::EMPTY);
            match SymbolicLu::analyze(cur_csc.pattern(), lu_opts.symbolic, Executor::Seq, &mut buf)
            {
                Ok(sym) => SparseLu::factor(
                    cur_csc.as_view(),
                    &sym,
                    NumericLuOptions::default(),
                    Executor::Seq,
                    &mut buf,
                )
                .ok(),
                Err(_) => None,
            }
        } else {
            None
        };

        Ok(Self {
            levels,
            coarse_csr: cur_csr,
            coarse_csc: cur_csc,
            coarse_omega_inv_diag,
            coarse_lu,
            options,
        })
    }

    /// Fine-level matrix dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.levels
            .first()
            .map_or(self.coarse_csr.nrows(), |lvl| lvl.a_csr.nrows())
    }

    /// Total number of levels in the hierarchy, including the coarsest level.
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    /// Dimensions of all levels ordered from finest (`0`) to coarsest (`num_levels() - 1`).
    pub fn level_dims(&self) -> Vec<usize> {
        let mut dims = Vec::with_capacity(self.num_levels());
        for lvl in &self.levels {
            dims.push(lvl.a_csr.nrows());
        }
        dims.push(self.coarse_csr.nrows());
        dims
    }

    /// Operator complexity `sum_{l} nnz(A_l) / nnz(A_0)`.
    pub fn operator_complexity(&self) -> f64 {
        let fine_nnz = self
            .levels
            .first()
            .map_or(self.coarse_csr.nnz(), |lvl| lvl.a_csr.nnz());
        if fine_nnz == 0 {
            return 1.0;
        }

        let total_nnz: usize =
            self.levels.iter().map(|lvl| lvl.a_csr.nnz()).sum::<usize>() + self.coarse_csr.nnz();
        total_nnz as f64 / fine_nnz as f64
    }

    /// Active options used to construct this hierarchy.
    #[inline]
    pub fn options(&self) -> NonsymAmgOptions {
        self.options
    }

    /// Transient scratch required by [`Preconditioner::apply`] and [`Preconditioner::apply_trans`].
    pub fn scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.apply_scratch_req(exec)
    }

    fn cycle_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let mut req = self
            .coarse_lu
            .as_ref()
            .map_or(StackReq::EMPTY, |lu| lu.solve_scratch_req(1, exec));

        for lvl in self.levels.iter().rev() {
            let n = lvl.a_csr.nrows();
            let nc = lvl.n_coarse;
            let coarse_vec = StackReq::new_aligned::<T>(nc, LANE_ALIGN);
            let fine_res = StackReq::new_aligned::<T>(n, LANE_ALIGN);
            req = coarse_vec.and(coarse_vec).and(fine_res.or(req));
        }

        req
    }

    fn cycle_in_place(
        &self,
        lvl_idx: usize,
        mode: ConjTrans,
        rhs: &[T],
        x: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let Some(level) = self.levels.get(lvl_idx) else {
            return self.solve_coarse(mode, rhs, x, exec, stack);
        };

        let (pre_sweeps, post_sweeps) = match mode {
            ConjTrans::NoTrans => (
                self.options.pre_smooth_sweeps,
                self.options.post_smooth_sweeps,
            ),
            ConjTrans::Trans | ConjTrans::ConjTrans => (
                self.options.post_smooth_sweeps,
                self.options.pre_smooth_sweeps,
            ),
        };

        // 1. Pre-smoothing (forward sweep on op(A_l)).
        smooth_level(
            &level.a_csr,
            &level.a_csc,
            &level.omega_inv_diag,
            mode,
            true,
            pre_sweeps,
            rhs,
            x,
            exec,
        )?;

        let n = level.a_csr.nrows();
        let nc = level.n_coarse;
        let (mut coarse_rhs, stack) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);
        let (mut coarse_corr, stack) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);

        // 2. Compute fine residual and restrict to coarse level.
        {
            let (mut res, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| rhs[i]);
            spmv_with_executor(
                level.a_csr.as_view(),
                mode,
                VectorView::from_slice(x),
                VectorViewMut::from_slice(&mut res),
                Accum::Add,
                -T::ONE,
                exec,
            )?;

            match mode {
                ConjTrans::NoTrans => {
                    spmv_with_executor(
                        level.r_csr.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(&res),
                        VectorViewMut::from_slice(&mut coarse_rhs),
                        Accum::Replace,
                        T::ONE,
                        exec,
                    )?;
                }
                ConjTrans::Trans | ConjTrans::ConjTrans => {
                    spmv_with_executor(
                        level.p_csr.as_view(),
                        mode,
                        VectorView::from_slice(&res),
                        VectorViewMut::from_slice(&mut coarse_rhs),
                        Accum::Replace,
                        T::ONE,
                        exec,
                    )?;
                }
            }
        }

        // 3. Recursive coarse-grid correction (1 pass for V-cycle, 2 for W-cycle on interior levels).
        let visits = match self.options.cycle {
            NonsymAmgCycle::VCycle => 1,
            NonsymAmgCycle::WCycle => {
                if lvl_idx + 1 < self.levels.len() {
                    2
                } else {
                    1
                }
            }
        };

        for _ in 0..visits {
            self.cycle_in_place(
                lvl_idx + 1,
                mode,
                &coarse_rhs,
                &mut coarse_corr,
                exec,
                stack,
            )?;
        }

        // 4. Prolongate coarse correction into x.
        match mode {
            ConjTrans::NoTrans => {
                spmv_with_executor(
                    level.p_csr.as_view(),
                    ConjTrans::NoTrans,
                    VectorView::from_slice(&coarse_corr),
                    VectorViewMut::from_slice(x),
                    Accum::Add,
                    T::ONE,
                    exec,
                )?;
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                spmv_with_executor(
                    level.r_csr.as_view(),
                    mode,
                    VectorView::from_slice(&coarse_corr),
                    VectorViewMut::from_slice(x),
                    Accum::Add,
                    T::ONE,
                    exec,
                )?;
            }
        }

        // 5. Post-smoothing (backward sweep on op(A_l)).
        smooth_level(
            &level.a_csr,
            &level.a_csc,
            &level.omega_inv_diag,
            mode,
            false,
            post_sweeps,
            rhs,
            x,
            exec,
        )
    }

    fn solve_coarse(
        &self,
        mode: ConjTrans,
        rhs: &[T],
        x: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if rhs.is_empty() {
            return Ok(());
        }

        if let Some(lu) = &self.coarse_lu {
            x.copy_from_slice(rhs);
            return lu.solve_vec_in_place(
                VectorViewMut::from_slice(x),
                mode,
                exec,
                Scratch::Fixed(stack),
            );
        }

        let sweeps = (self.options.pre_smooth_sweeps + self.options.post_smooth_sweeps).max(8);
        smooth_level(
            &self.coarse_csr,
            &self.coarse_csc,
            &self.coarse_omega_inv_diag,
            mode,
            true,
            sweeps,
            rhs,
            x,
            exec,
        )?;
        smooth_level(
            &self.coarse_csr,
            &self.coarse_csc,
            &self.coarse_omega_inv_diag,
            mode,
            false,
            sweeps,
            rhs,
            x,
            exec,
        )
    }
}

impl<T: KernelScalar> Preconditioner<T> for NonsymAmgPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();
        if n == 0 {
            return StackReq::EMPTY;
        }

        let vec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        vec_req.and(vec_req).and(self.cycle_scratch_req(exec))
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

        if let (Some(rs), Some(zs)) = (r.as_slice(), z.as_mut_slice()) {
            let mut scratch = Scratch::Fixed(stack);
            let stack = scratch.try_as_stack(self.cycle_scratch_req(exec))?;
            zs.fill(T::ZERO);
            return self.cycle_in_place(0, trans, rs, zs, exec, stack);
        }

        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;
        let (rhs, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r[i]);
        let (mut sol, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        self.cycle_in_place(0, trans, &rhs, &mut sol, exec, stack)?;

        for (dst, &val) in z.iter_mut().zip(sol.iter()) {
            *dst = val;
        }

        Ok(())
    }
}

fn to_usize_csr<T: KernelScalar, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = view.nrows();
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
    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs, indices)?;

    Ok(CompressedMat::from_pattern_and_values(
        pattern,
        csr_i.values().to_vec(),
    )?)
}

/// Compute reciprocal diagonal weights:
/// - `inv_smooth[i]`: `1 / A[i,i]` when diagonal is nonzero, else a positive damping fallback
///   `1 / max(row_inf_norm, col_inf_norm, 1.0)` for zero-diagonal rows.
/// - `inv_prolong[i]`: `1 / A[i,i]` when diagonal is nonzero, else `0` (leaving zero-diagonal
///   rows unsmoothed in `P` and `R`).
fn compute_diagonal_inverses<T: KernelScalar>(
    a_csr: &CompressedMat<T, usize>,
    a_csc: &CompressedMat<T, usize>,
) -> Result<(Vec<T>, Vec<T>), SolveError> {
    let n = a_csr.nrows();
    let mut inv_smooth = Vec::with_capacity(n);
    let mut inv_prolong = Vec::with_capacity(n);
    let rel_floor = if T::Real::IS_F32 { 1e-6 } else { 1e-14 };

    for i in 0..n {
        let (r_cols, r_vals) = a_csr.as_view().lane(i);
        let mut diag = T::ZERO;
        let mut row_max = T::Real::ZERO;

        for (&c, &v) in r_cols.iter().zip(r_vals) {
            let mag = Magnitude::abs(v);
            if mag > row_max {
                row_max = mag;
            }
            if c == i {
                diag = v;
            }
        }

        let (_, c_vals) = a_csc.as_view().lane(i);
        let mut col_max = T::Real::ZERO;
        for &v in c_vals {
            let mag = Magnitude::abs(v);
            if mag > col_max {
                col_max = mag;
            }
        }

        let scale_ref = row_max.max(col_max);
        let diag_mag = Magnitude::abs(diag);
        let threshold = scale_ref * T::Real::from_f64(rel_floor);

        if diag_mag > T::Real::ZERO && diag_mag >= threshold {
            let inv = KernelScalar::div_fast(T::ONE, diag);
            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            inv_smooth.push(inv);
            inv_prolong.push(inv);
        } else {
            let fallback_mag = if scale_ref > T::Real::ZERO {
                scale_ref
            } else {
                T::Real::ONE
            };
            let inv_fb = T::Real::ONE / fallback_mag;
            if !inv_fb.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            inv_smooth.push(T::from_real_imag(inv_fb, T::Real::ZERO));
            inv_prolong.push(T::ZERO);
        }
    }

    Ok((inv_smooth, inv_prolong))
}

/// Gershgorin upper bound on `rho(D^{-1} A)` over rows with nonzero diagonal.
fn estimate_d_inv_a_bound<T: KernelScalar>(a_csr: &CompressedMat<T, usize>, inv_diag: &[T]) -> f64 {
    let mut max_row_sum = 0.0_f64;

    for (r, &inv_d) in inv_diag.iter().enumerate() {
        let inv_mag = Magnitude::abs(inv_d).to_f64();
        if inv_mag == 0.0 {
            continue;
        }

        let (_, vals) = a_csr.as_view().lane(r);
        let mut sum = 0.0_f64;
        for &v in vals {
            sum += Magnitude::abs(v).to_f64() * inv_mag;
        }

        if sum > max_row_sum {
            max_row_sum = sum;
        }
    }

    max_row_sum
}

/// Build magnitude-based strong-connection graph `|a_ij| >= theta * max_{k != i} |a_ik|`
/// and partition fine nodes into balanced aggregates via greedy neighborhood aggregation.
fn build_nonsym_aggregates<T: KernelScalar>(
    a_csr: &CompressedMat<T, usize>,
    theta: f64,
) -> (Vec<usize>, Vec<usize>) {
    let n = a_csr.nrows();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let view = a_csr.as_view();
    let mut strong_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    for u in 0..n {
        let (cols, vals) = view.lane(u);
        let mut max_off = 0.0_f64;

        for (&c, &v) in cols.iter().zip(vals) {
            if c != u {
                let mag = Magnitude::abs(v).to_f64();
                if mag > max_off {
                    max_off = mag;
                }
            }
        }

        if max_off <= 0.0 {
            continue;
        }

        let cutoff = theta * max_off;
        for (&c, &v) in cols.iter().zip(vals) {
            if c != u {
                let mag = Magnitude::abs(v).to_f64();
                if mag >= cutoff {
                    let strength = mag / max_off;
                    strong_adj[u].push((c, strength));
                    strong_adj[c].push((u, strength));
                }
            }
        }
    }

    // Deduplicate undirected strong adjacency lists, keeping the maximum relative strength.
    for nbrs in &mut strong_adj {
        nbrs.sort_unstable_by_key(|&(v, _)| v);
        let mut write = 0usize;
        let mut read = 0usize;

        while read < nbrs.len() {
            let v = nbrs[read].0;
            let mut max_s = nbrs[read].1;
            read += 1;

            while read < nbrs.len() && nbrs[read].0 == v {
                if nbrs[read].1 > max_s {
                    max_s = nbrs[read].1;
                }
                read += 1;
            }

            nbrs[write] = (v, max_s);
            write += 1;
        }

        nbrs.truncate(write);
    }

    let mut agg_of = vec![UNASSIGNED; n];
    let mut agg_sizes: Vec<usize> = Vec::new();

    // Pass 1: Seed root aggregates where u and all its strong neighbors are unassigned.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED || strong_adj[u].is_empty() {
            continue;
        }

        if strong_adj[u].iter().all(|&(v, _)| agg_of[v] == UNASSIGNED) {
            let id = agg_sizes.len();
            agg_of[u] = id;
            let mut size = 1usize;

            for &(v, _) in &strong_adj[u] {
                agg_of[v] = id;
                size += 1;
            }

            agg_sizes.push(size);
        }
    }

    // Pass 2: Attach remaining unassigned nodes to their strongest assigned neighbor, breaking
    // ties toward smaller aggregates to keep coarsening balanced.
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

    // Pass 3: Form new aggregates from any remaining unassigned nodes and their unassigned
    // strong neighbors.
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

    (agg_of, agg_sizes)
}

/// Build Petrov–Galerkin right smoothed prolongator `P = (I - omega D^{-1} A) P_0` (`n x n_c` CSR).
fn build_smoothed_prolongator<T: KernelScalar>(
    a_csr: &CompressedMat<T, usize>,
    inv_diag: &[T],
    agg_of: &[usize],
    agg_sizes: &[usize],
    omega: f64,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = a_csr.nrows();
    let nc = agg_sizes.len();
    let norm_scale: Vec<T::Real> = agg_sizes
        .iter()
        .map(|&s| T::Real::from_f64(1.0 / (s as f64).sqrt()))
        .collect();
    let omega_r = T::Real::from_f64(omega);

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(a_csr.nnz());
    let mut values = Vec::with_capacity(a_csr.nnz());
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; nc];
    let mut accum = vec![T::ZERO; nc];
    let mut touched = Vec::new();
    let view = a_csr.as_view();

    for i in 0..n {
        touched.clear();

        // Tentative P_0 contribution: +1 / sqrt(|agg(i)|) at column agg(i).
        let c_self = agg_of[i];
        marker[c_self] = i;
        touched.push(c_self);
        accum[c_self] = T::from_real_imag(norm_scale[c_self], T::Real::ZERO);

        let inv_d = inv_diag[i];
        if omega > 0.0 && inv_d != T::ZERO {
            let neg_omega_inv_d = -inv_d.scale(omega_r);
            let (cols, vals) = view.lane(i);

            for (&j, &a_ij) in cols.iter().zip(vals) {
                let cj = agg_of[j];
                let term = KernelScalar::mul_fast(neg_omega_inv_d, a_ij).scale(norm_scale[cj]);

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
            if v != T::ZERO {
                indices.push(c);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, nc, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

/// Build Petrov–Galerkin left smoothed restriction `R = P_0^H (I - omega A D^{-1})` (`n_c x n` CSR).
fn build_smoothed_restriction<T: KernelScalar>(
    a_csr: &CompressedMat<T, usize>,
    inv_diag: &[T],
    agg_of: &[usize],
    agg_sizes: &[usize],
    omega: f64,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = a_csr.nrows();
    let nc = agg_sizes.len();
    let norm_scale: Vec<T::Real> = agg_sizes
        .iter()
        .map(|&s| T::Real::from_f64(1.0 / (s as f64).sqrt()))
        .collect();
    let omega_r = T::Real::from_f64(omega);

    // Group fine nodes by aggregate so each row c of R is assembled in one pass.
    let mut agg_ptrs = vec![0usize; nc + 1];
    for c in 0..nc {
        agg_ptrs[c + 1] = agg_ptrs[c] + agg_sizes[c];
    }

    let mut agg_nodes = vec![0usize; n];
    let mut cursor = agg_ptrs[..nc].to_vec();
    for (node, &c) in agg_of.iter().enumerate() {
        agg_nodes[cursor[c]] = node;
        cursor[c] += 1;
    }

    let mut ptrs = Vec::with_capacity(nc + 1);
    let mut indices = Vec::with_capacity(a_csr.nnz());
    let mut values = Vec::with_capacity(a_csr.nnz());
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n];
    let mut accum = vec![T::ZERO; n];
    let mut touched = Vec::new();
    let view = a_csr.as_view();

    for c in 0..nc {
        touched.clear();
        let w_c = norm_scale[c];
        let w_c_scalar = T::from_real_imag(w_c, T::Real::ZERO);
        let neg_omega_wc = -(omega_r * w_c);

        for &k in &agg_nodes[agg_ptrs[c]..agg_ptrs[c + 1]] {
            // Tentative R_0 = P_0^H contribution at column k.
            if marker[k] != c {
                marker[k] = c;
                touched.push(k);
                accum[k] = w_c_scalar;
            } else {
                accum[k] += w_c_scalar;
            }

            if omega > 0.0 {
                let (cols, vals) = view.lane(k);
                for (&j, &a_kj) in cols.iter().zip(vals) {
                    let inv_dj = inv_diag[j];
                    if inv_dj == T::ZERO {
                        continue;
                    }

                    let term = KernelScalar::mul_fast(a_kj, inv_dj).scale(neg_omega_wc);
                    if marker[j] != c {
                        marker[j] = c;
                        touched.push(j);
                        accum[j] = term;
                    } else {
                        accum[j] += term;
                    }
                }
            }
        }

        touched.sort_unstable();
        for &j in &touched {
            let v = accum[j];
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            if v != T::ZERO {
                indices.push(j);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, nc, n, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

/// Sparse CSR matrix-matrix multiplication `C = A * B` via Gustavson's row-wise scatter.
fn spgemm_csr<T: KernelScalar>(
    a: &CompressedMat<T, usize>,
    b: &CompressedMat<T, usize>,
    rel_drop_tol: f64,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let m = a.nrows();
    let n = b.ncols();
    let a_view = a.as_view();
    let b_view = b.as_view();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(a.nnz().max(b.nnz()));
    let mut values = Vec::with_capacity(a.nnz().max(b.nnz()));
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n];
    let mut accum = vec![T::ZERO; n];
    let mut touched = Vec::new();

    for i in 0..m {
        touched.clear();
        let (a_cols, a_vals) = a_view.lane(i);

        for (&k, &a_ik) in a_cols.iter().zip(a_vals) {
            if a_ik == T::ZERO {
                continue;
            }

            let (b_cols, b_vals) = b_view.lane(k);
            for (&j, &b_kj) in b_cols.iter().zip(b_vals) {
                if marker[j] != i {
                    marker[j] = i;
                    touched.push(j);
                    accum[j] = KernelScalar::mul_fast(a_ik, b_kj);
                } else {
                    accum[j] = Arithmetic::mul_add(a_ik, b_kj, accum[j]);
                }
            }
        }

        touched.sort_unstable();

        let mut row_max = 0.0_f64;
        if rel_drop_tol > 0.0 {
            for &j in &touched {
                let mag = Magnitude::abs(accum[j]).to_f64();
                if mag > row_max {
                    row_max = mag;
                }
            }
        }

        let cutoff = rel_drop_tol * row_max;
        for &j in &touched {
            let v = accum[j];
            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            let keep = j == i || (v != T::ZERO && Magnitude::abs(v).to_f64() >= cutoff);
            if keep {
                indices.push(j);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, n, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

/// Damped forward or backward Gauss–Seidel smoother on `op(A)` (`NoTrans`, `Trans`, `ConjTrans`).
///
/// Updates `x` in place via `(omega^{-1} D_eff + L_op) dx = rhs - op(A) x` (forward) or
/// `(omega^{-1} D_eff + U_op) dx = rhs - op(A) x` (backward). Zero-diagonal rows automatically
/// use their positive fallback diagonal in `omega_inv_diag`, and `Trans`/`ConjTrans` sweeps
/// form the exact algebraic dual of the `NoTrans` smoother.
#[allow(clippy::too_many_arguments)]
fn smooth_level<T: KernelScalar>(
    a_csr: &CompressedMat<T, usize>,
    a_csc: &CompressedMat<T, usize>,
    omega_inv_diag: &[T],
    mode: ConjTrans,
    forward: bool,
    sweeps: usize,
    rhs: &[T],
    x: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a_csr.nrows();
    if n == 0 || sweeps == 0 {
        return Ok(());
    }

    let view = match mode {
        ConjTrans::NoTrans => a_csr.as_view(),
        ConjTrans::Trans | ConjTrans::ConjTrans => a_csc.as_view(),
    };
    let conj = mode == ConjTrans::ConjTrans;

    for _ in 0..sweeps {
        if forward {
            for r in 0..n {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                smooth_row(view, omega_inv_diag[r], conj, r, rhs[r], x);
            }
        } else {
            for r in (0..n).rev() {
                if r.is_multiple_of(128) {
                    exec.check_cancelled()?;
                }
                smooth_row(view, omega_inv_diag[r], conj, r, rhs[r], x);
            }
        }
    }

    Ok(())
}

#[inline]
fn smooth_row<T: KernelScalar>(
    view: CompressedView<'_, T, usize>,
    omega_inv_d: T,
    conj: bool,
    r: usize,
    rhs_r: T,
    x: &mut [T],
) {
    let (cols, vals) = view.lane(r);
    let mut res = rhs_r;

    if conj {
        for (&c, &v) in cols.iter().zip(vals) {
            res = Arithmetic::mul_add(-v.conj(), x[c], res);
        }
        x[r] = Arithmetic::mul_add(omega_inv_d.conj(), res, x[r]);
    } else {
        for (&c, &v) in cols.iter().zip(vals) {
            res = Arithmetic::mul_add(-v, x[c], res);
        }
        x[r] = Arithmetic::mul_add(omega_inv_d, res, x[r]);
    }
}
