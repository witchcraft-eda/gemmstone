//! Block Smoothed-Aggregation Algebraic Multigrid (`BlockSaAmgPreconditioner`) operating directly
//! over [`BcsrMat`] block-sparse matrices for multi-DOF vector PDEs (such as 2D/3D linear
//! elasticity with rigid-body near-nullspace modes).
//!
//! Features:
//! - Generic over `f32` and `f64` ([`KernelReal`]), `#![forbid(unsafe_code)]`.
//! - Near-nullspace QR block aggregation constructing an orthonormal tentative prolongator `P_0`
//!   and coarse near-nullspace `B_c` such that `P_0 B_c = B` exactly.
//! - Smoothed prolongation `P = (I - ω D⁻¹ A) P_0` with automatically estimated spectral radius
//!   `ρ(D⁻¹ A)` and parallel `BcsrMat` block-SpGEMM Galerkin coarsening `A_c = R A P` (`R = Pᵀ`).
//! - CPU-parallel symmetric Chebyshev polynomial and `ℓ₁`-Jacobi smoothers via [`Executor`].
//! - Zero-allocation V-cycle and W-cycle [`Preconditioner`] application over [`MemStack`].
#![forbid(unsafe_code)]

use crate::bcsr::BcsrMat;
use crate::compressed::CompressedView;
use crate::index::SparseIndex;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, ExecContext, Executor, KernelReal, KernelScalar, LANE_ALIGN,
    MatrixView, MemBuffer, MemStack, Preconditioner, Scratch, Side, SolveError, StackReq,
    StructureError, VectorView, VectorViewMut,
};
use gemmstone_kernels::potrf;
use gemmstone_matrix::Mat;

const UNASSIGNED: usize = usize::MAX;
const PAR_ROW_MIN_LEN: usize = 2048;

/// Multigrid cycle schedule for [`BlockSaAmgPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlockSaAmgCycle {
    /// Standard symmetric V-cycle (one recursive coarse-grid visit per level).
    #[default]
    VCycle,
    /// Symmetric W-cycle (two recursive coarse-grid visits per intermediate level).
    WCycle,
}

/// CPU-parallel symmetric smoother used on fine and intermediate [`BlockSaAmgPreconditioner`]
/// levels.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BlockSaSmoother {
    /// Degree-`degree` optimal symmetric Chebyshev polynomial smoother in `D⁻¹ A` over
    /// `[lower_ratio * λ_max, 1.05 * λ_max]`.
    Chebyshev {
        /// Polynomial degree (number of smoothing steps per pre-/post-phase, default `2`).
        degree: usize,
        /// Ratio `λ_min / λ_max` defining the smoothed high-frequency interval (default `0.08`).
        lower_ratio: f64,
    },
    /// Parameter-free convergent `ℓ₁`-Jacobi smoother (`d_i = |a_ii| + ∑_{j≠i} |a_ij|`),
    /// guaranteed convergent for any SPD matrix without spectral-radius estimation.
    L1Jacobi {
        /// Number of `ℓ₁`-Jacobi sweeps per pre-/post-phase (default `2`).
        sweeps: usize,
        /// Optional relaxation multiplier `ω ∈ (0, 1.5]` (default `1.0`).
        damping: f64,
    },
}

impl Default for BlockSaSmoother {
    #[inline]
    fn default() -> Self {
        Self::Chebyshev {
            degree: 2,
            lower_ratio: 0.08,
        }
    }
}

/// Configuration options for [`BlockSaAmgPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlockSaAmgOptions {
    /// Symmetric Frobenius block strength-of-connection threshold `θ ∈ [0, 1]` (default `0.08`).
    pub strength_threshold: f64,
    /// Prolongator smoothing multiplier `ω_factor` in `ω = ω_factor / ρ(D⁻¹ A)` (default `4/3`).
    pub prolongator_damping_factor: f64,
    /// Maximum number of fine nodal blocks merged into one aggregate (default `16`).
    pub max_aggregate_size: usize,
    /// Maximum number of coarse levels above the coarsest grid (default `10`).
    pub max_levels: usize,
    /// Stop coarsening once scalar dimension `n <= max_coarse_size` (default `192`).
    pub max_coarse_size: usize,
    /// Maximum coarsest-grid scalar dimension for direct `FP64` Cholesky solve (default `512`).
    pub coarse_direct_limit: usize,
    /// Number of fallback smoother sweeps on the coarsest grid if direct Cholesky is skipped
    /// (default `16`).
    pub coarse_fallback_sweeps: usize,
    /// Parallel symmetric smoother applied pre- and post-coarse correction.
    pub smoother: BlockSaSmoother,
    /// Multigrid cycle schedule (`VCycle` or `WCycle`, default `VCycle`).
    pub cycle: BlockSaAmgCycle,
    /// Relative filter tolerance for dropping tiny blocks in `P` (default `0.0`, keep all).
    pub prolongator_drop_tol: f64,
}

impl Default for BlockSaAmgOptions {
    fn default() -> Self {
        Self {
            strength_threshold: 0.08,
            prolongator_damping_factor: 4.0 / 3.0,
            max_aggregate_size: 16,
            max_levels: 10,
            max_coarse_size: 192,
            coarse_direct_limit: 512,
            coarse_fallback_sweeps: 16,
            smoother: BlockSaSmoother::default(),
            cycle: BlockSaAmgCycle::VCycle,
            prolongator_drop_tol: 0.0,
        }
    }
}

impl BlockSaAmgOptions {
    /// Return a copy with `strength_threshold` updated.
    #[inline]
    pub fn with_strength_threshold(mut self, strength_threshold: f64) -> Self {
        self.strength_threshold = strength_threshold;
        self
    }

    /// Return a copy with `prolongator_damping_factor` updated (`0.0` disables smoothing).
    #[inline]
    pub fn with_prolongator_damping_factor(mut self, prolongator_damping_factor: f64) -> Self {
        self.prolongator_damping_factor = prolongator_damping_factor;
        self
    }

    /// Return a copy with `max_aggregate_size` updated.
    #[inline]
    pub fn with_max_aggregate_size(mut self, max_aggregate_size: usize) -> Self {
        self.max_aggregate_size = max_aggregate_size;
        self
    }

    /// Return a copy with `max_levels` updated.
    #[inline]
    pub fn with_max_levels(mut self, max_levels: usize) -> Self {
        self.max_levels = max_levels;
        self
    }

    /// Return a copy with `max_coarse_size` updated.
    #[inline]
    pub fn with_max_coarse_size(mut self, max_coarse_size: usize) -> Self {
        self.max_coarse_size = max_coarse_size;
        self
    }

    /// Return a copy with `coarse_direct_limit` updated.
    #[inline]
    pub fn with_coarse_direct_limit(mut self, coarse_direct_limit: usize) -> Self {
        self.coarse_direct_limit = coarse_direct_limit;
        self
    }

    /// Return a copy with `smoother` updated.
    #[inline]
    pub fn with_smoother(mut self, smoother: BlockSaSmoother) -> Self {
        self.smoother = smoother;
        self
    }

    /// Return a copy with `cycle` updated.
    #[inline]
    pub fn with_cycle(mut self, cycle: BlockSaAmgCycle) -> Self {
        self.cycle = cycle;
        self
    }

    /// Return a copy with `prolongator_drop_tol` updated.
    #[inline]
    pub fn with_prolongator_drop_tol(mut self, prolongator_drop_tol: f64) -> Self {
        self.prolongator_drop_tol = prolongator_drop_tol;
        self
    }

    /// Validate all Block SA-AMG configuration parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any threshold, damping, smoother parameter, or
    /// size bound is outside its valid domain.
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

        if !self.prolongator_damping_factor.is_finite()
            || self.prolongator_damping_factor < 0.0
            || self.prolongator_damping_factor > 2.0
        {
            return Err(SolveError::InvalidOption {
                name: "prolongator_damping_factor",
                requirement: "finite and in [0.0, 2.0]",
            });
        }

        if self.max_aggregate_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_aggregate_size",
                requirement: "at least one",
            });
        }

        if self.max_coarse_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_coarse_size",
                requirement: "at least one",
            });
        }

        if self.coarse_fallback_sweeps == 0 {
            return Err(SolveError::InvalidOption {
                name: "coarse_fallback_sweeps",
                requirement: "at least one",
            });
        }

        if !self.prolongator_drop_tol.is_finite() || self.prolongator_drop_tol < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "prolongator_drop_tol",
                requirement: "finite and nonnegative",
            });
        }

        match self.smoother {
            BlockSaSmoother::Chebyshev {
                degree,
                lower_ratio,
            } => {
                if degree == 0 {
                    return Err(SolveError::InvalidOption {
                        name: "smoother.degree",
                        requirement: "at least one",
                    });
                }

                if !lower_ratio.is_finite() || lower_ratio <= 0.0 || lower_ratio >= 1.0 {
                    return Err(SolveError::InvalidOption {
                        name: "smoother.lower_ratio",
                        requirement: "finite and in (0.0, 1.0)",
                    });
                }
            }
            BlockSaSmoother::L1Jacobi { sweeps, damping } => {
                if sweeps == 0 {
                    return Err(SolveError::InvalidOption {
                        name: "smoother.sweeps",
                        requirement: "at least one",
                    });
                }

                if !damping.is_finite() || damping <= 0.0 || damping > 1.5 {
                    return Err(SolveError::InvalidOption {
                        name: "smoother.damping",
                        requirement: "finite and in (0.0, 1.5]",
                    });
                }
            }
        }

        Ok(())
    }
}

/// Build the 3 rigid-body near-nullspace modes (`2 * nodes × 3`) for 2D vector linear elasticity
/// (`2` DOFs per mesh node: `(u_x, u_y)`).
///
/// Columns are:
/// - Column 0: uniform `x`-translation `(1, 0)`
/// - Column 1: uniform `y`-translation `(0, 1)`
/// - Column 2: centroid-centered infinitesimal rotation `(-(y - y_c), +(x - x_c))`
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if any coordinate is non-finite, or [`SolveError`] on
/// allocation failure.
pub fn rigid_body_modes_2d<T: KernelReal>(coords: &[[f64; 2]]) -> Result<Mat<T>, SolveError> {
    let n_nodes = coords.len();
    let n = n_nodes.checked_mul(2).ok_or(SolveError::OutOfRange)?;

    for &[x, y] in coords {
        if !x.is_finite() || !y.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let mut out = Mat::<T>::try_zeros(n, 3)?;

    if n_nodes == 0 {
        return Ok(out);
    }

    let inv_n = 1.0 / (n_nodes as f64);
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;

    for &[x, y] in coords {
        cx += x;
        cy += y;
    }

    cx *= inv_n;
    cy *= inv_n;

    let mut max_r = 0.0_f64;

    for &[x, y] in coords {
        let r = (x - cx).hypot(y - cy);
        if r > max_r {
            max_r = r;
        }
    }

    let scale = if max_r > 0.0 { 1.0 / max_r } else { 1.0 };

    for (i, &[x, y]) in coords.iter().enumerate() {
        let rx = (x - cx) * scale;
        let ry = (y - cy) * scale;
        let base = i * 2;

        out[(base, 0)] = T::ONE;
        out[(base + 1, 1)] = T::ONE;
        out[(base, 2)] = T::from_f64(-ry);
        out[(base + 1, 2)] = T::from_f64(rx);
    }

    Ok(out)
}

/// Build the 6 rigid-body near-nullspace modes (`3 * nodes × 6`) for 3D vector linear elasticity
/// (`3` DOFs per mesh node: `(u_x, u_y, u_z)`).
///
/// Columns are:
/// - Columns 0..3: uniform translations in `x, y, z`
/// - Columns 3..6: centroid-centered linearized rotations around the `x, y, z` axes
///
/// # Errors
///
/// Returns [`SolveError::NonFinite`] if any coordinate is non-finite, or [`SolveError`] on
/// allocation failure.
pub fn rigid_body_modes_3d<T: KernelReal>(coords: &[[f64; 3]]) -> Result<Mat<T>, SolveError> {
    let n_nodes = coords.len();
    let n = n_nodes.checked_mul(3).ok_or(SolveError::OutOfRange)?;

    for &[x, y, z] in coords {
        if !x.is_finite() || !y.is_finite() || !z.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    let mut out = Mat::<T>::try_zeros(n, 6)?;

    if n_nodes == 0 {
        return Ok(out);
    }

    let inv_n = 1.0 / (n_nodes as f64);
    let mut cx = 0.0_f64;
    let mut cy = 0.0_f64;
    let mut cz = 0.0_f64;

    for &[x, y, z] in coords {
        cx += x;
        cy += y;
        cz += z;
    }

    cx *= inv_n;
    cy *= inv_n;
    cz *= inv_n;

    let mut max_r = 0.0_f64;

    for &[x, y, z] in coords {
        let dx = x - cx;
        let dy = y - cy;
        let dz = z - cz;
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r > max_r {
            max_r = r;
        }
    }

    let scale = if max_r > 0.0 { 1.0 / max_r } else { 1.0 };

    for (i, &[x, y, z]) in coords.iter().enumerate() {
        let rx = (x - cx) * scale;
        let ry = (y - cy) * scale;
        let rz = (z - cz) * scale;
        let base = i * 3;

        // Translations
        out[(base, 0)] = T::ONE;
        out[(base + 1, 1)] = T::ONE;
        out[(base + 2, 2)] = T::ONE;

        // Rotation around x-axis: (0, -z, y)
        out[(base + 1, 3)] = T::from_f64(-rz);
        out[(base + 2, 3)] = T::from_f64(ry);

        // Rotation around y-axis: (z, 0, -x)
        out[(base, 4)] = T::from_f64(rz);
        out[(base + 2, 4)] = T::from_f64(-rx);

        // Rotation around z-axis: (-y, x, 0)
        out[(base, 5)] = T::from_f64(-ry);
        out[(base + 1, 5)] = T::from_f64(rx);
    }

    Ok(out)
}

/// One fine or intermediate level of a [`BlockSaAmgPreconditioner`] hierarchy.
#[derive(Clone, Debug)]
pub struct BlockSaAmgLevel<T: KernelReal> {
    /// Square [`BcsrMat`] operator `A_l` (`n_l × n_l`, block size `b_l × b_l`).
    pub matrix: BcsrMat<T, usize, usize>,
    /// Smoothed prolongation operator `P_l = (I - ω D⁻¹ A_l) P_0` (`n_l × n_{l+1}`, block size
    /// `b_l × b_{l+1}`).
    pub prolongator: BcsrMat<T, usize, usize>,
    /// Restriction operator `R_l = P_lᵀ` (`n_{l+1} × n_l`, block size `b_{l+1} × b_l`).
    pub restrictor: BcsrMat<T, usize, usize>,
    /// Positive reciprocal diagonal scaling (`1 / d_i`) used by the level smoother.
    pub smoother_inv_diag: Vec<T>,
    /// Estimated upper bound on `λ_max(D⁻¹ A_l)` for Chebyshev polynomial smoothing.
    pub lambda_max: f64,
}

/// Block Smoothed-Aggregation Algebraic Multigrid (`Block SA-AMG`) preconditioner for symmetric
/// positive definite scalar and multi-DOF vector PDE systems stored in [`BcsrMat`].
///
/// Supports `f32` and `f64`, near-nullspace QR block aggregation (e.g., 6 rigid-body modes for 3D
/// elasticity), smoothed prolongation `P = (I - ω D⁻¹ A) P_0`, parallel Galerkin `R A P`
/// coarsening, CPU-parallel symmetric Chebyshev and `ℓ₁`-Jacobi smoothers, V- and W-cycles, and
/// zero warm-loop heap allocations (`alloc_count == 0`).
#[derive(Clone, Debug)]
pub struct BlockSaAmgPreconditioner<T: KernelReal> {
    levels: Vec<BlockSaAmgLevel<T>>,
    coarse_matrix: BcsrMat<T, usize, usize>,
    coarse_inv_diag: Vec<T>,
    coarse_lambda_max: f64,
    coarse_chol: Option<Mat<f64>>,
    options: BlockSaAmgOptions,
}

impl<T: KernelReal> BlockSaAmgPreconditioner<T> {
    /// Build a [`BlockSaAmgPreconditioner`] directly from a square [`BcsrMat`] using default
    /// constant-per-component translational near-nullspace modes (`k_null = block_rows`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `options` fails validation or `fine` has
    /// non-square blocks, [`SolveError::NonSquare`] if `fine` is not square,
    /// [`SolveError::NonFinite`] if `fine` contains NaN or infinity, or propagates construction
    /// errors.
    pub fn build<P: SparseIndex, I: SparseIndex>(
        fine: &BcsrMat<T, P, I>,
        options: BlockSaAmgOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let bs = fine.block_rows();
        let n = fine.nrows();

        if bs == 0 || bs != fine.block_cols() {
            return Err(SolveError::InvalidOption {
                name: "block_dims",
                requirement: "square nonzero block dimensions (block_rows == block_cols >= 1)",
            });
        }

        let mut nullspace = Mat::<T>::try_zeros(n, bs)?;

        for i in 0..n {
            nullspace[(i, i % bs)] = T::ONE;
        }

        Self::build_with_near_nullspace(fine, nullspace.view(), options, exec)
    }

    /// Build a [`BlockSaAmgPreconditioner`] from a square [`BcsrMat`] and explicit near-nullspace
    /// matrix `near_nullspace` of shape `(fine.nrows(), k_null)` (e.g., from
    /// [`rigid_body_modes_3d`] for 3D linear elasticity).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::InvalidOption`] if `options`
    /// is invalid or `near_nullspace` has zero columns or `fine` has non-square blocks,
    /// [`SolveError::NonSquare`] if `fine` is not square, [`SolveError::DimensionMismatch`] if
    /// `near_nullspace.nrows() != fine.nrows()`, or [`SolveError::NonFinite`] if inputs contain
    /// non-finite values.
    pub fn build_with_near_nullspace<P: SparseIndex, I: SparseIndex>(
        fine: &BcsrMat<T, P, I>,
        near_nullspace: MatrixView<'_, T>,
        options: BlockSaAmgOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let n = fine.nrows();
        let bs = fine.block_rows();

        if n != fine.ncols() {
            return Err(SolveError::NonSquare);
        }

        if bs == 0 || bs != fine.block_cols() {
            return Err(SolveError::InvalidOption {
                name: "block_dims",
                requirement: "square nonzero block dimensions (block_rows == block_cols >= 1)",
            });
        }

        if !n.is_multiple_of(bs) {
            return Err(SolveError::InvalidOption {
                name: "nrows",
                requirement: "matrix dimension must be an exact multiple of block_size",
            });
        }

        if near_nullspace.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, near_nullspace.ncols()),
                actual: near_nullspace.shape(),
            });
        }

        if near_nullspace.ncols() == 0 {
            return Err(SolveError::InvalidOption {
                name: "near_nullspace",
                requirement: "at least one near-nullspace mode column",
            });
        }

        for &v in fine.values() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        for c in 0..near_nullspace.ncols() {
            for r in 0..n {
                if !near_nullspace[(r, c)].is_finite() {
                    return Err(SolveError::NonFinite);
                }
            }
        }

        let mut cur_a = bcsr_to_usize(fine)?;
        let mut cur_b = Mat::<T>::try_from_view(near_nullspace)?;
        let k_null = cur_b.ncols();
        let mut levels = Vec::new();

        while cur_a.nrows() > options.max_coarse_size && levels.len() < options.max_levels {
            exec.check_cancelled()?;

            let cur_n = cur_a.nrows();
            let cur_bs = cur_a.block_rows();
            let cur_nodes = cur_a.num_block_rows();

            let (diag_inv, l1_inv) = compute_bcsr_diagonals(&cur_a);
            let smoother_inv_diag = match options.smoother {
                BlockSaSmoother::Chebyshev { .. } => diag_inv.clone(),
                BlockSaSmoother::L1Jacobi { .. } => l1_inv,
            };

            let lambda_max = estimate_bcsr_spectral_radius(&cur_a, &diag_inv, exec)?;
            let smoother_lambda_max = match options.smoother {
                BlockSaSmoother::Chebyshev { .. } => lambda_max,
                BlockSaSmoother::L1Jacobi { .. } => 1.0,
            };

            let min_nodes_per_agg = k_null.div_ceil(cur_bs).max(1);
            let (agg_of, n_agg) = aggregate_bcsr_nodes(
                &cur_a,
                options.strength_threshold,
                min_nodes_per_agg,
                options.max_aggregate_size,
            );

            let next_n = n_agg.saturating_mul(k_null);

            if n_agg == 0 || next_n >= cur_n.saturating_sub(cur_n / 8) || n_agg >= cur_nodes {
                break;
            }

            let (p0, next_b) = build_tentative_prolongator(&cur_b, cur_bs, &agg_of, n_agg)?;

            let omega = if options.prolongator_damping_factor > 0.0 && lambda_max > 0.0 {
                T::from_f64(options.prolongator_damping_factor / lambda_max)
            } else {
                T::ZERO
            };

            let p = if omega == T::ZERO {
                p0
            } else {
                smooth_prolongator(
                    &cur_a,
                    &diag_inv,
                    &p0,
                    omega,
                    options.prolongator_drop_tol,
                    exec,
                )?
            };

            let r = transpose_bcsr(&p)?;
            let ap = bcsr_spgemm(&cur_a, &p, exec)?;
            let next_a = bcsr_spgemm(&r, &ap, exec)?;

            levels.push(BlockSaAmgLevel {
                matrix: cur_a,
                prolongator: p,
                restrictor: r,
                smoother_inv_diag,
                lambda_max: smoother_lambda_max,
            });

            cur_a = next_a;
            cur_b = next_b;
        }

        let (coarse_diag_inv, coarse_l1_inv) = compute_bcsr_diagonals(&cur_a);
        let coarse_inv_diag = match options.smoother {
            BlockSaSmoother::Chebyshev { .. } => coarse_diag_inv.clone(),
            BlockSaSmoother::L1Jacobi { .. } => coarse_l1_inv,
        };
        let coarse_lambda_max = match options.smoother {
            BlockSaSmoother::Chebyshev { .. } => {
                estimate_bcsr_spectral_radius(&cur_a, &coarse_diag_inv, exec)?
            }
            BlockSaSmoother::L1Jacobi { .. } => 1.0,
        };

        let coarse_chol = factor_coarse_bcsr_cholesky(&cur_a, options.coarse_direct_limit);

        Ok(Self {
            levels,
            coarse_matrix: cur_a,
            coarse_inv_diag,
            coarse_lambda_max,
            coarse_chol,
            options,
        })
    }

    /// Convenience constructor converting a square [`CompressedView`] into a [`BcsrMat`] with
    /// square block dimension `block_size` before building the hierarchy.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if conversion or [`Self::build_with_near_nullspace`] fails.
    pub fn build_from_compressed<I: SparseIndex>(
        fine: CompressedView<'_, T, I>,
        block_size: usize,
        near_nullspace: Option<MatrixView<'_, T>>,
        options: BlockSaAmgOptions,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        let bcsr = BcsrMat::<T, usize, usize>::from_compressed(fine, block_size, block_size)?;

        match near_nullspace {
            Some(ns) => Self::build_with_near_nullspace(&bcsr, ns, options, exec),
            None => Self::build(&bcsr, options, exec),
        }
    }

    /// Fine-level scalar operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.levels
            .first()
            .map_or(self.coarse_matrix.nrows(), |lvl| lvl.matrix.nrows())
    }

    /// Total number of hierarchy levels (including the coarsest level).
    #[inline]
    pub fn num_levels(&self) -> usize {
        self.levels.len() + 1
    }

    /// Read-only access to fine and intermediate levels (used by Metal/HIP GPU backends).
    #[inline]
    pub fn levels(&self) -> &[BlockSaAmgLevel<T>] {
        &self.levels
    }

    /// Coarsest-level [`BcsrMat`] operator.
    #[inline]
    pub fn coarse_matrix(&self) -> &BcsrMat<T, usize, usize> {
        &self.coarse_matrix
    }

    /// Whether the coarsest level was factored directly with `FP64` Cholesky.
    #[inline]
    pub fn has_direct_coarse_solver(&self) -> bool {
        self.coarse_chol.is_some()
    }

    /// Active configuration used to construct this hierarchy.
    #[inline]
    pub fn options(&self) -> BlockSaAmgOptions {
        self.options
    }

    /// Exact operator complexity `∑_l nnz(A_l) / nnz(A_0)`.
    pub fn operator_complexity(&self) -> f64 {
        let fine_nnz = self
            .levels
            .first()
            .map_or(self.coarse_matrix.stored_scalars(), |l| {
                l.matrix.stored_scalars()
            });

        if fine_nnz == 0 {
            return 1.0;
        }

        let total_nnz: usize = self
            .levels
            .iter()
            .map(|l| l.matrix.stored_scalars())
            .sum::<usize>()
            + self.coarse_matrix.stored_scalars();

        (total_nnz as f64) / (fine_nnz as f64)
    }

    /// Transient scratch required by [`Self::solve_from_level`] starting at `start_level`.
    pub fn cycle_scratch_req(&self, start_level: usize, exec: Executor<'_>) -> StackReq {
        if start_level >= self.num_levels() {
            return StackReq::EMPTY;
        }

        let nc = self.coarse_matrix.nrows();
        let v_c = StackReq::new_aligned::<T>(nc, LANE_ALIGN);
        let mut req = if self.coarse_chol.is_some() {
            StackReq::new_aligned::<f64>(nc, LANE_ALIGN)
                .and(potrf::solve_scratch_req::<f64>(nc, 1, exec))
        } else {
            v_c.and(v_c)
        };

        for (idx, level) in self.levels[start_level..].iter().enumerate().rev() {
            let lvl = start_level + idx;
            let n_fine = level.matrix.nrows();
            let n_coarse = level.prolongator.ncols();
            let vc = StackReq::new_aligned::<T>(n_coarse, LANE_ALIGN);
            let vf = StackReq::new_aligned::<T>(n_fine, LANE_ALIGN);
            let coarse_vecs = vc.and(vc);
            let smooth_work = vf.and(vf);
            let recurse_req =
                if self.options.cycle == BlockSaAmgCycle::WCycle && lvl + 1 < self.levels.len() {
                    vc.and(vc).and(req)
                } else {
                    req
                };
            req = coarse_vecs.and(smooth_work.or(recurse_req));
        }

        req
    }

    /// Solve from hierarchy level `start_level` (including the coarsest level) with zero heap
    /// allocations when fixed scratch is provided.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::Structure`] if
    /// `start_level >= self.num_levels()`, [`SolveError::DimensionMismatch`] if `rhs` or `x`
    /// length disagrees with the level dimension, or [`SolveError::InsufficientScratch`] if fixed
    /// scratch is too small.
    pub fn solve_from_level<'s>(
        &self,
        start_level: usize,
        rhs: &[T],
        x: &mut [T],
        ctx: impl Into<ExecContext<'s>>,
    ) -> Result<(), SolveError> {
        let mut ctx = ctx.into();
        ctx.exec.check_cancelled()?;

        if start_level >= self.num_levels() {
            return Err(StructureError::IndexOutOfBounds {
                index: start_level,
                bound: self.num_levels(),
            }
            .into());
        }

        let expected = self
            .levels
            .get(start_level)
            .map_or(self.coarse_matrix.nrows(), |lvl| lvl.matrix.nrows());

        if rhs.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (rhs.len(), 1),
            });
        }

        if x.len() != expected {
            return Err(SolveError::DimensionMismatch {
                expected: (expected, 1),
                actual: (x.len(), 1),
            });
        }

        let stack = ctx
            .scratch
            .try_as_stack(self.cycle_scratch_req(start_level, ctx.exec))?;

        self.cycle(start_level, rhs, x, ctx.exec, stack)
    }

    fn cycle(
        &self,
        lvl: usize,
        rhs: &[T],
        x: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let Some(level) = self.levels.get(lvl) else {
            return self.solve_coarse(rhs, x, exec, stack);
        };

        let n_fine = level.matrix.nrows();
        let n_coarse = level.prolongator.ncols();

        let (mut coarse_rhs, stack) =
            stack.make_aligned_with::<T>(n_coarse, LANE_ALIGN, |_| T::ZERO);
        let (mut coarse_x, stack) = stack.make_aligned_with::<T>(n_coarse, LANE_ALIGN, |_| T::ZERO);

        // Pre-smoothing starting from x = 0.
        x.fill(T::ZERO);
        {
            let (mut r_buf, sub_stack) =
                stack.make_aligned_with::<T>(n_fine, LANE_ALIGN, |_| T::ZERO);
            let (mut d_buf, _) = sub_stack.make_aligned_with::<T>(n_fine, LANE_ALIGN, |_| T::ZERO);

            smooth_level(
                &level.matrix,
                &level.smoother_inv_diag,
                level.lambda_max,
                self.options.smoother,
                rhs,
                x,
                true,
                &mut r_buf,
                &mut d_buf,
                exec,
            )?;

            // Compute residual r = rhs - A * x and restrict: coarse_rhs = R * r.
            r_buf.copy_from_slice(rhs);
            level.matrix.spmv_with_executor(
                ConjTrans::NoTrans,
                VectorView::from_slice(x),
                VectorViewMut::from_slice(&mut r_buf),
                Accum::Add,
                -T::ONE,
                exec,
            )?;

            level.restrictor.spmv_with_executor(
                ConjTrans::NoTrans,
                VectorView::from_slice(&r_buf),
                VectorViewMut::from_slice(&mut coarse_rhs),
                Accum::Replace,
                T::ONE,
                exec,
            )?;
        }

        // Recursive coarse-grid correction (V-cycle: 1 visit, W-cycle: 2 visits on interior levels).
        let visits = match self.options.cycle {
            BlockSaAmgCycle::VCycle => 1,
            BlockSaAmgCycle::WCycle => {
                if lvl + 1 < self.levels.len() {
                    2
                } else {
                    1
                }
            }
        };

        if visits == 1 {
            self.cycle(lvl + 1, &coarse_rhs, &mut coarse_x, exec, stack)?;
        } else {
            self.cycle(lvl + 1, &coarse_rhs, &mut coarse_x, exec, stack)?;

            // Second W-cycle visit on residual r_c = coarse_rhs - A_c * coarse_x.
            let next_a = &self.levels[lvl + 1].matrix;
            let (mut r_c, sub_stack) =
                stack.make_aligned_with::<T>(n_coarse, LANE_ALIGN, |i| coarse_rhs[i]);
            let (mut dx_c, sub_stack) =
                sub_stack.make_aligned_with::<T>(n_coarse, LANE_ALIGN, |_| T::ZERO);

            next_a.spmv_with_executor(
                ConjTrans::NoTrans,
                VectorView::from_slice(&coarse_x),
                VectorViewMut::from_slice(&mut r_c),
                Accum::Add,
                -T::ONE,
                exec,
            )?;

            self.cycle(lvl + 1, &r_c, &mut dx_c, exec, sub_stack)?;

            for (xc, &d) in coarse_x.iter_mut().zip(dx_c.iter()) {
                *xc += d;
            }
        }

        // Prolongate correction: x += P * coarse_x.
        level.prolongator.spmv_with_executor(
            ConjTrans::NoTrans,
            VectorView::from_slice(&coarse_x),
            VectorViewMut::from_slice(x),
            Accum::Add,
            T::ONE,
            exec,
        )?;

        // Post-smoothing starting from updated x.
        {
            let (mut r_buf, sub_stack) =
                stack.make_aligned_with::<T>(n_fine, LANE_ALIGN, |_| T::ZERO);
            let (mut d_buf, _) = sub_stack.make_aligned_with::<T>(n_fine, LANE_ALIGN, |_| T::ZERO);

            smooth_level(
                &level.matrix,
                &level.smoother_inv_diag,
                level.lambda_max,
                self.options.smoother,
                rhs,
                x,
                false,
                &mut r_buf,
                &mut d_buf,
                exec,
            )?;
        }

        Ok(())
    }

    fn solve_coarse(
        &self,
        rhs: &[T],
        x: &mut [T],
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let nc = self.coarse_matrix.nrows();

        if nc == 0 {
            return Ok(());
        }

        if let Some(ref chol) = self.coarse_chol {
            let (mut rhs64, stack) =
                stack.make_aligned_with::<f64>(nc, LANE_ALIGN, |i| rhs[i].to_f64());

            potrf::solve_with_cholesky_in_place(
                chol.view(),
                Side::Lower,
                VectorViewMut::from_slice(&mut rhs64).into_matrix(),
                exec,
                stack,
            )?;

            for (dst, &v) in x.iter_mut().zip(rhs64.iter()) {
                *dst = T::from_f64(v);
            }

            return Ok(());
        }

        x.fill(T::ZERO);
        let (mut r_buf, stack) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);
        let (mut d_buf, _) = stack.make_aligned_with::<T>(nc, LANE_ALIGN, |_| T::ZERO);

        let fallback_smoother = match self.options.smoother {
            BlockSaSmoother::Chebyshev { lower_ratio, .. } => BlockSaSmoother::Chebyshev {
                degree: self.options.coarse_fallback_sweeps,
                lower_ratio,
            },
            BlockSaSmoother::L1Jacobi { damping, .. } => BlockSaSmoother::L1Jacobi {
                sweeps: self.options.coarse_fallback_sweeps,
                damping,
            },
        };

        smooth_level(
            &self.coarse_matrix,
            &self.coarse_inv_diag,
            self.coarse_lambda_max,
            fallback_smoother,
            rhs,
            x,
            true,
            &mut r_buf,
            &mut d_buf,
            exec,
        )
    }
}

impl<T: KernelReal> Preconditioner<T> for BlockSaAmgPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        // In case r or z is non-contiguous, reserve contiguous staging vectors.
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let staging = v.and(v);

        staging.and(self.cycle_scratch_req(0, exec))
    }

    fn apply(
        &self,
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

        // For W-cycles, reserve extra scratch for the recursive second visit residual/correction.
        let mut scratch = Scratch::Fixed(stack);
        let stack = scratch.try_as_stack(self.apply_scratch_req(exec))?;

        match (r.as_slice(), z.as_mut_slice()) {
            (Some(rs), Some(zs)) => self.cycle(0, rs, zs, exec, stack),
            (Some(rs), None) => {
                let (mut z_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
                self.cycle(0, rs, &mut z_buf, exec, stack)?;

                for i in 0..n {
                    z[i] = z_buf[i];
                }

                Ok(())
            }
            (None, Some(zs)) => {
                let (r_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r[i]);
                self.cycle(0, &r_buf, zs, exec, stack)
            }
            (None, None) => {
                let (r_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| r[i]);
                let (mut z_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
                self.cycle(0, &r_buf, &mut z_buf, exec, stack)?;

                for i in 0..n {
                    z[i] = z_buf[i];
                }

                Ok(())
            }
        }
    }

    fn apply_trans(
        &self,
        _trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        // Hierarchy is symmetric (R = Pᵀ and Chebyshev / ℓ₁-Jacobi smoothers are symmetric).
        self.apply(r, z, exec, stack)
    }
}

/// Apply either symmetric 3-term Chebyshev polynomial smoothing or `ℓ₁`-Jacobi smoothing on a
/// single [`BcsrMat`] level with zero heap allocations.
#[allow(clippy::too_many_arguments)]
fn smooth_level<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    inv_diag: &[T],
    lambda_max: f64,
    smoother: BlockSaSmoother,
    rhs: &[T],
    x: &mut [T],
    zero_initial: bool,
    r_buf: &mut [T],
    d_buf: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a.nrows();

    if n == 0 {
        return Ok(());
    }

    match smoother {
        BlockSaSmoother::Chebyshev {
            degree,
            lower_ratio,
        } => {
            let hi = (if lambda_max.is_finite() && lambda_max > 1e-12 {
                lambda_max
            } else {
                2.0
            }) * 1.05;
            let lo = (hi * lower_ratio).min(hi * 0.99);
            let center = 0.5 * (hi + lo);
            let half = 0.5 * (hi - lo);

            // Step 0: delta_0 = (1 / center) * D^{-1} * r_0
            if zero_initial {
                r_buf.copy_from_slice(rhs);
            } else {
                r_buf.copy_from_slice(rhs);
                a.spmv_with_executor(
                    ConjTrans::NoTrans,
                    VectorView::from_slice(x),
                    VectorViewMut::from_slice(r_buf),
                    Accum::Add,
                    -T::ONE,
                    exec,
                )?;
            }

            let inv_center = T::from_f64(1.0 / center);
            par_cheb_step0(inv_diag, r_buf, d_buf, x, inv_center, exec);

            if degree <= 1 {
                return Ok(());
            }

            let z = center / half;
            let mut rho_prev = half / center;

            for _k in 1..degree {
                exec.check_cancelled()?;

                r_buf.copy_from_slice(rhs);
                a.spmv_with_executor(
                    ConjTrans::NoTrans,
                    VectorView::from_slice(x),
                    VectorViewMut::from_slice(r_buf),
                    Accum::Add,
                    -T::ONE,
                    exec,
                )?;

                let rho = 1.0 / (2.0 * z - rho_prev);
                let beta = T::from_f64(rho * rho_prev);
                let alpha = T::from_f64(2.0 * rho / half);

                par_cheb_stepk(inv_diag, r_buf, d_buf, x, beta, alpha, exec);
                rho_prev = rho;
            }

            Ok(())
        }
        BlockSaSmoother::L1Jacobi { sweeps, damping } => {
            let omega = T::from_f64(damping);

            for sweep in 0..sweeps {
                exec.check_cancelled()?;

                if sweep == 0 && zero_initial {
                    par_jacobi_zero_init(inv_diag, rhs, x, omega, exec);
                } else {
                    r_buf.copy_from_slice(rhs);
                    a.spmv_with_executor(
                        ConjTrans::NoTrans,
                        VectorView::from_slice(x),
                        VectorViewMut::from_slice(r_buf),
                        Accum::Add,
                        -T::ONE,
                        exec,
                    )?;
                    par_jacobi_update(inv_diag, r_buf, x, omega, exec);
                }
            }

            Ok(())
        }
    }
}

fn par_cheb_step0<T: KernelReal>(
    inv_diag: &[T],
    r: &[T],
    d: &mut [T],
    x: &mut [T],
    inv_center: T,
    exec: Executor<'_>,
) {
    let n = x.len();

    if exec.lanes() <= 1 || n < PAR_ROW_MIN_LEN {
        for i in 0..n {
            let di = inv_center * inv_diag[i] * r[i];
            d[i] = di;
            x[i] += di;
        }

        return;
    }

    let mid = n / 2;
    let (id_l, id_r) = inv_diag.split_at(mid);
    let (r_l, r_r) = r.split_at(mid);
    let (d_l, d_r) = d.split_at_mut(mid);
    let (x_l, x_r) = x.split_at_mut(mid);

    exec.join(
        MemStack::new(&mut []),
        |le, _| par_cheb_step0(id_l, r_l, d_l, x_l, inv_center, le),
        |re, _| par_cheb_step0(id_r, r_r, d_r, x_r, inv_center, re),
    );
}

fn par_cheb_stepk<T: KernelReal>(
    inv_diag: &[T],
    r: &[T],
    d: &mut [T],
    x: &mut [T],
    beta: T,
    alpha: T,
    exec: Executor<'_>,
) {
    let n = x.len();

    if exec.lanes() <= 1 || n < PAR_ROW_MIN_LEN {
        for i in 0..n {
            let di = Arithmetic::mul_add(alpha, inv_diag[i] * r[i], beta * d[i]);
            d[i] = di;
            x[i] += di;
        }

        return;
    }

    let mid = n / 2;
    let (id_l, id_r) = inv_diag.split_at(mid);
    let (r_l, r_r) = r.split_at(mid);
    let (d_l, d_r) = d.split_at_mut(mid);
    let (x_l, x_r) = x.split_at_mut(mid);

    exec.join(
        MemStack::new(&mut []),
        |le, _| par_cheb_stepk(id_l, r_l, d_l, x_l, beta, alpha, le),
        |re, _| par_cheb_stepk(id_r, r_r, d_r, x_r, beta, alpha, re),
    );
}

fn par_jacobi_zero_init<T: KernelReal>(
    inv_diag: &[T],
    rhs: &[T],
    x: &mut [T],
    omega: T,
    exec: Executor<'_>,
) {
    let n = x.len();

    if exec.lanes() <= 1 || n < PAR_ROW_MIN_LEN {
        for i in 0..n {
            x[i] = omega * inv_diag[i] * rhs[i];
        }

        return;
    }

    let mid = n / 2;
    let (id_l, id_r) = inv_diag.split_at(mid);
    let (b_l, b_r) = rhs.split_at(mid);
    let (x_l, x_r) = x.split_at_mut(mid);

    exec.join(
        MemStack::new(&mut []),
        |le, _| par_jacobi_zero_init(id_l, b_l, x_l, omega, le),
        |re, _| par_jacobi_zero_init(id_r, b_r, x_r, omega, re),
    );
}

fn par_jacobi_update<T: KernelReal>(
    inv_diag: &[T],
    r: &[T],
    x: &mut [T],
    omega: T,
    exec: Executor<'_>,
) {
    let n = x.len();

    if exec.lanes() <= 1 || n < PAR_ROW_MIN_LEN {
        for i in 0..n {
            x[i] = Arithmetic::mul_add(omega * inv_diag[i], r[i], x[i]);
        }

        return;
    }

    let mid = n / 2;
    let (id_l, id_r) = inv_diag.split_at(mid);
    let (r_l, r_r) = r.split_at(mid);
    let (x_l, x_r) = x.split_at_mut(mid);

    exec.join(
        MemStack::new(&mut []),
        |le, _| par_jacobi_update(id_l, r_l, x_l, omega, le),
        |re, _| par_jacobi_update(id_r, r_r, x_r, omega, re),
    );
}

/// Convert any [`BcsrMat<T, P, I>`] into canonical `usize`-indexed [`BcsrMat<T, usize, usize>`].
fn bcsr_to_usize<T: KernelReal, P: SparseIndex, I: SparseIndex>(
    mat: &BcsrMat<T, P, I>,
) -> Result<BcsrMat<T, usize, usize>, SolveError> {
    let block_ptrs: Vec<usize> = mat.block_ptrs().iter().map(|p| p.to_usize()).collect();
    let block_col_idx: Vec<usize> = mat.block_col_idx().iter().map(|c| c.to_usize()).collect();

    BcsrMat::from_parts(
        mat.nrows(),
        mat.ncols(),
        mat.block_rows(),
        mat.block_cols(),
        block_ptrs,
        block_col_idx,
        mat.values().to_vec(),
    )
}

/// Compute scalar reciprocal diagonal `1 / |a_ii|` and `ℓ₁`-Jacobi reciprocal diagonal
/// `1 / (|a_ii| + ∑_{j≠i} |a_ij|)` for a square [`BcsrMat`].
fn compute_bcsr_diagonals<T: KernelReal>(a: &BcsrMat<T, usize, usize>) -> (Vec<T>, Vec<T>) {
    let n = a.nrows();
    let bs = a.block_rows();
    let block_elems = bs * bs;
    let ptrs = a.block_ptrs();
    let cols = a.block_col_idx();
    let vals = a.values();

    let mut diag_abs = vec![T::ZERO; n];
    let mut row_l1 = vec![T::ZERO; n];

    for br in 0..a.num_block_rows() {
        let r_base = br * bs;

        for (b, &bc) in cols.iter().enumerate().take(ptrs[br + 1]).skip(ptrs[br]) {
            let base = b * block_elems;

            for lr in 0..bs {
                let row = r_base + lr;
                let mut sum = T::ZERO;

                for lc in 0..bs {
                    let v = vals[base + lr * bs + lc].abs();
                    sum += v;

                    if br == bc && lr == lc {
                        diag_abs[row] = v;
                    }
                }

                row_l1[row] += sum;
            }
        }
    }

    let floor = T::EPSILON * T::from_f64(64.0);
    let mut inv_diag = Vec::with_capacity(n);
    let mut inv_l1 = Vec::with_capacity(n);

    for i in 0..n {
        let d = diag_abs[i];
        let id = if d > floor && d.is_finite() {
            let inv = KernelScalar::div_fast(T::ONE, d);
            if inv.is_finite() { inv } else { T::ONE }
        } else {
            T::ONE
        };

        let l1 = row_l1[i];
        let il1 = if l1 > floor && l1.is_finite() {
            let inv = KernelScalar::div_fast(T::ONE, l1);
            if inv.is_finite() { inv } else { id }
        } else {
            id
        };

        inv_diag.push(id);
        inv_l1.push(il1);
    }

    (inv_diag, inv_l1)
}

/// Estimate `λ_max(D⁻¹ A)` via 16-step symmetric power iteration on `D^{-1/2} A D^{-1/2}`,
/// capped by the exact Gershgorin bound.
fn estimate_bcsr_spectral_radius<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    inv_diag: &[T],
    exec: Executor<'_>,
) -> Result<f64, SolveError> {
    let n = a.nrows();

    if n == 0 {
        return Ok(2.0);
    }

    let bs = a.block_rows();
    let block_elems = bs * bs;
    let ptrs = a.block_ptrs();
    let vals = a.values();

    let mut gershgorin_max = 0.0_f64;
    let mut row_bounds = vec![0.0_f64; n];
    let mut sqrt_inv = vec![T::ZERO; n];

    for br in 0..a.num_block_rows() {
        let r_base = br * bs;

        for lr in 0..bs {
            let row = r_base + lr;
            let id = inv_diag[row].to_f64();

            if id > 0.0 && id.is_finite() {
                sqrt_inv[row] = T::from_f64(id.sqrt());
            }

            let mut row_sum = 0.0_f64;

            for b in ptrs[br]..ptrs[br + 1] {
                let off = b * block_elems + lr * bs;

                for lc in 0..bs {
                    row_sum += vals[off + lc].to_f64().abs();
                }
            }

            let bound = id * row_sum;

            if bound.is_finite() {
                row_bounds[row] = bound;

                if bound > gershgorin_max {
                    gershgorin_max = bound;
                }
            }
        }
    }

    if !gershgorin_max.is_finite() || gershgorin_max <= 0.0 {
        return Ok(2.0);
    }

    let mut v = vec![T::ZERO; n];
    let mut v_sq = 0.0_f64;

    for i in 0..n {
        let mut h = (i as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let u = ((h >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        let w = 0.25 + 0.75 * (row_bounds[i] / gershgorin_max);
        let val = u * w;
        v[i] = T::from_f64(val);
        v_sq += val * val;
    }

    if v_sq <= 0.0 || !v_sq.is_finite() {
        return Ok(gershgorin_max);
    }

    let inv_v = T::from_f64(v_sq.sqrt().recip());

    for vi in &mut v {
        *vi *= inv_v;
    }

    let mut u_buf = vec![T::ZERO; n];
    let mut w_buf = vec![T::ZERO; n];
    let mut est = 0.0_f64;

    for _ in 0..16 {
        exec.check_cancelled()?;

        for i in 0..n {
            u_buf[i] = sqrt_inv[i] * v[i];
        }

        a.spmv_with_executor(
            ConjTrans::NoTrans,
            VectorView::from_slice(&u_buf),
            VectorViewMut::from_slice(&mut w_buf),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        let mut w_sq = 0.0_f64;

        for i in 0..n {
            let wi = sqrt_inv[i] * w_buf[i];
            w_buf[i] = wi;
            let wf = wi.to_f64();
            w_sq += wf * wf;
        }

        if w_sq <= 0.0 || !w_sq.is_finite() {
            break;
        }

        let norm_w = w_sq.sqrt();
        est = norm_w;
        let inv_w = T::from_f64(norm_w.recip());

        for i in 0..n {
            v[i] = w_buf[i] * inv_w;
        }
    }

    if est <= 0.0 || !est.is_finite() {
        return Ok(gershgorin_max);
    }

    Ok((est * 1.10).min(gershgorin_max))
}

/// Vaněk–Mandel–Brezina 3-pass nodal block aggregation using symmetric Frobenius block strength
/// `‖A_ij‖_F >= θ * sqrt(‖A_ii‖_F * ‖A_jj‖_F)` with minimum aggregate size enforcement so every
/// aggregate supports full near-nullspace QR rank.
fn aggregate_bcsr_nodes<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    theta: f64,
    min_agg_nodes: usize,
    max_agg_nodes: usize,
) -> (Vec<usize>, usize) {
    let n_nodes = a.num_block_rows();

    if n_nodes == 0 {
        return (Vec::new(), 0);
    }

    let bs = a.block_rows();
    let block_elems = bs * bs;
    let ptrs = a.block_ptrs();
    let cols = a.block_col_idx();
    let vals = a.values();

    // Compute Frobenius norm of each diagonal block.
    let mut diag_norm = vec![0.0_f64; n_nodes];

    for br in 0..n_nodes {
        for b in ptrs[br]..ptrs[br + 1] {
            if cols[b] == br {
                let slice = &vals[b * block_elems..(b + 1) * block_elems];
                let sq: f64 = slice.iter().map(|&v| v.to_f64() * v.to_f64()).sum();
                diag_norm[br] = sq.sqrt();
                break;
            }
        }
    }

    // Build symmetric strong-connection adjacency lists.
    let mut strong: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_nodes];

    for br in 0..n_nodes {
        let di = diag_norm[br];

        for b in ptrs[br]..ptrs[br + 1] {
            let bc = cols[b];

            if bc == br {
                continue;
            }

            let slice = &vals[b * block_elems..(b + 1) * block_elems];
            let sq: f64 = slice.iter().map(|&v| v.to_f64() * v.to_f64()).sum();
            let norm_ij = sq.sqrt();
            let dj = diag_norm[bc];
            let thresh = theta * (di * dj).sqrt();

            if norm_ij > 0.0 && norm_ij >= thresh {
                strong[br].push((bc, norm_ij));
            }
        }

        strong[br].sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    }

    let max_cap = max_agg_nodes.max(min_agg_nodes);
    let mut agg_of = vec![UNASSIGNED; n_nodes];
    let mut agg_sizes: Vec<usize> = Vec::new();

    // Pass 1: startup root aggregates from nodes whose strong neighborhood is entirely free.
    for i in 0..n_nodes {
        if agg_of[i] != UNASSIGNED || strong[i].is_empty() {
            continue;
        }

        let all_free = strong[i].iter().all(|&(j, _)| agg_of[j] == UNASSIGNED);

        if all_free {
            let agg_id = agg_sizes.len();
            agg_of[i] = agg_id;
            let mut sz = 1usize;

            for &(j, _) in &strong[i] {
                if sz >= max_cap {
                    break;
                }

                if agg_of[j] == UNASSIGNED {
                    agg_of[j] = agg_id;
                    sz += 1;
                }
            }

            agg_sizes.push(sz);
        }
    }

    // Pass 2: assign remaining nodes to the strongest neighboring aggregate with available room.
    for i in 0..n_nodes {
        if agg_of[i] != UNASSIGNED {
            continue;
        }

        let mut best_agg = UNASSIGNED;
        let mut best_score = -1.0_f64;

        for &(j, w) in &strong[i] {
            let aj = agg_of[j];

            if aj != UNASSIGNED && agg_sizes[aj] < max_cap {
                let score = w / (agg_sizes[aj] as f64);

                if score > best_score {
                    best_score = score;
                    best_agg = aj;
                }
            }
        }

        if best_agg != UNASSIGNED {
            agg_of[i] = best_agg;
            agg_sizes[best_agg] += 1;
        }
    }

    // Pass 3: form new aggregates from leftover unassigned nodes and their free strong neighbors.
    for i in 0..n_nodes {
        if agg_of[i] != UNASSIGNED {
            continue;
        }

        let agg_id = agg_sizes.len();
        agg_of[i] = agg_id;
        let mut sz = 1usize;

        for &(j, _) in &strong[i] {
            if sz >= max_cap {
                break;
            }

            if agg_of[j] == UNASSIGNED {
                agg_of[j] = agg_id;
                sz += 1;
            }
        }

        agg_sizes.push(sz);
    }

    // Merge undersized aggregates (< min_agg_nodes) into a neighboring aggregate when possible so
    // block QR over each aggregate has full column rank `k_null`.
    if min_agg_nodes > 1 && agg_sizes.len() > 1 {
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); agg_sizes.len()];

        for (node, &a_id) in agg_of.iter().enumerate() {
            members[a_id].push(node);
        }

        for a_id in 0..agg_sizes.len() {
            if agg_sizes[a_id] == 0 || agg_sizes[a_id] >= min_agg_nodes {
                continue;
            }

            let mut target = UNASSIGNED;
            let mut target_sz = usize::MAX;

            for &u in &members[a_id] {
                for &v in cols.iter().take(ptrs[u + 1]).skip(ptrs[u]) {
                    let av = agg_of[v];

                    if av != a_id
                        && av != UNASSIGNED
                        && agg_sizes[av] > 0
                        && agg_sizes[av] < target_sz
                    {
                        target_sz = agg_sizes[av];
                        target = av;
                    }
                }
            }

            if target != UNASSIGNED {
                let moved = std::mem::take(&mut members[a_id]);
                agg_sizes[a_id] = 0;

                for u in moved {
                    agg_of[u] = target;
                    agg_sizes[target] += 1;
                    members[target].push(u);
                }
            }
        }

        // Compact non-empty aggregate IDs to 0..n_agg.
        let mut remap = vec![UNASSIGNED; agg_sizes.len()];
        let mut next_id = 0usize;

        for (old_id, &sz) in agg_sizes.iter().enumerate() {
            if sz > 0 {
                remap[old_id] = next_id;
                next_id += 1;
            }
        }

        for slot in &mut agg_of {
            *slot = remap[*slot];
        }

        return (agg_of, next_id);
    }

    (agg_of, agg_sizes.len())
}

type TentativeProlongator<T> = (BcsrMat<T, usize, usize>, Mat<T>);
type BcsrRowChunk<T> = (Vec<usize>, Vec<usize>, Vec<T>);

/// Build the orthonormal tentative prolongator `P_0` (`n × (n_agg * k_null)`, `BcsrMat` with block
/// shape `bs × k_null`) and coarse near-nullspace `B_c` (`(n_agg * k_null) × k_null`) via
/// per-aggregate thin Householder QR (`B_{I_J} = Q_J R_J`).
fn build_tentative_prolongator<T: KernelReal>(
    near_nullspace: &Mat<T>,
    bs: usize,
    agg_of: &[usize],
    n_agg: usize,
) -> Result<TentativeProlongator<T>, SolveError> {
    let n_nodes = agg_of.len();
    let n_fine = n_nodes * bs;
    let k_null = near_nullspace.ncols();
    let n_coarse = n_agg.checked_mul(k_null).ok_or(SolveError::OutOfRange)?;

    let mut agg_members: Vec<Vec<usize>> = vec![Vec::new(); n_agg];

    for (node, &agg) in agg_of.iter().enumerate() {
        agg_members[agg].push(node);
    }

    // P_0 has exactly 1 block per fine block-row (at block-column `agg_of[node]`).
    let block_elems = bs * k_null;
    let block_ptrs: Vec<usize> = (0..=n_nodes).collect();
    let block_col_idx: Vec<usize> = agg_of.to_vec();
    let mut p0_values = vec![T::ZERO; n_nodes * block_elems];
    let mut coarse_b = Mat::<T>::try_zeros(n_coarse, k_null)?;

    let mut q_work: Vec<f64> = Vec::new();
    let mut r_work = vec![0.0_f64; k_null * k_null];

    for (agg_id, members) in agg_members.iter().enumerate() {
        let m = members.len() * bs;
        q_work.clear();
        q_work.resize(m * k_null, 0.0);

        for c in 0..k_null {
            let col_off = c * m;

            for (pos, &node) in members.iter().enumerate() {
                for lr in 0..bs {
                    q_work[col_off + pos * bs + lr] = near_nullspace[(node * bs + lr, c)].to_f64();
                }
            }
        }

        // Two-pass Modified Gram-Schmidt with rank guard in FP64 (produces orthonormal Q and upper R).
        r_work.fill(0.0);
        let mut active_cols = Vec::with_capacity(k_null);

        for j in 0..k_null {
            let col_j = j * m;
            let mut init_sq = 0.0_f64;

            for i in 0..m {
                init_sq += q_work[col_j + i] * q_work[col_j + i];
            }

            let init_norm = init_sq.sqrt();

            if init_norm <= 1e-14 {
                for i in 0..m {
                    q_work[col_j + i] = 0.0;
                }
                continue;
            }

            for _pass in 0..2 {
                for &prev in &active_cols {
                    let col_p = prev * m;
                    let mut dot = 0.0_f64;

                    for i in 0..m {
                        dot += q_work[col_p + i] * q_work[col_j + i];
                    }

                    r_work[j * k_null + prev] += dot;

                    for i in 0..m {
                        q_work[col_j + i] -= dot * q_work[col_p + i];
                    }
                }
            }

            let mut rem_sq = 0.0_f64;

            for i in 0..m {
                rem_sq += q_work[col_j + i] * q_work[col_j + i];
            }

            let rem_norm = rem_sq.sqrt();

            if rem_norm <= 1e-12 * init_norm {
                for i in 0..m {
                    q_work[col_j + i] = 0.0;
                }
                continue;
            }

            r_work[j * k_null + j] = rem_norm;
            let inv = 1.0 / rem_norm;

            for i in 0..m {
                q_work[col_j + i] *= inv;
            }

            active_cols.push(j);
        }

        // Write orthonormal block rows of Q_J into P_0 (row-major per bs × k_null block).
        for (pos, &node) in members.iter().enumerate() {
            let blk_off = node * block_elems;

            for lr in 0..bs {
                for c in 0..k_null {
                    p0_values[blk_off + lr * k_null + c] =
                        T::from_f64(q_work[c * m + pos * bs + lr]);
                }
            }
        }

        // Write R_J into coarse_b[agg_id * k_null .. (agg_id + 1) * k_null, 0..k_null].
        let cb_base = agg_id * k_null;

        for c in 0..k_null {
            for r in 0..=c {
                coarse_b[(cb_base + r, c)] = T::from_f64(r_work[c * k_null + r]);
            }
        }
    }

    let p0 = BcsrMat::from_parts(
        n_fine,
        n_coarse,
        bs,
        k_null,
        block_ptrs,
        block_col_idx,
        p0_values,
    )?;

    Ok((p0, coarse_b))
}

/// Compute smoothed prolongator `P = (I - ω D⁻¹ A) P_0` in parallel over block rows.
fn smooth_prolongator<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    inv_diag: &[T],
    p0: &BcsrMat<T, usize, usize>,
    omega: T,
    drop_tol: f64,
    exec: Executor<'_>,
) -> Result<BcsrMat<T, usize, usize>, SolveError> {
    let n_br = a.num_block_rows();
    let n_bc = p0.num_block_cols();
    let bs = a.block_rows();
    let k_null = p0.block_cols();

    let (block_ptrs, block_col_idx, values) =
        smooth_prolongator_range(a, inv_diag, p0, omega, drop_tol, 0..n_br, exec)?;

    let _ = n_bc;

    BcsrMat::from_parts(
        a.nrows(),
        p0.ncols(),
        bs,
        k_null,
        block_ptrs,
        block_col_idx,
        values,
    )
}

fn smooth_prolongator_range<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    inv_diag: &[T],
    p0: &BcsrMat<T, usize, usize>,
    omega: T,
    drop_tol: f64,
    row_range: core::ops::Range<usize>,
    exec: Executor<'_>,
) -> Result<BcsrRowChunk<T>, SolveError> {
    let count = row_range.len();

    if exec.lanes() > 1 && count >= 64 {
        let mid = row_range.start + count / 2;
        let (left, right) = exec.join(
            MemStack::new(&mut []),
            |le, _| {
                smooth_prolongator_range(a, inv_diag, p0, omega, drop_tol, row_range.start..mid, le)
            },
            |re, _| {
                smooth_prolongator_range(a, inv_diag, p0, omega, drop_tol, mid..row_range.end, re)
            },
        );

        return Ok(merge_bcsr_row_chunks(left?, right?));
    }

    let bs = a.block_rows();
    let k_null = p0.block_cols();
    let a_elems = bs * bs;
    let p_elems = bs * k_null;
    let n_bc = p0.num_block_cols();

    let a_ptrs = a.block_ptrs();
    let a_cols = a.block_col_idx();
    let a_vals = a.values();

    let p0_ptrs = p0.block_ptrs();
    let p0_cols = p0.block_col_idx();
    let p0_vals = p0.values();

    let mut out_ptrs = Vec::with_capacity(count + 1);
    let mut out_cols = Vec::with_capacity(count.saturating_mul(4));
    let mut out_vals = Vec::with_capacity(count.saturating_mul(4 * p_elems));
    out_ptrs.push(0usize);

    let mut marker = vec![UNASSIGNED; n_bc];
    let mut touched: Vec<usize> = Vec::new();
    let mut acc_blocks: Vec<T> = Vec::new();

    for br in row_range {
        exec.check_cancelled()?;

        touched.clear();
        acc_blocks.clear();

        // Add identity term: +P_0[br, *]
        for pb in p0_ptrs[br]..p0_ptrs[br + 1] {
            let bc = p0_cols[pb];
            let slot = touched.len();
            marker[bc] = slot;
            touched.push(bc);
            acc_blocks.extend_from_slice(&p0_vals[pb * p_elems..(pb + 1) * p_elems]);
        }

        // Subtract damped term: -ω D_br^{-1} ∑_j A[br, j] * P_0[j, *]
        let r_base = br * bs;

        for ab in a_ptrs[br]..a_ptrs[br + 1] {
            let j = a_cols[ab];
            let a_blk = &a_vals[ab * a_elems..(ab + 1) * a_elems];

            for pb in p0_ptrs[j]..p0_ptrs[j + 1] {
                let bc = p0_cols[pb];
                let p_blk = &p0_vals[pb * p_elems..(pb + 1) * p_elems];

                let slot = if marker[bc] == UNASSIGNED {
                    let s = touched.len();
                    marker[bc] = s;
                    touched.push(bc);
                    acc_blocks.resize(acc_blocks.len() + p_elems, T::ZERO);
                    s
                } else {
                    marker[bc]
                };

                let dst = &mut acc_blocks[slot * p_elems..(slot + 1) * p_elems];

                for lr in 0..bs {
                    let scale = -omega * inv_diag[r_base + lr];

                    for mid_k in 0..bs {
                        let a_val = scale * a_blk[lr * bs + mid_k];

                        if a_val == T::ZERO {
                            continue;
                        }

                        for lc in 0..k_null {
                            dst[lr * k_null + lc] = Arithmetic::mul_add(
                                a_val,
                                p_blk[mid_k * k_null + lc],
                                dst[lr * k_null + lc],
                            );
                        }
                    }
                }
            }
        }

        let mut order: Vec<(usize, usize)> = touched
            .iter()
            .enumerate()
            .map(|(slot, &bc)| (bc, slot))
            .collect();
        order.sort_unstable_by_key(|&(bc, _)| bc);

        let mut max_row_norm = 0.0_f64;

        if drop_tol > 0.0 {
            for &(_, slot) in &order {
                let blk = &acc_blocks[slot * p_elems..(slot + 1) * p_elems];
                let sq: f64 = blk.iter().map(|&v| v.to_f64() * v.to_f64()).sum();
                let nrm = sq.sqrt();

                if nrm > max_row_norm {
                    max_row_norm = nrm;
                }
            }
        }

        for &(bc, slot) in &order {
            let blk = &acc_blocks[slot * p_elems..(slot + 1) * p_elems];

            if drop_tol > 0.0 && max_row_norm > 0.0 {
                let sq: f64 = blk.iter().map(|&v| v.to_f64() * v.to_f64()).sum();

                if sq.sqrt() < drop_tol * max_row_norm {
                    continue;
                }
            }

            out_cols.push(bc);
            out_vals.extend_from_slice(blk);
        }

        for &bc in &touched {
            marker[bc] = UNASSIGNED;
        }

        out_ptrs.push(out_cols.len());
    }

    Ok((out_ptrs, out_cols, out_vals))
}

/// Exact block transpose `R = Pᵀ` mapping a `(br × bc)` [`BcsrMat`] to a `(bc × br)` [`BcsrMat`].
fn transpose_bcsr<T: KernelReal>(
    p: &BcsrMat<T, usize, usize>,
) -> Result<BcsrMat<T, usize, usize>, SolveError> {
    let n_br = p.num_block_rows();
    let n_bc = p.num_block_cols();
    let br_dim = p.block_rows();
    let bc_dim = p.block_cols();
    let blk_elems = br_dim * bc_dim;

    let ptrs = p.block_ptrs();
    let cols = p.block_col_idx();
    let vals = p.values();

    let mut counts = vec![0usize; n_bc];

    for &c in cols {
        counts[c] += 1;
    }

    let mut out_ptrs = vec![0usize; n_bc + 1];

    for c in 0..n_bc {
        out_ptrs[c + 1] = out_ptrs[c] + counts[c];
    }

    let total_blocks = out_ptrs[n_bc];
    let mut out_cols = vec![0usize; total_blocks];
    let mut out_vals = vec![T::ZERO; total_blocks * blk_elems];
    let mut cursor = out_ptrs[..n_bc].to_vec();

    for br in 0..n_br {
        for (b, &bc) in cols.iter().enumerate().take(ptrs[br + 1]).skip(ptrs[br]) {
            let dst_b = cursor[bc];
            cursor[bc] += 1;
            out_cols[dst_b] = br;

            let src_off = b * blk_elems;
            let dst_off = dst_b * blk_elems;

            for r in 0..br_dim {
                for c in 0..bc_dim {
                    out_vals[dst_off + c * br_dim + r] = vals[src_off + r * bc_dim + c];
                }
            }
        }
    }

    BcsrMat::from_parts(
        p.ncols(),
        p.nrows(),
        bc_dim,
        br_dim,
        out_ptrs,
        out_cols,
        out_vals,
    )
}

/// Parallel block-SpGEMM `C = A * B` for compatible [`BcsrMat`] operands using [`Executor`]
/// binary fission across block rows.
fn bcsr_spgemm<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    b: &BcsrMat<T, usize, usize>,
    exec: Executor<'_>,
) -> Result<BcsrMat<T, usize, usize>, SolveError> {
    if a.ncols() != b.nrows() || a.block_cols() != b.block_rows() {
        return Err(SolveError::DimensionMismatch {
            expected: (a.ncols(), b.ncols()),
            actual: (b.nrows(), b.ncols()),
        });
    }

    let n_br = a.num_block_rows();
    let (ptrs, cols, vals) = bcsr_spgemm_range(a, b, 0..n_br, exec)?;

    BcsrMat::from_parts(
        a.nrows(),
        b.ncols(),
        a.block_rows(),
        b.block_cols(),
        ptrs,
        cols,
        vals,
    )
}

fn bcsr_spgemm_range<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    b: &BcsrMat<T, usize, usize>,
    row_range: core::ops::Range<usize>,
    exec: Executor<'_>,
) -> Result<BcsrRowChunk<T>, SolveError> {
    let count = row_range.len();

    if exec.lanes() > 1 && count >= 32 {
        let mid = row_range.start + count / 2;
        let (left, right) = exec.join(
            MemStack::new(&mut []),
            |le, _| bcsr_spgemm_range(a, b, row_range.start..mid, le),
            |re, _| bcsr_spgemm_range(a, b, mid..row_range.end, re),
        );

        return Ok(merge_bcsr_row_chunks(left?, right?));
    }

    let m_blk = a.block_rows();
    let k_blk = a.block_cols();
    let n_blk = b.block_cols();
    let a_elems = m_blk * k_blk;
    let b_elems = k_blk * n_blk;
    let c_elems = m_blk * n_blk;
    let n_bc = b.num_block_cols();

    let a_ptrs = a.block_ptrs();
    let a_cols = a.block_col_idx();
    let a_vals = a.values();

    let b_ptrs = b.block_ptrs();
    let b_cols = b.block_col_idx();
    let b_vals = b.values();

    let mut out_ptrs = Vec::with_capacity(count + 1);
    let mut out_cols = Vec::with_capacity(count.saturating_mul(8));
    let mut out_vals = Vec::with_capacity(count.saturating_mul(8 * c_elems));
    out_ptrs.push(0usize);

    let mut marker = vec![UNASSIGNED; n_bc];
    let mut touched: Vec<usize> = Vec::new();
    let mut acc_blocks: Vec<f64> = Vec::new();

    for br in row_range {
        exec.check_cancelled()?;

        touched.clear();
        acc_blocks.clear();

        for ab in a_ptrs[br]..a_ptrs[br + 1] {
            let j = a_cols[ab];
            let a_blk = &a_vals[ab * a_elems..(ab + 1) * a_elems];

            for bb in b_ptrs[j]..b_ptrs[j + 1] {
                let bc = b_cols[bb];
                let b_blk = &b_vals[bb * b_elems..(bb + 1) * b_elems];

                let slot = if marker[bc] == UNASSIGNED {
                    let s = touched.len();
                    marker[bc] = s;
                    touched.push(bc);
                    acc_blocks.resize(acc_blocks.len() + c_elems, 0.0_f64);
                    s
                } else {
                    marker[bc]
                };

                let dst = &mut acc_blocks[slot * c_elems..(slot + 1) * c_elems];

                for r in 0..m_blk {
                    for k in 0..k_blk {
                        let av = a_blk[r * k_blk + k].to_f64();

                        if av == 0.0 {
                            continue;
                        }

                        for c in 0..n_blk {
                            dst[r * n_blk + c] =
                                av.mul_add(b_blk[k * n_blk + c].to_f64(), dst[r * n_blk + c]);
                        }
                    }
                }
            }
        }

        let mut order: Vec<(usize, usize)> = touched
            .iter()
            .enumerate()
            .map(|(slot, &bc)| (bc, slot))
            .collect();
        order.sort_unstable_by_key(|&(bc, _)| bc);

        for &(bc, slot) in &order {
            let blk = &acc_blocks[slot * c_elems..(slot + 1) * c_elems];

            if blk.iter().any(|&v| v != 0.0) {
                out_cols.push(bc);

                for &v in blk {
                    out_vals.push(T::from_f64(v));
                }
            }
        }

        for &bc in &touched {
            marker[bc] = UNASSIGNED;
        }

        out_ptrs.push(out_cols.len());
    }

    Ok((out_ptrs, out_cols, out_vals))
}

fn merge_bcsr_row_chunks<T>(
    left: (Vec<usize>, Vec<usize>, Vec<T>),
    right: (Vec<usize>, Vec<usize>, Vec<T>),
) -> (Vec<usize>, Vec<usize>, Vec<T>) {
    let (mut l_ptrs, mut l_cols, mut l_vals) = left;
    let (r_ptrs, r_cols, r_vals) = right;
    let base = l_cols.len();

    l_ptrs.reserve(r_ptrs.len().saturating_sub(1));

    for &p in r_ptrs.iter().skip(1) {
        l_ptrs.push(base + p);
    }

    l_cols.extend(r_cols);
    l_vals.extend(r_vals);

    (l_ptrs, l_cols, l_vals)
}

/// Factor a small coarsest-level [`BcsrMat`] directly with dense `FP64` Cholesky (`potrf`),
/// applying exact symmetrization and returning `None` if dimensions exceed `limit` or Cholesky
/// fails.
fn factor_coarse_bcsr_cholesky<T: KernelReal>(
    a: &BcsrMat<T, usize, usize>,
    limit: usize,
) -> Option<Mat<f64>> {
    let nc = a.nrows();

    if nc == 0 || nc > limit {
        return None;
    }

    let bs = a.block_rows();
    let block_elems = bs * bs;
    let ptrs = a.block_ptrs();
    let cols = a.block_col_idx();
    let vals = a.values();

    let mut dense = Mat::<f64>::try_zeros(nc, nc).ok()?;

    for br in 0..a.num_block_rows() {
        let r_base = br * bs;

        for (b, &bc) in cols.iter().enumerate().take(ptrs[br + 1]).skip(ptrs[br]) {
            let c_base = bc * bs;
            let off = b * block_elems;

            for lr in 0..bs {
                for lc in 0..bs {
                    dense[(r_base + lr, c_base + lc)] += vals[off + lr * bs + lc].to_f64();
                }
            }
        }
    }

    // Symmetrize numerically before Cholesky.
    for r in 0..nc {
        for c in (r + 1)..nc {
            let avg = 0.5 * (dense[(r, c)] + dense[(c, r)]);
            dense[(r, c)] = avg;
            dense[(c, r)] = avg;
        }
    }

    let mut buf = MemBuffer::new(potrf::factor_scratch_req::<f64>(nc, Executor::Seq));
    let mut factored = dense.clone();

    if potrf::factor_in_place(
        factored.view_mut(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .is_ok()
    {
        return Some(factored);
    }

    // Fallback for FP32 Galerkin roundoff on deep hierarchies: add a tiny relative diagonal shift
    // so the coarse grid retains an exact direct solve rather than stalling.
    let mut max_diag = 0.0_f64;

    for i in 0..nc {
        max_diag = max_diag.max(dense[(i, i)].abs());
    }

    let shift = max_diag.max(1.0) * 1e-7;

    for i in 0..nc {
        dense[(i, i)] += shift;
    }

    potrf::factor_in_place(
        dense.view_mut(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .ok()
    .map(|()| dense)
}
