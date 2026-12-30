//! General `k × k` block [`FieldSplitPreconditioner`] for coupled multi-physics systems
//! (Stokes, Oseen/Navier–Stokes, poroelasticity, saddle-point KKT, MHD, and thermo-mechanics).
//!
//! Lifts the fixed 2×2 direct-Cholesky restriction of [`crate::kkt`] by supporting:
//! - Arbitrary `k >= 2` disjoint field decompositions (contiguous block sizes or general
//!   interleaved index sets).
//! - **Additive** (parallel block-Jacobi), **Multiplicative** (block Gauss–Seidel),
//!   **SymmetricMultiplicative**, and **Schur** (`Diag`, `Lower`, `Upper`, and **Full
//!   Symmetric-LDU**) composition modes.
//! - Pluggable inner block solvers (`SparseLu`, `SparseCholesky`, `Amg`, `BlockSaAmg`,
//!   `NonsymAmg`, `Ilu0`, `Ilut`, `Ras`, `Jacobi`, `Identity`, or any custom
//!   `Box<dyn Preconditioner<T> + Send + Sync>`, such as [`crate::AmsPreconditioner`]).
//! - Five Schur-complement approximations:
//!   - [`SchurApprox::DiagSchur`]: sparse `Ŝ = C - B diag(F)⁻¹ Bᵀ` solved by a pluggable solver.
//!   - [`SchurApprox::AmgSchur`]: `AMG(Ŝ)` with automatic saddle-point sign handling.
//!   - [`SchurApprox::Lsc`]: Elman–Howle–Shadid–Shuttleworth–Tuminaro Least-Squares Commutator
//!     `Ŝ⁻¹ = ±(B Q⁻¹ Bᵀ)⁻¹ (B Q⁻¹ F Q⁻¹ Bᵀ) (B Q⁻¹ Bᵀ)⁻¹`.
//!   - [`SchurApprox::Bfbt`]: Elman `BFBt` weighted commutator preconditioner.
//!   - [`SchurApprox::Pcd`]: Kay–Loghin–Wathen Pressure Convection–Diffusion
//!     `Ŝ⁻¹ = ±M_p⁻¹ F_p A_p⁻¹`.
//! - Zero warm-loop heap allocations (`alloc_count == 0`) over [`MemStack`].
#![forbid(unsafe_code)]

use crate::cholesky::{CholeskyOptions, SparseCholesky, SymbolicCholesky};
use crate::compressed::{CompressedMat, CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::iterative::{
    AmgOptions, AmgPreconditioner, BlockSaAmgOptions, BlockSaAmgPreconditioner, Ilu0Options,
    Ilu0Preconditioner, IlutOptions, IlutPreconditioner, NonsymAmgOptions, NonsymAmgPreconditioner,
    RasOptions, RasPreconditioner,
};
use crate::lu::{LuOptions, SparseLu, SymbolicLu};
use crate::op::{IdentityPreconditioner, JacobiPreconditioner};
use crate::spmv::spmv_with_executor;
use gemmstone_core::{
    Accum, Arithmetic, ConjTrans, Executor, Factorization, KernelReal, KernelScalar, LANE_ALIGN,
    MemBuffer, MemStack, NumericError, Preconditioner, Scratch, SolveError, StackReq, VectorView,
    VectorViewMut,
};

/// Disjoint partition of `0..n` into `k >= 2` coupled physics fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldSplitSpec {
    dim: usize,
    fields: Vec<Vec<usize>>,
}

impl FieldSplitSpec {
    /// Construct a contiguous `k`-field split from per-field block sizes `[n_0, n_1, ..., n_{k-1}]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if fewer than 2 fields are given, any field size is
    /// zero, or the sum overflows `usize`.
    pub fn from_block_sizes(sizes: &[usize]) -> Result<Self, SolveError> {
        if sizes.len() < 2 {
            return Err(SolveError::InvalidOption {
                name: "sizes",
                requirement: "at least 2 fields",
            });
        }

        let mut fields = Vec::with_capacity(sizes.len());
        let mut offset = 0usize;

        for &sz in sizes {
            if sz == 0 {
                return Err(SolveError::InvalidOption {
                    name: "sizes",
                    requirement: "each field must have at least one DOF",
                });
            }

            let end = offset.checked_add(sz).ok_or(SolveError::OutOfRange)?;
            fields.push((offset..end).collect());
            offset = end;
        }

        Ok(Self {
            dim: offset,
            fields,
        })
    }

    /// Construct a general `k`-field split from explicit disjoint DOF index lists covering `0..n`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if `fields.len() < 2`, any field is empty, any index
    /// is out of range or duplicated, or the union of fields does not cover `0..dim`.
    pub fn from_fields(dim: usize, fields: Vec<Vec<usize>>) -> Result<Self, SolveError> {
        if fields.len() < 2 {
            return Err(SolveError::InvalidOption {
                name: "fields",
                requirement: "at least 2 fields",
            });
        }

        let mut seen = vec![false; dim];
        let mut total = 0usize;

        for field in &fields {
            if field.is_empty() {
                return Err(SolveError::InvalidOption {
                    name: "fields",
                    requirement: "each field must be non-empty",
                });
            }

            for &idx in field {
                if idx >= dim {
                    return Err(SolveError::InvalidOption {
                        name: "fields",
                        requirement: "every DOF index must satisfy idx < dim",
                    });
                }

                if seen[idx] {
                    return Err(SolveError::InvalidOption {
                        name: "fields",
                        requirement: "field index sets must be mutually disjoint",
                    });
                }

                seen[idx] = true;
                total += 1;
            }
        }

        if total != dim {
            return Err(SolveError::InvalidOption {
                name: "fields",
                requirement: "union of fields must partition 0..dim completely",
            });
        }

        Ok(Self { dim, fields })
    }

    /// Global dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of coupled fields `k`.
    #[inline]
    pub fn num_fields(&self) -> usize {
        self.fields.len()
    }

    /// Slice of per-field global DOF index lists.
    #[inline]
    pub fn fields(&self) -> &[Vec<usize>] {
        &self.fields
    }
}

/// Pluggable inner block solver specification for each field or Schur complement block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldSolverKind {
    /// Direct sparse LU factorization (`SparseLu`).
    SparseLu(LuOptions),
    /// Direct sparse Cholesky factorization (`SparseCholesky`, with automatic minimal positive
    /// diagonal shift if semi-definite).
    SparseCholesky(CholeskyOptions),
    /// Scalar aggregation `FP32` AMG (`AmgPreconditioner`) adapted to `T`.
    Amg(AmgOptions),
    /// Block smoothed-aggregation AMG (`BlockSaAmgPreconditioner`) with explicit block size.
    BlockSaAmg {
        /// Nodal DOF block size (`>= 1`, e.g., `2` or `3` for 2D/3D vector velocity/elasticity).
        block_size: usize,
        /// Block SA-AMG configuration.
        options: BlockSaAmgOptions,
    },
    /// Non-symmetric Petrov–Galerkin smoothed-aggregation AMG (`NonsymAmgPreconditioner`).
    NonsymAmg(NonsymAmgOptions),
    /// Zero-fill incomplete LU (`Ilu0Preconditioner`).
    Ilu0(Ilu0Options),
    /// Dual-threshold incomplete LU (`IlutPreconditioner`).
    Ilut(IlutOptions),
    /// Restricted Additive Schwarz (`RasPreconditioner`).
    Ras(RasOptions),
    /// Pointwise diagonal Jacobi scaling (`JacobiPreconditioner`).
    Jacobi,
    /// Identity (no-op) block preconditioner.
    Identity,
}

impl Default for FieldSolverKind {
    #[inline]
    fn default() -> Self {
        Self::SparseLu(LuOptions::default())
    }
}

/// Block factorization pattern for [`FieldSplitMode::Schur`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchurFactorType {
    /// Block-diagonal `blkdiag(A_00^{-1}, ..., S^{-1})` (SPD when positive Schur signs are used,
    /// suitable for `Minres` / `Cg`).
    Diag,
    /// Lower block-triangular elimination `L D` (`[A_00, 0; A_10, S]^{-1}`).
    Lower,
    /// Upper block-triangular elimination `D U` (`[A_00, A_01; 0, S]^{-1}`).
    Upper,
    /// Full symmetric block-LDU factorization `U^{-1} D^{-1} L^{-1}` (exact inverse when inner
    /// block solvers and Schur approximation are exact).
    #[default]
    Full,
}

/// Schur-complement approximation strategy for [`FieldSplitMode::Schur`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SchurApprox {
    /// Explicit sparse diagonal-lumped Schur complement `Ŝ = C - B diag(F)⁻¹ Bᵀ` solved by the
    /// configured Schur inner solver.
    #[default]
    DiagSchur,
    /// Sparse approximate Schur complement `Ŝ = C - B diag(F)⁻¹ Bᵀ` preconditioned by `AMG(Ŝ)`
    /// (with automatic sign detection for negative-definite saddle-point Schur complements).
    AmgSchur,
    /// Least-Squares Commutator (`LSC`, Elman et al.):
    /// `Ŝ⁻¹ = ±(B Q⁻¹ Bᵀ)⁻¹ (B Q⁻¹ F Q⁻¹ Bᵀ) (B Q⁻¹ Bᵀ)⁻¹` with optional velocity mass diagonal
    /// `Q` (defaults to `I` or `diag(|F|)`).
    Lsc,
    /// Elman `BFBt` weighted commutator preconditioner using `D = diag(|F|)` (or caller diagonal).
    Bfbt,
    /// Pressure Convection–Diffusion (`PCD`, Kay–Loghin–Wathen):
    /// `Ŝ⁻¹ = ±M_p⁻¹ F_p A_p⁻¹` using caller-provided pressure operators [`PcdOperators`].
    Pcd,
}

/// Composition mode for [`FieldSplitPreconditioner`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldSplitMode {
    /// Parallel block-Jacobi across all `k` fields: `z_i = Â_{ii}⁻¹ r_i`.
    Additive,
    /// Forward block Gauss–Seidel across fields `0..k`: `z_i = Â_{ii}⁻¹ (r_i - ∑_{j<i} A_{ij} z_j)`.
    Multiplicative,
    /// Symmetric forward + backward block Gauss–Seidel (SPD when `A` and `Â_{ii}` are SPD).
    SymmetricMultiplicative,
    /// Block Schur-complement elimination (`Diag`, `Lower`, `Upper`, or `Full` Symmetric-LDU).
    Schur {
        /// Triangular / diagonal / full Symmetric-LDU factor pattern.
        factor_type: SchurFactorType,
        /// Approximation used for the terminal Schur complement `S`.
        approx: SchurApprox,
    },
}

impl Default for FieldSplitMode {
    #[inline]
    fn default() -> Self {
        Self::Schur {
            factor_type: SchurFactorType::Full,
            approx: SchurApprox::DiagSchur,
        }
    }
}

/// Auxiliary pressure-space sparse operators required by [`SchurApprox::Pcd`]
/// (Kay–Loghin–Wathen Pressure Convection–Diffusion preconditioner `Ŝ⁻¹ = ±M_p⁻¹ F_p A_p⁻¹`).
#[derive(Clone, Debug)]
pub struct PcdOperators<T: KernelReal> {
    /// Pressure mass matrix `M_p` (`n_p × n_p`, CSR or CSC).
    pub mass_p: CompressedMat<T, usize>,
    /// Pressure convection–diffusion operator `F_p` (`n_p × n_p`, CSR or CSC).
    pub conv_diff_p: CompressedMat<T, usize>,
    /// Pressure Laplacian / Poisson operator `A_p` (`n_p × n_p`, CSR or CSC).
    pub laplacian_p: CompressedMat<T, usize>,
    /// Inner solver used for `A_p` (default `Amg` / `SparseCholesky`).
    pub laplacian_solver: FieldSolverKind,
    /// Inner solver used for `M_p` (default `Jacobi` / `SparseCholesky`).
    pub mass_solver: FieldSolverKind,
}

impl<T: KernelReal> PcdOperators<T> {
    /// Create [`PcdOperators`] with default AMG solver for `A_p` and Cholesky solver for `M_p`.
    pub fn new(
        mass_p: CompressedMat<T, usize>,
        conv_diff_p: CompressedMat<T, usize>,
        laplacian_p: CompressedMat<T, usize>,
    ) -> Self {
        Self {
            mass_p,
            conv_diff_p,
            laplacian_p,
            laplacian_solver: FieldSolverKind::Amg(AmgOptions::default()),
            mass_solver: FieldSolverKind::SparseCholesky(CholeskyOptions::default()),
        }
    }

    /// Override the inner solver used for the pressure Laplacian `A_p`.
    #[inline]
    pub fn with_laplacian_solver(mut self, solver: FieldSolverKind) -> Self {
        self.laplacian_solver = solver;
        self
    }

    /// Override the inner solver used for the pressure mass matrix `M_p`.
    #[inline]
    pub fn with_mass_solver(mut self, solver: FieldSolverKind) -> Self {
        self.mass_solver = solver;
        self
    }
}

/// Configuration options for [`FieldSplitPreconditioner::build`].
pub struct FieldSplitOptions<T: KernelReal> {
    /// Composition mode (`Additive`, `Multiplicative`, `SymmetricMultiplicative`, or `Schur`).
    pub mode: FieldSplitMode,
    /// Default inner solver kind applied to any field without an explicit entry in `field_solvers`.
    pub default_field_solver: FieldSolverKind,
    /// Per-field inner solver kinds (if empty, `default_field_solver` is used for every field).
    pub field_solvers: Vec<FieldSolverKind>,
    /// Inner solver kind applied to the Schur complement `Ŝ` (or `B Q⁻¹ Bᵀ` for `Lsc`/`Bfbt`).
    pub schur_solver: FieldSolverKind,
    /// Optional positive diagonal regularization shift added to `Ŝ` (or `B Q⁻¹ Bᵀ` if singular,
    /// default `0.0`; a tiny relative stabilization is added automatically if singular).
    pub schur_diag_shift: f64,
    /// Relative floor for `|diag(F)|` when forming `diag(F)⁻¹` (default `1e-12`).
    pub min_diag_floor: f64,
    /// For [`SchurFactorType::Diag`], force positive-definite Schur sign (`|Ŝ|⁻¹` rather than
    /// `Ŝ⁻¹`) so the block-diagonal preconditioner is strictly SPD for `Minres` (default `true`).
    pub positive_diag_schur: bool,
    /// Optional diagonal scaling `Q` (length `n_v`) for [`SchurApprox::Lsc`] or
    /// [`SchurApprox::Bfbt`]; when `None`, `Lsc` uses `diag(|F|)` (or unit scaling) and `Bfbt`
    /// uses `diag(|F|)`.
    pub commutator_diag: Option<Vec<T>>,
    /// Optional Pressure Convection–Diffusion operators required when `approx == SchurApprox::Pcd`.
    pub pcd: Option<PcdOperators<T>>,
    /// Optional caller-supplied custom preconditioners keyed by `(field_index, precond)` (e.g.,
    /// [`crate::AmsPreconditioner`], [`crate::BlockSaAmgPreconditioner`], or a nested
    /// [`FieldSplitPreconditioner`]).
    pub custom_field_solvers: Vec<(usize, Box<dyn Preconditioner<T> + Send + Sync>)>,
    /// Optional caller-supplied custom preconditioner for the terminal Schur complement.
    pub custom_schur_solver: Option<Box<dyn Preconditioner<T> + Send + Sync>>,
}

impl<T: KernelReal> Default for FieldSplitOptions<T> {
    fn default() -> Self {
        Self {
            mode: FieldSplitMode::default(),
            default_field_solver: FieldSolverKind::default(),
            field_solvers: Vec::new(),
            schur_solver: FieldSolverKind::default(),
            schur_diag_shift: 0.0,
            min_diag_floor: 1e-12,
            positive_diag_schur: true,
            commutator_diag: None,
            pcd: None,
            custom_field_solvers: Vec::new(),
            custom_schur_solver: None,
        }
    }
}

impl<T: KernelReal> FieldSplitOptions<T> {
    /// Return a copy with `mode` updated.
    #[inline]
    pub fn with_mode(mut self, mode: FieldSplitMode) -> Self {
        self.mode = mode;
        self
    }

    /// Return a copy with `default_field_solver` updated.
    #[inline]
    pub fn with_default_field_solver(mut self, solver: FieldSolverKind) -> Self {
        self.default_field_solver = solver;
        self
    }

    /// Return a copy with per-field solver kinds updated.
    #[inline]
    pub fn with_field_solvers(mut self, solvers: Vec<FieldSolverKind>) -> Self {
        self.field_solvers = solvers;
        self
    }

    /// Return a copy with `schur_solver` updated.
    #[inline]
    pub fn with_schur_solver(mut self, solver: FieldSolverKind) -> Self {
        self.schur_solver = solver;
        self
    }

    /// Return a copy with `schur_diag_shift` updated.
    #[inline]
    pub fn with_schur_diag_shift(mut self, shift: f64) -> Self {
        self.schur_diag_shift = shift;
        self
    }

    /// Return a copy with `positive_diag_schur` updated.
    #[inline]
    pub fn with_positive_diag_schur(mut self, positive: bool) -> Self {
        self.positive_diag_schur = positive;
        self
    }

    /// Return a copy with explicit `commutator_diag` (`Q`) weights for `Lsc`/`Bfbt`.
    #[inline]
    pub fn with_commutator_diag(mut self, diag: Vec<T>) -> Self {
        self.commutator_diag = Some(diag);
        self
    }

    /// Return a copy with Pressure Convection–Diffusion operators attached.
    #[inline]
    pub fn with_pcd(mut self, pcd: PcdOperators<T>) -> Self {
        self.pcd = Some(pcd);
        self
    }

    /// Attach a custom preconditioner for field `field_idx`.
    pub fn with_custom_field_solver(
        mut self,
        field_idx: usize,
        solver: Box<dyn Preconditioner<T> + Send + Sync>,
    ) -> Self {
        self.custom_field_solvers.push((field_idx, solver));
        self
    }

    /// Attach a custom preconditioner for the terminal Schur complement.
    pub fn with_custom_schur_solver(
        mut self,
        solver: Box<dyn Preconditioner<T> + Send + Sync>,
    ) -> Self {
        self.custom_schur_solver = Some(solver);
        self
    }

    fn validate(&self, num_fields: usize) -> Result<(), SolveError> {
        if !self.schur_diag_shift.is_finite() || self.schur_diag_shift < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "schur_diag_shift",
                requirement: "finite and nonnegative",
            });
        }

        if !self.min_diag_floor.is_finite() || self.min_diag_floor <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "min_diag_floor",
                requirement: "finite and strictly positive",
            });
        }

        if !self.field_solvers.is_empty() && self.field_solvers.len() != num_fields {
            return Err(SolveError::DimensionMismatch {
                expected: (num_fields, 1),
                actual: (self.field_solvers.len(), 1),
            });
        }

        for &(idx, _) in &self.custom_field_solvers {
            if idx >= num_fields {
                return Err(SolveError::InvalidOption {
                    name: "custom_field_solvers",
                    requirement: "field index must satisfy idx < num_fields",
                });
            }
        }

        if matches!(
            self.mode,
            FieldSplitMode::Schur {
                approx: SchurApprox::Pcd,
                ..
            }
        ) && self.pcd.is_none()
        {
            return Err(SolveError::InvalidOption {
                name: "pcd",
                requirement: "PcdOperators must be provided when SchurApprox::Pcd is selected",
            });
        }

        Ok(())
    }
}

/// Internal adapter wrapping [`SparseCholesky`] as a zero-alloc [`Preconditioner<T>`].
struct CholeskyBlockPrecond<T: KernelReal> {
    chol: SparseCholesky<T, usize>,
    dim: usize,
}

impl<T: KernelReal> Preconditioner<T> for CholeskyBlockPrecond<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.chol.solve_scratch_req(1, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        for i in 0..self.dim {
            z[i] = r[i];
        }

        self.chol.solve_vec_in_place(z, exec, Scratch::Fixed(stack))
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

/// Internal adapter wrapping `FP32` [`AmgPreconditioner`] as a zero-alloc [`Preconditioner<T>`].
struct Fp32AmgPrecond<T: KernelReal> {
    amg: AmgPreconditioner,
    _marker: core::marker::PhantomData<T>,
}

impl<T: KernelReal> Preconditioner<T> for Fp32AmgPrecond<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.amg.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.amg.dim();
        let v = StackReq::new_aligned::<f32>(n, LANE_ALIGN);

        v.and(v).and(self.amg.cycle_scratch_req(0, exec))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.amg.dim();

        if n == 0 {
            return Ok(());
        }

        let (r32, stack) = stack.make_aligned_with::<f32>(n, LANE_ALIGN, |i| r[i].to_f64() as f32);
        let (mut z32, stack) = stack.make_aligned_with::<f32>(n, LANE_ALIGN, |_| 0.0_f32);

        self.amg
            .apply_slices(&r32, &mut z32, (exec, Scratch::Fixed(stack)))?;

        for i in 0..n {
            z[i] = T::from_f64(f64::from(z32[i]));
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

/// Internal adapter multiplying the output of an inner [`Preconditioner<T>`] by a constant sign
/// (`+1` or `-1`) with zero heap allocations.
struct SignedPrecond<T: KernelReal> {
    inner: Box<dyn Preconditioner<T> + Send + Sync>,
    sign: T,
}

impl<T: KernelReal> Preconditioner<T> for SignedPrecond<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.inner.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.inner.apply(r, z.reborrow(), exec, stack)?;

        if self.sign != T::ONE {
            for i in 0..z.len() {
                z[i] *= self.sign;
            }
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.inner
            .apply_trans(trans, r, z.reborrow(), exec, stack)?;

        if self.sign != T::ONE {
            for i in 0..z.len() {
                z[i] *= self.sign;
            }
        }

        Ok(())
    }
}

/// Internal zero-allocation Least-Squares Commutator / `BFBt` Schur-complement inverse operator:
/// `Ŝ⁻¹ w = sign * L_p⁻¹ (B Q⁻¹ F Q⁻¹ Bᵀ) L_p⁻¹ w` where `L_p = B Q⁻¹ Bᵀ`.
struct CommutatorSchurPrecond<T: KernelReal> {
    n_p: usize,
    n_v: usize,
    f_mat: CompressedMat<T, usize>,
    b_mat: CompressedMat<T, usize>,
    bt_mat: CompressedMat<T, usize>,
    inv_q: Vec<T>,
    lp_solver: Box<dyn Preconditioner<T> + Send + Sync>,
    sign: T,
}

impl<T: KernelReal> Preconditioner<T> for CommutatorSchurPrecond<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.n_p
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let vp = StackReq::new_aligned::<T>(self.n_p, LANE_ALIGN);
        let vv = StackReq::new_aligned::<T>(self.n_v, LANE_ALIGN);

        vp.and(vp)
            .and(vv)
            .and(vv)
            .and(self.lp_solver.apply_scratch_req(exec))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (mut t1, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);
        let (mut t2, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);
        let (mut v1, stack) = stack.make_aligned_with::<T>(self.n_v, LANE_ALIGN, |_| T::ZERO);
        let (mut v2, stack) = stack.make_aligned_with::<T>(self.n_v, LANE_ALIGN, |_| T::ZERO);

        // 1. t1 = L_p^{-1} r
        self.lp_solver
            .apply(r, VectorViewMut::from_slice(&mut t1), exec, stack)?;

        // 2. v1 = Q^{-1} B^T t1
        spmv_with_executor(
            self.bt_mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&t1),
            VectorViewMut::from_slice(&mut v1),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        for i in 0..self.n_v {
            v1[i] *= self.inv_q[i];
        }

        // 3. v2 = Q^{-1} F v1
        spmv_with_executor(
            self.f_mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&v1),
            VectorViewMut::from_slice(&mut v2),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        for i in 0..self.n_v {
            v2[i] *= self.inv_q[i];
        }

        // 4. t2 = B v2
        spmv_with_executor(
            self.b_mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&v2),
            VectorViewMut::from_slice(&mut t2),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        // 5. z = sign * L_p^{-1} t2
        self.lp_solver
            .apply(VectorView::from_slice(&t2), z.reborrow(), exec, stack)?;

        if self.sign != T::ONE {
            for i in 0..self.n_p {
                z[i] *= self.sign;
            }
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if trans == ConjTrans::NoTrans {
            return self.apply(r, z, exec, stack);
        }

        let (mut t1, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);
        let (mut t2, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);
        let (mut v1, stack) = stack.make_aligned_with::<T>(self.n_v, LANE_ALIGN, |_| T::ZERO);
        let (mut v2, stack) = stack.make_aligned_with::<T>(self.n_v, LANE_ALIGN, |_| T::ZERO);

        self.lp_solver
            .apply_trans(trans, r, VectorViewMut::from_slice(&mut t1), exec, stack)?;

        spmv_with_executor(
            self.b_mat.as_view(),
            trans,
            VectorView::from_slice(&t1),
            VectorViewMut::from_slice(&mut v1),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        for i in 0..self.n_v {
            v1[i] *= self.inv_q[i];
        }

        spmv_with_executor(
            self.f_mat.as_view(),
            trans,
            VectorView::from_slice(&v1),
            VectorViewMut::from_slice(&mut v2),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        for i in 0..self.n_v {
            v2[i] *= self.inv_q[i];
        }

        spmv_with_executor(
            self.bt_mat.as_view(),
            trans,
            VectorView::from_slice(&v2),
            VectorViewMut::from_slice(&mut t2),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        self.lp_solver.apply_trans(
            trans,
            VectorView::from_slice(&t2),
            z.reborrow(),
            exec,
            stack,
        )?;

        if self.sign != T::ONE {
            for i in 0..self.n_p {
                z[i] *= self.sign;
            }
        }

        Ok(())
    }
}

/// Internal zero-allocation Pressure Convection–Diffusion (`PCD`) Schur inverse:
/// `Ŝ⁻¹ w = sign * M_p⁻¹ F_p A_p⁻¹ w`.
struct PcdSchurPrecond<T: KernelReal> {
    n_p: usize,
    conv_diff_p: CompressedMat<T, usize>,
    laplacian_solver: Box<dyn Preconditioner<T> + Send + Sync>,
    mass_solver: Box<dyn Preconditioner<T> + Send + Sync>,
    sign: T,
}

impl<T: KernelReal> Preconditioner<T> for PcdSchurPrecond<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.n_p
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let vp = StackReq::new_aligned::<T>(self.n_p, LANE_ALIGN);
        let sub = self
            .laplacian_solver
            .apply_scratch_req(exec)
            .or(self.mass_solver.apply_scratch_req(exec));

        vp.and(vp).and(sub)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (mut t1, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);
        let (mut t2, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);

        self.laplacian_solver
            .apply(r, VectorViewMut::from_slice(&mut t1), exec, stack)?;

        spmv_with_executor(
            self.conv_diff_p.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&t1),
            VectorViewMut::from_slice(&mut t2),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        self.mass_solver
            .apply(VectorView::from_slice(&t2), z.reborrow(), exec, stack)?;

        if self.sign != T::ONE {
            for i in 0..self.n_p {
                z[i] *= self.sign;
            }
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if trans == ConjTrans::NoTrans {
            return self.apply(r, z, exec, stack);
        }

        let (mut t1, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);
        let (mut t2, stack) = stack.make_aligned_with::<T>(self.n_p, LANE_ALIGN, |_| T::ZERO);

        self.mass_solver
            .apply_trans(trans, r, VectorViewMut::from_slice(&mut t1), exec, stack)?;

        spmv_with_executor(
            self.conv_diff_p.as_view(),
            trans,
            VectorView::from_slice(&t1),
            VectorViewMut::from_slice(&mut t2),
            Accum::Replace,
            T::ONE,
            exec,
        )?;

        self.laplacian_solver.apply_trans(
            trans,
            VectorView::from_slice(&t2),
            z.reborrow(),
            exec,
            stack,
        )?;

        if self.sign != T::ONE {
            for i in 0..self.n_p {
                z[i] *= self.sign;
            }
        }

        Ok(())
    }
}

/// General `k × k` block field-split preconditioner supporting Additive, Multiplicative,
/// SymmetricMultiplicative, and block-LDU Schur (`DiagSchur`, `AmgSchur`, `Lsc`, `Bfbt`, `Pcd`)
/// modes with arbitrary pluggable inner solvers and zero warm-loop heap allocations.
pub struct FieldSplitPreconditioner<T: KernelReal> {
    spec: FieldSplitSpec,
    mode: FieldSplitMode,
    /// Off-diagonal coupling blocks `blocks[i][j]` (`n_i × n_j` CSR) for `i != j`, `None` for
    /// empty or diagonal entries (diagonal blocks live in `solvers`).
    off_blocks: Vec<Vec<Option<CompressedMat<T, usize>>>>,
    /// Preconditioner / solver for each diagonal stage `0..k` (in `Schur` mode, stage `i > 0`
    /// holds the Schur complement solver `Ŝ_i^{-1}`).
    solvers: Vec<Box<dyn Preconditioner<T> + Send + Sync>>,
    /// Per-field starting offsets into a contiguous field-ordered buffer (`len == k + 1`).
    field_offsets: Vec<usize>,
    /// Maximum single-field dimension across `0..k`.
    max_field_dim: usize,
}

impl<T: KernelReal> FieldSplitPreconditioner<T> {
    /// Extract all `k × k` field sub-blocks of `mat`, assemble the requested inner block solvers
    /// and Schur-complement approximations, and return a ready-to-apply
    /// [`FieldSplitPreconditioner`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if cancelled, [`SolveError::NonSquare`] if `mat` is not
    /// square, [`SolveError::DimensionMismatch`] if `mat.nrows() != spec.dim()`,
    /// [`SolveError::NonFinite`] if `mat` contains non-finite values, or propagates any inner
    /// solver setup error.
    pub fn build<I: SparseIndex>(
        mat: CompressedView<'_, T, I>,
        spec: FieldSplitSpec,
        mut options: FieldSplitOptions<T>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        let n = spec.dim();
        let k = spec.num_fields();
        options.validate(k)?;

        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }

        if mat.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (mat.nrows(), mat.ncols()),
            });
        }

        for &v in mat.values() {
            if !v.is_finite() {
                return Err(SolveError::NonFinite);
            }
        }

        let csr = to_usize_csr(mat)?;
        let (diag_blocks, off_blocks) = extract_field_blocks(&csr, &spec)?;

        let mut field_offsets = Vec::with_capacity(k + 1);
        field_offsets.push(0);
        let mut max_field_dim = 0usize;

        for f in spec.fields() {
            max_field_dim = max_field_dim.max(f.len());
            field_offsets.push(field_offsets.last().copied().unwrap_or(0) + f.len());
        }

        let mut custom_slots: Vec<Option<Box<dyn Preconditioner<T> + Send + Sync>>> =
            (0..k).map(|_| None).collect();

        for (idx, solver) in options.custom_field_solvers.drain(..) {
            let expected_dim = spec.fields()[idx].len();

            if solver.dim() != expected_dim {
                return Err(SolveError::DimensionMismatch {
                    expected: (expected_dim, 1),
                    actual: (solver.dim(), 1),
                });
            }

            custom_slots[idx] = Some(solver);
        }

        let kind_for = |idx: usize| -> FieldSolverKind {
            if options.field_solvers.is_empty() {
                options.default_field_solver
            } else {
                options.field_solvers[idx]
            }
        };

        let mut solvers: Vec<Box<dyn Preconditioner<T> + Send + Sync>> = Vec::with_capacity(k);

        match options.mode {
            FieldSplitMode::Additive
            | FieldSplitMode::Multiplicative
            | FieldSplitMode::SymmetricMultiplicative => {
                for (i, diag_mat) in diag_blocks.iter().enumerate() {
                    exec.check_cancelled()?;

                    let solver = if let Some(custom) = custom_slots[i].take() {
                        custom
                    } else {
                        build_inner_solver(diag_mat, kind_for(i), exec)?
                    };

                    solvers.push(solver);
                }
            }
            FieldSplitMode::Schur {
                factor_type,
                approx,
            } => {
                // Sequential block-LDU Schur elimination across stages 0..k.
                // Maintain active upper-right/lower-left Schur blocks `cur[i][j]` for i, j >= stage.
                let mut cur_diag = diag_blocks;
                let mut cur_off = off_blocks.clone();

                for stage in 0..k {
                    exec.check_cancelled()?;

                    let is_terminal_schur = stage + 1 == k;

                    if stage == 0 {
                        let solver = if let Some(custom) = custom_slots[0].take() {
                            custom
                        } else {
                            build_inner_solver(&cur_diag[0], kind_for(0), exec)?
                        };
                        solvers.push(solver);
                    } else if is_terminal_schur {
                        let prev = stage - 1;
                        let f_block = &cur_diag[prev];
                        let b_block = cur_off[stage][prev].as_ref();
                        let bt_block = cur_off[prev][stage].as_ref();
                        let c_block = &cur_diag[stage];

                        let solver = if let Some(custom) = options.custom_schur_solver.take() {
                            if custom.dim() != c_block.nrows() {
                                return Err(SolveError::DimensionMismatch {
                                    expected: (c_block.nrows(), 1),
                                    actual: (custom.dim(), 1),
                                });
                            }

                            custom
                        } else if let Some(custom) = custom_slots[stage].take() {
                            custom
                        } else {
                            build_terminal_schur_solver(
                                f_block,
                                b_block,
                                bt_block,
                                c_block,
                                factor_type,
                                approx,
                                &options,
                                exec,
                            )?
                        };

                        solvers.push(solver);
                    } else {
                        // Intermediate stage (k >= 3): solve active Schur block `cur_diag[stage]`.
                        let solver = if let Some(custom) = custom_slots[stage].take() {
                            custom
                        } else {
                            build_schur_block_solver(
                                &cur_diag[stage],
                                kind_for(stage),
                                factor_type,
                                options.positive_diag_schur,
                                options.schur_diag_shift,
                                exec,
                            )?
                        };
                        solvers.push(solver);
                    }

                    // Update trailing Schur complement blocks for stages > stage, EXCEPT when the
                    // next stage is the terminal stage using commutator/PCD operators (which need
                    // the uneliminated `(F, B, B^T, C)` pair directly).
                    let next_uses_raw_pair = stage + 2 == k
                        && matches!(
                            approx,
                            SchurApprox::Lsc | SchurApprox::Bfbt | SchurApprox::Pcd
                        );

                    if stage + 1 < k && !next_uses_raw_pair {
                        let inv_d =
                            compute_inv_diag_signed(&cur_diag[stage], options.min_diag_floor);

                        for r in (stage + 1)..k {
                            let Some(l_rs) = cur_off[r][stage].clone() else {
                                continue;
                            };

                            for c in (stage + 1)..k {
                                let Some(u_sc) = cur_off[stage][c].clone() else {
                                    continue;
                                };

                                let prod = spgemm_csr_diag_scaled(&l_rs, &inv_d, &u_sc)?;

                                if r == c {
                                    cur_diag[r] = csr_sub(&cur_diag[r], &prod)?;
                                } else {
                                    let updated = match &cur_off[r][c] {
                                        Some(existing) => csr_sub(existing, &prod)?,
                                        None => csr_neg(&prod)?,
                                    };
                                    cur_off[r][c] = Some(updated);
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            spec,
            mode: options.mode,
            off_blocks,
            solvers,
            field_offsets,
            max_field_dim,
        })
    }

    /// Global operator dimension `n`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.spec.dim()
    }

    /// Number of coupled fields `k`.
    #[inline]
    pub fn num_fields(&self) -> usize {
        self.spec.num_fields()
    }

    /// Borrow the field partition specification.
    #[inline]
    pub fn spec(&self) -> &FieldSplitSpec {
        &self.spec
    }

    /// Active composition mode.
    #[inline]
    pub fn mode(&self) -> FieldSplitMode {
        self.mode
    }
}

impl<T: KernelReal> Preconditioner<T> for FieldSplitPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.spec.dim()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.spec.dim();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let mut max_solver_req = StackReq::EMPTY;

        for s in &self.solvers {
            max_solver_req = max_solver_req.or(s.apply_scratch_req(exec));
        }

        // Field-ordered RHS (`r_f`), solution (`z_f`), intermediate (`y_f`), plus two temporary
        // single-field scratch vectors (`tmp_a`, `tmp_b`).
        let vn = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        let vf = StackReq::new_aligned::<T>(self.max_field_dim, LANE_ALIGN);
        let full_vecs = vn.and(vn).and(vn);
        let field_vecs = vf.and(vf);

        let parallel_req = if matches!(self.mode, FieldSplitMode::Additive) && exec.lanes() > 1 {
            let mut per_lane = StackReq::EMPTY;

            for s in &self.solvers {
                per_lane = per_lane.or(s.apply_scratch_req(Executor::Seq));
            }

            exec.fission_scratch_req(per_lane)
        } else {
            max_solver_req
        };

        full_vecs
            .and(field_vecs)
            .and(parallel_req.or(max_solver_req))
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.spec.dim();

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

        let k = self.spec.num_fields();
        let (mut r_f, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z_f, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut y_f, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut tmp_a, stack) =
            stack.make_aligned_with::<T>(self.max_field_dim, LANE_ALIGN, |_| T::ZERO);
        let (mut tmp_b, stack) =
            stack.make_aligned_with::<T>(self.max_field_dim, LANE_ALIGN, |_| T::ZERO);

        // Gather input vector into contiguous field-ordered buffer `r_f`.
        for (fi, dofs) in self.spec.fields().iter().enumerate() {
            let base = self.field_offsets[fi];

            for (loc, &g) in dofs.iter().enumerate() {
                r_f[base + loc] = r[g];
            }
        }

        match self.mode {
            FieldSplitMode::Additive => {
                apply_additive_fields(
                    &self.solvers,
                    &self.field_offsets,
                    0,
                    &r_f,
                    &mut z_f,
                    exec,
                    stack,
                )?;
            }
            FieldSplitMode::Multiplicative => {
                for i in 0..k {
                    exec.check_cancelled()?;
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let rhs_i = &mut tmp_a[..ni];
                    rhs_i.copy_from_slice(&r_f[lo..hi]);

                    for j in 0..i {
                        if let Some(ref a_ij) = self.off_blocks[i][j] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            spmv_with_executor(
                                a_ij.as_view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&z_f[j_lo..j_hi]),
                                VectorViewMut::from_slice(rhs_i),
                                Accum::Add,
                                -T::ONE,
                                exec,
                            )?;
                        }
                    }

                    self.solvers[i].apply(
                        VectorView::from_slice(rhs_i),
                        VectorViewMut::from_slice(&mut z_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }
            }
            FieldSplitMode::SymmetricMultiplicative => {
                // Forward Gauss-Seidel sweep into y_f.
                for i in 0..k {
                    exec.check_cancelled()?;
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let rhs_i = &mut tmp_a[..ni];
                    rhs_i.copy_from_slice(&r_f[lo..hi]);

                    for j in 0..i {
                        if let Some(ref a_ij) = self.off_blocks[i][j] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            spmv_with_executor(
                                a_ij.as_view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(&y_f[j_lo..j_hi]),
                                VectorViewMut::from_slice(rhs_i),
                                Accum::Add,
                                -T::ONE,
                                exec,
                            )?;
                        }
                    }

                    self.solvers[i].apply(
                        VectorView::from_slice(rhs_i),
                        VectorViewMut::from_slice(&mut y_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }

                // Backward Gauss-Seidel sweep from y_f into z_f.
                z_f.copy_from_slice(&y_f);

                for i in (0..k).rev() {
                    exec.check_cancelled()?;
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let rhs_i = &mut tmp_a[..ni];
                    rhs_i.copy_from_slice(&r_f[lo..hi]);

                    for j in 0..k {
                        if i == j {
                            continue;
                        }

                        if let Some(ref a_ij) = self.off_blocks[i][j] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            let src = if j < i {
                                &y_f[j_lo..j_hi]
                            } else {
                                &z_f[j_lo..j_hi]
                            };

                            spmv_with_executor(
                                a_ij.as_view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(src),
                                VectorViewMut::from_slice(rhs_i),
                                Accum::Add,
                                -T::ONE,
                                exec,
                            )?;
                        }
                    }

                    self.solvers[i].apply(
                        VectorView::from_slice(rhs_i),
                        VectorViewMut::from_slice(&mut z_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }
            }
            FieldSplitMode::Schur { factor_type, .. } => match factor_type {
                SchurFactorType::Diag => {
                    for i in 0..k {
                        exec.check_cancelled()?;
                        let lo = self.field_offsets[i];
                        let hi = self.field_offsets[i + 1];
                        self.solvers[i].apply(
                            VectorView::from_slice(&r_f[lo..hi]),
                            VectorViewMut::from_slice(&mut z_f[lo..hi]),
                            exec,
                            stack,
                        )?;
                    }
                }
                SchurFactorType::Lower => {
                    for i in 0..k {
                        exec.check_cancelled()?;
                        let lo = self.field_offsets[i];
                        let hi = self.field_offsets[i + 1];
                        let ni = hi - lo;
                        let rhs_i = &mut tmp_a[..ni];
                        rhs_i.copy_from_slice(&r_f[lo..hi]);

                        for j in 0..i {
                            if let Some(ref a_ij) = self.off_blocks[i][j] {
                                let j_lo = self.field_offsets[j];
                                let j_hi = self.field_offsets[j + 1];
                                spmv_with_executor(
                                    a_ij.as_view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(&z_f[j_lo..j_hi]),
                                    VectorViewMut::from_slice(rhs_i),
                                    Accum::Add,
                                    -T::ONE,
                                    exec,
                                )?;
                            }
                        }

                        self.solvers[i].apply(
                            VectorView::from_slice(rhs_i),
                            VectorViewMut::from_slice(&mut z_f[lo..hi]),
                            exec,
                            stack,
                        )?;
                    }
                }
                SchurFactorType::Upper => {
                    for i in (0..k).rev() {
                        exec.check_cancelled()?;
                        let lo = self.field_offsets[i];
                        let hi = self.field_offsets[i + 1];
                        let ni = hi - lo;
                        let rhs_i = &mut tmp_a[..ni];
                        rhs_i.copy_from_slice(&r_f[lo..hi]);

                        for j in (i + 1)..k {
                            if let Some(ref a_ij) = self.off_blocks[i][j] {
                                let j_lo = self.field_offsets[j];
                                let j_hi = self.field_offsets[j + 1];
                                spmv_with_executor(
                                    a_ij.as_view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(&z_f[j_lo..j_hi]),
                                    VectorViewMut::from_slice(rhs_i),
                                    Accum::Add,
                                    -T::ONE,
                                    exec,
                                )?;
                            }
                        }

                        self.solvers[i].apply(
                            VectorView::from_slice(rhs_i),
                            VectorViewMut::from_slice(&mut z_f[lo..hi]),
                            exec,
                            stack,
                        )?;
                    }
                }
                SchurFactorType::Full => {
                    // Forward L^{-1} + D^{-1}: y_i = S_i^{-1} (r_i - ∑_{j<i} A_{ij} y_j).
                    for i in 0..k {
                        exec.check_cancelled()?;
                        let lo = self.field_offsets[i];
                        let hi = self.field_offsets[i + 1];
                        let ni = hi - lo;
                        let rhs_i = &mut tmp_a[..ni];
                        rhs_i.copy_from_slice(&r_f[lo..hi]);

                        for j in 0..i {
                            if let Some(ref a_ij) = self.off_blocks[i][j] {
                                let j_lo = self.field_offsets[j];
                                let j_hi = self.field_offsets[j + 1];
                                spmv_with_executor(
                                    a_ij.as_view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(&y_f[j_lo..j_hi]),
                                    VectorViewMut::from_slice(rhs_i),
                                    Accum::Add,
                                    -T::ONE,
                                    exec,
                                )?;
                            }
                        }

                        self.solvers[i].apply(
                            VectorView::from_slice(rhs_i),
                            VectorViewMut::from_slice(&mut y_f[lo..hi]),
                            exec,
                            stack,
                        )?;
                    }

                    // Backward U^{-1}: z_i = y_i - S_i^{-1} (∑_{j>i} A_{ij} z_j).
                    z_f.copy_from_slice(&y_f);

                    for i in (0..k - 1).rev() {
                        exec.check_cancelled()?;
                        let lo = self.field_offsets[i];
                        let hi = self.field_offsets[i + 1];
                        let ni = hi - lo;
                        let sum_i = &mut tmp_a[..ni];
                        sum_i.fill(T::ZERO);

                        for j in (i + 1)..k {
                            if let Some(ref a_ij) = self.off_blocks[i][j] {
                                let j_lo = self.field_offsets[j];
                                let j_hi = self.field_offsets[j + 1];
                                spmv_with_executor(
                                    a_ij.as_view(),
                                    ConjTrans::NoTrans,
                                    VectorView::from_slice(&z_f[j_lo..j_hi]),
                                    VectorViewMut::from_slice(sum_i),
                                    Accum::Add,
                                    T::ONE,
                                    exec,
                                )?;
                            }
                        }

                        let corr_i = &mut tmp_b[..ni];
                        self.solvers[i].apply(
                            VectorView::from_slice(sum_i),
                            VectorViewMut::from_slice(corr_i),
                            exec,
                            stack,
                        )?;

                        for loc in 0..ni {
                            z_f[lo + loc] -= corr_i[loc];
                        }
                    }
                }
            },
        }

        // Scatter contiguous field-ordered result back into global output vector `z`.
        for (fi, dofs) in self.spec.fields().iter().enumerate() {
            let base = self.field_offsets[fi];

            for (loc, &g) in dofs.iter().enumerate() {
                z[g] = z_f[base + loc];
            }
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if trans == ConjTrans::NoTrans {
            return self.apply(r, z, exec, stack);
        }

        // Dual application for transposed operator (L and U swap roles, inner solvers use trans).
        exec.check_cancelled()?;
        let n = self.spec.dim();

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

        let k = self.spec.num_fields();
        let (mut r_f, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut z_f, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut y_f, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut tmp_a, stack) =
            stack.make_aligned_with::<T>(self.max_field_dim, LANE_ALIGN, |_| T::ZERO);
        let (mut tmp_b, stack) =
            stack.make_aligned_with::<T>(self.max_field_dim, LANE_ALIGN, |_| T::ZERO);

        for (fi, dofs) in self.spec.fields().iter().enumerate() {
            let base = self.field_offsets[fi];

            for (loc, &g) in dofs.iter().enumerate() {
                r_f[base + loc] = r[g];
            }
        }

        match self.mode {
            FieldSplitMode::Additive
            | FieldSplitMode::Schur {
                factor_type: SchurFactorType::Diag,
                ..
            } => {
                for i in 0..k {
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    self.solvers[i].apply_trans(
                        trans,
                        VectorView::from_slice(&r_f[lo..hi]),
                        VectorViewMut::from_slice(&mut z_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }
            }
            FieldSplitMode::Multiplicative
            | FieldSplitMode::Schur {
                factor_type: SchurFactorType::Lower,
                ..
            } => {
                // Transpose of lower triangular is upper triangular with A_{ji}^T.
                for i in (0..k).rev() {
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let rhs_i = &mut tmp_a[..ni];
                    rhs_i.copy_from_slice(&r_f[lo..hi]);

                    for j in (i + 1)..k {
                        if let Some(ref a_ji) = self.off_blocks[j][i] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            spmv_with_executor(
                                a_ji.as_view(),
                                trans,
                                VectorView::from_slice(&z_f[j_lo..j_hi]),
                                VectorViewMut::from_slice(rhs_i),
                                Accum::Add,
                                -T::ONE,
                                exec,
                            )?;
                        }
                    }

                    self.solvers[i].apply_trans(
                        trans,
                        VectorView::from_slice(rhs_i),
                        VectorViewMut::from_slice(&mut z_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }
            }
            FieldSplitMode::Schur {
                factor_type: SchurFactorType::Upper,
                ..
            } => {
                // Transpose of upper triangular is lower triangular with A_{ji}^T.
                for i in 0..k {
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let rhs_i = &mut tmp_a[..ni];
                    rhs_i.copy_from_slice(&r_f[lo..hi]);

                    for j in 0..i {
                        if let Some(ref a_ji) = self.off_blocks[j][i] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            spmv_with_executor(
                                a_ji.as_view(),
                                trans,
                                VectorView::from_slice(&z_f[j_lo..j_hi]),
                                VectorViewMut::from_slice(rhs_i),
                                Accum::Add,
                                -T::ONE,
                                exec,
                            )?;
                        }
                    }

                    self.solvers[i].apply_trans(
                        trans,
                        VectorView::from_slice(rhs_i),
                        VectorViewMut::from_slice(&mut z_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }
            }
            FieldSplitMode::SymmetricMultiplicative
            | FieldSplitMode::Schur {
                factor_type: SchurFactorType::Full,
                ..
            } => {
                // Dual of Full LDU (U^{-1} D^{-1} L^{-1})^T = L^{-T} D^{-T} U^{-T}.
                for i in 0..k {
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let rhs_i = &mut tmp_a[..ni];
                    rhs_i.copy_from_slice(&r_f[lo..hi]);

                    for j in 0..i {
                        if let Some(ref a_ji) = self.off_blocks[j][i] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            spmv_with_executor(
                                a_ji.as_view(),
                                trans,
                                VectorView::from_slice(&y_f[j_lo..j_hi]),
                                VectorViewMut::from_slice(rhs_i),
                                Accum::Add,
                                -T::ONE,
                                exec,
                            )?;
                        }
                    }

                    self.solvers[i].apply_trans(
                        trans,
                        VectorView::from_slice(rhs_i),
                        VectorViewMut::from_slice(&mut y_f[lo..hi]),
                        exec,
                        stack,
                    )?;
                }

                z_f.copy_from_slice(&y_f);

                for i in (0..k - 1).rev() {
                    let lo = self.field_offsets[i];
                    let hi = self.field_offsets[i + 1];
                    let ni = hi - lo;
                    let sum_i = &mut tmp_a[..ni];
                    sum_i.fill(T::ZERO);

                    for j in (i + 1)..k {
                        if let Some(ref a_ji) = self.off_blocks[j][i] {
                            let j_lo = self.field_offsets[j];
                            let j_hi = self.field_offsets[j + 1];
                            spmv_with_executor(
                                a_ji.as_view(),
                                trans,
                                VectorView::from_slice(&z_f[j_lo..j_hi]),
                                VectorViewMut::from_slice(sum_i),
                                Accum::Add,
                                T::ONE,
                                exec,
                            )?;
                        }
                    }

                    let corr_i = &mut tmp_b[..ni];
                    self.solvers[i].apply_trans(
                        trans,
                        VectorView::from_slice(sum_i),
                        VectorViewMut::from_slice(corr_i),
                        exec,
                        stack,
                    )?;

                    for loc in 0..ni {
                        z_f[lo + loc] -= corr_i[loc];
                    }
                }
            }
        }

        for (fi, dofs) in self.spec.fields().iter().enumerate() {
            let base = self.field_offsets[fi];

            for (loc, &g) in dofs.iter().enumerate() {
                z[g] = z_f[base + loc];
            }
        }

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_additive_fields<T: KernelReal>(
    solvers: &[Box<dyn Preconditioner<T> + Send + Sync>],
    offsets: &[usize],
    base_idx: usize,
    r_f: &[T],
    z_f: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let count = solvers.len();

    if count == 0 {
        return Ok(());
    }

    if exec.lanes() <= 1 || count == 1 {
        let base_off = offsets[base_idx];

        for (loc, solver) in solvers.iter().enumerate() {
            let lo = offsets[base_idx + loc];
            let hi = offsets[base_idx + loc + 1];
            let z_lo = lo - base_off;
            let z_hi = hi - base_off;
            solver.apply(
                VectorView::from_slice(&r_f[lo..hi]),
                VectorViewMut::from_slice(&mut z_f[z_lo..z_hi]),
                Executor::Seq,
                stack,
            )?;
        }

        return Ok(());
    }

    let mid = count / 2;
    let (l_solvers, r_solvers) = solvers.split_at(mid);
    let split = offsets[base_idx + mid] - offsets[base_idx];
    let (l_z, r_z) = z_f.split_at_mut(split);

    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| apply_additive_fields(l_solvers, offsets, base_idx, r_f, l_z, le, ls),
        |re, rs| apply_additive_fields(r_solvers, offsets, base_idx + mid, r_f, r_z, re, rs),
    );

    res_l?;
    res_r
}

/// Build the terminal Schur-complement inverse operator according to `approx` and `factor_type`.
#[allow(clippy::too_many_arguments)]
fn build_terminal_schur_solver<T: KernelReal>(
    f_block: &CompressedMat<T, usize>,
    b_block: Option<&CompressedMat<T, usize>>,
    bt_block: Option<&CompressedMat<T, usize>>,
    c_block: &CompressedMat<T, usize>,
    factor_type: SchurFactorType,
    approx: SchurApprox,
    options: &FieldSplitOptions<T>,
    exec: Executor<'_>,
) -> Result<Box<dyn Preconditioner<T> + Send + Sync>, SolveError> {
    match approx {
        SchurApprox::DiagSchur => build_schur_block_solver(
            c_block,
            options.schur_solver,
            factor_type,
            options.positive_diag_schur,
            options.schur_diag_shift,
            exec,
        ),
        SchurApprox::AmgSchur => {
            let amg_kind = match options.schur_solver {
                FieldSolverKind::Amg(opts) => FieldSolverKind::Amg(opts),
                FieldSolverKind::BlockSaAmg {
                    block_size,
                    options: opts,
                } => FieldSolverKind::BlockSaAmg {
                    block_size,
                    options: opts,
                },
                _ => FieldSolverKind::BlockSaAmg {
                    block_size: 1,
                    options: BlockSaAmgOptions::default(),
                },
            };

            build_schur_block_solver(
                c_block,
                amg_kind,
                factor_type,
                options.positive_diag_schur,
                options.schur_diag_shift,
                exec,
            )
        }
        SchurApprox::Lsc | SchurApprox::Bfbt => {
            let (Some(b_mat), Some(bt_mat)) = (b_block, bt_block) else {
                return build_schur_block_solver(
                    c_block,
                    options.schur_solver,
                    factor_type,
                    options.positive_diag_schur,
                    options.schur_diag_shift,
                    exec,
                );
            };

            let n_v = f_block.nrows();
            let n_p = c_block.nrows();

            let inv_q = if let Some(ref q_diag) = options.commutator_diag {
                if q_diag.len() != n_v {
                    return Err(SolveError::DimensionMismatch {
                        expected: (n_v, 1),
                        actual: (q_diag.len(), 1),
                    });
                }

                compute_inv_slice(q_diag, options.min_diag_floor)
            } else {
                compute_inv_diag_abs(f_block, options.min_diag_floor)
            };

            // Form pressure Laplacian L_p = B Q^{-1} B^T (SPD up to constant pressure nullspace).
            let mut lp = spgemm_csr_diag_scaled(b_mat, &inv_q, bt_mat)?;

            // Add stabilization shift if requested or if C has a stabilizing term (e.g. -C in Stokes).
            let shift = if options.schur_diag_shift > 0.0 {
                T::from_f64(options.schur_diag_shift)
            } else {
                T::ZERO
            };

            if shift > T::ZERO {
                lp = lp.add_diag(shift)?;
            }

            // Detect saddle-point sign (typically negative for S = -C - B F^{-1} B^T).
            let want_positive = factor_type == SchurFactorType::Diag && options.positive_diag_schur;
            let sign = if want_positive { T::ONE } else { -T::ONE };

            let lp_solver = build_spd_stabilized_solver(&lp, options.schur_solver, exec)?;

            Ok(Box::new(CommutatorSchurPrecond {
                n_p,
                n_v,
                f_mat: f_block.clone(),
                b_mat: b_mat.clone(),
                bt_mat: bt_mat.clone(),
                inv_q,
                lp_solver,
                sign,
            }))
        }
        SchurApprox::Pcd => {
            let pcd = options.pcd.as_ref().ok_or(SolveError::InvalidOption {
                name: "pcd",
                requirement: "PcdOperators must be provided when SchurApprox::Pcd is selected",
            })?;

            let n_p = c_block.nrows();

            for (label, op) in [
                ("mass_p", &pcd.mass_p),
                ("conv_diff_p", &pcd.conv_diff_p),
                ("laplacian_p", &pcd.laplacian_p),
            ] {
                if op.nrows() != n_p || op.ncols() != n_p {
                    let _ = label;

                    return Err(SolveError::DimensionMismatch {
                        expected: (n_p, n_p),
                        actual: (op.nrows(), op.ncols()),
                    });
                }
            }

            let lap_csr = to_usize_csr(pcd.laplacian_p.as_view())?;
            let mass_csr = to_usize_csr(pcd.mass_p.as_view())?;
            let fp_csr = to_usize_csr(pcd.conv_diff_p.as_view())?;

            let lap_solver = build_spd_stabilized_solver(&lap_csr, pcd.laplacian_solver, exec)?;
            let mass_solver = build_spd_stabilized_solver(&mass_csr, pcd.mass_solver, exec)?;

            let want_positive = factor_type == SchurFactorType::Diag && options.positive_diag_schur;
            let sign = if want_positive { T::ONE } else { -T::ONE };

            Ok(Box::new(PcdSchurPrecond {
                n_p,
                conv_diff_p: fp_csr,
                laplacian_solver: lap_solver,
                mass_solver,
                sign,
            }))
        }
    }
}

/// Build an inner preconditioner on a Schur complement block `S`, automatically handling negative
/// saddle-point signs (e.g. `S = -C - B D^{-1} B^T < 0`) so SPD solvers (`Amg`, `BlockSaAmg`,
/// `SparseCholesky`) always receive a strictly positive-definite matrix.
fn build_schur_block_solver<T: KernelReal>(
    s_mat: &CompressedMat<T, usize>,
    kind: FieldSolverKind,
    factor_type: SchurFactorType,
    positive_diag_schur: bool,
    explicit_shift: f64,
    exec: Executor<'_>,
) -> Result<Box<dyn Preconditioner<T> + Send + Sync>, SolveError> {
    let n = s_mat.nrows();
    let mut diag_sum = 0.0_f64;

    for i in 0..n {
        if let Some(&v) = s_mat.get(i, i) {
            diag_sum += v.to_f64();
        }
    }

    let is_negative_definite = diag_sum < 0.0;
    let want_positive_output = factor_type == SchurFactorType::Diag && positive_diag_schur;

    let (work_mat, output_sign) = if is_negative_definite {
        let pos = csr_neg(s_mat)?;
        let sign = if want_positive_output {
            T::ONE
        } else {
            -T::ONE
        };
        (pos, sign)
    } else {
        (s_mat.clone(), T::ONE)
    };

    let work_mat = if explicit_shift > 0.0 {
        work_mat.add_diag(T::from_f64(explicit_shift))?
    } else {
        work_mat
    };

    let inner = build_spd_stabilized_solver(&work_mat, kind, exec)?;

    if output_sign == T::ONE {
        Ok(inner)
    } else {
        Ok(Box::new(SignedPrecond {
            inner,
            sign: output_sign,
        }))
    }
}

/// Build an inner solver on a (possibly slightly semi-definite, e.g. pure-Neumann pressure
/// Laplacian) SPD matrix, applying minimal diagonal stabilization only if direct factoring fails.
fn build_spd_stabilized_solver<T: KernelReal>(
    mat: &CompressedMat<T, usize>,
    kind: FieldSolverKind,
    exec: Executor<'_>,
) -> Result<Box<dyn Preconditioner<T> + Send + Sync>, SolveError> {
    match build_inner_solver(mat, kind, exec) {
        Ok(solver) => Ok(solver),
        Err(
            SolveError::Numeric(NumericError::NotPositiveDefinite { .. })
            | SolveError::Numeric(NumericError::Singular { .. }),
        ) => {
            let scale = max_abs_diag(mat).max(1.0);

            for &rel in &[1e-10, 1e-8, 1e-6, 1e-4, 1e-2] {
                let shifted = mat.add_diag(T::from_f64(scale * rel))?;

                if let Ok(solver) = build_inner_solver(&shifted, kind, exec) {
                    return Ok(solver);
                }
            }

            let shifted = mat.add_diag(T::from_f64(scale * 1e-1))?;
            build_inner_solver(&shifted, kind, exec)
        }
        Err(other) => Err(other),
    }
}

/// Construct a concrete inner [`Preconditioner<T>`] for a square CSR block according to `kind`.
fn build_inner_solver<T: KernelReal>(
    csr: &CompressedMat<T, usize>,
    kind: FieldSolverKind,
    exec: Executor<'_>,
) -> Result<Box<dyn Preconditioner<T> + Send + Sync>, SolveError> {
    let n = csr.nrows();

    match kind {
        FieldSolverKind::SparseLu(opts) => {
            let csc = csr.to_csc()?;
            let sym_req = SymbolicLu::<usize>::analyze_scratch_req(n, exec);
            let fac_req = SymbolicLu::<usize>::factor_scratch_req_for_dim::<T>(n, exec);
            let mut buf = MemBuffer::new(sym_req.or(fac_req));
            let sym = SymbolicLu::analyze(
                csc.pattern(),
                opts.symbolic,
                exec,
                Scratch::Growable(&mut buf),
            )?;
            let lu = SparseLu::factor(
                csc.as_view(),
                &sym,
                opts.numeric,
                exec,
                Scratch::Growable(&mut buf),
            )?;

            Ok(Box::new(lu))
        }
        FieldSolverKind::SparseCholesky(opts) => {
            let csc = symmetrize_lower_csc(csr)?;
            let chol = factor_cholesky_with_auto_shift(&csc, opts, exec)?;

            Ok(Box::new(CholeskyBlockPrecond { chol, dim: n }))
        }
        FieldSolverKind::Amg(opts) => {
            let f32_csr = to_u32_f32_csr(csr)?;
            let amg = AmgPreconditioner::build_with_options(f32_csr.as_view(), opts)?;

            Ok(Box::new(Fp32AmgPrecond {
                amg,
                _marker: core::marker::PhantomData,
            }))
        }
        FieldSolverKind::BlockSaAmg {
            block_size,
            options,
        } => {
            let bsa = BlockSaAmgPreconditioner::build_from_compressed(
                csr.as_view(),
                block_size,
                None,
                options,
                exec,
            )?;

            Ok(Box::new(bsa))
        }
        FieldSolverKind::NonsymAmg(opts) => {
            let namg = NonsymAmgPreconditioner::setup(csr.as_view(), opts)?;

            Ok(Box::new(namg))
        }
        FieldSolverKind::Ilu0(opts) => {
            let ilu = Ilu0Preconditioner::factor_with_options(csr.as_view(), opts)?;

            Ok(Box::new(ilu))
        }
        FieldSolverKind::Ilut(opts) => {
            let ilut = IlutPreconditioner::factor(csr.as_view(), opts)?;

            Ok(Box::new(ilut))
        }
        FieldSolverKind::Ras(opts) => {
            let ras = RasPreconditioner::setup(csr.as_view(), opts, exec)?;

            Ok(Box::new(ras))
        }
        FieldSolverKind::Jacobi => {
            let jac = JacobiPreconditioner::from_compressed(csr.as_view())?;

            Ok(Box::new(jac))
        }
        FieldSolverKind::Identity => Ok(Box::new(IdentityPreconditioner::new(n))),
    }
}

fn factor_cholesky_with_auto_shift<T: KernelReal>(
    csc: &CompressedMat<T, usize>,
    opts: CholeskyOptions,
    exec: Executor<'_>,
) -> Result<SparseCholesky<T, usize>, SolveError> {
    let n = csc.nrows();

    if n == 0 {
        let sym = SymbolicCholesky::analyze(csc.pattern(), opts, exec, MemStack::new(&mut []))?;
        let mut buf = MemBuffer::new(StackReq::EMPTY);

        return SparseCholesky::factor(csc.as_view(), &sym, exec, &mut buf);
    }

    let sym = SymbolicCholesky::analyze(csc.pattern(), opts, exec, MemStack::new(&mut []))?;
    let mut buf = MemBuffer::new(sym.factor_scratch_req::<T>(exec));

    match SparseCholesky::factor(csc.as_view(), &sym, exec, &mut buf) {
        Ok(chol) => Ok(chol),
        Err(SolveError::Numeric(NumericError::NotPositiveDefinite { .. })) => {
            let scale = max_abs_diag(csc).max(1.0);

            for &rel in &[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1, 1.0] {
                let shifted = csc.add_diag(T::from_f64(scale * rel))?;
                let s2 = SymbolicCholesky::analyze(
                    shifted.pattern(),
                    opts,
                    exec,
                    MemStack::new(&mut []),
                )?;
                let mut b2 = MemBuffer::new(s2.factor_scratch_req::<T>(exec));

                if let Ok(chol) = SparseCholesky::factor(shifted.as_view(), &s2, exec, &mut b2) {
                    return Ok(chol);
                }
            }

            Err(SolveError::not_positive_definite(0))
        }
        Err(other) => Err(other),
    }
}

fn max_abs_diag<T: KernelReal>(mat: &CompressedMat<T, usize>) -> f64 {
    let mut max_d = 0.0_f64;

    for i in 0..mat.nrows() {
        if let Some(&v) = mat.get(i, i) {
            let a = v.to_f64().abs();

            if a > max_d {
                max_d = a;
            }
        }
    }

    max_d
}

fn to_usize_csr<T: KernelReal, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let owned_csr;
    let csr = if view.major() == Major::Row {
        view
    } else {
        owned_csr = view.to_csr()?;
        owned_csr.as_view()
    };

    let ptrs: Vec<usize> = csr.ptrs().iter().map(|p| p.to_usize()).collect();
    let indices: Vec<usize> = csr.indices().iter().map(|c| c.to_usize()).collect();
    let pattern = CompressedPattern::new(Major::Row, csr.nrows(), csr.ncols(), ptrs, indices)?;

    Ok(CompressedMat::from_pattern_and_values(
        pattern,
        csr.values().to_vec(),
    )?)
}

fn to_u32_f32_csr<T: KernelReal>(
    csr: &CompressedMat<T, usize>,
) -> Result<CompressedMat<f32, u32>, SolveError> {
    let n = csr.nrows();
    let ptrs: Result<Vec<u32>, _> = csr
        .pattern()
        .ptrs()
        .iter()
        .map(|&p| u32::try_from(p).map_err(|_| crate::StructureError::IndexOverflow))
        .collect();
    let indices: Result<Vec<u32>, _> = csr
        .pattern()
        .indices()
        .iter()
        .map(|&c| u32::try_from(c).map_err(|_| crate::StructureError::IndexOverflow))
        .collect();
    let values: Vec<f32> = csr.values().iter().map(|&v| v.to_f64() as f32).collect();
    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs?, indices?)?;

    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

fn symmetrize_lower_csc<T: KernelReal>(
    csr: &CompressedMat<T, usize>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let n = csr.nrows();
    let csc = csr.to_csc()?;
    let half = T::from_f64(0.5);

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(csr.nnz());
    let mut values = Vec::with_capacity(csr.nnz());
    ptrs.push(0usize);

    let mut marker = vec![usize::MAX; n];
    let mut acc = vec![T::ZERO; n];
    let mut active = Vec::new();

    for col in 0..n {
        active.clear();

        // Contribution from column `col` of A (A_{row, col} for row >= col).
        let (rows, vals) = csc.as_view().lane(col);

        for (&row, &v) in rows.iter().zip(vals) {
            if row >= col {
                if marker[row] != col {
                    marker[row] = col;
                    active.push(row);
                    acc[row] = if row == col { v } else { half * v };
                } else {
                    acc[row] += if row == col { v } else { half * v };
                }
            }
        }

        // Contribution from row `col` of A (A_{col, row} for row > col).
        let (cols_r, vals_r) = csr.as_view().lane(col);

        for (&row, &v) in cols_r.iter().zip(vals_r) {
            if row > col {
                if marker[row] != col {
                    marker[row] = col;
                    active.push(row);
                    acc[row] = half * v;
                } else {
                    acc[row] += half * v;
                }
            }
        }

        active.sort_unstable();

        for &row in &active {
            let v = acc[row];
            acc[row] = T::ZERO;

            if v != T::ZERO || row == col {
                indices.push(row);
                values.push(v);
            }
        }

        ptrs.push(values.len());
    }

    let pattern = CompressedPattern::new(Major::Col, n, n, ptrs, indices)?;

    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

#[allow(clippy::type_complexity)]
fn extract_field_blocks<T: KernelReal>(
    csr: &CompressedMat<T, usize>,
    spec: &FieldSplitSpec,
) -> Result<
    (
        Vec<CompressedMat<T, usize>>,
        Vec<Vec<Option<CompressedMat<T, usize>>>>,
    ),
    SolveError,
> {
    let n = spec.dim();
    let k = spec.num_fields();

    let mut dof_field = vec![0usize; n];
    let mut dof_local = vec![0usize; n];

    for (fi, dofs) in spec.fields().iter().enumerate() {
        for (loc, &g) in dofs.iter().enumerate() {
            dof_field[g] = fi;
            dof_local[g] = loc;
        }
    }

    let mut ptrs: Vec<Vec<Vec<usize>>> = (0..k)
        .map(|i| {
            let ni = spec.fields()[i].len();
            (0..k)
                .map(|_| {
                    let mut v = Vec::with_capacity(ni + 1);
                    v.push(0);
                    v
                })
                .collect()
        })
        .collect();
    let mut cols: Vec<Vec<Vec<usize>>> = (0..k)
        .map(|_| (0..k).map(|_| Vec::new()).collect())
        .collect();
    let mut vals: Vec<Vec<Vec<T>>> = (0..k)
        .map(|_| (0..k).map(|_| Vec::new()).collect())
        .collect();

    let mut per_field_entries: Vec<Vec<(usize, T)>> = (0..k).map(|_| Vec::new()).collect();

    for (fi, dofs) in spec.fields().iter().enumerate() {
        for &g_row in dofs {
            for buf in &mut per_field_entries {
                buf.clear();
            }

            let (row_cols, row_vals) = csr.as_view().lane(g_row);

            for (&g_col, &val) in row_cols.iter().zip(row_vals) {
                let fj = dof_field[g_col];
                per_field_entries[fj].push((dof_local[g_col], val));
            }

            for fj in 0..k {
                let entries = &mut per_field_entries[fj];
                entries.sort_unstable_by_key(|&(c, _)| c);

                for &(c, v) in entries.iter() {
                    cols[fi][fj].push(c);
                    vals[fi][fj].push(v);
                }

                ptrs[fi][fj].push(cols[fi][fj].len());
            }
        }
    }

    let mut diag_blocks = Vec::with_capacity(k);
    let mut off_blocks: Vec<Vec<Option<CompressedMat<T, usize>>>> =
        (0..k).map(|_| (0..k).map(|_| None).collect()).collect();

    for i in 0..k {
        let ni = spec.fields()[i].len();

        for j in 0..k {
            let nj = spec.fields()[j].len();
            let p = std::mem::take(&mut ptrs[i][j]);
            let c = std::mem::take(&mut cols[i][j]);
            let v = std::mem::take(&mut vals[i][j]);

            if i == j {
                let pat = CompressedPattern::new(Major::Row, ni, nj, p, c)?;
                diag_blocks.push(CompressedMat::from_pattern_and_values(pat, v)?);
            } else if !c.is_empty() {
                let pat = CompressedPattern::new(Major::Row, ni, nj, p, c)?;
                off_blocks[i][j] = Some(CompressedMat::from_pattern_and_values(pat, v)?);
            }
        }
    }

    Ok((diag_blocks, off_blocks))
}

fn compute_inv_diag_signed<T: KernelReal>(mat: &CompressedMat<T, usize>, min_floor: f64) -> Vec<T> {
    let n = mat.nrows();
    let mut raw = vec![T::ZERO; n];
    let mut max_d = T::ZERO;

    for (i, slot) in raw.iter_mut().enumerate() {
        if let Some(&v) = mat.get(i, i) {
            *slot = v;
            let a = v.abs();

            if a > max_d {
                max_d = a;
            }
        }
    }

    let floor = T::from_f64(min_floor).max(T::EPSILON * T::from_f64(64.0)) * max_d.max(T::ONE);

    raw.into_iter()
        .map(|d| {
            let sign = if d < T::ZERO { -T::ONE } else { T::ONE };
            let mag = d.abs().max(floor);
            KernelScalar::div_fast(sign, mag)
        })
        .collect()
}

fn compute_inv_diag_abs<T: KernelReal>(mat: &CompressedMat<T, usize>, min_floor: f64) -> Vec<T> {
    let n = mat.nrows();
    let mut raw = vec![T::ZERO; n];

    for (i, slot) in raw.iter_mut().enumerate() {
        if let Some(&v) = mat.get(i, i) {
            *slot = v.abs();
        }
    }

    compute_inv_slice(&raw, min_floor)
}

fn compute_inv_slice<T: KernelReal>(vals: &[T], min_floor: f64) -> Vec<T> {
    let mut max_d = T::ZERO;

    for &v in vals {
        let a = v.abs();

        if a > max_d {
            max_d = a;
        }
    }

    let floor = T::from_f64(min_floor).max(T::EPSILON * T::from_f64(64.0)) * max_d.max(T::ONE);

    vals.iter()
        .map(|&v| KernelScalar::div_fast(T::ONE, v.abs().max(floor)))
        .collect()
}

/// Sparse CSR product `A * diag(scale) * B`.
fn spgemm_csr_diag_scaled<T: KernelReal>(
    a: &CompressedMat<T, usize>,
    scale: &[T],
    b: &CompressedMat<T, usize>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let m = a.nrows();
    let n = b.ncols();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut cols = Vec::with_capacity(m.saturating_mul(8));
    let mut vals = Vec::with_capacity(m.saturating_mul(8));
    ptrs.push(0usize);

    let mut marker = vec![usize::MAX; n];
    let mut acc = vec![T::ZERO; n];
    let mut active = Vec::new();

    for row in 0..m {
        active.clear();
        let (a_cols, a_vals) = a.as_view().lane(row);

        for (&k, &av) in a_cols.iter().zip(a_vals) {
            let w = av * scale[k];

            if w == T::ZERO {
                continue;
            }

            let (b_cols, b_vals) = b.as_view().lane(k);

            for (&col, &bv) in b_cols.iter().zip(b_vals) {
                if marker[col] != row {
                    marker[col] = row;
                    active.push(col);
                    acc[col] = w * bv;
                } else {
                    acc[col] = Arithmetic::mul_add(w, bv, acc[col]);
                }
            }
        }

        active.sort_unstable();

        for &col in &active {
            let v = acc[col];
            acc[col] = T::ZERO;

            if v != T::ZERO {
                cols.push(col);
                vals.push(v);
            }
        }

        ptrs.push(cols.len());
    }

    let pat = CompressedPattern::new(Major::Row, m, n, ptrs, cols)?;

    Ok(CompressedMat::from_pattern_and_values(pat, vals)?)
}

/// Sparse CSR subtraction `A - B`.
fn csr_sub<T: KernelReal>(
    a: &CompressedMat<T, usize>,
    b: &CompressedMat<T, usize>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let m = a.nrows();
    let n = a.ncols();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut cols = Vec::with_capacity(a.nnz() + b.nnz());
    let mut vals = Vec::with_capacity(a.nnz() + b.nnz());
    ptrs.push(0usize);

    let mut marker = vec![usize::MAX; n];
    let mut acc = vec![T::ZERO; n];
    let mut active = Vec::new();

    for row in 0..m {
        active.clear();
        let (ac, av) = a.as_view().lane(row);

        for (&c, &v) in ac.iter().zip(av) {
            marker[c] = row;
            active.push(c);
            acc[c] = v;
        }

        let (bc, bv) = b.as_view().lane(row);

        for (&c, &v) in bc.iter().zip(bv) {
            if marker[c] != row {
                marker[c] = row;
                active.push(c);
                acc[c] = -v;
            } else {
                acc[c] -= v;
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

    let pat = CompressedPattern::new(Major::Row, m, n, ptrs, cols)?;

    Ok(CompressedMat::from_pattern_and_values(pat, vals)?)
}

/// Sparse CSR negation `-A`.
fn csr_neg<T: KernelReal>(
    a: &CompressedMat<T, usize>,
) -> Result<CompressedMat<T, usize>, SolveError> {
    let vals: Vec<T> = a.values().iter().map(|&v| -v).collect();

    Ok(CompressedMat::from_pattern_and_values(
        a.pattern().clone(),
        vals,
    )?)
}
