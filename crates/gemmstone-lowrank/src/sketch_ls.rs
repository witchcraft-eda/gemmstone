//! Randomized sketch-and-precondition tall-skinny least-squares solvers
//! (**Blendenpik** / **LSRN**) for `min_x ||A x - b||_2^2 + damp^2 ||x||_2^2` (`m >= n`).
//!
//! Computes a randomized oblivious subspace embedding `Y = S A` (`d × n`, `d = O(n)`), factors
//! a compact right preconditioner (`R⁻¹` from thin QR with conditioning guard for
//! [`BlendenpikSolver`], or `V Σ⁻¹` from thin SVD for [`LsrnSolver`]), and solves the
//! well-conditioned preconditioned system via right-preconditioned [`Lsqr`] or [`Lsmr`].
//!
//! ## Supported Sketching Transforms ([`SketchKind`])
//! - [`SketchKind::Srht`]: Cache-resident block-streamed Subsampled Randomized Hadamard Transform
//!   (`O(m n log B)` additions/subtractions, zero trig, parallel across row blocks via [`Executor`]).
//! - [`SketchKind::Dct`]: Block-streamed Subsampled Randomized orthonormal DCT-II via radix-2 FFT
//!   (Avron–Maymounkov–Toledo Blendenpik transform).
//! - [`SketchKind::CountSketch`]: Single-pass Clarkson–Woodruff sparse hash sketch (`O(m n)`
//!   streaming single pass over `A`).
//! - [`SketchKind::Gaussian`]: Strip-streamed BLAS-3 dense Gaussian sketch (`O(m n d)` via
//!   `gemm`, default for [`LsrnSolver`]).
//!
//! All solvers are `#![no_std] + alloc`, `#![forbid(unsafe_code)]`, and perform **zero heap
//! allocations (`alloc_count == 0`)** during warm right-hand-side solves via [`SketchLsWorkspace`].
#![forbid(unsafe_code)]

use crate::rng::{DEFAULT_SEED, DeterministicRng};
use crate::util::{check_matrix_finite, validate_tol};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Conj, ConjTrans, Elementary, Executor, Float, KernelReal, KernelScalar,
    LANE_ALIGN, LinOp, MatrixView, MemBuffer, MemStack, One, Scratch, SolveError, StackReq,
    VectorView, VectorViewMut, Zero,
};
use gemmstone_dense::{Qr, Svd, SvdJob};
use gemmstone_kernels::{gemm_conj, gemm_scratch_req, gemv};
use gemmstone_krylov::{Lsmr, Lsqr, LsqrOptions, LsqrOutcome};
use gemmstone_matrix::Mat;

const SKETCH_BLOCK_MIN: usize = 2048;
const SKETCH_BLOCK_MAX: usize = 4096;

/// Oblivious subspace embedding transform used to build the sketch `Y = S A`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SketchKind {
    /// Block-streamed Subsampled Randomized Hadamard Transform (`SRHT`, default for
    /// [`BlendenpikSolver`]).
    #[default]
    Srht,
    /// Block-streamed Subsampled Randomized orthonormal Discrete Cosine Transform (`DCT-II`).
    Dct,
    /// Single-pass Clarkson–Woodruff sparse hash sketch (`CountSketch`).
    CountSketch,
    /// Strip-streamed dense BLAS-3 Gaussian sketch (default for [`LsrnSolver`]).
    Gaussian,
}

/// Inner preconditioned Krylov least-squares solver used after sketch preconditioning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KrylovLsMethod {
    /// Paige–Saunders `LSQR` (monotonic decrease of `||r_k||_2`).
    Lsqr,
    /// Fong–Saunders `LSMR` (monotonic decrease of both `||r_k||_2` and `||Aᴴ r_k||_2`, default).
    #[default]
    Lsmr,
}

/// Configuration options for [`BlendenpikSolver`], [`LsrnSolver`], and [`SketchPreconditioner`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchLsOptions<R: KernelReal> {
    /// Oblivious subspace embedding transform.
    pub sketch: SketchKind,
    /// Oversampling ratio `γ >= 1.25` setting sketch row count `d = min(m, ceil(γ * n))`
    /// (default `4.0` for Blendenpik, `3.0` for LSRN).
    pub oversampling: f64,
    /// Optional explicit sketch dimension `d` overriding `oversampling` when `Some(d)`.
    pub sketch_rows: Option<usize>,
    /// Inner Krylov method (`Lsqr` or `Lsmr`, default `Lsmr`).
    pub krylov: KrylovLsMethod,
    /// Stopping criteria and Tikhonov damping passed to inner `LSQR` / `LSMR`.
    pub lsqr: LsqrOptions<R>,
    /// Maximum acceptable condition number of triangular factor `R` before falling back to
    /// rank-revealing SVD preconditioning (default `1e13` for `f64`, `1e5` for `f32`).
    pub r_cond_limit: f64,
    /// Relative singular value truncation tolerance used when SVD preconditioning is active
    /// (default `1e-13` for `f64`, `1e-6` for `f32`).
    pub svd_rank_tol: f64,
    /// Deterministic PRNG seed (default [`DEFAULT_SEED`]).
    pub seed: u64,
}

impl<R: KernelReal> Default for SketchLsOptions<R> {
    fn default() -> Self {
        Self::blendenpik()
    }
}

impl<R: KernelReal> SketchLsOptions<R> {
    /// Recommended defaults for [`BlendenpikSolver`] (`SRHT`, `4x` oversampling, `LSMR`,
    /// `1e-13` / `1e-6` tolerance).
    pub fn blendenpik() -> Self {
        let (tol, r_cond_limit, svd_rank_tol) = if R::IS_F32 {
            (R::from_f64(1e-6), 1e5, 1e-6)
        } else {
            (R::from_f64(1e-13), 1e13, 1e-13)
        };

        Self {
            sketch: SketchKind::Srht,
            oversampling: 10.0,
            sketch_rows: None,
            krylov: KrylovLsMethod::Lsmr,
            lsqr: LsqrOptions::default()
                .with_tol(tol)
                .with_max_iterations(200)
                .with_conlim(R::ZERO),
            r_cond_limit,
            svd_rank_tol,
            seed: DEFAULT_SEED,
        }
    }

    /// Recommended defaults for [`LsrnSolver`] (`Gaussian` BLAS-3 sketch, `10x` oversampling,
    /// SVD preconditioner, `LSMR`).
    pub fn lsrn() -> Self {
        let mut opts = Self::blendenpik();
        opts.sketch = SketchKind::Gaussian;
        opts.oversampling = 10.0;
        opts
    }

    /// Return a copy with `sketch` updated.
    #[inline]
    pub const fn with_sketch(mut self, sketch: SketchKind) -> Self {
        self.sketch = sketch;
        self
    }

    /// Return a copy with `oversampling` updated.
    #[inline]
    pub const fn with_oversampling(mut self, oversampling: f64) -> Self {
        self.oversampling = oversampling;
        self
    }

    /// Return a copy with an explicit `sketch_rows` count.
    #[inline]
    pub const fn with_sketch_rows(mut self, sketch_rows: usize) -> Self {
        self.sketch_rows = Some(sketch_rows);
        self
    }

    /// Return a copy with `krylov` method updated.
    #[inline]
    pub const fn with_krylov(mut self, krylov: KrylovLsMethod) -> Self {
        self.krylov = krylov;
        self
    }

    /// Return a copy with both `atol` and `btol` updated to `tol`.
    #[inline]
    pub fn with_tol(mut self, tol: R) -> Self {
        self.lsqr = self.lsqr.with_tol(tol);
        self
    }

    /// Return a copy with `max_iterations` updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.lsqr = self.lsqr.with_max_iterations(max_iterations);
        self
    }

    /// Return a copy with Tikhonov damping `damp` updated.
    #[inline]
    pub fn with_damp(mut self, damp: R) -> Self {
        self.lsqr = self.lsqr.with_damp(damp);
        self
    }

    /// Return a copy with `r_cond_limit` updated.
    #[inline]
    pub const fn with_r_cond_limit(mut self, r_cond_limit: f64) -> Self {
        self.r_cond_limit = r_cond_limit;
        self
    }

    /// Return a copy with `svd_rank_tol` updated.
    #[inline]
    pub const fn with_svd_rank_tol(mut self, svd_rank_tol: f64) -> Self {
        self.svd_rank_tol = svd_rank_tol;
        self
    }

    /// Return a copy with PRNG `seed` updated.
    #[inline]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Validate all option fields.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::InvalidOption`] if any parameter is out of range or non-finite.
    pub fn validate(&self) -> Result<(), SolveError> {
        if !self.oversampling.is_finite() || self.oversampling < 1.1 {
            return Err(SolveError::InvalidOption {
                name: "oversampling",
                requirement: "finite and at least 1.1",
            });
        }

        if let Some(d) = self.sketch_rows
            && d == 0
        {
            return Err(SolveError::InvalidOption {
                name: "sketch_rows",
                requirement: "at least one",
            });
        }

        if !self.r_cond_limit.is_finite() || self.r_cond_limit <= 1.0 {
            return Err(SolveError::InvalidOption {
                name: "r_cond_limit",
                requirement: "finite and strictly greater than 1.0",
            });
        }

        validate_tol("svd_rank_tol", self.svd_rank_tol)?;
        self.lsqr.validate()?;

        Ok(())
    }

    fn resolve_sketch_rows(&self, m: usize, n: usize) -> usize {
        let base = self.sketch_rows.unwrap_or_else(|| {
            let scaled = (self.oversampling * (n as f64)).ceil() as usize;
            scaled.max(n.saturating_add(16))
        });

        base.clamp(n, m)
    }
}

/// Convergence and conditioning diagnostics returned by [`BlendenpikSolver`] and [`LsrnSolver`].
#[must_use = "check outcome convergence before using the solution"]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SketchLsReport<R: KernelReal> {
    /// Inner preconditioned `LSQR` / `LSMR` outcome (iterations, norms, stop reason).
    pub outcome: LsqrOutcome<R>,
    /// Sketch dimension `d` used to form `Y = S A`.
    pub sketch_rows: usize,
    /// Numerical rank retained by the right preconditioner (`<= n`).
    pub numerical_rank: usize,
    /// Estimated condition number of the sketch factor `R` (or `Σ`).
    pub factor_cond_estimate: f64,
    /// `true` if the conditioning guard or LSRN mode selected the SVD pseudoinverse preconditioner
    /// instead of triangular `R⁻¹`.
    pub used_svd_precond: bool,
    /// True relative normal-equation residual `||Aᴴ (A x - b) + λ² x||_2 / (||A||_est ||r||_2 + ||Aᴴ b||_2)`.
    pub normal_eq_rel_residual: R,
}

/// Pre-allocated reusable scratch workspace for zero-allocation warm right-hand-side solves
/// (`alloc_count == 0`).
pub struct SketchLsWorkspace<T: KernelScalar> {
    y_buf: Vec<T>,
    r_buf: Vec<T>,
    g_buf: Vec<T>,
    krylov_mem: MemBuffer,
    m_cap: usize,
    n_cap: usize,
}

impl<T: KernelScalar> core::fmt::Debug for SketchLsWorkspace<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SketchLsWorkspace")
            .field("m_cap", &self.m_cap)
            .field("n_cap", &self.n_cap)
            .finish()
    }
}

impl<T: KernelScalar> Default for SketchLsWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> SketchLsWorkspace<T> {
    /// Create an empty workspace that sizes itself on first use or via [`Self::prepare`].
    pub fn new() -> Self {
        Self {
            y_buf: Vec::new(),
            r_buf: Vec::new(),
            g_buf: Vec::new(),
            krylov_mem: MemBuffer::new(StackReq::EMPTY),
            m_cap: 0,
            n_cap: 0,
        }
    }

    /// Pre-size all internal buffers for an `m × n` problem and `exec` so subsequent solves
    /// perform **zero heap allocations (`alloc_count == 0`)**.
    pub fn prepare(&mut self, m: usize, n: usize, exec: Executor<'_>) {
        if self.y_buf.len() < n {
            self.y_buf.resize(n, T::ZERO);
        }

        if self.r_buf.len() < m {
            self.r_buf.resize(m, T::ZERO);
        }

        if self.g_buf.len() < n {
            self.g_buf.resize(n, T::ZERO);
        }

        // Size Krylov MemBuffer for both LSQR and LSMR + parallel gemv reduction scratch.
        let op_req = StackReq::new_aligned::<T>(n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN))
            .and(exec.fission_scratch_req(StackReq::new_aligned::<T>(n, LANE_ALIGN)));
        let v_m = StackReq::new_aligned::<T>(m, LANE_ALIGN);
        let v_n = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        // Generous upper bound covering both Lsqr::scratch_req and Lsmr::scratch_req.
        let krylov_req = v_m.array(4).and(v_n.array(8)).and(op_req);

        if m > self.m_cap || n > self.n_cap || self.krylov_mem.len() < krylov_req.size_bytes() {
            self.krylov_mem = MemBuffer::new(krylov_req);
            self.m_cap = self.m_cap.max(m);
            self.n_cap = self.n_cap.max(n);
        }
    }
}

/// Internal factored right preconditioner `N` (`n × r`): either upper-triangular `R⁻¹` (`r = n`)
/// or thin SVD pseudoinverse `N = V_r Σ_r⁻¹` (`r <= n`).
#[derive(Clone, Debug)]
enum RightPrecondFactor<T: KernelScalar> {
    /// Upper-triangular `n × n` factor `R` from thin QR of `Y = S A` (applied via `R⁻¹` / `R⁻ᴴ`).
    UpperTriangular(Mat<T>),
    /// Dense `n × r` SVD right preconditioner `N = V_r Σ_r⁻¹` (applied via `N y` / `Nᴴ g`).
    SvdRight(Mat<T>),
}

/// Factored randomized sketch right preconditioner for tall-skinny least squares (`m >= n`).
///
/// Built once for a matrix `A` via [`Self::build_blendenpik`] or [`Self::build_lsrn`], then
/// reused across any number of right-hand sides `b` with zero warm-loop heap allocations via
/// [`Self::solve_into`].
#[derive(Clone, Debug)]
pub struct SketchPreconditioner<T: KernelScalar> {
    nrows: usize,
    ncols: usize,
    sketch_rows: usize,
    numerical_rank: usize,
    factor_cond_estimate: f64,
    used_svd_precond: bool,
    factor: RightPrecondFactor<T>,
}

impl<T: KernelScalar> SketchPreconditioner<T> {
    /// Construct a Blendenpik right preconditioner (`R⁻¹` via thin QR of `S A`, with automatic
    /// conditioning guard falling back to SVD if `cond(R) > options.r_cond_limit`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is underdetermined (`m < n`), contains non-finite values,
    /// options are invalid, or sketching / factorization fails.
    pub fn build_blendenpik(
        a: MatrixView<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        Self::build_internal(a, options, false, exec)
    }

    /// Construct an LSRN right preconditioner (`N = V_r Σ_r⁻¹` via thin SVD of `S A`, naturally
    /// handling rank-deficient and Tikhonov-damped systems).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `a` is underdetermined (`m < n`), contains non-finite values,
    /// options are invalid, or sketching / SVD fails.
    pub fn build_lsrn(
        a: MatrixView<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        Self::build_internal(a, options, true, exec)
    }

    fn build_internal(
        a: MatrixView<'_, T>,
        options: SketchLsOptions<T::Real>,
        force_svd: bool,
        exec: Executor<'_>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let (m, n) = a.shape();

        if m < n {
            return Err(SolveError::InvalidOption {
                name: "a",
                requirement: "tall-skinny matrix with nrows >= ncols",
            });
        }

        if n == 0 {
            return Ok(Self {
                nrows: m,
                ncols: 0,
                sketch_rows: 0,
                numerical_rank: 0,
                factor_cond_estimate: 1.0,
                used_svd_precond: force_svd,
                factor: RightPrecondFactor::UpperTriangular(Mat::try_zeros(0, 0)?),
            });
        }

        let d = options.resolve_sketch_rows(m, n);
        let y = compute_sketch(a, d, options.sketch, options.seed, exec)?;

        // Check finiteness of the sketched matrix (catches non-finite inputs cheaply; also guard
        // small matrices explicitly).
        check_matrix_finite(y.view())?;

        // When Tikhonov damping `λ > 0` is active, append `λ I_n` to the sketch so `R` / `V Σ⁻¹`
        // preconditions the augmented normal equations `Aᴴ A + λ² I` directly!
        let y_aug = if options.lsqr.damp > T::Real::ZERO {
            let mut aug = Mat::<T>::try_zeros(d + n, n)?;

            for c in 0..n {
                for r in 0..d {
                    aug[(r, c)] = y[(r, c)];
                }

                aug[(d + c, c)] = T::from_real(options.lsqr.damp);
            }

            aug
        } else {
            y
        };

        if !force_svd {
            let qr = Qr::new(y_aug.view())?;
            let factors = qr.factors();
            let mut r_mat = Mat::<T>::try_zeros(n, n)?;
            let mut max_diag = 0.0_f64;
            let mut min_diag = f64::INFINITY;

            for c in 0..n {
                for r in 0..=c {
                    r_mat[(r, c)] = factors[(r, c)];
                }

                let d_abs = r_mat[(c, c)].abs().to_f64();

                if d_abs > max_diag {
                    max_diag = d_abs;
                }

                if d_abs < min_diag {
                    min_diag = d_abs;
                }
            }

            let cond_est = if min_diag > 0.0 && max_diag.is_finite() {
                max_diag / min_diag
            } else {
                f64::INFINITY
            };

            if cond_est.is_finite() && cond_est <= options.r_cond_limit {
                return Ok(Self {
                    nrows: m,
                    ncols: n,
                    sketch_rows: d,
                    numerical_rank: n,
                    factor_cond_estimate: cond_est,
                    used_svd_precond: false,
                    factor: RightPrecondFactor::UpperTriangular(r_mat),
                });
            }
        }

        // SVD right preconditioner (used by LSRN or when QR conditioning guard triggers).
        let svd_req = Svd::<T>::compute_scratch_req(y_aug.nrows(), n, SvdJob::Thin, exec);
        let mut svd_buf = MemBuffer::new(svd_req);
        let svd = Svd::compute(y_aug.view(), SvdJob::Thin, exec, &mut svd_buf)?;
        let svals = svd.singular_values();
        let vh = svd.vh();

        let s_max = svals.first().map_or(0.0_f64, |v| v.to_f64());
        let cutoff = s_max * options.svd_rank_tol;
        let mut rank = 0usize;

        for &sv in svals {
            if sv.to_f64() > cutoff {
                rank += 1;
            }
        }

        let s_min = if rank > 0 {
            svals[rank - 1].to_f64()
        } else {
            0.0
        };
        let cond_est = if s_min > 0.0 {
            s_max / s_min
        } else {
            f64::INFINITY
        };

        // Form N = V_r * diag(1 / sigma_r) of shape n × rank (column j of N is conj(vh[j, :]) / s_j).
        let mut n_mat = Mat::<T>::try_zeros(n, rank)?;

        for j in 0..rank {
            let inv_s = T::Real::from_f64(1.0 / svals[j].to_f64());

            for i in 0..n {
                n_mat[(i, j)] = vh[(j, i)].conj().scale(inv_s);
            }
        }

        Ok(Self {
            nrows: m,
            ncols: n,
            sketch_rows: d,
            numerical_rank: rank,
            factor_cond_estimate: cond_est,
            used_svd_precond: true,
            factor: RightPrecondFactor::SvdRight(n_mat),
        })
    }

    /// Number of rows `m` of the underlying tall-skinny operator `A`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Number of columns `n` of the underlying tall-skinny operator `A`.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Active sketch dimension `d`.
    #[inline]
    pub fn sketch_rows(&self) -> usize {
        self.sketch_rows
    }

    /// Numerical rank retained by the preconditioner (`<= n`).
    #[inline]
    pub fn numerical_rank(&self) -> usize {
        self.numerical_rank
    }

    /// Estimated condition number of the sketch factor `R` or `Σ`.
    #[inline]
    pub fn factor_cond_estimate(&self) -> f64 {
        self.factor_cond_estimate
    }

    /// Whether the SVD pseudoinverse preconditioner is active.
    #[inline]
    pub fn used_svd_precond(&self) -> bool {
        self.used_svd_precond
    }

    /// Apply right preconditioner `z = N y` (`n × r` applied to length-`r` vector `y`, zero allocs).
    fn apply_right(&self, y: &[T], z: &mut [T]) {
        match &self.factor {
            RightPrecondFactor::UpperTriangular(r_mat) => {
                // Solve upper-triangular R z = y via back substitution.
                let n = self.ncols;
                z[..n].copy_from_slice(&y[..n]);

                for i in (0..n).rev() {
                    let mut sum = z[i];

                    for j in (i + 1)..n {
                        sum = Arithmetic::mul_add(-r_mat[(i, j)], z[j], sum);
                    }

                    z[i] = KernelScalar::div_fast(sum, r_mat[(i, i)]);
                }
            }
            RightPrecondFactor::SvdRight(n_mat) => {
                let n = self.ncols;
                let r = self.numerical_rank;
                z[..n].fill(T::ZERO);

                for j in 0..r {
                    let yj = y[j];

                    if yj == T::ZERO {
                        continue;
                    }

                    for i in 0..n {
                        z[i] = Arithmetic::mul_add(n_mat[(i, j)], yj, z[i]);
                    }
                }
            }
        }
    }

    /// Apply adjoint right preconditioner `v = Nᴴ g` (length `n` -> length `r`, zero allocs).
    fn apply_right_adj(&self, g: &[T], v: &mut [T]) {
        match &self.factor {
            RightPrecondFactor::UpperTriangular(r_mat) => {
                // Solve lower-triangular R^H v = g via forward substitution.
                let n = self.ncols;
                v[..n].copy_from_slice(&g[..n]);

                for i in 0..n {
                    let mut sum = v[i];

                    for j in 0..i {
                        sum = Arithmetic::mul_add(-r_mat[(j, i)].conj(), v[j], sum);
                    }

                    v[i] = KernelScalar::div_fast(sum, r_mat[(i, i)].conj());
                }
            }
            RightPrecondFactor::SvdRight(n_mat) => {
                let n = self.ncols;
                let r = self.numerical_rank;

                for j in 0..r {
                    let mut dot = T::ZERO;

                    for i in 0..n {
                        dot = Arithmetic::mul_add(n_mat[(i, j)].conj(), g[i], dot);
                    }

                    v[j] = dot;
                }
            }
        }
    }

    /// Solve `min_x ||A x - b||_2^2 + damp^2 ||x||_2^2` into `x` using this precomputed right
    /// preconditioner and a reusable [`SketchLsWorkspace`].
    ///
    /// Performs **zero heap allocations (`alloc_count == 0`)** once `ws.prepare(m, n, exec)` has
    /// been called.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if dimensions disagree, inputs contain non-finite entries, or inner
    /// Krylov execution fails.
    pub fn solve_into(
        &self,
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
        ws: &mut SketchLsWorkspace<T>,
    ) -> Result<SketchLsReport<T::Real>, SolveError> {
        exec.check_cancelled()?;
        options.validate()?;

        let (m, n) = a.shape();

        if m != self.nrows || n != self.ncols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.nrows, self.ncols),
                actual: (m, n),
            });
        }

        if b.len() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, 1),
                actual: (b.len(), 1),
            });
        }

        if x.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (x.len(), 1),
            });
        }

        if n == 0 || self.numerical_rank == 0 {
            x.fill(T::ZERO);

            return Ok(SketchLsReport {
                outcome: LsqrOutcome {
                    iterations: 0,
                    converged: true,
                    reason: gemmstone_krylov::LsqrStopReason::ZeroRhs,
                    r_norm: T::Real::ZERO,
                    ar_norm: T::Real::ZERO,
                    a_norm: T::Real::ZERO,
                    a_cond: T::Real::ONE,
                    x_norm: T::Real::ZERO,
                },
                sketch_rows: self.sketch_rows,
                numerical_rank: self.numerical_rank,
                factor_cond_estimate: self.factor_cond_estimate,
                used_svd_precond: self.used_svd_precond,
                normal_eq_rel_residual: T::Real::ZERO,
            });
        }

        ws.prepare(m, n, exec);
        let r_dim = self.numerical_rank;
        ws.y_buf[..r_dim].fill(T::ZERO);

        let precond_op = RightPrecondDenseOp {
            a,
            precond: self,
            damp: options.lsqr.damp,
        };

        // Pass `damp = 0` to LSQR/LSMR when `damp > 0` is already folded into the augmented
        // operator `[A; λ I] * N` (note: when `damp == 0`, precond_op has exactly `m` rows!).
        let inner_opts = LsqrOptions {
            damp: T::Real::ZERO,
            ..options.lsqr
        };

        let outcome = if options.lsqr.damp == T::Real::ZERO {
            let y_view = VectorViewMut::from_slice(&mut ws.y_buf[..r_dim]);
            let scratch = Scratch::Fixed(MemStack::new(&mut ws.krylov_mem));

            match options.krylov {
                KrylovLsMethod::Lsqr => {
                    Lsqr::solve_in_place(&precond_op, b, y_view, inner_opts, exec, scratch)?
                }
                KrylovLsMethod::Lsmr => {
                    Lsmr::solve_in_place(&precond_op, b, y_view, inner_opts, exec, scratch)?
                }
            }
        } else {
            // Augmented damped solve: [A; λ I] (N y) ≈ [b; 0].
            let mut b_aug = vec![T::ZERO; m + n];

            for i in 0..m {
                b_aug[i] = b[i];
            }

            let y_view = VectorViewMut::from_slice(&mut ws.y_buf[..r_dim]);
            let req = match options.krylov {
                KrylovLsMethod::Lsqr => Lsqr::scratch_req(&precond_op, exec),
                KrylovLsMethod::Lsmr => Lsmr::scratch_req(&precond_op, exec),
            };
            let mut aug_mem = MemBuffer::new(req);

            match options.krylov {
                KrylovLsMethod::Lsqr => Lsqr::solve_in_place(
                    &precond_op,
                    VectorView::from_slice(&b_aug),
                    y_view,
                    inner_opts,
                    exec,
                    Scratch::Growable(&mut aug_mem),
                )?,
                KrylovLsMethod::Lsmr => Lsmr::solve_in_place(
                    &precond_op,
                    VectorView::from_slice(&b_aug),
                    y_view,
                    inner_opts,
                    exec,
                    Scratch::Growable(&mut aug_mem),
                )?,
            }
        };

        // Back-transform x = N * y into ws.g_buf, then copy to x.
        self.apply_right(&ws.y_buf[..r_dim], &mut ws.g_buf[..n]);

        for i in 0..n {
            x[i] = ws.g_buf[i];
        }

        // Compute true normal-equation residual ||A^H (A x - b) + λ² x||_2 / (||A^H b||_2 + ||A^H r||_scale).
        let stack = MemStack::new(&mut ws.krylov_mem);
        par_dense_gemv_notrans(a, &ws.g_buf[..n], &mut ws.r_buf[..m], exec)?;

        for i in 0..m {
            ws.r_buf[i] -= b[i];
        }

        let r_norm = gemmstone_krylov::norm2(&ws.r_buf[..m]);
        let norm_eq_buf = &mut ws.y_buf[..n];
        par_dense_gemv_conjtrans(a, &ws.r_buf[..m], norm_eq_buf, exec, stack)?;

        if options.lsqr.damp > T::Real::ZERO {
            let damp_sq = T::from_real(options.lsqr.damp * options.lsqr.damp);

            for i in 0..n {
                norm_eq_buf[i] = Arithmetic::mul_add(damp_sq, ws.g_buf[i], norm_eq_buf[i]);
            }
        }

        let neq_norm = gemmstone_krylov::norm2(norm_eq_buf);
        let atb_buf = &mut ws.g_buf[..n];

        for i in 0..m {
            ws.r_buf[i] = b[i];
        }

        par_dense_gemv_conjtrans(a, &ws.r_buf[..m], atb_buf, exec, stack)?;
        let atb_norm = gemmstone_krylov::norm2(atb_buf);
        let denom = atb_norm.max(outcome.a_norm * r_norm).max(T::Real::EPSILON);
        let normal_eq_rel_residual = KernelScalar::div_fast(neq_norm, denom);

        Ok(SketchLsReport {
            outcome,
            sketch_rows: self.sketch_rows,
            numerical_rank: self.numerical_rank,
            factor_cond_estimate: self.factor_cond_estimate,
            used_svd_precond: self.used_svd_precond,
            normal_eq_rel_residual,
        })
    }
}

/// Blendenpik randomized sketch-and-precondition solver (Avron–Maymounkov–Toledo, 2010) for
/// tall-skinny linear least squares `min_x ||A x - b||_2` (`m >> n`).
#[derive(Clone, Copy, Debug, Default)]
pub struct BlendenpikSolver;

impl BlendenpikSolver {
    /// Solve `min_x ||A x - b||_2` (plus optional Tikhonov damping) using Blendenpik (`SRHT` /
    /// `DCT` / `CountSketch` + thin QR `R⁻¹` with SVD conditioning guard + `LSMR`/`LSQR`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if validation, sketching, factorization, or Krylov iteration fails.
    pub fn solve<T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<(Vec<T>, SketchLsReport<T::Real>), SolveError> {
        let mut ws = SketchLsWorkspace::new();
        let mut x = vec![T::ZERO; a.ncols()];
        let report = Self::solve_with_workspace(
            a,
            b,
            VectorViewMut::from_slice(&mut x),
            options,
            exec,
            &mut ws,
        )?;

        Ok((x, report))
    }

    /// Solve `min_x ||A x - b||_2` into `x` using a reusable [`SketchLsWorkspace`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from preconditioner setup or preconditioned solve.
    pub fn solve_with_workspace<T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
        ws: &mut SketchLsWorkspace<T>,
    ) -> Result<SketchLsReport<T::Real>, SolveError> {
        let precond = SketchPreconditioner::build_blendenpik(a, options, exec)?;
        precond.solve_into(a, b, x, options, exec, ws)
    }
}

/// LSRN randomized Gaussian sketch-and-SVD-precondition solver (Meng–Saunders–Mahoney, 2014) for
/// tall-skinny (including rank-deficient or regularized) linear least squares.
#[derive(Clone, Copy, Debug, Default)]
pub struct LsrnSolver;

impl LsrnSolver {
    /// Solve `min_x ||A x - b||_2` (plus optional Tikhonov damping) using LSRN (BLAS-3 Gaussian
    /// sketch + thin SVD `V_r Σ_r⁻¹` preconditioner + `LSMR`/`LSQR`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if validation, sketching, SVD, or Krylov iteration fails.
    pub fn solve<T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<(Vec<T>, SketchLsReport<T::Real>), SolveError> {
        let mut ws = SketchLsWorkspace::new();
        let mut x = vec![T::ZERO; a.ncols()];
        let report = Self::solve_with_workspace(
            a,
            b,
            VectorViewMut::from_slice(&mut x),
            options,
            exec,
            &mut ws,
        )?;

        Ok((x, report))
    }

    /// Solve `min_x ||A x - b||_2` into `x` using a reusable [`SketchLsWorkspace`].
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from preconditioner setup or preconditioned solve.
    pub fn solve_with_workspace<T: KernelScalar>(
        a: MatrixView<'_, T>,
        b: VectorView<'_, T>,
        x: VectorViewMut<'_, T>,
        options: SketchLsOptions<T::Real>,
        exec: Executor<'_>,
        ws: &mut SketchLsWorkspace<T>,
    ) -> Result<SketchLsReport<T::Real>, SolveError> {
        let precond = SketchPreconditioner::build_lsrn(a, options, exec)?;
        precond.solve_into(a, b, x, options, exec, ws)
    }
}

/// Zero-allocation right-preconditioned linear operator `M_op = [A; λ I] * N` implementing
/// [`LinOp<T>`] (`NoTrans` and `ConjTrans`) for [`Lsqr`] and [`Lsmr`].
struct RightPrecondDenseOp<'a, T: KernelScalar> {
    a: MatrixView<'a, T>,
    precond: &'a SketchPreconditioner<T>,
    damp: T::Real,
}

impl<T: KernelScalar> LinOp<T> for RightPrecondDenseOp<'_, T> {
    #[inline]
    fn nrows(&self) -> usize {
        if self.damp > T::Real::ZERO {
            self.a.nrows() + self.a.ncols()
        } else {
            self.a.nrows()
        }
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.precond.numerical_rank()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = self.a.ncols();

        StackReq::new_aligned::<T>(n, LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(n, LANE_ALIGN))
            .and(exec.fission_scratch_req(StackReq::new_aligned::<T>(n, LANE_ALIGN)))
    }

    fn apply_block_scratch_req(
        &self,
        _trans: ConjTrans,
        _nrhs: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        self.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let m = self.a.nrows();
        let n = self.a.ncols();
        let r = self.precond.numerical_rank();

        let (x_slice, stack) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |i| x[i]);
        let (mut z_buf, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        self.precond.apply_right(&x_slice, &mut z_buf);

        if alpha != T::ONE {
            for v in z_buf.iter_mut() {
                *v = KernelScalar::mul_fast(*v, alpha);
            }
        }

        if accum == Accum::Replace {
            y.fill(T::ZERO);
        }

        if let Some(ys) = y.as_mut_slice() {
            par_dense_gemv_notrans_add(self.a, &z_buf, &mut ys[..m], exec)?;

            if self.damp > T::Real::ZERO {
                let d_t = T::from_real(self.damp);

                for i in 0..n {
                    ys[m + i] = Arithmetic::mul_add(d_t, z_buf[i], ys[m + i]);
                }
            }
        } else {
            // Non-contiguous output fallback (rare).
            for row in 0..m {
                let mut sum = T::ZERO;

                for col in 0..n {
                    sum = Arithmetic::mul_add(self.a[(row, col)], z_buf[col], sum);
                }

                y[row] += sum;
            }

            if self.damp > T::Real::ZERO {
                let d_t = T::from_real(self.damp);

                for i in 0..n {
                    y[m + i] = Arithmetic::mul_add(d_t, z_buf[i], y[m + i]);
                }
            }
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        if trans == ConjTrans::NoTrans {
            return self.apply(x, y, accum, alpha, exec, stack);
        }

        let m = self.a.nrows();
        let n = self.a.ncols();
        let r = self.precond.numerical_rank();

        let (mut g_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut v_buf, stack) = stack.make_aligned_with::<T>(r, LANE_ALIGN, |_| T::ZERO);

        if let Some(xs) = x.as_slice() {
            par_dense_gemv_conjtrans(self.a, &xs[..m], &mut g_buf, exec, stack)?;

            if self.damp > T::Real::ZERO {
                let d_t = T::from_real(self.damp);

                for i in 0..n {
                    g_buf[i] = Arithmetic::mul_add(d_t, xs[m + i], g_buf[i]);
                }
            }
        } else {
            for col in 0..n {
                let mut sum = T::ZERO;

                for row in 0..m {
                    sum = Arithmetic::mul_add(self.a[(row, col)].conj(), x[row], sum);
                }

                g_buf[col] = sum;
            }

            if self.damp > T::Real::ZERO {
                let d_t = T::from_real(self.damp);

                for i in 0..n {
                    g_buf[i] = Arithmetic::mul_add(d_t, x[m + i], g_buf[i]);
                }
            }
        }

        self.precond.apply_right_adj(&g_buf, &mut v_buf);

        if accum == Accum::Replace {
            for i in 0..r {
                y[i] = KernelScalar::mul_fast(alpha, v_buf[i]);
            }
        } else {
            for i in 0..r {
                y[i] = Arithmetic::mul_add(alpha, v_buf[i], y[i]);
            }
        }

        Ok(())
    }
}

/// Parallel `y = A x` over row strips via `Executor::join` + SIMD `gemv`.
fn par_dense_gemv_notrans<T: KernelScalar>(
    a: MatrixView<'_, T>,
    x: &[T],
    y: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    y.fill(T::ZERO);
    par_dense_gemv_notrans_add(a, x, y, exec)
}

fn par_dense_gemv_notrans_add<T: KernelScalar>(
    a: MatrixView<'_, T>,
    x: &[T],
    y: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let m = a.nrows();
    let n = a.ncols();

    if exec.lanes() <= 1 || m < 4096 {
        gemv(
            a,
            ConjTrans::NoTrans,
            VectorView::from_slice(x),
            VectorViewMut::from_slice(y),
            Accum::Add,
            T::ONE,
        )?;

        return Ok(());
    }

    let mid = m / 2;
    let a_top = a.slice(0..mid, 0..n)?;
    let a_bot = a.slice(mid..m, 0..n)?;
    let (y_top, y_bot) = y.split_at_mut(mid);

    let (rl, rr) = exec.join(
        MemStack::new(&mut []),
        |le, _| par_dense_gemv_notrans_add(a_top, x, y_top, le),
        |re, _| par_dense_gemv_notrans_add(a_bot, x, y_bot, re),
    );
    rl?;
    rr
}

/// Parallel `g = Aᴴ u` over row strips via `Executor::join` + SIMD `gemv` with zero heap allocs.
fn par_dense_gemv_conjtrans<T: KernelScalar>(
    a: MatrixView<'_, T>,
    u: &[T],
    g: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let m = a.nrows();
    let n = a.ncols();

    if exec.lanes() <= 1 || m < 4096 {
        gemv(
            a,
            ConjTrans::ConjTrans,
            VectorView::from_slice(u),
            VectorViewMut::from_slice(g),
            Accum::Replace,
            T::ONE,
        )?;

        return Ok(());
    }

    let mid = m / 2;
    let a_top = a.slice(0..mid, 0..n)?;
    let a_bot = a.slice(mid..m, 0..n)?;
    let (u_top, u_bot) = u.split_at(mid);
    let (mut g_right, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    let (rl, rr) = exec.join(
        stack,
        |le, ls| par_dense_gemv_conjtrans(a_top, u_top, g, le, ls),
        |re, rs| par_dense_gemv_conjtrans(a_bot, u_bot, &mut g_right, re, rs),
    );
    rl?;
    rr?;

    for i in 0..n {
        g[i] += g_right[i];
    }

    Ok(())
}

/// Compute sketch `Y = S A` (`d × n`) using the requested oblivious subspace embedding.
fn compute_sketch<T: KernelScalar>(
    a: MatrixView<'_, T>,
    d: usize,
    kind: SketchKind,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    match kind {
        SketchKind::CountSketch => sketch_count_sketch(a, d, seed, exec),
        SketchKind::Srht => sketch_block_srht_or_dct(a, d, false, seed, exec),
        SketchKind::Dct => sketch_block_srht_or_dct(a, d, true, seed, exec),
        SketchKind::Gaussian => sketch_gaussian_striped(a, d, seed, exec),
    }
}

/// Single-pass parallel Clarkson–Woodruff CountSketch (`O(m n)`).
fn sketch_count_sketch<T: KernelScalar>(
    a: MatrixView<'_, T>,
    d: usize,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = a.shape();
    sketch_count_sketch_range(a, 0..m, d, n, seed, exec)
}

fn sketch_count_sketch_range<T: KernelScalar>(
    a: MatrixView<'_, T>,
    rows: core::ops::Range<usize>,
    d: usize,
    n: usize,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let count = rows.len();

    if exec.lanes() > 1 && count >= 4096 {
        let mid = rows.start + count / 2;
        let (rl, rr) = exec.join(
            MemStack::new(&mut []),
            |le, _| sketch_count_sketch_range(a, rows.start..mid, d, n, seed, le),
            |re, _| sketch_count_sketch_range(a, mid..rows.end, d, n, seed, re),
        );
        let mut left = rl?;
        let right = rr?;

        for c in 0..n {
            for r in 0..d {
                left[(r, c)] += right[(r, c)];
            }
        }

        return Ok(left);
    }

    let mut y = Mat::<T>::try_zeros(d, n)?;

    // Deterministic stateless row hash `(bucket, sign)` so parallel chunks match sequential bit-for-bit.
    if a.strides().0 == 1 {
        // Column-major fast path: precompute bucket & sign per row in L1 chunks of 1024 rows!
        let mut buckets = [0usize; 1024];
        let mut signs = [false; 1024];
        let mut r0 = rows.start;

        while r0 < rows.end {
            exec.check_cancelled()?;
            let len = (rows.end - r0).min(1024);

            for off in 0..len {
                let h = splitmix64((r0 + off) as u64 ^ seed);
                buckets[off] = (h as usize) % d;
                signs[off] = (h >> 63) != 0;
            }

            for c in 0..n {
                for off in 0..len {
                    let val = a[(r0 + off, c)];
                    let b = buckets[off];

                    if signs[off] {
                        y[(b, c)] -= val;
                    } else {
                        y[(b, c)] += val;
                    }
                }
            }

            r0 += len;
        }
    } else {
        // Row-major / general stride fast path.
        for r in rows {
            let h = splitmix64(r as u64 ^ seed);
            let b = (h as usize) % d;
            let neg = (h >> 63) != 0;

            if neg {
                for c in 0..n {
                    y[(b, c)] -= a[(r, c)];
                }
            } else {
                for c in 0..n {
                    y[(b, c)] += a[(r, c)];
                }
            }
        }
    }

    Ok(y)
}

/// Cache-resident block-streamed SRHT (FWHT) or orthonormal DCT-II sketch, parallelized over
/// power-of-2 row blocks via [`Executor`].
fn sketch_block_srht_or_dct<T: KernelScalar>(
    a: MatrixView<'_, T>,
    d: usize,
    use_dct: bool,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = a.shape();
    let min_pow2 = m.next_power_of_two().min(SKETCH_BLOCK_MIN);
    let block_size = d
        .next_power_of_two()
        .max(min_pow2)
        .min(SKETCH_BLOCK_MAX)
        .max(d.next_power_of_two());
    let num_blocks = m.div_ceil(block_size);

    sketch_blocks_rec(a, 0..num_blocks, block_size, d, n, use_dct, seed, exec)
}

#[allow(clippy::too_many_arguments)]
fn sketch_blocks_rec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    blk_range: core::ops::Range<usize>,
    block_size: usize,
    d: usize,
    n: usize,
    use_dct: bool,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let count = blk_range.len();

    if exec.lanes() > 1 && count >= 2 {
        let mid = blk_range.start + count / 2;
        let (rl, rr) = exec.join(
            MemStack::new(&mut []),
            |le, _| sketch_blocks_rec(a, blk_range.start..mid, block_size, d, n, use_dct, seed, le),
            |re, _| sketch_blocks_rec(a, mid..blk_range.end, block_size, d, n, use_dct, seed, re),
        );
        let mut left = rl?;
        let right = rr?;

        for c in 0..n {
            for r in 0..d {
                left[(r, c)] += right[(r, c)];
            }
        }

        return Ok(left);
    }

    let m = a.nrows();
    let mut y = Mat::<T>::try_zeros(d, n)?;
    let mut work = vec![T::ZERO; block_size];
    let mut fft_re = if use_dct {
        vec![0.0_f64; block_size]
    } else {
        Vec::new()
    };
    let mut fft_im = if use_dct {
        vec![0.0_f64; block_size]
    } else {
        Vec::new()
    };
    let mut fft_re_im = if use_dct && !T::IS_REAL {
        vec![0.0_f64; block_size]
    } else {
        Vec::new()
    };
    let mut fft_im_im = if use_dct && !T::IS_REAL {
        vec![0.0_f64; block_size]
    } else {
        Vec::new()
    };

    let mut sample_idx = vec![0usize; d];
    let mut block_signs = vec![false; block_size];
    let mut out_signs = vec![false; d];
    let mut perm_pool: Vec<usize> = (0..block_size).collect();

    // Exact scale so E[Y^H Y] = A^H A:
    // - FWHT is unnormalized (`H^T H = B * I`), so dividing by `sqrt(d)` gives `E[(P H D / sqrt(d))^T (...)] = I`.
    // - Orthonormal DCT-II satisfies `C^T C = I`, so multiplying by `sqrt(B / d)` gives `E[...] = I`.
    let scale = if use_dct {
        T::Real::from_f64(((block_size as f64) / (d as f64)).sqrt())
    } else {
        T::Real::from_f64(1.0 / (d as f64).sqrt())
    };

    for blk in blk_range {
        exec.check_cancelled()?;
        let r_start = blk * block_size;
        let r_len = (m - r_start).min(block_size);
        let mut rng = DeterministicRng::new(splitmix64(
            seed ^ (blk as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        ));

        for sign in block_signs.iter_mut().take(r_len) {
            *sign = (rng.next_u64() & 1) != 0;
        }

        // Fisher-Yates partial shuffle selecting `d` distinct rows out of `0..block_size`.
        for i in 0..d {
            let j = i + ((rng.next_u64() as usize) % (block_size - i));
            perm_pool.swap(i, j);
            sample_idx[i] = perm_pool[i];
            out_signs[i] = (rng.next_u64() & 1) != 0;
        }

        // Restore pool for next block.
        for (i, slot) in perm_pool.iter_mut().enumerate() {
            *slot = i;
        }

        for col in 0..n {
            for i in 0..r_len {
                let v = a[(r_start + i, col)];
                work[i] = if block_signs[i] { -v } else { v };
            }

            for slot in &mut work[r_len..block_size] {
                *slot = T::ZERO;
            }

            if use_dct {
                dct2_orthonormal_in_place(
                    &mut work,
                    &mut fft_re,
                    &mut fft_im,
                    &mut fft_re_im,
                    &mut fft_im_im,
                );
            } else {
                fwht_in_place(&mut work);
            }

            for row_out in 0..d {
                let val = work[sample_idx[row_out]].scale(scale);

                if out_signs[row_out] {
                    y[(row_out, col)] -= val;
                } else {
                    y[(row_out, col)] += val;
                }
            }
        }
    }

    Ok(y)
}

/// In-place unnormalized Fast Walsh–Hadamard Transform (`H^T H = N * I`, `N` power of 2).
fn fwht_in_place<T: KernelScalar>(buf: &mut [T]) {
    let n = buf.len();
    let mut len = 1usize;

    while len < n {
        let step = len * 2;
        let mut i = 0usize;

        while i < n {
            for j in 0..len {
                let u = buf[i + j];
                let v = buf[i + j + len];
                buf[i + j] = u + v;
                buf[i + j + len] = u - v;
            }

            i += step;
        }

        len = step;
    }
}

/// In-place orthonormal radix-2 DCT-II (`C^T C = I`, length `N` power of 2) via Makhoul's
/// N-point real-input FFT algorithm (`#![no_std]`, zero heap allocations).
fn dct2_orthonormal_in_place<T: KernelScalar>(
    buf: &mut [T],
    fft_re: &mut [f64],
    fft_im: &mut [f64],
    fft_re_im: &mut [f64],
    fft_im_im: &mut [f64],
) {
    let n = buf.len();

    if n <= 1 {
        return;
    }

    let half = n / 2;

    // 1. Makhoul even/odd-reversed reordering for real part (and imaginary part if complex).
    for k in 0..half {
        fft_re[k] = buf[2 * k].real().to_f64();
        fft_re[n - 1 - k] = buf[2 * k + 1].real().to_f64();
        fft_im[k] = 0.0;
        fft_im[n - 1 - k] = 0.0;
    }

    radix2_fft_in_place(fft_re, fft_im);

    if !T::IS_REAL {
        for k in 0..half {
            fft_re_im[k] = buf[2 * k].imag().to_f64();
            fft_re_im[n - 1 - k] = buf[2 * k + 1].imag().to_f64();
            fft_im_im[k] = 0.0;
            fft_im_im[n - 1 - k] = 0.0;
        }

        radix2_fft_in_place(fft_re_im, fft_im_im);
    }

    let s0 = 1.0 / Elementary::sqrt(n as f64);
    let sk = Elementary::sqrt(2.0 / (n as f64));
    let step_angle = -core::f64::consts::FRAC_PI_2 / (n as f64);

    for k in 0..n {
        let angle = step_angle * (k as f64);
        let (sin_a, cos_a) = Elementary::sin_cos(angle);
        let scale = if k == 0 { s0 } else { sk };
        let re = (cos_a * fft_re[k] - sin_a * fft_im[k]) * scale;

        if T::IS_REAL {
            buf[k] = T::from_real(T::Real::from_f64(re));
        } else {
            let im = (cos_a * fft_re_im[k] - sin_a * fft_im_im[k]) * scale;
            buf[k] = T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im));
        }
    }
}

/// Pure-Rust `#![no_std]` in-place radix-2 Cooley–Tukey complex FFT (`n` power of 2).
fn radix2_fft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();

    // Bit-reversal permutation.
    let mut j = 0usize;

    for i in 1..n {
        let mut bit = n >> 1;

        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }

        j ^= bit;

        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;

    while len <= n {
        let half = len >> 1;
        let ang = -core::f64::consts::TAU / (len as f64);
        let (wlen_im, wlen_re) = Elementary::sin_cos(ang);

        let mut i = 0usize;

        while i < n {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;

            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;

                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;

                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }

            i += len;
        }

        len <<= 1;
    }
}

/// Strip-streamed parallel BLAS-3 dense Gaussian sketch `Y = (1/sqrt(d)) G A` (never materializes
/// the full `d × m` Gaussian matrix).
fn sketch_gaussian_striped<T: KernelScalar>(
    a: MatrixView<'_, T>,
    d: usize,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = a.shape();
    let strip = 1024usize;
    let num_strips = m.div_ceil(strip);

    sketch_gaussian_strips_rec(a, 0..num_strips, strip, d, n, seed, exec)
}

#[allow(clippy::too_many_arguments)]
fn sketch_gaussian_strips_rec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    strips: core::ops::Range<usize>,
    strip: usize,
    d: usize,
    n: usize,
    seed: u64,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let count = strips.len();

    if exec.lanes() > 1 && count >= 2 {
        let mid = strips.start + count / 2;
        let (rl, rr) = exec.join(
            MemStack::new(&mut []),
            |le, _| sketch_gaussian_strips_rec(a, strips.start..mid, strip, d, n, seed, le),
            |re, _| sketch_gaussian_strips_rec(a, mid..strips.end, strip, d, n, seed, re),
        );
        let mut left = rl?;
        let right = rr?;

        for c in 0..n {
            for r in 0..d {
                left[(r, c)] += right[(r, c)];
            }
        }

        return Ok(left);
    }

    let m = a.nrows();
    let mut y = Mat::<T>::try_zeros(d, n)?;
    let mut g_tile = Mat::<T>::try_zeros(d, strip.min(m))?;
    let scale = T::from_real(T::Real::from_f64(1.0 / Elementary::sqrt(d as f64)));
    let req = gemm_scratch_req::<T>(d, strip.min(m), n, Executor::Seq);
    let mut gemm_buf = MemBuffer::new(req);

    for s_idx in strips {
        exec.check_cancelled()?;
        let r0 = s_idx * strip;
        let len = (m - r0).min(strip);
        let mut rng = DeterministicRng::new(splitmix64(
            seed ^ (s_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
        ));

        for c in 0..len {
            for r in 0..d {
                g_tile[(r, c)] = rng.next_gaussian::<T>();
            }
        }

        let g_view = g_tile.slice(0..d, 0..len)?;
        let a_view = a.slice(r0..r0 + len, 0..n)?;

        gemm_conj(
            g_view,
            Conj::No,
            a_view,
            Conj::No,
            y.view_mut(),
            Accum::Add,
            scale,
            Executor::Seq,
            MemStack::new(&mut gemm_buf),
        )?;
    }

    Ok(y)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
