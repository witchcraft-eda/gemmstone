//! Multi-eigenpair matrix-free Krylov eigensolvers:
//!
//! - [`thick_restart_lanczos`]: Wu–Simon Thick-Restart Lanczos with full two-pass DGKS
//!   reorthogonalization for real symmetric and complex Hermitian [`LinOp<T>`] operators.
//! - [`thick_restart_lanczos_generalized`]: $M$-orthogonal Thick-Restart Lanczos for generalized
//!   symmetric/Hermitian pencils $A x = \lambda M x$ ($M$ SPD/HPD), supporting both standard
//!   ($M^{-1} A$) and shift-invert ($(A - \sigma M)^{-1} M$) modes.
//! - [`implicitly_restarted_arnoldi`]: Krylov–Schur implicitly restarted Arnoldi for general
//!   non-symmetric / non-Hermitian real and complex [`LinOp<T>`] operators.
//! - [`implicitly_restarted_arnoldi_generalized`]: Krylov–Schur implicitly restarted Arnoldi for
//!   general real and complex matrix pencils $A x = \lambda B x$ in standard ($B^{-1} A$) and
//!   shift-invert ($(A - \sigma B)^{-1} B$) modes.
//!
//! All solvers operate purely through [`LinOp::apply`] (no matrix entries required) and compose
//! directly with operator combinators such as [`gemmstone_core::ShiftedOp`] and
//! [`gemmstone_core::FnLinOp`].

use crate::{
    MaxGain, check_hermitian_positive, inner_product as dot_conj, inner_product_scaled_with_norms,
    norm2 as vec_norm2,
};
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Complex, Elementary, Executor, Float, Givens, KernelReal, KernelScalar,
    LinOp, Magnitude, MemBuffer, MemStack, One, SolveError, VectorView, VectorViewMut, Zero,
    lanv2_real_canonical,
};
use gemmstone_matrix::Mat;

/// Spectral selection target for [`thick_restart_lanczos`] and [`implicitly_restarted_arnoldi`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EigenWhich {
    /// Eigenvalues with largest magnitude `|λ|` (ARPACK `LM`).
    #[default]
    LargestMagnitude,
    /// Eigenvalues with smallest magnitude `|λ|` (ARPACK `SM`).
    SmallestMagnitude,
    /// Eigenvalues with largest real part `Re(λ)` (ARPACK `LR`).
    LargestReal,
    /// Eigenvalues with smallest real part `Re(λ)` (ARPACK `SR`).
    SmallestReal,
    /// Largest algebraic real eigenvalues (ARPACK `LA`; equivalent to `LargestReal`).
    LargestAlgebraic,
    /// Smallest algebraic real eigenvalues (ARPACK `SA`; equivalent to `SmallestReal`).
    SmallestAlgebraic,
}

/// Configuration for [`thick_restart_lanczos`] and [`implicitly_restarted_arnoldi`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SparseEigenOptions<R: KernelReal> {
    /// Number of wanted eigenpairs (`1 <= nev <= n`).
    pub nev: usize,
    /// Krylov subspace dimension `m` (`0` selects an automatic dimension `min(n, max(2*nev + 2, 20))`).
    pub ncv: usize,
    /// Maximum number of restart cycles.
    pub max_restarts: usize,
    /// Relative residual tolerance: converge when `||A u - λ u||_2 <= tol * max(|λ|, ||H||_F, 1)`.
    pub tol: R,
    /// Which part of the spectrum to compute.
    pub which: EigenWhich,
}

impl<R: KernelReal> Default for SparseEigenOptions<R> {
    fn default() -> Self {
        Self::new(6)
    }
}

impl<R: KernelReal> SparseEigenOptions<R> {
    /// Create default options requesting `nev` eigenpairs.
    #[inline]
    pub fn new(nev: usize) -> Self {
        Self {
            nev,
            ncv: 0,
            max_restarts: 300,
            tol: R::EPSILON.sqrt(),
            which: EigenWhich::LargestMagnitude,
        }
    }

    /// Return a copy with `nev` updated.
    #[inline]
    pub fn with_nev(mut self, nev: usize) -> Self {
        self.nev = nev;
        self
    }

    /// Return a copy with Krylov subspace dimension `ncv` updated (`0` for auto).
    #[inline]
    pub fn with_ncv(mut self, ncv: usize) -> Self {
        self.ncv = ncv;
        self
    }

    /// Return a copy with `max_restarts` updated.
    #[inline]
    pub fn with_max_restarts(mut self, max_restarts: usize) -> Self {
        self.max_restarts = max_restarts;
        self
    }

    /// Return a copy with convergence tolerance `tol` updated.
    #[inline]
    pub fn with_tol(mut self, tol: R) -> Self {
        self.tol = tol;
        self
    }

    /// Return a copy with spectral target `which` updated.
    #[inline]
    pub fn with_which(mut self, which: EigenWhich) -> Self {
        self.which = which;
        self
    }

    fn validate_and_choose_ncv(&self, n: usize) -> Result<usize, SolveError> {
        if n == 0 {
            return Err(SolveError::InvalidOption {
                name: "dim",
                requirement: "at least one",
            });
        }
        if self.nev == 0 || self.nev > n {
            return Err(SolveError::InvalidOption {
                name: "nev",
                requirement: "between 1 and operator dimension",
            });
        }
        if !self.tol.is_finite() || self.tol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and nonnegative",
            });
        }

        let m = if self.ncv == 0 {
            n.min((2 * self.nev + 2).max(20))
        } else {
            if self.ncv < self.nev || (self.nev < n && self.ncv <= self.nev) {
                return Err(SolveError::InvalidOption {
                    name: "ncv",
                    requirement: "greater than nev (or equal to operator dimension)",
                });
            }
            self.ncv.min(n)
        };

        Ok(m)
    }
}

/// Converged (or best-available) eigenpairs from [`thick_restart_lanczos`].
#[derive(Clone, Debug)]
pub struct SymmetricEigenResult<T: KernelScalar> {
    /// Real eigenvalues ordered according to [`SparseEigenOptions::which`].
    pub eigenvalues: Vec<T::Real>,
    /// `n × nev` matrix whose columns are orthonormal eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: Mat<T>,
    /// True Euclidean residual norms `||A v_j - λ_j v_j||_2` for each returned eigenpair.
    pub residuals: Vec<T::Real>,
    /// Number of returned eigenpairs meeting the requested residual tolerance.
    pub converged: usize,
    /// Number of restart cycles executed.
    pub restarts: usize,
}

impl<T: KernelScalar> SymmetricEigenResult<T> {
    /// Returns `true` if all requested eigenpairs met the tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        self.converged >= self.eigenvalues.len()
    }
}

/// Converged (or best-available) eigenpairs from [`implicitly_restarted_arnoldi`].
#[derive(Clone, Debug)]
pub struct UnsymmetricEigenResult<T: KernelScalar> {
    /// Complex eigenvalues ordered according to [`SparseEigenOptions::which`].
    pub eigenvalues: Vec<Complex<T::Real>>,
    /// `n × nev` matrix whose columns are unit-norm right eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: Mat<Complex<T::Real>>,
    /// True Euclidean residual norms `||A u_j - λ_j u_j||_2` for each returned eigenpair.
    pub residuals: Vec<T::Real>,
    /// Number of returned eigenpairs meeting the requested residual tolerance.
    pub converged: usize,
    /// Number of restart cycles executed.
    pub restarts: usize,
}

impl<T: KernelScalar> UnsymmetricEigenResult<T> {
    /// Returns `true` if all requested eigenpairs met the tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        self.converged >= self.eigenvalues.len()
    }
}

/// Deterministic SplitMix64 generator for reproducible starting and invariant-subspace vectors.
struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn fill_scalar<T: KernelScalar>(&mut self, dst: &mut [T]) {
        for slot in dst.iter_mut() {
            let re = T::Real::from_f64(self.next_unit_f64());
            if T::IS_REAL {
                *slot = T::from_real(re);
            } else {
                let im = T::Real::from_f64(self.next_unit_f64());
                *slot = T::from_real_imag(re, im);
            }
        }
    }
}

/// Draw a deterministic unit vector orthogonal to `v_basis[0..cols * n]` via two-pass DGKS MGS.
/// Returns `Ok(false)` if no nonzero orthogonal component exists (full space already spanned).
fn generate_orthogonal_unit<T: KernelScalar>(
    v_basis: &[T],
    n: usize,
    cols: usize,
    dst: &mut [T],
    rng: &mut DetRng,
) -> Result<bool, SolveError> {
    let eps = T::Real::EPSILON;

    for _attempt in 0..4 {
        rng.fill_scalar(dst);
        let init_norm = vec_norm2(dst);
        if init_norm == T::Real::ZERO {
            continue;
        }

        for _pass in 0..2 {
            for i in 0..cols {
                let vi = &v_basis[i * n..(i + 1) * n];
                let proj = dot_conj(vi, dst)?;
                let neg_proj = -proj;
                for r in 0..n {
                    dst[r] = Arithmetic::mul_add(neg_proj, vi[r], dst[r]);
                }
            }
        }

        let rem = vec_norm2(dst);
        if rem > eps * init_norm * T::Real::from_f64(16.0) {
            let inv = KernelScalar::div_fast(T::Real::ONE, rem);
            for slot in dst.iter_mut() {
                *slot = slot.scale(inv);
            }
            return Ok(true);
        }
    }

    Ok(false)
}

fn initialize_start_vector<T: KernelScalar>(
    v0: Option<VectorView<'_, T>>,
    n: usize,
    dst: &mut [T],
    rng: &mut DetRng,
) -> Result<(), SolveError> {
    if let Some(v) = v0 {
        if v.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (v.len(), 1),
            });
        }
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = v[i];
        }
        let norm = vec_norm2(dst);
        if !norm.is_finite() || dst.iter().any(|x| !x.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        if norm == T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "v0",
                requirement: "nonzero initial vector",
            });
        }
        let inv = KernelScalar::div_fast(T::Real::ONE, norm);
        for slot in dst.iter_mut() {
            *slot = slot.scale(inv);
        }
    } else {
        rng.fill_scalar(dst);
        let norm = vec_norm2(dst);
        let inv = KernelScalar::div_fast(T::Real::ONE, norm);
        for slot in dst.iter_mut() {
            *slot = slot.scale(inv);
        }
    }

    Ok(())
}

#[inline]
fn cmp_real<R: KernelReal>(a: R, b: R) -> core::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| {
        if a.is_nan() && b.is_nan() {
            core::cmp::Ordering::Equal
        } else if a.is_nan() {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Less
        }
    })
}

#[inline]
fn compare_real_which<R: KernelReal>(a: R, b: R, which: EigenWhich) -> core::cmp::Ordering {
    let key_a = match which {
        EigenWhich::LargestMagnitude => -a.abs(),
        EigenWhich::SmallestMagnitude => a.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -a,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => a,
    };
    let key_b = match which {
        EigenWhich::LargestMagnitude => -b.abs(),
        EigenWhich::SmallestMagnitude => b.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -b,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => b,
    };

    cmp_real(key_a, key_b)
}

#[inline]
fn compare_complex_which<R: KernelReal>(
    a: Complex<R>,
    b: Complex<R>,
    which: EigenWhich,
) -> core::cmp::Ordering {
    let key_a = match which {
        EigenWhich::LargestMagnitude => -a.abs(),
        EigenWhich::SmallestMagnitude => a.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -a.re,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => a.re,
    };
    let key_b = match which {
        EigenWhich::LargestMagnitude => -b.abs(),
        EigenWhich::SmallestMagnitude => b.abs(),
        EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -b.re,
        EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => b.re,
    };

    cmp_real(key_a, key_b)
        .then_with(|| cmp_real(b.im.abs(), a.im.abs()))
        .then_with(|| cmp_real(b.im, a.im))
}

/// Self-contained small `m × m` real symmetric eigensolver (Householder tridiagonalization +
/// implicit QL with Wilkinson shifts, `tql2`).
///
/// Input `a` is column-major `m × m` symmetric. Returns `(eigenvalues, eigenvectors_col_major)`.
fn symmetric_eigen_small<R: KernelReal>(a: &[R], m: usize) -> Result<(Vec<R>, Vec<R>), SolveError> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if m == 1 {
        return Ok((vec![a[0]], vec![R::ONE]));
    }

    let mut z = a.to_vec();
    let mut d = vec![R::ZERO; m];
    let mut e = vec![R::ZERO; m];
    let half = R::from_f64(0.5);

    // 1. Householder reduction to symmetric tridiagonal form (`tred2`).
    for i in (1..m).rev() {
        let l = i - 1;
        let mut h = R::ZERO;
        let mut scale = R::ZERO;

        if l > 0 {
            for k in 0..=l {
                scale += z[i * m + k].abs();
            }

            if scale == R::ZERO {
                e[i] = z[i * m + l];
            } else {
                let inv_scale = KernelScalar::div_fast(R::ONE, scale);
                for k in 0..=l {
                    z[i * m + k] *= inv_scale;
                    h += z[i * m + k] * z[i * m + k];
                }

                let f = z[i * m + l];
                let g = if f >= R::ZERO { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[i * m + l] = f - g;

                let mut f_acc = R::ZERO;
                for j in 0..=l {
                    z[j * m + i] = KernelScalar::div_fast(z[i * m + j], h);
                    let mut g_acc = R::ZERO;
                    for k in 0..=j {
                        g_acc += z[j * m + k] * z[i * m + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += z[k * m + j] * z[i * m + k];
                    }
                    e[j] = KernelScalar::div_fast(g_acc, h);
                    f_acc += e[j] * z[i * m + j];
                }

                let hh = KernelScalar::div_fast(f_acc, h + h);
                for j in 0..=l {
                    let f_j = z[i * m + j];
                    let g_j = e[j] - hh * f_j;
                    e[j] = g_j;
                    for k in 0..=j {
                        let z_ik = z[i * m + k];
                        z[j * m + k] -= f_j * e[k] + g_j * z_ik;
                    }
                }
            }
        } else {
            e[i] = z[i * m + l];
        }

        d[i] = h;
    }

    d[0] = R::ZERO;
    e[0] = R::ZERO;

    // Accumulate orthogonal transformation matrix Q in `z`.
    for i in 0..m {
        if d[i] != R::ZERO {
            for j in 0..i {
                let mut g = R::ZERO;
                for k in 0..i {
                    g += z[i * m + k] * z[j * m + k];
                }
                for k in 0..i {
                    let z_ki = z[k * m + i];
                    z[j * m + k] -= g * z_ki;
                }
            }
        }
        d[i] = z[i * m + i];
        z[i * m + i] = R::ONE;
        for j in 0..i {
            z[j * m + i] = R::ZERO;
            z[i * m + j] = R::ZERO;
        }
    }

    // Shift off-diagonal `e[1..m]` to `e[0..m-1]` for `tql2`.
    for i in 1..m {
        e[i - 1] = e[i];
    }
    e[m - 1] = R::ZERO;

    // 2. Implicit QL iteration with Wilkinson shifts (`tql2`).
    let eps = R::EPSILON;
    let two = R::from_f64(2.0);
    let max_iter = 40 * m.max(10);

    for l in 0..m {
        let mut iter = 0usize;
        loop {
            let mut mm = l;
            while mm + 1 < m {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() <= eps * dd {
                    e[mm] = R::ZERO;
                    break;
                }
                mm += 1;
            }

            if mm == l {
                break;
            }
            if iter >= max_iter {
                return Err(SolveError::ConvergenceFailure);
            }
            iter += 1;

            let g0 = KernelScalar::div_fast(d[l + 1] - d[l], two * e[l]);
            let r0 = g0.hypot(R::ONE);
            let denom = if g0 >= R::ZERO { g0 + r0 } else { g0 - r0 };
            let mut g = d[mm] - d[l] + KernelScalar::div_fast(e[l], denom);

            let mut s = R::ONE;
            let mut c = R::ONE;
            let mut p = R::ZERO;
            let mut broke_early = false;

            for i in (l..mm).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r = f.hypot(g);
                e[i + 1] = r;

                if r == R::ZERO {
                    d[i + 1] -= p;
                    e[mm] = R::ZERO;
                    broke_early = true;
                    break;
                }

                s = KernelScalar::div_fast(f, r);
                c = KernelScalar::div_fast(g, r);
                g = d[i + 1] - p;
                let r_rot = (d[i] - g) * s + two * c * b;
                p = s * r_rot;
                d[i + 1] = g + p;
                g = c * r_rot - b;

                for row in 0..m {
                    let fz = z[(i + 1) * m + row];
                    let zi = z[i * m + row];
                    z[(i + 1) * m + row] = s * zi + c * fz;
                    z[i * m + row] = c * zi - s * fz;
                }
            }

            if !broke_early {
                d[l] -= p;
                e[l] = g;
                e[mm] = R::ZERO;
            }
        }
    }

    let _ = half;
    Ok((d, z))
}

/// Compute `options.nev` eigenpairs of a real symmetric or complex Hermitian matrix-free linear
/// operator `op` using Wu–Simon Thick-Restart Lanczos with full two-pass DGKS reorthogonalization.
///
/// # Errors
/// Returns [`SolveError`] if `op` is non-square or empty, `options` (`nev`, `ncv`, or `tol`) are
/// invalid, `v0` has mismatched length, is zero, or is non-finite, execution is cancelled, a
/// non-finite projection is encountered, or `op.apply` / the projected eigensolve fails.
pub fn thick_restart_lanczos<T, A>(
    op: &A,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<SymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    if op.nrows() != op.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();
    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;

    let mut rng = DetRng::new(0x51a7_9c3d_2e1b_4f09);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut h_mat = vec![T::Real::ZERO; m * m];
    let mut op_buf = MemBuffer::new(op.apply_scratch_req(exec));

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;

    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_evals = vec![T::Real::ZERO; nev];
    let mut best_evecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

        // Expand Lanczos basis from `start_step` to `m`.
        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            let vj = &v_basis[j * n..(j + 1) * n];
            op.apply(
                VectorView::from_slice(vj),
                VectorViewMut::from_slice(&mut w),
                Accum::Replace,
                T::ONE,
                exec,
                MemStack::new(&mut op_buf),
            )?;

            let w_norm = vec_norm2(&w);
            if !w_norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            // Full two-pass DGKS reorthogonalization against all current basis vectors 0..=j.
            let mut alpha_j = T::Real::ZERO;
            for pass in 0..2 {
                for i in 0..=j {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let proj = dot_conj(vi, &w)?;
                    if !proj.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    if i == j {
                        alpha_j += proj.real();
                    }
                    let neg_proj = -proj;
                    for r in 0..n {
                        w[r] = Arithmetic::mul_add(neg_proj, vi[r], w[r]);
                    }
                }
                let _ = pass;
            }

            h_mat[j * m + j] = alpha_j;

            let beta_next = vec_norm2(&w);
            if !beta_next.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let invariant = beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[(j + 1) * m + j] = T::Real::ZERO;
                    h_mat[j * m + (j + 1)] = T::Real::ZERO;

                    let (prefix, rest) = v_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit(prefix, n, j + 1, &mut rest[..n], &mut rng)?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[(j + 1) * m + j] = beta_next;
                    h_mat[j * m + (j + 1)] = beta_next;

                    let inv = KernelScalar::div_fast(T::Real::ONE, beta_next);
                    let dst = &mut v_basis[(j + 1) * n..(j + 2) * n];
                    for r in 0..n {
                        dst[r] = w[r].scale(inv);
                    }
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                let inv = KernelScalar::div_fast(T::Real::ONE, beta_next);
                let dst = &mut v_basis[m * n..(m + 1) * n];
                for r in 0..n {
                    dst[r] = w[r].scale(inv);
                }
            }
        }

        // Extract active submatrix H_sub (active_m × active_m) and diagonalize.
        let mut h_sub = vec![T::Real::ZERO; active_m * active_m];
        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                let val = h_mat[c * m + r];
                h_sub[c * active_m + r] = val;
                h_norm_sq += val * val;
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let (ritz_vals, ritz_vecs) = symmetric_eigen_small(&h_sub, active_m)?;

        let mut order: Vec<usize> = (0..active_m).collect();
        order.sort_by(|&a, &b| compare_real_which(ritz_vals[a], ritz_vals[b], options.which));

        let mut converged_count = 0usize;
        for &idx in order.iter().take(nev) {
            let last_comp = ritz_vecs[idx * active_m + (active_m - 1)];
            let est_res = (beta_m * last_comp).abs();
            let scale = ritz_vals[idx].abs().max(h_norm);
            if est_res <= options.tol * scale {
                converged_count += 1;
            }
        }

        let done =
            converged_count == nev || active_m < m || m == n || restarts >= options.max_restarts;

        if done {
            // Form the `nev` Ritz vectors and compute exact true residual norms.
            best_converged = 0;
            for (out_j, &idx) in order.iter().take(nev).enumerate() {
                let lambda = ritz_vals[idx];
                best_evals[out_j] = lambda;

                let mut col_vec = vec![T::ZERO; n];
                for i in 0..active_m {
                    let coeff = T::from_real(ritz_vecs[idx * active_m + i]);
                    let vi = &v_basis[i * n..(i + 1) * n];
                    for r in 0..n {
                        col_vec[r] = Arithmetic::mul_add(coeff, vi[r], col_vec[r]);
                    }
                }

                let vn = vec_norm2(&col_vec);
                if vn > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn);
                    for entry in &mut col_vec {
                        *entry = entry.scale(inv);
                    }
                }

                for (r, &val) in col_vec.iter().enumerate() {
                    best_evecs[(r, out_j)] = val;
                }

                op.apply(
                    VectorView::from_slice(&col_vec),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
                let neg_lam = T::from_real(-lambda);
                for r in 0..n {
                    w[r] = Arithmetic::mul_add(neg_lam, col_vec[r], w[r]);
                }
                let true_res = vec_norm2(&w);
                best_res[out_j] = true_res;
                if true_res <= options.tol * lambda.abs().max(h_norm) {
                    best_converged += 1;
                }
            }

            return Ok(SymmetricEigenResult {
                eigenvalues: best_evals,
                eigenvectors: best_evecs,
                residuals: best_res,
                converged: best_converged,
                restarts,
            });
        }

        // Wu–Simon thick restart: retain `k` Ritz pairs and arrow-couple with `v_{m+1}`.
        let extra = ((m - nev) / 2).max(1);
        let k = (nev + extra).min(m - 1);

        for slot in v_scratch[..k * n].iter_mut() {
            *slot = T::ZERO;
        }
        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let dst = &mut v_scratch[new_j * n..(new_j + 1) * n];
            for i in 0..m {
                let coeff = T::from_real(ritz_vecs[idx * m + i]);
                let vi = &v_basis[i * n..(i + 1) * n];
                for r in 0..n {
                    dst[r] = Arithmetic::mul_add(coeff, vi[r], dst[r]);
                }
            }
        }

        v_basis[..k * n].copy_from_slice(&v_scratch[..k * n]);

        if beta_m == T::Real::ZERO {
            let (prefix, rest) = v_basis.split_at_mut(k * n);
            let ok = generate_orthogonal_unit(prefix, n, k, &mut rest[..n], &mut rng)?;
            if !ok {
                restarts += 1;
                break;
            }
        } else {
            let (left, right) = v_basis.split_at_mut(m * n);
            left[k * n..(k + 1) * n].copy_from_slice(&right[..n]);
        }

        h_mat.fill(T::Real::ZERO);
        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let res_entry = beta_m * ritz_vecs[idx * m + (m - 1)];
            h_mat[new_j * m + new_j] = ritz_vals[idx];
            h_mat[k * m + new_j] = res_entry;
            h_mat[new_j * m + k] = res_entry;
        }

        start_step = k;
        restarts += 1;
    }

    Ok(SymmetricEigenResult {
        eigenvalues: best_evals,
        eigenvectors: best_evecs,
        residuals: best_res,
        converged: best_converged,
        restarts,
    })
}

// ---------------------------------------------------------------------------
// Small dense Hessenberg / Schur / Reorder / Eigenvector helpers for IRA
// ---------------------------------------------------------------------------

#[inline]
fn to_complex<T: KernelScalar>(x: T) -> Complex<T::Real> {
    Complex::from_cartesian(x.real(), x.imag())
}

fn small_hessenberg_reduce<T: KernelScalar>(h: &mut [T], m: usize) -> Vec<T> {
    let mut u = vec![T::ZERO; m * m];
    for i in 0..m {
        u[i * m + i] = T::ONE;
    }
    if m <= 2 {
        return u;
    }

    let mut v = vec![T::ZERO; m];

    for k in 0..(m - 2) {
        let start = k + 1;
        let len = m - start;

        let mut norm_sq = T::Real::ZERO;
        for r in 0..len {
            norm_sq += h[k * m + start + r].abs_sq();
        }
        let x_norm = norm_sq.sqrt();
        if x_norm == T::Real::ZERO {
            continue;
        }

        let alpha = h[k * m + start];
        let alpha_abs = alpha.abs();
        let phase = if alpha_abs == T::Real::ZERO {
            T::ONE
        } else {
            alpha.scale(KernelScalar::div_fast(T::Real::ONE, alpha_abs))
        };
        let beta = -phase.scale(x_norm);
        let v0 = alpha - beta;
        let v0_abs = v0.abs();
        if v0_abs == T::Real::ZERO {
            continue;
        }

        v[0] = T::ONE;
        let mut v_sq = T::Real::ONE;
        for r in 1..len {
            let vr = KernelScalar::div_fast(h[k * m + start + r], v0);
            v[r] = vr;
            v_sq += vr.abs_sq();
        }
        let tau = KernelScalar::div_fast(T::Real::from_f64(2.0), v_sq);

        // Left multiply: H <- (I - tau v v^H) H on rows start..m, cols k..m.
        for c in k..m {
            let mut dot = T::ZERO;
            for r in 0..len {
                dot = Arithmetic::mul_add(v[r].conj(), h[c * m + start + r], dot);
            }
            let s = dot.scale(tau);
            for r in 0..len {
                h[c * m + start + r] = Arithmetic::mul_add(-v[r], s, h[c * m + start + r]);
            }
        }
        h[k * m + start] = beta;
        for r in 1..len {
            h[k * m + start + r] = T::ZERO;
        }

        // Right multiply: H <- H (I - tau v v^H) on rows 0..m, cols start..m.
        for row in 0..m {
            let mut dot = T::ZERO;
            for c in 0..len {
                dot = Arithmetic::mul_add(h[(start + c) * m + row], v[c], dot);
            }
            let s = dot.scale(tau);
            for c in 0..len {
                h[(start + c) * m + row] =
                    Arithmetic::mul_add(-s, v[c].conj(), h[(start + c) * m + row]);
            }
        }

        // Accumulate U <- U (I - tau v v^H).
        for row in 0..m {
            let mut dot = T::ZERO;
            for c in 0..len {
                dot = Arithmetic::mul_add(u[(start + c) * m + row], v[c], dot);
            }
            let s = dot.scale(tau);
            for c in 0..len {
                u[(start + c) * m + row] =
                    Arithmetic::mul_add(-s, v[c].conj(), u[(start + c) * m + row]);
            }
        }
    }

    u
}

fn standardize_small_real_2x2<T: KernelScalar>(h: &mut [T], u: &mut [T], m: usize, k: usize) {
    let (rot, aa, bb, cc, dd) = lanv2_real_canonical(
        h[k * m + k].real(),
        h[(k + 1) * m + k].real(),
        h[k * m + (k + 1)].real(),
        h[(k + 1) * m + (k + 1)].real(),
    );
    let g = Givens::<T>::from_real(rot.c, rot.s);

    if !g.is_identity() {
        for c in (k + 2)..m {
            let (a, b) = g.apply_2(h[c * m + k], h[c * m + k + 1]);
            h[c * m + k] = a;
            h[c * m + k + 1] = b;
        }
        let g_adj = g.adjoint();
        for r in 0..k {
            let (a, b) = g_adj.apply_2_right(h[k * m + r], h[(k + 1) * m + r]);
            h[k * m + r] = a;
            h[(k + 1) * m + r] = b;
        }
        for r in 0..m {
            let (a, b) = g_adj.apply_2_right(u[k * m + r], u[(k + 1) * m + r]);
            u[k * m + r] = a;
            u[(k + 1) * m + r] = b;
        }
    }

    h[k * m + k] = T::from_real(aa);
    h[(k + 1) * m + k] = T::from_real(bb);
    h[k * m + (k + 1)] = T::from_real(cc);
    h[(k + 1) * m + (k + 1)] = T::from_real(dd);
}

fn householder_small_real_3<R: KernelReal>(v: &[R; 3], len: usize) -> ([R; 3], R, R) {
    let mut norm_sq = R::ZERO;
    for &entry in v.iter().take(len) {
        norm_sq += entry * entry;
    }
    let norm = norm_sq.sqrt();
    if norm == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, R::ZERO);
    }

    let alpha = if v[0] >= R::ZERO { -norm } else { norm };
    let v0 = v[0] - alpha;
    if v0 == R::ZERO {
        return ([R::ZERO; 3], R::ZERO, alpha);
    }

    let mut refl = [R::ZERO; 3];
    refl[0] = R::ONE;
    let mut r_sq = R::ONE;
    for k in 1..len {
        refl[k] = KernelScalar::div_fast(v[k], v0);
        r_sq += refl[k] * refl[k];
    }
    let tau = KernelScalar::div_fast(R::from_f64(2.0), r_sq);
    (refl, tau, alpha)
}

fn small_schur_qr_real<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
) -> Result<(), SolveError> {
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(m.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let max_total = 60 * m.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = m.saturating_sub(1);

    while iu > 0 {
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = h[(i - 1) * m + i].abs();
            if sub <= small_num {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
            let mut tst = h[(i - 1) * m + (i - 1)].abs() + h[i * m + i].abs();
            if tst == T::Real::ZERO {
                if i >= 2 {
                    tst += h[(i - 2) * m + (i - 1)].abs();
                }
                if i + 1 < m {
                    tst += h[i * m + (i + 1)].abs();
                }
            }
            if sub <= eps * tst {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu = iu.saturating_sub(1);
            block_iter = 0;
            continue;
        }
        if l + 1 == iu {
            standardize_small_real_2x2(h, u, m, l);
            if iu < 2 {
                break;
            }
            iu -= 2;
            block_iter = 0;
            continue;
        }

        if total_iter >= max_total {
            return Err(SolveError::ConvergenceFailure);
        }
        total_iter += 1;
        block_iter += 1;

        let (s, t_det) = if block_iter.is_multiple_of(10) {
            let ex = h[(iu - 1) * m + iu].abs()
                + if iu >= 2 {
                    h[(iu - 2) * m + (iu - 1)].abs()
                } else {
                    T::Real::ZERO
                };
            let shift_a = T::Real::from_f64(0.75) * ex + h[iu * m + iu].real();
            let shift_d = shift_a;
            let shift_b = -T::Real::from_f64(0.4375) * ex;
            let shift_c = ex;
            (shift_a + shift_d, shift_a * shift_d - shift_b * shift_c)
        } else {
            let a = h[(iu - 1) * m + (iu - 1)].real();
            let b = h[iu * m + (iu - 1)].real();
            let c = h[(iu - 1) * m + iu].real();
            let d = h[iu * m + iu].real();
            (a + d, a * d - b * c)
        };

        let mut v = [T::Real::ZERO; 3];
        let mut start = l;
        for cand in (l..=(iu - 2)).rev() {
            let h00 = h[cand * m + cand].real();
            let h10 = h[cand * m + (cand + 1)].real();
            let h01 = h[(cand + 1) * m + cand].real();
            let h11 = h[(cand + 1) * m + (cand + 1)].real();
            let h21 = h[(cand + 1) * m + (cand + 2)].real();

            v[0] = (h00 * h00 - s * h00 + t_det) + h01 * h10;
            v[1] = h10 * (h00 + h11 - s);
            v[2] = h10 * h21;
            let scale = v[0].abs() + v[1].abs() + v[2].abs();
            if scale > T::Real::ZERO {
                let inv = KernelScalar::div_fast(T::Real::ONE, scale);
                v[0] *= inv;
                v[1] *= inv;
                v[2] *= inv;
            }
            start = cand;
            if cand == l {
                break;
            }
            let lhs = h[(cand - 1) * m + cand].abs() * (v[1].abs() + v[2].abs());
            let rhs =
                eps * v[0].abs() * (h[(cand - 1) * m + (cand - 1)].abs() + h00.abs() + h11.abs());
            if lhs <= rhs {
                break;
            }
        }

        for k in start..iu {
            let nr = (iu - k + 1).min(3);
            if k > start {
                v[0] = h[(k - 1) * m + k].real();
                v[1] = h[(k - 1) * m + (k + 1)].real();
                v[2] = if nr == 3 {
                    h[(k - 1) * m + (k + 2)].real()
                } else {
                    T::Real::ZERO
                };
            }

            let (refl, tau, alpha) = householder_small_real_3(&v, nr);
            if tau == T::Real::ZERO {
                continue;
            }

            if k > start {
                h[(k - 1) * m + k] = T::from_real(alpha);
                h[(k - 1) * m + (k + 1)] = T::ZERO;
                if nr == 3 {
                    h[(k - 1) * m + (k + 2)] = T::ZERO;
                }
            } else if start > l {
                let factor = T::Real::ONE - tau * refl[0] * refl[0];
                h[(start - 1) * m + start] = h[(start - 1) * m + start].scale(factor);
            }

            let r_end = (k + nr + 1).min(iu + 1);
            for c in k..m {
                let mut dot = T::ZERO;
                for r in 0..nr {
                    dot += h[c * m + (k + r)].scale(refl[r]);
                }
                let scaled = dot.scale(tau);
                for r in 0..nr {
                    h[c * m + (k + r)] -= scaled.scale(refl[r]);
                }
            }
            for row in 0..r_end {
                let mut dot = T::ZERO;
                for c in 0..nr {
                    dot += h[(k + c) * m + row].scale(refl[c]);
                }
                let scaled = dot.scale(tau);
                for c in 0..nr {
                    h[(k + c) * m + row] -= scaled.scale(refl[c]);
                }
            }
            for row in 0..m {
                let mut dot = T::ZERO;
                for c in 0..nr {
                    dot += u[(k + c) * m + row].scale(refl[c]);
                }
                let scaled = dot.scale(tau);
                for c in 0..nr {
                    u[(k + c) * m + row] -= scaled.scale(refl[c]);
                }
            }
        }
    }

    // Zero strict lower triangle below subdiagonal.
    for c in 0..m {
        for r in (c + 2)..m {
            h[c * m + r] = T::ZERO;
        }
    }

    Ok(())
}

fn complex_sqrt_t<T: KernelScalar>(z: T) -> T {
    let re = z.real();
    let im = z.imag();
    if re == T::Real::ZERO && im == T::Real::ZERO {
        return T::ZERO;
    }
    let mag = z.abs();
    let half = T::Real::from_f64(0.5);
    let two = T::Real::from_f64(2.0);
    if re >= T::Real::ZERO {
        let u = ((mag + re) * half).sqrt();
        let v = if u == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im, two * u)
        };
        T::from_real_imag(u, v)
    } else {
        let v_mag = ((mag - re) * half).sqrt();
        let v = if im >= T::Real::ZERO { v_mag } else { -v_mag };
        let u = if v_mag == T::Real::ZERO {
            T::Real::ZERO
        } else {
            KernelScalar::div_fast(im.abs(), two * v_mag)
        };
        T::from_real_imag(u, v)
    }
}

fn small_schur_qr_complex<T: KernelScalar>(
    h: &mut [T],
    u: &mut [T],
    m: usize,
) -> Result<(), SolveError> {
    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(m.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );
    let half = T::Real::from_f64(0.5);
    let max_total = 60 * m.max(10);
    let mut total_iter = 0usize;
    let mut block_iter = 0usize;
    let mut iu = m.saturating_sub(1);

    while iu > 0 {
        let mut l = 0usize;
        for i in (1..=iu).rev() {
            let sub = h[(i - 1) * m + i].abs();
            if sub <= small_num {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
            let tst = h[(i - 1) * m + (i - 1)].abs() + h[i * m + i].abs();
            if sub <= eps * tst.max(small_num) {
                h[(i - 1) * m + i] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == iu {
            iu = iu.saturating_sub(1);
            block_iter = 0;
            continue;
        }

        if total_iter >= max_total {
            return Err(SolveError::ConvergenceFailure);
        }
        total_iter += 1;
        block_iter += 1;

        let shift = if block_iter.is_multiple_of(10) {
            let ex = h[(iu - 1) * m + iu].abs();
            h[iu * m + iu]
                + T::from_real_imag(T::Real::from_f64(0.75) * ex, T::Real::from_f64(0.4375) * ex)
        } else {
            let a = h[(iu - 1) * m + (iu - 1)];
            let b = h[iu * m + (iu - 1)];
            let c = h[(iu - 1) * m + iu];
            let d = h[iu * m + iu];
            let tr = (a + d).scale(half);
            let diff = (a - d).scale(half);
            let disc = complex_sqrt_t(diff * diff + b * c);
            let lam1 = tr + disc;
            let lam2 = tr - disc;
            if (lam1 - d).abs() <= (lam2 - d).abs() {
                lam1
            } else {
                lam2
            }
        };

        let mut x = h[l * m + l] - shift;
        let mut y = h[l * m + (l + 1)];

        for k in l..iu {
            let (rot, r) = Givens::lartg(x, y);
            if k > l {
                h[(k - 1) * m + k] = r;
                h[(k - 1) * m + (k + 1)] = T::ZERO;
            }

            for c in k..m {
                let (a, b) = rot.apply_2(h[c * m + k], h[c * m + k + 1]);
                h[c * m + k] = a;
                h[c * m + k + 1] = b;
            }

            let rot_h = rot.adjoint();
            let row_end = (k + 3).min(iu + 1);
            for row in 0..row_end {
                let (a, b) = rot_h.apply_2_right(h[k * m + row], h[(k + 1) * m + row]);
                h[k * m + row] = a;
                h[(k + 1) * m + row] = b;
            }
            for row in 0..m {
                let (a, b) = rot_h.apply_2_right(u[k * m + row], u[(k + 1) * m + row]);
                u[k * m + row] = a;
                u[(k + 1) * m + row] = b;
            }

            if k + 1 < iu {
                x = h[k * m + (k + 1)];
                y = h[k * m + (k + 2)];
            }
        }
    }

    for c in 0..m {
        for r in (c + 1)..m {
            h[c * m + r] = T::ZERO;
        }
    }

    Ok(())
}

fn small_schur_blocks<T: KernelScalar>(t: &[T], m: usize) -> Vec<(usize, usize)> {
    let mut blocks = Vec::with_capacity(m);
    let mut i = 0usize;
    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            blocks.push((i, 2));
            i += 2;
        } else {
            blocks.push((i, 1));
            i += 1;
        }
    }
    blocks
}

fn small_schur_eigenvalues<T: KernelScalar>(t: &[T], m: usize) -> Vec<Complex<T::Real>> {
    let mut out = Vec::with_capacity(m);
    let half = T::Real::from_f64(0.5);
    let mut i = 0usize;

    while i < m {
        if T::IS_REAL && i + 1 < m && t[i * m + (i + 1)] != T::ZERO {
            let a = t[i * m + i].real();
            let b = t[(i + 1) * m + i].real();
            let c = t[i * m + (i + 1)].real();
            let d = t[(i + 1) * m + (i + 1)].real();
            let tr = (a + d) * half;
            let dh = (a - d) * half;
            let disc = dh * dh + b * c;
            if disc < T::Real::ZERO {
                let im = (-disc).sqrt();
                out.push(Complex::from_cartesian(tr, im));
                out.push(Complex::from_cartesian(tr, -im));
            } else {
                let root = disc.sqrt();
                out.push(Complex::from_cartesian(tr + root, T::Real::ZERO));
                out.push(Complex::from_cartesian(tr - root, T::Real::ZERO));
            }
            i += 2;
        } else {
            out.push(to_complex(t[i * m + i]));
            i += 1;
        }
    }

    out
}

fn solve_tiny_4x4<R: KernelReal>(
    mut a: [[R; 4]; 4],
    mut b: [R; 4],
    d: usize,
    tol: R,
) -> Option<[R; 4]> {
    let mut col_perm = [0usize, 1, 2, 3];

    for k in 0..d {
        let mut pr = k;
        let mut pc = k;
        let mut pmax = R::ZERO;
        for (r, row) in a.iter().enumerate().take(d).skip(k) {
            for (c, &val) in row.iter().enumerate().take(d).skip(k) {
                if val.abs() > pmax {
                    pmax = val.abs();
                    pr = r;
                    pc = c;
                }
            }
        }
        if !pmax.is_finite() || pmax <= tol {
            return None;
        }
        if pr != k {
            a.swap(k, pr);
            b.swap(k, pr);
        }
        if pc != k {
            for row in a.iter_mut().take(d) {
                row.swap(k, pc);
            }
            col_perm.swap(k, pc);
        }

        let diag = a[k][k];
        for r in (k + 1)..d {
            let f = KernelScalar::div_fast(a[r][k], diag);
            a[r][k] = R::ZERO;
            for c in (k + 1)..d {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }

    let mut y = [R::ZERO; 4];
    for k in (0..d).rev() {
        let mut sum = b[k];
        for c in (k + 1)..d {
            sum -= a[k][c] * y[c];
        }
        y[k] = KernelScalar::div_fast(sum, a[k][k]);
        if !y[k].is_finite() {
            return None;
        }
    }

    let mut x = [R::ZERO; 4];
    for k in 0..d {
        x[col_perm[k]] = y[k];
    }
    Some(x)
}

fn swap_small_schur_blocks<T: KernelScalar>(
    t: &mut [T],
    u: &mut [T],
    m: usize,
    j1: usize,
    n1: usize,
    n2: usize,
) -> Result<(), SolveError> {
    if n1 == 1 && n2 == 1 {
        let t00 = t[j1 * m + j1];
        let t01 = t[(j1 + 1) * m + j1];
        let t11 = t[(j1 + 1) * m + (j1 + 1)];
        let (rot, _) = Givens::lartg(t01, t11 - t00);

        for c in j1..m {
            let (a, b) = rot.apply_2(t[c * m + j1], t[c * m + j1 + 1]);
            t[c * m + j1] = a;
            t[c * m + j1 + 1] = b;
        }
        let rot_h = rot.adjoint();
        for r in 0..=(j1 + 1) {
            let (a, b) = rot_h.apply_2_right(t[j1 * m + r], t[(j1 + 1) * m + r]);
            t[j1 * m + r] = a;
            t[(j1 + 1) * m + r] = b;
        }
        for r in 0..m {
            let (a, b) = rot_h.apply_2_right(u[j1 * m + r], u[(j1 + 1) * m + r]);
            u[j1 * m + r] = a;
            u[(j1 + 1) * m + r] = b;
        }
        t[j1 * m + (j1 + 1)] = T::ZERO;
        return Ok(());
    }

    // Real (1, 2), (2, 1), or (2, 2) swap via 4x4 Sylvester + orthogonal Householder QR.
    let dim = n1 + n2;
    let d = n1 * n2;
    let mut sys = [[T::Real::ZERO; 4]; 4];
    let mut rhs = [T::Real::ZERO; 4];
    let mut lmax = T::Real::ZERO;
    for r in 0..dim {
        for c in 0..dim {
            lmax = lmax.max(t[(j1 + c) * m + (j1 + r)].abs());
        }
    }
    let tol = T::Real::EPSILON * lmax.max(T::Real::ONE) * T::Real::from_f64(16.0);

    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let row = q_idx * n1 + p_idx;
            rhs[row] = t[(j1 + n1 + q_idx) * m + (j1 + p_idx)].real();
            for rr in 0..n1 {
                sys[row][q_idx * n1 + rr] += t[(j1 + rr) * m + (j1 + p_idx)].real();
            }
            for ss in 0..n2 {
                sys[row][ss * n1 + p_idx] -= t[(j1 + n1 + q_idx) * m + (j1 + n1 + ss)].real();
            }
        }
    }

    let x_vec = solve_tiny_4x4(sys, rhs, d, tol).ok_or(SolveError::ConvergenceFailure)?;

    let mut w = [[T::Real::ZERO; 2]; 4];
    let mut w_max = T::Real::ONE;
    for q_idx in 0..n2 {
        for p_idx in 0..n1 {
            let val = x_vec[q_idx * n1 + p_idx];
            w[p_idx][q_idx] = val;
            w_max = w_max.max(val.abs());
        }
        w[n1 + q_idx][q_idx] = -T::Real::ONE;
    }
    for row in w.iter_mut().take(dim) {
        for entry in row.iter_mut().take(n2) {
            *entry = KernelScalar::div_fast(*entry, w_max);
        }
    }

    let mut q_loc = [[T::Real::ZERO; 4]; 4];
    for (i, row) in q_loc.iter_mut().enumerate().take(dim) {
        row[i] = T::Real::ONE;
    }
    for col in 0..n2 {
        let mut nsq = T::Real::ZERO;
        for row in w.iter().take(dim).skip(col) {
            nsq += row[col] * row[col];
        }
        let nrm = nsq.sqrt();
        if nrm == T::Real::ZERO {
            continue;
        }
        let sgn = if w[col][col] >= T::Real::ZERO {
            T::Real::ONE
        } else {
            -T::Real::ONE
        };
        let mut v = [T::Real::ZERO; 4];
        v[col] = w[col][col] + sgn * nrm;
        let mut vsq = v[col] * v[col];
        for r in (col + 1)..dim {
            v[r] = w[r][col];
            vsq += v[r] * v[r];
        }
        if vsq == T::Real::ZERO {
            continue;
        }
        let beta = KernelScalar::div_fast(T::Real::from_f64(2.0), vsq);

        for c in col..n2 {
            let mut dot = T::Real::ZERO;
            for r in col..dim {
                dot += v[r] * w[r][c];
            }
            let s = beta * dot;
            for r in col..dim {
                w[r][c] -= s * v[r];
            }
        }
        for row in q_loc.iter_mut().take(dim) {
            let mut dot = T::Real::ZERO;
            for r in col..dim {
                dot += row[r] * v[r];
            }
            let s = beta * dot;
            for r in col..dim {
                row[r] -= s * v[r];
            }
        }
    }

    // Apply Q_loc^T on left of T, Q_loc on right of T and U.
    for c in j1..m {
        let mut tmp = [T::ZERO; 4];
        for (i, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(T::from_real(q_row[i]), t[c * m + j1 + p], acc);
            }
            *dst = acc;
        }
        for (i, &val) in tmp.iter().enumerate().take(dim) {
            t[c * m + j1 + i] = val;
        }
    }
    for r in 0..(j1 + dim) {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(t[(j1 + p) * m + r], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(dim) {
            t[(j1 + j) * m + r] = val;
        }
    }
    for r in 0..m {
        let mut tmp = [T::ZERO; 4];
        for (j, dst) in tmp.iter_mut().enumerate().take(dim) {
            let mut acc = T::ZERO;
            for (p, q_row) in q_loc.iter().enumerate().take(dim) {
                acc = Arithmetic::mul_add(u[(j1 + p) * m + r], T::from_real(q_row[j]), acc);
            }
            *dst = acc;
        }
        for (j, &val) in tmp.iter().enumerate().take(dim) {
            u[(j1 + j) * m + r] = val;
        }
    }

    for r in n2..dim {
        for c in 0..n2 {
            t[(j1 + c) * m + (j1 + r)] = T::ZERO;
        }
    }
    if T::IS_REAL {
        if n2 == 2 {
            standardize_small_real_2x2(t, u, m, j1);
        }
        if n1 == 2 {
            standardize_small_real_2x2(t, u, m, j1 + n2);
        }
    }

    Ok(())
}

struct SmallOrderedSchur<T: KernelScalar> {
    u: Vec<T>,
    k_keep: usize,
}

/// Compute ordered Schur decomposition `H = U T U^H`, moving the `k_want` highest-priority
/// blocks (respecting 2x2 real blocks) to the top-left of `T`.
fn small_schur_and_order<T: KernelScalar>(
    h: &mut [T],
    m: usize,
    k_want: usize,
    which: EigenWhich,
) -> Result<SmallOrderedSchur<T>, SolveError> {
    let mut u = small_hessenberg_reduce(h, m);
    if T::IS_REAL {
        small_schur_qr_real(h, &mut u, m)?;
    } else {
        small_schur_qr_complex(h, &mut u, m)?;
    }

    let raw_blocks = small_schur_blocks(h, m);
    let eigs = small_schur_eigenvalues(h, m);

    // Rank blocks by their best-scoring eigenvalue under `which`.
    let mut ranked: Vec<usize> = (0..raw_blocks.len()).collect();
    ranked.sort_by(|&a, &b| {
        let ea = eigs[raw_blocks[a].0];
        let eb = eigs[raw_blocks[b].0];
        compare_complex_which(ea, eb, which)
    });

    let mut selected = vec![false; raw_blocks.len()];
    let mut picked_dim = 0usize;
    for &b_idx in &ranked {
        if picked_dim >= k_want {
            break;
        }
        let sz = raw_blocks[b_idx].1;
        // Avoid filling the entire m x m matrix when restarting so at least 1 step remains.
        if picked_dim + sz == m && k_want < m && picked_dim > 0 {
            continue;
        }
        selected[b_idx] = true;
        picked_dim += sz;
    }

    let mut blocks: Vec<(usize, usize, bool)> = raw_blocks
        .into_iter()
        .enumerate()
        .map(|(idx, (start, sz))| (start, sz, selected[idx]))
        .collect();

    let mut target_block = 0usize;
    let mut moved_dim = 0usize;
    for b in 0..blocks.len() {
        if !blocks[b].2 {
            continue;
        }
        let mut cur = b;
        while cur > target_block {
            let prev = cur - 1;
            let j1 = blocks[prev].0;
            let n1 = blocks[prev].1;
            let n2 = blocks[cur].1;
            if swap_small_schur_blocks(h, &mut u, m, j1, n1, n2).is_err() {
                break;
            }
            let prev_sel = blocks[prev].2;
            let cur_sel = blocks[cur].2;
            blocks[prev] = (j1, n2, cur_sel);
            blocks[cur] = (j1 + n2, n1, prev_sel);
            cur = prev;
        }
        moved_dim += blocks[cur].1;
        target_block += 1;
    }

    Ok(SmallOrderedSchur {
        u,
        k_keep: moved_dim,
    })
}

/// Solve a safeguarded 2x2 complex linear system for real Schur 2x2 block back-substitution.
fn solve_complex_2x2_safe<R: KernelReal>(
    mut a: [[Complex<R>; 2]; 2],
    mut b: [Complex<R>; 2],
    smin: R,
) -> [Complex<R>; 2] {
    let mut perm = [0usize, 1];
    let floor = smin.max(R::MIN_POSITIVE);

    for k in 0..2 {
        let mut pr = k;
        let mut pc = k;
        let mut pmax = R::ZERO;
        for (r, row) in a.iter().enumerate().skip(k) {
            for (c, &val) in row.iter().enumerate().skip(k) {
                if val.abs() > pmax {
                    pmax = val.abs();
                    pr = r;
                    pc = c;
                }
            }
        }
        if pr != k {
            a.swap(k, pr);
            b.swap(k, pr);
        }
        if pc != k {
            for row in &mut a {
                row.swap(k, pc);
            }
            perm.swap(k, pc);
        }
        if a[k][k].abs() < floor {
            a[k][k] = Complex::from_cartesian(floor, R::ZERO);
        }
        if k == 0 {
            let f = KernelScalar::div_fast(a[1][0], a[0][0]);
            a[1][0] = Complex::ZERO;
            a[1][1] = Arithmetic::mul_add(-f, a[0][1], a[1][1]);
            b[1] = Arithmetic::mul_add(-f, b[0], b[1]);
        }
    }

    let y1 = KernelScalar::div_fast(b[1], a[1][1]);
    let y0 = KernelScalar::div_fast(Arithmetic::mul_add(-a[0][1], y1, b[0]), a[0][0]);
    let mut x = [Complex::ZERO; 2];
    x[perm[0]] = y0;
    x[perm[1]] = y1;
    x
}

struct SmallSchurEigenpairs<R: KernelReal> {
    eigenvalues: Vec<Complex<R>>,
    eigenvectors: Vec<Complex<R>>,
}

/// Compute right eigenvectors `Z = U * Y` (`m × m` col-major in `Complex<T::Real>`) of an
/// already-computed Schur form `(T, U)`.
fn small_schur_right_eigenvectors<T: KernelScalar>(
    t: &[T],
    u: &[T],
    m: usize,
) -> SmallSchurEigenpairs<T::Real> {
    let blocks = small_schur_blocks(t, m);
    let eigs = small_schur_eigenvalues(t, m);

    let mut t_norm = T::Real::ZERO;
    for &entry in t {
        t_norm = t_norm.max(entry.abs());
    }
    let smin_base = T::Real::EPSILON * t_norm.max(T::Real::ONE);

    let mut y_col = vec![Complex::<T::Real>::ZERO; m];
    let mut z_out = vec![Complex::<T::Real>::ZERO; m * m];

    for (b_idx, &(j, nb)) in blocks.iter().enumerate() {
        y_col.fill(Complex::ZERO);
        let lambda = eigs[j];

        if nb == 1 {
            y_col[j] = Complex::ONE;
        } else {
            let a = t[j * m + j].real();
            let b = t[(j + 1) * m + j].real();
            let c = t[j * m + (j + 1)].real();
            let d = t[(j + 1) * m + (j + 1)].real();
            let r00 = Complex::from_cartesian(a, T::Real::ZERO) - lambda;
            let r01 = Complex::from_cartesian(b, T::Real::ZERO);
            let r10 = Complex::from_cartesian(c, T::Real::ZERO);
            let r11 = Complex::from_cartesian(d, T::Real::ZERO) - lambda;

            if r00.abs_sq() + r01.abs_sq() >= r10.abs_sq() + r11.abs_sq() {
                y_col[j] = -r01;
                y_col[j + 1] = r00;
            } else {
                y_col[j] = -r11;
                y_col[j + 1] = r10;
            }
            let nrm = (y_col[j].abs_sq() + y_col[j + 1].abs_sq()).sqrt();
            if nrm > T::Real::ZERO {
                let inv = KernelScalar::div_fast(T::Real::ONE, nrm);
                y_col[j] = y_col[j].scale(inv);
                y_col[j + 1] = y_col[j + 1].scale(inv);
            } else {
                y_col[j] = Complex::ONE;
            }
        }

        let smin = smin_base.max(T::Real::EPSILON * lambda.abs());
        for &(i, mb) in blocks[..b_idx].iter().rev() {
            if mb == 1 {
                let mut rhs = Complex::ZERO;
                for col in (i + 1)..(j + nb) {
                    rhs = Arithmetic::mul_add(-to_complex(t[col * m + i]), y_col[col], rhs);
                }
                let mut diag = to_complex(t[i * m + i]) - lambda;
                if diag.abs() < smin {
                    diag = Complex::from_cartesian(smin.max(T::Real::MIN_POSITIVE), T::Real::ZERO);
                }
                y_col[i] = KernelScalar::div_fast(rhs, diag);
            } else {
                let mut rhs = [Complex::ZERO; 2];
                for col in (i + 2)..(j + nb) {
                    rhs[0] = Arithmetic::mul_add(-to_complex(t[col * m + i]), y_col[col], rhs[0]);
                    rhs[1] =
                        Arithmetic::mul_add(-to_complex(t[col * m + i + 1]), y_col[col], rhs[1]);
                }
                let mat = [
                    [
                        to_complex(t[i * m + i]) - lambda,
                        to_complex(t[(i + 1) * m + i]),
                    ],
                    [
                        to_complex(t[i * m + i + 1]),
                        to_complex(t[(i + 1) * m + i + 1]) - lambda,
                    ],
                ];
                let sol = solve_complex_2x2_safe(mat, rhs, smin);
                y_col[i] = sol[0];
                y_col[i + 1] = sol[1];
            }
        }

        // Back-transform z = U * y_col and normalize.
        let mut norm_sq = T::Real::ZERO;
        for row in 0..m {
            let mut sum = Complex::ZERO;
            for (k, &yk) in y_col.iter().enumerate().take(j + nb) {
                sum = Arithmetic::mul_add(to_complex(u[k * m + row]), yk, sum);
            }
            z_out[j * m + row] = sum;
            norm_sq += sum.abs_sq();
        }
        let nrm = norm_sq.sqrt();
        if nrm > T::Real::ZERO {
            let inv = KernelScalar::div_fast(T::Real::ONE, nrm);
            for row in 0..m {
                z_out[j * m + row] = z_out[j * m + row].scale(inv);
                if nb == 2 {
                    z_out[(j + 1) * m + row] = z_out[j * m + row].conj();
                }
            }
        }
    }

    SmallSchurEigenpairs {
        eigenvalues: eigs,
        eigenvectors: z_out,
    }
}

/// Compute the true residual norm `||A x - λ x||_2` for a complex Ritz vector `x` against an
/// operator `op` over `T` (applying `op` separately to `Re(x)` and `Im(x)` when `T` is real).
fn true_complex_residual<T, A>(
    op: &A,
    x: &[Complex<T::Real>],
    lambda: Complex<T::Real>,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<T::Real, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
{
    let n = x.len();
    if T::IS_REAL {
        let x_re: Vec<T> = x.iter().map(|z| T::from_real(z.re)).collect();
        let x_im: Vec<T> = x.iter().map(|z| T::from_real(z.im)).collect();
        let mut ax_re = vec![T::ZERO; n];
        let mut ax_im = vec![T::ZERO; n];

        op.apply(
            VectorView::from_slice(&x_re),
            VectorViewMut::from_slice(&mut ax_re),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        op.apply(
            VectorView::from_slice(&x_im),
            VectorViewMut::from_slice(&mut ax_im),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let mut res = vec![Complex::<T::Real>::ZERO; n];
        for i in 0..n {
            let ax = Complex::from_cartesian(ax_re[i].real(), ax_im[i].real());
            res[i] = ax - lambda * x[i];
        }
        Ok(vec_norm2(&res))
    } else {
        let x_t: Vec<T> = x.iter().map(|z| T::from_real_imag(z.re, z.im)).collect();
        let mut ax_t = vec![T::ZERO; n];

        op.apply(
            VectorView::from_slice(&x_t),
            VectorViewMut::from_slice(&mut ax_t),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let lam_t = T::from_real_imag(lambda.re, lambda.im);
        for i in 0..n {
            ax_t[i] = Arithmetic::mul_add(-lam_t, x_t[i], ax_t[i]);
        }
        Ok(vec_norm2(&ax_t))
    }
}

/// Compute `options.nev` eigenpairs of a general real or complex non-symmetric matrix-free linear
/// operator `op` using Krylov–Schur implicitly restarted Arnoldi with full two-pass DGKS
/// reorthogonalization.
///
/// # Errors
/// Returns [`SolveError`] if `op` is non-square or empty, `options` (`nev`, `ncv`, or `tol`) are
/// invalid, `v0` has mismatched length, is zero, or is non-finite, execution is cancelled, a
/// non-finite projection is encountered, or `op.apply` / the projected Schur solve fails.
pub fn implicitly_restarted_arnoldi<T, A>(
    op: &A,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<UnsymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    if op.nrows() != op.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = op.nrows();
    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;

    let mut rng = DetRng::new(0x7c3e_29a1_8b45_d617);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut h_mat = vec![T::ZERO; m * m];
    let mut op_buf = MemBuffer::new(op.apply_scratch_req(exec));

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;

    let mut start_step = 0usize;
    let mut restarts = 0usize;

    loop {
        exec.check_cancelled()?;

        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            let vj = &v_basis[j * n..(j + 1) * n];
            op.apply(
                VectorView::from_slice(vj),
                VectorViewMut::from_slice(&mut w),
                Accum::Replace,
                T::ONE,
                exec,
                MemStack::new(&mut op_buf),
            )?;

            let w_norm = vec_norm2(&w);
            if !w_norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            for i in 0..=j {
                h_mat[j * m + i] = T::ZERO;
            }
            for _pass in 0..2 {
                for i in 0..=j {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let hij = dot_conj(vi, &w)?;
                    if !hij.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    h_mat[j * m + i] += hij;
                    let neg_h = -hij;
                    for r in 0..n {
                        w[r] = Arithmetic::mul_add(neg_h, vi[r], w[r]);
                    }
                }
            }

            let beta_next = vec_norm2(&w);
            if !beta_next.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let invariant = beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[j * m + (j + 1)] = T::ZERO;
                    let (prefix, rest) = v_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit(prefix, n, j + 1, &mut rest[..n], &mut rng)?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[j * m + (j + 1)] = T::from_real(beta_next);
                    let inv = KernelScalar::div_fast(T::Real::ONE, beta_next);
                    let dst = &mut v_basis[(j + 1) * n..(j + 2) * n];
                    for r in 0..n {
                        dst[r] = w[r].scale(inv);
                    }
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                let inv = KernelScalar::div_fast(T::Real::ONE, beta_next);
                let dst = &mut v_basis[m * n..(m + 1) * n];
                for r in 0..n {
                    dst[r] = w[r].scale(inv);
                }
            }
        }

        // Extract active submatrix H_sub (active_m x active_m) and compute ordered Schur form.
        let mut h_sub = vec![T::ZERO; active_m * active_m];
        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                let val = h_mat[c * m + r];
                h_sub[c * active_m + r] = val;
                h_norm_sq += val.abs_sq();
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let extra = ((active_m.saturating_sub(nev)) / 2).max(1);
        let k_want = if active_m > nev {
            (nev + extra).min(active_m - 1)
        } else {
            active_m
        };

        let SmallOrderedSchur { u: u_schur, k_keep } =
            small_schur_and_order(&mut h_sub, active_m, k_want, options.which)?;

        let SmallSchurEigenpairs {
            eigenvalues: eigs,
            eigenvectors: z_ritz,
        } = small_schur_right_eigenvectors(&h_sub, &u_schur, active_m);

        let mut order: Vec<usize> = (0..active_m).collect();
        order.sort_by(|&a, &b| compare_complex_which(eigs[a], eigs[b], options.which));

        let mut converged_count = 0usize;
        for &idx in order.iter().take(nev) {
            let last_comp = z_ritz[idx * active_m + (active_m - 1)];
            let est_res = beta_m * last_comp.abs();
            let scale = eigs[idx].abs().max(h_norm);
            if est_res <= options.tol * scale {
                converged_count += 1;
            }
        }

        let done = converged_count == nev
            || active_m < m
            || m == n
            || restarts >= options.max_restarts
            || k_keep == 0
            || k_keep >= active_m;

        if done {
            let mut out_eigs = Vec::with_capacity(nev);
            let mut out_vecs = Mat::zeros(n, nev);
            let mut out_res = Vec::with_capacity(nev);
            let mut true_converged = 0usize;

            for (out_j, &idx) in order.iter().take(nev).enumerate() {
                let lambda = eigs[idx];
                out_eigs.push(lambda);

                let mut vec_c = vec![Complex::<T::Real>::ZERO; n];
                for i in 0..active_m {
                    let coeff = z_ritz[idx * active_m + i];
                    let vi = &v_basis[i * n..(i + 1) * n];
                    for r in 0..n {
                        vec_c[r] = Arithmetic::mul_add(coeff, to_complex(vi[r]), vec_c[r]);
                    }
                }

                let vn = vec_norm2(&vec_c);
                if vn > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn);
                    for entry in &mut vec_c {
                        *entry = entry.scale(inv);
                    }
                }

                for (r, &val) in vec_c.iter().enumerate() {
                    out_vecs[(r, out_j)] = val;
                }

                let res = true_complex_residual(op, &vec_c, lambda, exec, &mut op_buf)?;
                out_res.push(res);
                if res <= options.tol * lambda.abs().max(h_norm) {
                    true_converged += 1;
                }
            }

            return Ok(UnsymmetricEigenResult {
                eigenvalues: out_eigs,
                eigenvectors: out_vecs,
                residuals: out_res,
                converged: true_converged,
                restarts,
            });
        }

        // Krylov–Schur truncation to `k_keep` columns: V_new[:, 0..k] = V_m * U[:, 0..k].
        for slot in v_scratch[..k_keep * n].iter_mut() {
            *slot = T::ZERO;
        }
        for col in 0..k_keep {
            let dst = &mut v_scratch[col * n..(col + 1) * n];
            for i in 0..m {
                let coeff = u_schur[col * m + i];
                let vi = &v_basis[i * n..(i + 1) * n];
                for r in 0..n {
                    dst[r] = Arithmetic::mul_add(coeff, vi[r], dst[r]);
                }
            }
        }

        v_basis[..k_keep * n].copy_from_slice(&v_scratch[..k_keep * n]);

        if beta_m == T::Real::ZERO {
            let (prefix, rest) = v_basis.split_at_mut(k_keep * n);
            let ok = generate_orthogonal_unit(prefix, n, k_keep, &mut rest[..n], &mut rng)?;
            if !ok {
                restarts += 1;
                continue;
            }
        } else {
            let (left, right) = v_basis.split_at_mut(m * n);
            left[k_keep * n..(k_keep + 1) * n].copy_from_slice(&right[..n]);
        }

        // H_new[0..k, 0..k] = T[0..k, 0..k], H_new[k, 0..k] = beta_m * U[m - 1, 0..k].
        h_mat.fill(T::ZERO);
        for c in 0..k_keep {
            for r in 0..k_keep {
                h_mat[c * m + r] = h_sub[c * m + r];
            }
            h_mat[c * m + k_keep] = u_schur[c * m + (m - 1)].scale(beta_m);
        }

        start_step = k_keep;
        restarts += 1;
    }
}

// ---------------------------------------------------------------------------
// Generalized matrix-free eigensolvers: A x = λ M x and A x = λ B x
// ---------------------------------------------------------------------------

fn validate_generalized_ops<T, A, B, S>(
    a_op: &A,
    b_op: &B,
    solve_op: &S,
) -> Result<usize, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    B: LinOp<T> + ?Sized,
    S: LinOp<T> + ?Sized,
{
    if a_op.nrows() != a_op.ncols()
        || b_op.nrows() != b_op.ncols()
        || solve_op.nrows() != solve_op.ncols()
    {
        return Err(SolveError::NonSquare);
    }

    let n = a_op.nrows();

    if b_op.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: (b_op.nrows(), b_op.ncols()),
        });
    }

    if solve_op.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, n),
            actual: (solve_op.nrows(), solve_op.ncols()),
        });
    }

    Ok(n)
}

#[inline]
fn scale_div_slice_real<T: KernelScalar>(src: &[T], denom: T::Real, dst: &mut [T]) {
    let inv = KernelScalar::div_fast(T::Real::ONE, denom);

    if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = val.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = KernelScalar::div_fast(val, denom_t);
        }
    }
}

/// Apply `m_op` to `v` into `mv`, verify that `M` is Hermitian positive-definite on `v`, and
/// return the $M$-norm `sqrt(vᴴ M v)`.
#[allow(clippy::too_many_arguments)]
fn m_norm_checked<T, M>(
    m_op: &M,
    v: &[T],
    mv: &mut [T],
    sqrt_n: T::Real,
    max_m_gain: &mut MaxGain<T::Real>,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<T::Real, SolveError>
where
    T: KernelScalar,
    M: LinOp<T> + ?Sized,
{
    m_op.apply(
        VectorView::from_slice(v),
        VectorViewMut::from_slice(mv),
        Accum::Replace,
        T::ONE,
        exec,
        MemStack::new(op_buf),
    )?;

    if mv.iter().any(|x| !x.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    let v_euc = vec_norm2(v);
    if !v_euc.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if v_euc == T::Real::ZERO {
        return Ok(T::Real::ZERO);
    }

    let (dot_s, v_inf, mv_inf) = inner_product_scaled_with_norms(v, mv)?;
    if !dot_s.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if !check_hermitian_positive(dot_s, v_inf, mv_inf, sqrt_n, max_m_gain) {
        return Err(SolveError::not_positive_definite(0));
    }

    let raw = dot_conj(v, mv)?.real();
    let min_safe = T::Real::MIN_POSITIVE * T::Real::from_f64(1e4);

    if raw.is_finite() && raw > min_safe {
        return Ok(raw.sqrt());
    }

    let inv_euc = KernelScalar::div_fast(T::Real::ONE, v_euc);
    let mut scaled_sum = T::Real::ZERO;
    for (&vi, &mvi) in v.iter().zip(mv.iter()) {
        let vs = vi.scale(inv_euc);
        let mvs = mvi.scale(inv_euc);
        scaled_sum += KernelScalar::mul_fast(vs.conj(), mvs).real();
    }

    if !scaled_sum.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if scaled_sum <= T::Real::ZERO {
        return Err(SolveError::not_positive_definite(0));
    }

    Ok(v_euc * scaled_sum.sqrt())
}

/// Draw a deterministic $M$-unit vector $M$-orthogonal to `v_basis[0..cols * n]` via two-pass
/// DGKS $M$-reorthogonalization, storing `v` in `dst` and `M v` in `mdst`.
#[allow(clippy::too_many_arguments)]
fn generate_orthogonal_unit_m<T, M>(
    m_op: &M,
    v_basis: &[T],
    mv_basis: &[T],
    n: usize,
    cols: usize,
    dst: &mut [T],
    mdst: &mut [T],
    sqrt_n: T::Real,
    max_m_gain: &mut MaxGain<T::Real>,
    rng: &mut DetRng,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<bool, SolveError>
where
    T: KernelScalar,
    M: LinOp<T> + ?Sized,
{
    let eps = T::Real::EPSILON;

    for _attempt in 0..4 {
        rng.fill_scalar(dst);
        let init_m = m_norm_checked(m_op, dst, mdst, sqrt_n, max_m_gain, exec, op_buf)?;
        if init_m == T::Real::ZERO {
            continue;
        }

        for _pass in 0..2 {
            for i in 0..cols {
                let vi = &v_basis[i * n..(i + 1) * n];
                let qi = &mv_basis[i * n..(i + 1) * n];
                let proj = dot_conj(qi, dst)?;
                if !proj.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let neg_proj = -proj;
                for r in 0..n {
                    dst[r] = Arithmetic::mul_add(neg_proj, vi[r], dst[r]);
                }
            }
        }

        let rem_euc = vec_norm2(dst);
        if !rem_euc.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if rem_euc == T::Real::ZERO {
            continue;
        }

        let rem_m = m_norm_checked(m_op, dst, mdst, sqrt_n, max_m_gain, exec, op_buf)?;

        if rem_m > eps * init_m * T::Real::from_f64(16.0) {
            let inv = KernelScalar::div_fast(T::Real::ONE, rem_m);
            if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
                for slot in dst.iter_mut() {
                    *slot = slot.scale(inv);
                }
                for slot in mdst.iter_mut() {
                    *slot = slot.scale(inv);
                }
            } else {
                let denom = T::from_real(rem_m);
                for slot in dst.iter_mut() {
                    *slot = KernelScalar::div_fast(*slot, denom);
                }
                for slot in mdst.iter_mut() {
                    *slot = KernelScalar::div_fast(*slot, denom);
                }
            }
            return Ok(true);
        }
    }

    Ok(false)
}

/// Compute `options.nev` eigenpairs of the generalized symmetric/Hermitian eigenvalue problem
/// `A x = λ M x` (`A` symmetric/Hermitian, `M` SPD/HPD) using $M$-orthogonal Wu–Simon
/// Thick-Restart Lanczos with full two-pass DGKS $M$-reorthogonalization.
///
/// The returned eigenvectors satisfy `Vᴴ M V = I` and `residuals[i] = ||A v_i - λ_i M v_i||_2`.
///
/// Two spectral modes are selected by `shift`:
/// - **Standard mode (`shift == None`)**: `a_op` applies `A`, `m_op` applies `M`, and `solve_op`
///   applies `M⁻¹`. The $M$-self-adjoint Krylov operator is `M⁻¹ A` and eigenvalues are selected
///   directly by `options.which`.
/// - **Shift-invert mode (`shift == Some(sigma)`)**: `a_op` applies `A` (for Rayleigh quotients
///   and exact generalized residual validation), `m_op` applies `M`, and `solve_op` applies
///   `(A - σ M)⁻¹`. The $M$-self-adjoint Krylov operator is `(A - σ M)⁻¹ M`, targeting interior
///   eigenvalues closest to `sigma` (largest `|μ|` where `λ = σ + 1 / μ`). When `options.which`
///   is [`EigenWhich::LargestMagnitude`] (the default), the returned eigenpairs are ordered
///   closest-to-`sigma` first; otherwise they are ordered according to `options.which`.
///
/// # Errors
/// Returns [`SolveError`] if any operator is non-square, empty, or dimension-mismatched, `shift`
/// is non-finite, `options` (`nev`, `ncv`, or `tol`) are invalid, `v0` has mismatched length, is
/// zero, or is non-finite, `m_op` fails the SPD/HPD positive-definiteness check
/// ([`SolveError::not_positive_definite`]), execution is cancelled, a non-finite projection is
/// encountered, or an operator application / projected eigensolve fails.
#[allow(clippy::too_many_arguments)]
pub fn thick_restart_lanczos_generalized<T, A, M, S>(
    a_op: &A,
    m_op: &M,
    solve_op: &S,
    shift: Option<T::Real>,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<SymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    M: LinOp<T> + ?Sized,
    S: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    let n = validate_generalized_ops(a_op, m_op, solve_op)?;

    if let Some(sigma) = shift
        && !sigma.is_finite()
    {
        return Err(SolveError::NonFinite);
    }

    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;
    let sqrt_n = T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE).sqrt();
    let krylov_which = if shift.is_some() {
        EigenWhich::LargestMagnitude
    } else {
        options.which
    };

    let mut rng = DetRng::new(0x63c1_a4b7_9d0e_5283);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut mv_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut mv_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut mw = vec![T::ZERO; n];
    let mut tmp = vec![T::ZERO; n];
    let mut h_mat = vec![T::Real::ZERO; m * m];
    let op_req = a_op
        .apply_scratch_req(exec)
        .or(m_op.apply_scratch_req(exec))
        .or(solve_op.apply_scratch_req(exec));
    let mut op_buf = MemBuffer::new(op_req);
    let mut max_m_gain: MaxGain<T::Real> = None;

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;
    let v0_m_norm = m_norm_checked(
        m_op,
        &v_basis[0..n],
        &mut mv_basis[0..n],
        sqrt_n,
        &mut max_m_gain,
        exec,
        &mut op_buf,
    )?;
    if v0_m_norm == T::Real::ZERO {
        return Err(SolveError::not_positive_definite(0));
    }

    {
        let inv = KernelScalar::div_fast(T::Real::ONE, v0_m_norm);
        if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
            for slot in &mut v_basis[0..n] {
                *slot = slot.scale(inv);
            }
            for slot in &mut mv_basis[0..n] {
                *slot = slot.scale(inv);
            }
        } else {
            let denom = T::from_real(v0_m_norm);
            for slot in &mut v_basis[0..n] {
                *slot = KernelScalar::div_fast(*slot, denom);
            }
            for slot in &mut mv_basis[0..n] {
                *slot = KernelScalar::div_fast(*slot, denom);
            }
        }
    }

    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_evals = vec![T::Real::ZERO; nev];
    let mut best_evecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            if shift.is_none() {
                let vj = &v_basis[j * n..(j + 1) * n];
                a_op.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
                solve_op.apply(
                    VectorView::from_slice(&tmp),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            } else {
                let qj = &mv_basis[j * n..(j + 1) * n];
                solve_op.apply(
                    VectorView::from_slice(qj),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            }

            if w.iter().any(|x| !x.is_finite()) {
                return Err(SolveError::NonFinite);
            }

            // Two-pass DGKS M-reorthogonalization against v_0..=v_j using q_i = M v_i.
            let mut alpha_j = T::Real::ZERO;
            let mut proj_sq = T::Real::ZERO;

            for pass in 0..2 {
                for i in 0..=j {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let qi = &mv_basis[i * n..(i + 1) * n];
                    let proj = dot_conj(qi, &w)?;
                    if !proj.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    if pass == 0 {
                        proj_sq += proj.abs_sq();
                    }
                    if i == j {
                        alpha_j += proj.real();
                    }

                    let neg_proj = -proj;
                    for r in 0..n {
                        w[r] = Arithmetic::mul_add(neg_proj, vi[r], w[r]);
                    }
                }
            }

            h_mat[j * m + j] = alpha_j;

            let w_euc = vec_norm2(&w);
            if !w_euc.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let beta_next = if w_euc == T::Real::ZERO {
                T::Real::ZERO
            } else {
                m_norm_checked(
                    m_op,
                    &w,
                    &mut mw,
                    sqrt_n,
                    &mut max_m_gain,
                    exec,
                    &mut op_buf,
                )?
            };

            let op_m_scale = proj_sq.sqrt().hypot(beta_next).max(T::Real::ONE);
            let invariant = beta_next <= eps * op_m_scale * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[(j + 1) * m + j] = T::Real::ZERO;
                    h_mat[j * m + (j + 1)] = T::Real::ZERO;

                    let (v_prefix, v_rest) = v_basis.split_at_mut((j + 1) * n);
                    let (mv_prefix, mv_rest) = mv_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit_m(
                        m_op,
                        v_prefix,
                        mv_prefix,
                        n,
                        j + 1,
                        &mut v_rest[..n],
                        &mut mv_rest[..n],
                        sqrt_n,
                        &mut max_m_gain,
                        &mut rng,
                        exec,
                        &mut op_buf,
                    )?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[(j + 1) * m + j] = beta_next;
                    h_mat[j * m + (j + 1)] = beta_next;

                    scale_div_slice_real(&w, beta_next, &mut v_basis[(j + 1) * n..(j + 2) * n]);
                    scale_div_slice_real(&mw, beta_next, &mut mv_basis[(j + 1) * n..(j + 2) * n]);
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                scale_div_slice_real(&w, beta_next, &mut v_basis[m * n..(m + 1) * n]);
                scale_div_slice_real(&mw, beta_next, &mut mv_basis[m * n..(m + 1) * n]);
            }
        }

        let mut h_sub = vec![T::Real::ZERO; active_m * active_m];
        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                let val = h_mat[c * m + r];
                h_sub[c * active_m + r] = val;
                h_norm_sq += val * val;
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let (ritz_vals, ritz_vecs) = symmetric_eigen_small(&h_sub, active_m)?;

        let mut order: Vec<usize> = (0..active_m).collect();
        order.sort_by(|&a, &b| compare_real_which(ritz_vals[a], ritz_vals[b], krylov_which));

        let mut converged_count = 0usize;
        for &idx in order.iter().take(nev) {
            let last_comp = ritz_vecs[idx * active_m + (active_m - 1)];
            let est_res = (beta_m * last_comp).abs();
            let scale = if shift.is_some() {
                ritz_vals[idx].abs().max(T::Real::MIN_POSITIVE)
            } else {
                ritz_vals[idx].abs().max(h_norm)
            };
            if est_res <= options.tol * scale {
                converged_count += 1;
            }
        }

        let must_stop = active_m < m || m == n || restarts >= options.max_restarts;

        if converged_count == nev || must_stop {
            let out_count = nev.min(active_m);
            let mut evals = vec![T::Real::ZERO; out_count];
            let mut evecs = Mat::zeros(n, out_count);
            let mut res_norms = vec![T::Real::ZERO; out_count];
            let mut true_converged = 0usize;

            for (out_j, &idx) in order.iter().take(out_count).enumerate() {
                let mut col_vec = vec![T::ZERO; n];
                for i in 0..active_m {
                    let coeff = T::from_real(ritz_vecs[idx * active_m + i]);
                    let vi = &v_basis[i * n..(i + 1) * n];
                    for r in 0..n {
                        col_vec[r] = Arithmetic::mul_add(coeff, vi[r], col_vec[r]);
                    }
                }

                let vn_m = m_norm_checked(
                    m_op,
                    &col_vec,
                    &mut mw,
                    sqrt_n,
                    &mut max_m_gain,
                    exec,
                    &mut op_buf,
                )?;
                if vn_m > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn_m);
                    if inv.is_finite() && inv > T::Real::MIN_POSITIVE {
                        for entry in &mut col_vec {
                            *entry = entry.scale(inv);
                        }
                        for entry in &mut mw {
                            *entry = entry.scale(inv);
                        }
                    } else {
                        let denom = T::from_real(vn_m);
                        for entry in &mut col_vec {
                            *entry = KernelScalar::div_fast(*entry, denom);
                        }
                        for entry in &mut mw {
                            *entry = KernelScalar::div_fast(*entry, denom);
                        }
                    }
                }

                for (r, &val) in col_vec.iter().enumerate() {
                    evecs[(r, out_j)] = val;
                }

                a_op.apply(
                    VectorView::from_slice(&col_vec),
                    VectorViewMut::from_slice(&mut w),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;

                let rq = dot_conj(&col_vec, &w)?.real();
                let lambda = if rq.is_finite() {
                    rq
                } else if let Some(sigma) = shift {
                    let mu = ritz_vals[idx];
                    if mu != T::Real::ZERO {
                        sigma + KernelScalar::div_fast(T::Real::ONE, mu)
                    } else {
                        T::Real::INFINITY
                    }
                } else {
                    ritz_vals[idx]
                };

                evals[out_j] = lambda;

                let aw_norm = vec_norm2(&w);
                let mw_norm = vec_norm2(&mw);
                let neg_lam = T::from_real(-lambda);
                for r in 0..n {
                    w[r] = Arithmetic::mul_add(neg_lam, mw[r], w[r]);
                }

                let true_res = vec_norm2(&w);
                res_norms[out_j] = true_res;
                let res_scale = (lambda.abs() * mw_norm).max(aw_norm).max(T::Real::ONE);
                if true_res.is_finite() && true_res <= options.tol * res_scale {
                    true_converged += 1;
                }
            }

            if shift.is_some() && options.which != EigenWhich::LargestMagnitude && out_count > 1 {
                let mut perm: Vec<usize> = (0..out_count).collect();
                perm.sort_by(|&a, &b| compare_real_which(evals[a], evals[b], options.which));

                let mut sorted_evals = Vec::with_capacity(out_count);
                let mut sorted_res = Vec::with_capacity(out_count);
                let mut sorted_evecs = Mat::zeros(n, out_count);

                for (new_c, &old_c) in perm.iter().enumerate() {
                    sorted_evals.push(evals[old_c]);
                    sorted_res.push(res_norms[old_c]);
                    for r in 0..n {
                        sorted_evecs[(r, new_c)] = evecs[(r, old_c)];
                    }
                }

                evals = sorted_evals;
                res_norms = sorted_res;
                evecs = sorted_evecs;
            }

            best_evals = evals;
            best_evecs = evecs;
            best_res = res_norms;
            best_converged = true_converged;

            if true_converged == nev || must_stop {
                return Ok(SymmetricEigenResult {
                    eigenvalues: best_evals,
                    eigenvectors: best_evecs,
                    residuals: best_res,
                    converged: best_converged,
                    restarts,
                });
            }
        }

        // Wu–Simon thick restart in the M-inner product: retain `k` Ritz pairs.
        let extra = ((m - nev) / 2).max(1);
        let k = (nev + extra).min(m - 1);

        v_scratch[..k * n].fill(T::ZERO);
        mv_scratch[..k * n].fill(T::ZERO);

        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let v_dst = &mut v_scratch[new_j * n..(new_j + 1) * n];
            let mv_dst = &mut mv_scratch[new_j * n..(new_j + 1) * n];
            for i in 0..m {
                let coeff = T::from_real(ritz_vecs[idx * m + i]);
                let vi = &v_basis[i * n..(i + 1) * n];
                let qi = &mv_basis[i * n..(i + 1) * n];
                for r in 0..n {
                    v_dst[r] = Arithmetic::mul_add(coeff, vi[r], v_dst[r]);
                    mv_dst[r] = Arithmetic::mul_add(coeff, qi[r], mv_dst[r]);
                }
            }
        }

        v_basis[..k * n].copy_from_slice(&v_scratch[..k * n]);
        mv_basis[..k * n].copy_from_slice(&mv_scratch[..k * n]);

        if beta_m == T::Real::ZERO {
            let (v_prefix, v_rest) = v_basis.split_at_mut(k * n);
            let (mv_prefix, mv_rest) = mv_basis.split_at_mut(k * n);
            let ok = generate_orthogonal_unit_m(
                m_op,
                v_prefix,
                mv_prefix,
                n,
                k,
                &mut v_rest[..n],
                &mut mv_rest[..n],
                sqrt_n,
                &mut max_m_gain,
                &mut rng,
                exec,
                &mut op_buf,
            )?;
            if !ok {
                restarts += 1;
                break;
            }
        } else {
            let (v_left, v_right) = v_basis.split_at_mut(m * n);
            v_left[k * n..(k + 1) * n].copy_from_slice(&v_right[..n]);

            let (mv_left, mv_right) = mv_basis.split_at_mut(m * n);
            mv_left[k * n..(k + 1) * n].copy_from_slice(&mv_right[..n]);
        }

        h_mat.fill(T::Real::ZERO);
        for (new_j, &idx) in order.iter().take(k).enumerate() {
            let res_entry = beta_m * ritz_vecs[idx * m + (m - 1)];
            h_mat[new_j * m + new_j] = ritz_vals[idx];
            h_mat[k * m + new_j] = res_entry;
            h_mat[new_j * m + k] = res_entry;
        }

        start_step = k;
        restarts += 1;
    }

    Ok(SymmetricEigenResult {
        eigenvalues: best_evals,
        eigenvectors: best_evecs,
        residuals: best_res,
        converged: best_converged,
        restarts,
    })
}

type GeneralizedResidualNorms<R> = (R, R, R);

/// Compute `(||A x - λ B x||_2, ||A x||_2, ||B x||_2)` for a complex Ritz vector `x` against
/// matrix pencil `(a_op, b_op)` over scalar type `T`.
fn true_complex_generalized_residual<T, A, B>(
    a_op: &A,
    b_op: &B,
    x: &[Complex<T::Real>],
    lambda: Complex<T::Real>,
    exec: Executor<'_>,
    op_buf: &mut MemBuffer,
) -> Result<GeneralizedResidualNorms<T::Real>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    B: LinOp<T> + ?Sized,
{
    let n = x.len();

    if T::IS_REAL {
        let x_re: Vec<T> = x.iter().map(|z| T::from_real(z.re)).collect();
        let x_im: Vec<T> = x.iter().map(|z| T::from_real(z.im)).collect();
        let mut ax_re = vec![T::ZERO; n];
        let mut ax_im = vec![T::ZERO; n];
        let mut bx_re = vec![T::ZERO; n];
        let mut bx_im = vec![T::ZERO; n];

        a_op.apply(
            VectorView::from_slice(&x_re),
            VectorViewMut::from_slice(&mut ax_re),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        a_op.apply(
            VectorView::from_slice(&x_im),
            VectorViewMut::from_slice(&mut ax_im),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        b_op.apply(
            VectorView::from_slice(&x_re),
            VectorViewMut::from_slice(&mut bx_re),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        b_op.apply(
            VectorView::from_slice(&x_im),
            VectorViewMut::from_slice(&mut bx_im),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let mut ax_c = vec![Complex::<T::Real>::ZERO; n];
        let mut bx_c = vec![Complex::<T::Real>::ZERO; n];
        let mut res = vec![Complex::<T::Real>::ZERO; n];

        for i in 0..n {
            let ax = Complex::from_cartesian(ax_re[i].real(), ax_im[i].real());
            let bx = Complex::from_cartesian(bx_re[i].real(), bx_im[i].real());
            ax_c[i] = ax;
            bx_c[i] = bx;
            res[i] = Arithmetic::mul_add(-lambda, bx, ax);
        }

        Ok((vec_norm2(&res), vec_norm2(&ax_c), vec_norm2(&bx_c)))
    } else {
        let x_t: Vec<T> = x.iter().map(|z| T::from_real_imag(z.re, z.im)).collect();
        let mut ax_t = vec![T::ZERO; n];
        let mut bx_t = vec![T::ZERO; n];

        a_op.apply(
            VectorView::from_slice(&x_t),
            VectorViewMut::from_slice(&mut ax_t),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;
        b_op.apply(
            VectorView::from_slice(&x_t),
            VectorViewMut::from_slice(&mut bx_t),
            Accum::Replace,
            T::ONE,
            exec,
            MemStack::new(op_buf),
        )?;

        let ax_norm = vec_norm2(&ax_t);
        let bx_norm = vec_norm2(&bx_t);
        let lam_t = T::from_real_imag(lambda.re, lambda.im);

        for i in 0..n {
            ax_t[i] = Arithmetic::mul_add(-lam_t, bx_t[i], ax_t[i]);
        }

        Ok((vec_norm2(&ax_t), ax_norm, bx_norm))
    }
}

/// Compute `options.nev` eigenpairs of a general real or complex matrix pencil `A x = λ B x`
/// using Krylov–Schur implicitly restarted Arnoldi with full two-pass DGKS reorthogonalization.
///
/// The returned eigenvectors have unit Euclidean norm and `residuals[i] = ||A v_i - λ_i B v_i||_2`.
///
/// Two spectral modes are selected by `shift`:
/// - **Standard mode (`shift == None`)**: `a_op` applies `A`, `b_op` applies `B`, and `solve_op`
///   applies `B⁻¹`. The Krylov operator is `B⁻¹ A` and eigenpairs are selected directly by
///   `options.which`.
/// - **Shift-invert mode (`shift == Some(sigma)`)**: `a_op` applies `A`, `b_op` applies `B`, and
///   `solve_op` applies `(A - σ B)⁻¹`. The Krylov operator is `(A - σ B)⁻¹ B`, targeting interior
///   eigenvalues closest to `sigma` (largest `|μ|` during Krylov–Schur restarts, recovering
///   `λ = σ + 1 / μ`). When `options.which` is [`EigenWhich::LargestMagnitude`] (the default),
///   the returned eigenpairs are ordered closest-to-`sigma` first; otherwise they are ordered
///   according to `options.which`.
///
/// # Errors
/// Returns [`SolveError`] if any operator is non-square, empty, or dimension-mismatched, `shift`
/// is non-finite, `options` (`nev`, `ncv`, or `tol`) are invalid, `v0` has mismatched length, is
/// zero, or is non-finite, execution is cancelled, a non-finite projection is encountered, or an
/// operator application / projected Schur solve fails.
#[allow(clippy::too_many_arguments)]
pub fn implicitly_restarted_arnoldi_generalized<T, A, B, S>(
    a_op: &A,
    b_op: &B,
    solve_op: &S,
    shift: Option<T>,
    v0: Option<VectorView<'_, T>>,
    options: SparseEigenOptions<T::Real>,
    exec: Executor<'_>,
) -> Result<UnsymmetricEigenResult<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    B: LinOp<T> + ?Sized,
    S: LinOp<T> + ?Sized,
{
    exec.check_cancelled()?;
    let n = validate_generalized_ops(a_op, b_op, solve_op)?;

    if let Some(sigma) = shift
        && !sigma.is_finite()
    {
        return Err(SolveError::NonFinite);
    }

    let nev = options.nev;
    let m = options.validate_and_choose_ncv(n)?;
    let eps = T::Real::EPSILON;
    let krylov_which = if shift.is_some() {
        EigenWhich::LargestMagnitude
    } else {
        options.which
    };

    let mut rng = DetRng::new(0x4b9e_17c5_d238_a6f1);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut tmp = vec![T::ZERO; n];
    let mut h_mat = vec![T::ZERO; m * m];
    let op_req = a_op
        .apply_scratch_req(exec)
        .or(b_op.apply_scratch_req(exec))
        .or(solve_op.apply_scratch_req(exec));
    let mut op_buf = MemBuffer::new(op_req);

    initialize_start_vector(v0, n, &mut v_basis[0..n], &mut rng)?;

    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_eigs = vec![Complex::<T::Real>::ZERO; nev];
    let mut best_vecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            let vj = &v_basis[j * n..(j + 1) * n];
            if shift.is_none() {
                a_op.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            } else {
                b_op.apply(
                    VectorView::from_slice(vj),
                    VectorViewMut::from_slice(&mut tmp),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut op_buf),
                )?;
            }

            solve_op.apply(
                VectorView::from_slice(&tmp),
                VectorViewMut::from_slice(&mut w),
                Accum::Replace,
                T::ONE,
                exec,
                MemStack::new(&mut op_buf),
            )?;

            let w_norm = vec_norm2(&w);
            if !w_norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            for i in 0..=j {
                h_mat[j * m + i] = T::ZERO;
            }
            for _pass in 0..2 {
                for i in 0..=j {
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let hij = dot_conj(vi, &w)?;
                    if !hij.is_finite() {
                        return Err(SolveError::NonFinite);
                    }
                    h_mat[j * m + i] += hij;

                    let neg_h = -hij;
                    for r in 0..n {
                        w[r] = Arithmetic::mul_add(neg_h, vi[r], w[r]);
                    }
                }
            }

            let beta_next = vec_norm2(&w);
            if !beta_next.is_finite() {
                return Err(SolveError::NonFinite);
            }

            let invariant = beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[j * m + (j + 1)] = T::ZERO;
                    let (prefix, rest) = v_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit(prefix, n, j + 1, &mut rest[..n], &mut rng)?;
                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[j * m + (j + 1)] = T::from_real(beta_next);
                    scale_div_slice_real(&w, beta_next, &mut v_basis[(j + 1) * n..(j + 2) * n]);
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                scale_div_slice_real(&w, beta_next, &mut v_basis[m * n..(m + 1) * n]);
            }
        }

        let mut h_sub = vec![T::ZERO; active_m * active_m];
        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                let val = h_mat[c * m + r];
                h_sub[c * active_m + r] = val;
                h_norm_sq += val.abs_sq();
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let extra = ((active_m.saturating_sub(nev)) / 2).max(1);
        let k_want = if active_m > nev {
            (nev + extra).min(active_m - 1)
        } else {
            active_m
        };

        let SmallOrderedSchur { u: u_schur, k_keep } =
            small_schur_and_order(&mut h_sub, active_m, k_want, krylov_which)?;

        let SmallSchurEigenpairs {
            eigenvalues: eigs,
            eigenvectors: z_ritz,
        } = small_schur_right_eigenvectors(&h_sub, &u_schur, active_m);

        let mut order: Vec<usize> = (0..active_m).collect();
        order.sort_by(|&a, &b| compare_complex_which(eigs[a], eigs[b], krylov_which));

        let mut converged_count = 0usize;
        for &idx in order.iter().take(nev) {
            let last_comp = z_ritz[idx * active_m + (active_m - 1)];
            let est_res = beta_m * last_comp.abs();
            let scale = if shift.is_some() {
                eigs[idx].abs().max(T::Real::MIN_POSITIVE)
            } else {
                eigs[idx].abs().max(h_norm)
            };
            if est_res <= options.tol * scale {
                converged_count += 1;
            }
        }

        let must_stop = active_m < m
            || m == n
            || restarts >= options.max_restarts
            || k_keep == 0
            || k_keep >= active_m;

        if converged_count == nev || must_stop {
            let out_count = nev.min(active_m);
            let mut out_eigs = Vec::with_capacity(out_count);
            let mut out_vecs = Mat::zeros(n, out_count);
            let mut out_res = Vec::with_capacity(out_count);
            let mut true_converged = 0usize;

            for (out_j, &idx) in order.iter().take(out_count).enumerate() {
                let mu = eigs[idx];
                let lambda = if let Some(sigma) = shift {
                    if mu.abs() > T::Real::ZERO {
                        to_complex(sigma) + KernelScalar::div_fast(Complex::ONE, mu)
                    } else {
                        Complex::from_cartesian(T::Real::INFINITY, T::Real::ZERO)
                    }
                } else {
                    mu
                };
                out_eigs.push(lambda);

                let mut vec_c = vec![Complex::<T::Real>::ZERO; n];
                for i in 0..active_m {
                    let coeff = z_ritz[idx * active_m + i];
                    let vi = &v_basis[i * n..(i + 1) * n];
                    for r in 0..n {
                        vec_c[r] = Arithmetic::mul_add(coeff, to_complex(vi[r]), vec_c[r]);
                    }
                }

                let vn = vec_norm2(&vec_c);
                if vn > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn);
                    for entry in &mut vec_c {
                        *entry = entry.scale(inv);
                    }
                }

                for (r, &val) in vec_c.iter().enumerate() {
                    out_vecs[(r, out_j)] = val;
                }

                let (res, ax_norm, bx_norm) = true_complex_generalized_residual(
                    a_op,
                    b_op,
                    &vec_c,
                    lambda,
                    exec,
                    &mut op_buf,
                )?;
                out_res.push(res);

                let res_scale = (lambda.abs() * bx_norm).max(ax_norm).max(T::Real::ONE);
                if res.is_finite() && res <= options.tol * res_scale {
                    true_converged += 1;
                }
            }

            if shift.is_some() && options.which != EigenWhich::LargestMagnitude && out_count > 1 {
                let mut perm: Vec<usize> = (0..out_count).collect();
                perm.sort_by(|&a, &b| {
                    compare_complex_which(out_eigs[a], out_eigs[b], options.which)
                });

                let mut sorted_eigs = Vec::with_capacity(out_count);
                let mut sorted_res = Vec::with_capacity(out_count);
                let mut sorted_vecs = Mat::zeros(n, out_count);

                for (new_c, &old_c) in perm.iter().enumerate() {
                    sorted_eigs.push(out_eigs[old_c]);
                    sorted_res.push(out_res[old_c]);
                    for r in 0..n {
                        sorted_vecs[(r, new_c)] = out_vecs[(r, old_c)];
                    }
                }

                out_eigs = sorted_eigs;
                out_res = sorted_res;
                out_vecs = sorted_vecs;
            }

            best_eigs = out_eigs;
            best_vecs = out_vecs;
            best_res = out_res;
            best_converged = true_converged;

            if true_converged == nev || must_stop {
                return Ok(UnsymmetricEigenResult {
                    eigenvalues: best_eigs,
                    eigenvectors: best_vecs,
                    residuals: best_res,
                    converged: best_converged,
                    restarts,
                });
            }
        }

        // Krylov–Schur truncation to `k_keep` columns: V_new[:, 0..k] = V_m * U[:, 0..k].
        v_scratch[..k_keep * n].fill(T::ZERO);
        for col in 0..k_keep {
            let dst = &mut v_scratch[col * n..(col + 1) * n];
            for i in 0..m {
                let coeff = u_schur[col * m + i];
                let vi = &v_basis[i * n..(i + 1) * n];
                for r in 0..n {
                    dst[r] = Arithmetic::mul_add(coeff, vi[r], dst[r]);
                }
            }
        }

        v_basis[..k_keep * n].copy_from_slice(&v_scratch[..k_keep * n]);

        if beta_m == T::Real::ZERO {
            let (prefix, rest) = v_basis.split_at_mut(k_keep * n);
            let ok = generate_orthogonal_unit(prefix, n, k_keep, &mut rest[..n], &mut rng)?;
            if !ok {
                restarts += 1;
                break;
            }
        } else {
            let (left, right) = v_basis.split_at_mut(m * n);
            left[k_keep * n..(k_keep + 1) * n].copy_from_slice(&right[..n]);
        }

        h_mat.fill(T::ZERO);
        for c in 0..k_keep {
            for r in 0..k_keep {
                h_mat[c * m + r] = h_sub[c * m + r];
            }
            h_mat[c * m + k_keep] = u_schur[c * m + (m - 1)].scale(beta_m);
        }

        start_step = k_keep;
        restarts += 1;
    }

    Ok(UnsymmetricEigenResult {
        eigenvalues: best_eigs,
        eigenvectors: best_vecs,
        residuals: best_res,
        converged: best_converged,
        restarts,
    })
}
