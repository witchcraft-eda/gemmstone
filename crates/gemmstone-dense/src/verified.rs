//! Mathematically certified Rump `verifylss` / Krawczyk linear and eigenvalue enclosures.
//!
//! Every enclosure returned by this module is certified using IEEE-754 outward-rounded
//! [`Interval<f64>`] arithmetic paired with error-free [`two_prod`] / [`two_sum`] compensated
//! dot-product accumulation. By Brouwer's fixed-point theorem, strict interior inclusion
//! `K([Y]) ⊂ int([Y])` mathematically proves both nonsingularity and exact containment; if
//! verification does not succeed, an error is always returned rather than an uncertified bound.
#![forbid(unsafe_code)]

use crate::error::{ConjTrans, Side, SolveError};
use crate::lu::Lu;
use crate::mat::Mat;
use crate::spectral::hermitian_eigen::HermitianEigen;
use crate::spectral::schur::Schur;
use crate::spectral::sylvester::schur_blocks;
use alloc::{vec, vec::Vec};
use broomstick_core::compensated::{two_prod, two_sum};
use broomstick_interval::Interval;
use gemmstone_core::{Executor, MatrixView, VectorView};

/// Safe lower threshold for exact `two_prod(a, b)` error-free splitting.
///
/// Since `2^-969 ≈ 2.004e-292`, any finite product with `|p| >= 1e-290` guarantees that
/// the exact residual `a * b - p` suffers zero subnormal underflow in binary64.
const TWO_PROD_MIN_NORMAL: f64 = 1e-290;

/// Safe upper magnitude threshold for overflow-free exact `two_sum(a, b)`.
const TWO_SUM_MAX_SAFE: f64 = 1e300;

/// Configuration for Rump `verifylss` / Krawczyk certified enclosure solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifiedOptions {
    /// Maximum number of Krawczyk epsilon-inflation iterations (default: `15`).
    pub max_krawczyk_iters: usize,
    /// Multiplicative epsilon-inflation factor applied during each iteration (default: `0.1`).
    pub inflation_eps: f64,
    /// Additive inflation floor used to escape zero-width points (default: `1e-300`).
    pub inflation_eta: f64,
    /// Number of compensated iterative refinement steps used to polish the approximate
    /// midpoint solution prior to Krawczyk verification (default: `4`).
    pub refine_steps: usize,
}

impl Default for VerifiedOptions {
    fn default() -> Self {
        Self {
            max_krawczyk_iters: 15,
            inflation_eps: 0.1,
            inflation_eta: 1e-300,
            refine_steps: 4,
        }
    }
}

impl VerifiedOptions {
    fn validate(self) -> Result<(), SolveError> {
        if self.max_krawczyk_iters == 0 {
            return Err(SolveError::InvalidOption {
                name: "max_krawczyk_iters",
                requirement: "at least 1",
            });
        }

        if !self.inflation_eps.is_finite() || self.inflation_eps <= 0.0 {
            return Err(SolveError::InvalidOption {
                name: "inflation_eps",
                requirement: "finite and strictly positive",
            });
        }

        if !self.inflation_eta.is_finite() || self.inflation_eta < 0.0 {
            return Err(SolveError::InvalidOption {
                name: "inflation_eta",
                requirement: "finite and nonnegative",
            });
        }

        Ok(())
    }
}

/// Mathematically certified enclosure of the exact solution `x*` of a dense linear system
/// `A x = b` (or interval family `[A] x = [b]`).
///
/// A successful result certifies via Brouwer's fixed-point theorem that every matrix `A ∈ [A]`
/// is nonsingular and that every exact solution `x* = A⁻¹ b` (`b ∈ [b]`) satisfies
/// `x*_i ∈ enclosures[i]` for all `0 <= i < n`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedLinearSolution {
    /// Certified componentwise intervals guaranteed to contain every exact solution entry `x*_i`.
    pub enclosures: Vec<Interval<f64>>,
    /// Polished floating-point approximate solution `x̃` around which the enclosure was built.
    pub approximate: Vec<f64>,
    /// Number of Krawczyk inflation iterations executed until strict interior inclusion held.
    pub iterations: usize,
    /// Rigorous upper bound on `max_i rad(enclosures[i])`.
    pub max_radius: f64,
    /// Rigorous upper bound on the maximum relative radius across all components.
    pub max_relative_radius: f64,
    /// Rigorous outward-rounded upper bound on `||I - R [A]||_∞`.
    pub contraction_norm_inf: f64,
}

impl VerifiedLinearSolution {
    /// Return whether every component `x[i]` lies inside `self.enclosures[i]`.
    #[must_use]
    pub fn contains_point(&self, x: &[f64]) -> bool {
        x.len() == self.enclosures.len()
            && self
                .enclosures
                .iter()
                .zip(x)
                .all(|(iv, &xi)| iv.contains(xi))
    }

    /// Return the maximum upward-rounded enclosure width `max_i width(enclosures[i])`.
    #[must_use]
    pub fn max_width(&self) -> f64 {
        let mut max_w = 0.0_f64;

        for &iv in &self.enclosures {
            let w = iv.width().unwrap_or(f64::INFINITY);

            if w > max_w {
                max_w = w;
            }
        }

        max_w
    }
}

/// Mathematically certified enclosure of a simple real eigenpair `(λ*, v*)` of `A`.
///
/// Returning `Ok(pair)` from [`verify_eigenpair`] proves both exact containment
/// `λ* ∈ eigenvalue`, `v*_i ∈ eigenvector[i]` and algebraic simplicity of `λ*`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedEigenpair {
    /// Certified enclosure of the simple real eigenvalue `λ*`.
    pub eigenvalue: Interval<f64>,
    /// Certified componentwise enclosure of a nonzero real eigenvector `v*` for `λ*`.
    pub eigenvector: Vec<Interval<f64>>,
    /// Number of Krawczyk inflation iterations performed.
    pub iterations: usize,
}

/// Mathematically certified enclosures for all `n` real eigenvalues of a symmetric matrix
/// `A = Aᵀ`, ordered from smallest to largest.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedSymmetricSpectrum {
    /// Ordered certified enclosures satisfying `λ_k(A) ∈ eigenvalues[k]` for all `0 <= k < n`.
    pub eigenvalues: Vec<Interval<f64>>,
    /// Maximum upward-rounded radius across all eigenvalue enclosures.
    pub max_radius: f64,
}

/// Certified closed disk `{ z ∈ ℂ : |z - (center_re + i * center_im)| <= radius }`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifiedComplexDisk {
    /// Real part of the disk center.
    pub center_re: f64,
    /// Imaginary part of the disk center.
    pub center_im: f64,
    /// Rigorous upward-rounded disk radius.
    pub radius: f64,
}

impl VerifiedComplexDisk {
    /// Return whether the complex point `re + i * im` is rigorously certified to lie inside
    /// this closed disk.
    #[must_use]
    pub fn contains(&self, re: f64, im: f64) -> bool {
        let (Ok(re_iv), Ok(im_iv), Ok(cre_iv), Ok(cim_iv)) = (
            Interval::point(re),
            Interval::point(im),
            Interval::point(self.center_re),
            Interval::point(self.center_im),
        ) else {
            return false;
        };

        let dist = (re_iv - cre_iv).hypot(im_iv - cim_iv);

        dist.upper()
            .is_some_and(|u| u.is_finite() && u <= self.radius)
    }
}

/// Mathematically certified complex Gershgorin disk union enclosing every eigenvalue of a
/// general real square matrix `A`.
///
/// By Gershgorin's continuity theorem, every eigenvalue of `A` lies in the union of `disks`,
/// and any connected component consisting of `k` disks contains exactly `k` eigenvalues of `A`
/// counted with algebraic multiplicity.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedGeneralSpectrum {
    /// Certified complex disks covering the entire spectrum of `A`.
    pub disks: Vec<VerifiedComplexDisk>,
    /// Maximum disk radius across `disks`.
    pub max_radius: f64,
}

impl VerifiedGeneralSpectrum {
    /// Return whether at least one certified disk contains `re + i * im`.
    #[must_use]
    pub fn contains_point(&self, re: f64, im: f64) -> bool {
        self.disks.iter().any(|d| d.contains(re, im))
    }
}

/// Error-free 3-word compensated accumulator backed by an outward-rounded [`Interval<f64>`] tail.
///
/// Invariant: at every point, the exact real sum lies in `s0 + s1 + s2 + err`.
#[derive(Clone, Copy, Debug)]
struct CompIntervalAcc {
    s0: f64,
    s1: f64,
    s2: f64,
    err: Interval<f64>,
}

impl CompIntervalAcc {
    #[inline]
    fn new() -> Self {
        Self {
            s0: 0.0,
            s1: 0.0,
            s2: 0.0,
            err: Interval::ZERO,
        }
    }

    #[inline]
    fn point_or_entire(x: f64) -> Interval<f64> {
        Interval::point(x).unwrap_or_else(|_| Interval::entire())
    }

    #[inline]
    fn flush_to_err(&mut self) {
        self.err = self.err
            + Self::point_or_entire(self.s2)
            + Self::point_or_entire(self.s1)
            + Self::point_or_entire(self.s0);
        self.s0 = 0.0;
        self.s1 = 0.0;
        self.s2 = 0.0;
    }

    #[inline]
    fn add_point(&mut self, x: f64) {
        if x == 0.0 {
            return;
        }

        if !x.is_finite() || !self.err.is_bounded() {
            self.err = Interval::entire();
            self.s0 = 0.0;
            self.s1 = 0.0;
            self.s2 = 0.0;
            return;
        }

        if self.s0.abs() <= TWO_SUM_MAX_SAFE && x.abs() <= TWO_SUM_MAX_SAFE {
            let (sum0, e0) = two_sum(self.s0, x);

            if sum0.is_finite() && e0.is_finite() {
                self.s0 = sum0;

                if e0 == 0.0 {
                    return;
                }

                if self.s1.abs() <= TWO_SUM_MAX_SAFE && e0.abs() <= TWO_SUM_MAX_SAFE {
                    let (sum1, e1) = two_sum(self.s1, e0);

                    if sum1.is_finite() && e1.is_finite() {
                        self.s1 = sum1;

                        if e1 == 0.0 {
                            return;
                        }

                        if self.s2.abs() <= TWO_SUM_MAX_SAFE && e1.abs() <= TWO_SUM_MAX_SAFE {
                            let (sum2, e2) = two_sum(self.s2, e1);

                            if sum2.is_finite() && e2.is_finite() {
                                self.s2 = sum2;

                                if e2 != 0.0 {
                                    self.err += Self::point_or_entire(e2);
                                }

                                return;
                            }
                        }

                        self.err += Self::point_or_entire(e1);
                        return;
                    }
                }

                self.err += Self::point_or_entire(e0);
                return;
            }
        }

        self.flush_to_err();
        self.err += Self::point_or_entire(x);
    }

    #[inline]
    fn add_prod(&mut self, a: f64, b: f64) {
        if a == 0.0 || b == 0.0 {
            return;
        }

        if !a.is_finite() || !b.is_finite() || !self.err.is_bounded() {
            self.err = Interval::entire();
            self.s0 = 0.0;
            self.s1 = 0.0;
            self.s2 = 0.0;
            return;
        }

        let (p, e) = two_prod(a, b);

        if p.is_finite() && e.is_finite() && p.abs() >= TWO_PROD_MIN_NORMAL {
            self.add_point(p);
            self.add_point(e);
        } else {
            self.err += Self::point_or_entire(a) * Self::point_or_entire(b);
        }
    }

    #[inline]
    fn add_interval(&mut self, iv: Interval<f64>) {
        self.err += iv;
    }

    #[inline]
    fn finish(self) -> Interval<f64> {
        if !self.err.is_bounded() {
            return self.err;
        }

        if self.s0.abs() <= TWO_SUM_MAX_SAFE
            && self.s1.abs() <= TWO_SUM_MAX_SAFE
            && self.s2.abs() <= TWO_SUM_MAX_SAFE
        {
            let (t1, e2) = two_sum(self.s1, self.s2);
            let (t0, e1) = two_sum(self.s0, t1);

            if t0.is_finite()
                && t1.is_finite()
                && e1.is_finite()
                && e2.is_finite()
                && t0.abs() <= TWO_SUM_MAX_SAFE
                && e1.abs() <= TWO_SUM_MAX_SAFE
                && e2.abs() <= TWO_SUM_MAX_SAFE
            {
                let (u1, u2) = two_sum(e1, e2);
                let (v0, v1) = two_sum(t0, u1);

                if v0.is_finite() && v1.is_finite() && u2.is_finite() {
                    return ((self.err + Self::point_or_entire(u2)) + Self::point_or_entire(v1))
                        + Self::point_or_entire(v0);
                }
            }
        }

        ((self.err + Self::point_or_entire(self.s2)) + Self::point_or_entire(self.s1))
            + Self::point_or_entire(self.s0)
    }
}

#[inline]
fn strict_subset_of(inner: Interval<f64>, outer: Interval<f64>) -> bool {
    if !inner.is_bounded() || !outer.is_bounded() {
        return false;
    }

    match (inner.bounds(), outer.bounds()) {
        (Some((ilo, ihi)), Some((olo, ohi))) => ilo > olo && ihi < ohi,
        _ => false,
    }
}

fn inflate_interval(iv: Interval<f64>, eps: f64, eta: f64) -> Result<Interval<f64>, SolveError> {
    if !iv.is_bounded() {
        return Err(SolveError::NonFinite);
    }

    let mid = iv.midpoint().ok_or(SolveError::NonFinite)?;
    let rad = iv.radius().ok_or(SolveError::NonFinite)?;
    let factor = Interval::from_bounds(1.0 - eps, 1.0 + eps).map_err(|_| SolveError::NonFinite)?;

    let kick = if rad == 0.0 {
        let rel = mid.abs() * 1e-16;
        let base = if rel > eta { rel } else { eta };

        if base == 0.0 { f64::MIN_POSITIVE } else { base }
    } else if eta == 0.0 {
        f64::MIN_POSITIVE
    } else {
        eta
    };

    let eta_iv = Interval::from_bounds(-kick, kick).map_err(|_| SolveError::NonFinite)?;
    let inflated = iv * factor + eta_iv;

    if !inflated.is_bounded() {
        return Err(SolveError::OutOfRange);
    }

    Ok(inflated)
}

fn matrix_inf_norm_upper(c_mat: &[Interval<f64>], n: usize) -> Result<f64, SolveError> {
    let mut max_row = 0.0_f64;

    for i in 0..n {
        let mut row_sum = Interval::ZERO;

        for j in 0..n {
            let mag = c_mat[i * n + j].magnitude().ok_or(SolveError::NonFinite)?;

            if !mag.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            row_sum += Interval::point(mag).map_err(|_| SolveError::NonFinite)?;
        }

        let hi = row_sum.upper().ok_or(SolveError::NonFinite)?;

        if !hi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if hi > max_row {
            max_row = hi;
        }
    }

    Ok(max_row)
}

fn build_verified_linear_solution(
    enclosures: Vec<Interval<f64>>,
    approximate: Vec<f64>,
    iterations: usize,
    contraction_norm_inf: f64,
) -> Result<VerifiedLinearSolution, SolveError> {
    let mut max_radius = 0.0_f64;
    let mut max_relative_radius = 0.0_f64;

    for &iv in &enclosures {
        if !iv.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        let rad = iv.radius().ok_or(SolveError::NonFinite)?;

        if !rad.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if rad > max_radius {
            max_radius = rad;
        }

        let mig = iv.mignitude().ok_or(SolveError::NonFinite)?;
        let rel = if mig > 0.0 {
            let q = Interval::point(rad)
                .map_err(|_| SolveError::NonFinite)?
                .checked_div(Interval::point(mig).map_err(|_| SolveError::NonFinite)?)
                .map_err(|_| SolveError::NonFinite)?;

            q.upper().ok_or(SolveError::NonFinite)?
        } else {
            rad
        };

        if !rel.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if rel > max_relative_radius {
            max_relative_radius = rel;
        }
    }

    Ok(VerifiedLinearSolution {
        enclosures,
        approximate,
        iterations,
        max_radius,
        max_relative_radius,
        contraction_norm_inf,
    })
}

/// Run Rump's Gauss–Seidel Krawczyk epsilon-inflation proof on `y = z + C y`, returning
/// `(certified_correction, iterations)`.
fn krawczyk_linear_loop(
    z_rhs: &[Interval<f64>],
    c_mat: &[Interval<f64>],
    opts: VerifiedOptions,
) -> Result<(Vec<Interval<f64>>, usize), SolveError> {
    let n = z_rhs.len();

    for &zi in z_rhs {
        if !zi.is_bounded() {
            return Err(SolveError::OutOfRange);
        }
    }

    let mut x = z_rhs.to_vec();
    let mut y = vec![Interval::ZERO; n];
    let mut work = vec![Interval::ZERO; n];
    let mut z_out = vec![Interval::ZERO; n];

    for iter in 0..opts.max_krawczyk_iters {
        for i in 0..n {
            y[i] = inflate_interval(x[i], opts.inflation_eps, opts.inflation_eta)?;
            work[i] = y[i];
        }

        let mut all_strict = true;

        for i in 0..n {
            let row_off = i * n;
            let mut acc = z_rhs[i];

            for j in 0..n {
                acc += c_mat[row_off + j] * work[j];
            }

            if !acc.is_bounded() {
                return Err(SolveError::Inaccurate);
            }

            z_out[i] = acc;

            if strict_subset_of(acc, y[i]) {
                work[i] = acc;
            } else {
                all_strict = false;
            }
        }

        if all_strict {
            // Certified strict interior inclusion holds for the Gauss-Seidel map F_GS(Y) ⊂ int(Y).
            // Perform one sound tightening pass: every fixed point y* ∈ Z satisfies y* ∈ z + C Z.
            for i in 0..n {
                let row_off = i * n;
                let mut acc = z_rhs[i];

                for j in 0..n {
                    acc += c_mat[row_off + j] * z_out[j];
                }

                let inter = z_out[i].intersection(acc);

                if !inter.is_empty() && inter.is_bounded() {
                    z_out[i] = inter;
                }
            }

            return Ok((z_out, iter + 1));
        }

        x.copy_from_slice(&z_out);
    }

    Err(SolveError::ConvergenceFailure)
}

fn polish_point_solution(
    a: MatrixView<'_, f64>,
    b: VectorView<'_, f64>,
    lu: &Lu<f64>,
    x_tilde: &mut [f64],
    refine_steps: usize,
) {
    let n = x_tilde.len();
    let mut res = vec![0.0_f64; n];

    for _ in 0..refine_steps {
        let mut max_res = 0.0_f64;

        for i in 0..n {
            let mut acc = CompIntervalAcc::new();
            acc.add_point(b[i]);

            for j in 0..n {
                acc.add_prod(-a[(i, j)], x_tilde[j]);
            }

            let Some(mid) = acc.finish().midpoint() else {
                return;
            };

            res[i] = mid;
            let ra = mid.abs();

            if ra > max_res {
                max_res = ra;
            }
        }

        if max_res == 0.0 {
            break;
        }

        let Ok(delta) = lu.solve_vec(VectorView::from_slice(&res)) else {
            break;
        };

        let mut max_delta = 0.0_f64;

        for i in 0..n {
            let d = delta[i];

            if !d.is_finite() {
                return;
            }

            let updated = x_tilde[i] + d;

            if !updated.is_finite() {
                return;
            }

            x_tilde[i] = updated;
            let da = d.abs();

            if da > max_delta {
                max_delta = da;
            }
        }

        if max_delta == 0.0 {
            break;
        }
    }
}

fn compute_point_c_matrix(r: MatrixView<'_, f64>, a: MatrixView<'_, f64>) -> Vec<Interval<f64>> {
    let n = a.nrows();
    let mut c_mat = vec![Interval::ZERO; n * n];

    for i in 0..n {
        let row_off = i * n;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            for k in 0..n {
                acc.add_prod(-r[(i, k)], a[(k, j)]);
            }

            c_mat[row_off + j] = acc.finish();
        }
    }

    c_mat
}

fn refine_inverse_once(
    a: MatrixView<'_, f64>,
    lu: &Lu<f64>,
    r: &Mat<f64>,
) -> Result<Mat<f64>, SolveError> {
    let n = a.nrows();
    let mut delta = Mat::<f64>::try_zeros(n, n)?;

    for i in 0..n {
        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            for k in 0..n {
                acc.add_prod(-a[(i, k)], r[(k, j)]);
            }

            let mid = acc.finish().midpoint().ok_or(SolveError::NonFinite)?;
            delta[(i, j)] = mid;
        }
    }

    lu.solve_in_place(
        delta.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        &mut crate::owned::scratch(),
    )?;

    let mut r_new = Mat::<f64>::try_zeros(n, n)?;

    for i in 0..n {
        for j in 0..n {
            let val = r[(i, j)] + delta[(i, j)];

            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            r_new[(i, j)] = val;
        }
    }

    Ok(r_new)
}

fn mul_point_mat_interval_vec(
    r: MatrixView<'_, f64>,
    v: &[Interval<f64>],
) -> Result<Vec<Interval<f64>>, SolveError> {
    let n = r.nrows();
    let m = r.ncols();
    let mut v_mid = vec![0.0_f64; m];
    let mut v_del = vec![Interval::ZERO; m];

    for k in 0..m {
        let mid = v[k].midpoint().ok_or(SolveError::NonFinite)?;
        v_mid[k] = mid;
        v_del[k] = v[k] - Interval::point(mid).map_err(|_| SolveError::NonFinite)?;
    }

    let mut out = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();

        for k in 0..m {
            let rik = r[(i, k)];
            acc.add_prod(rik, v_mid[k]);

            if !v_del[k].is_empty() && v_del[k] != Interval::ZERO {
                acc.add_interval(
                    Interval::point(rik).map_err(|_| SolveError::NonFinite)? * v_del[k],
                );
            }
        }

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        out[i] = res;
    }

    Ok(out)
}

/// Compute a mathematically certified enclosure of the exact solution `x* = A⁻¹ b` for a
/// dense point linear system `A x = b` using default [`VerifiedOptions`].
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`]
/// if `b.len() != a.nrows()`, [`SolveError::NonFinite`] if any input entry is NaN or infinite,
/// [`SolveError::Numeric`] (singular, inaccurate, out-of-range, or convergence failure) if
/// nonsingularity and strict Krawczyk enclosure cannot be rigorously certified.
pub fn verify_linear_system(
    a: MatrixView<'_, f64>,
    b: VectorView<'_, f64>,
) -> Result<VerifiedLinearSolution, SolveError> {
    verify_linear_system_with_options(a, b, VerifiedOptions::default())
}

/// Compute a mathematically certified enclosure of the exact solution `x* = A⁻¹ b` for a
/// dense point linear system `A x = b` with explicit [`VerifiedOptions`].
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid, [`SolveError::NonSquare`] if
/// `a` is not square, [`SolveError::DimensionMismatch`] if `b.len() != a.nrows()`,
/// [`SolveError::NonFinite`] if any input entry is NaN or infinite, or a numeric
/// [`SolveError`] if `A` is singular or strict Krawczyk fixed-point inclusion fails within
/// `opts.max_krawczyk_iters`.
pub fn verify_linear_system_with_options(
    a: MatrixView<'_, f64>,
    b: VectorView<'_, f64>,
    opts: VerifiedOptions,
) -> Result<VerifiedLinearSolution, SolveError> {
    opts.validate()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if b.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (b.len(), 1),
        });
    }

    if n == 0 {
        return Ok(VerifiedLinearSolution {
            enclosures: Vec::new(),
            approximate: Vec::new(),
            iterations: 0,
            max_radius: 0.0,
            max_relative_radius: 0.0,
            contraction_norm_inf: 0.0,
        });
    }

    for i in 0..n {
        if !b[i].is_finite() {
            return Err(SolveError::NonFinite);
        }

        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let lu = Lu::new(a)?;
    let mut r = lu.inverse()?;
    let x_col = lu.solve_vec(b)?;
    let mut x_tilde: Vec<f64> = (0..n).map(|i| x_col[i]).collect();

    polish_point_solution(a, b, &lu, &mut x_tilde, opts.refine_steps);

    let mut c_mat = compute_point_c_matrix(r.view(), a);
    let mut contraction_norm_inf = matrix_inf_norm_upper(&c_mat, n)?;

    if contraction_norm_inf >= 0.25 && opts.refine_steps > 0 {
        for _ in 0..2 {
            let Ok(r_cand) = refine_inverse_once(a, &lu, &r) else {
                break;
            };

            let c_cand = compute_point_c_matrix(r_cand.view(), a);

            let Ok(norm_cand) = matrix_inf_norm_upper(&c_cand, n) else {
                break;
            };

            if norm_cand < contraction_norm_inf {
                r = r_cand;
                c_mat = c_cand;
                contraction_norm_inf = norm_cand;
            } else {
                break;
            }
        }
    }

    let mut r_iv = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();
        acc.add_point(b[i]);

        for j in 0..n {
            acc.add_prod(-a[(i, j)], x_tilde[j]);
        }

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        r_iv[i] = res;
    }

    let z_rhs = mul_point_mat_interval_vec(r.view(), &r_iv)?;
    let (z_cert, iterations) = krawczyk_linear_loop(&z_rhs, &c_mat, opts)?;

    let mut enclosures = Vec::with_capacity(n);

    for i in 0..n {
        let enc = Interval::point(x_tilde[i]).map_err(|_| SolveError::NonFinite)? + z_cert[i];

        if !enc.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        enclosures.push(enc);
    }

    build_verified_linear_solution(enclosures, x_tilde, iterations, contraction_norm_inf)
}

/// Compute a mathematically certified enclosure containing the exact solution `x* = A⁻¹ b`
/// simultaneously for **every** matrix `A ∈ [A]` and **every** right-hand side `b ∈ [b]`.
///
/// Returning `Ok(sol)` proves that every matrix `A ∈ [A]` is nonsingular.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid, [`SolveError::NonSquare`] if
/// `a` is not square, [`SolveError::DimensionMismatch`] if `b.len() != a.nrows()`,
/// [`SolveError::NonFinite`] if any input interval is empty or unbounded, or a numeric
/// [`SolveError`] if the midpoint matrix is singular or strict Krawczyk fixed-point inclusion
/// fails within `opts.max_krawczyk_iters`.
pub fn verify_linear_system_interval(
    a: MatrixView<'_, Interval<f64>>,
    b: VectorView<'_, Interval<f64>>,
    opts: VerifiedOptions,
) -> Result<VerifiedLinearSolution, SolveError> {
    opts.validate()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if b.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (b.len(), 1),
        });
    }

    if n == 0 {
        return Ok(VerifiedLinearSolution {
            enclosures: Vec::new(),
            approximate: Vec::new(),
            iterations: 0,
            max_radius: 0.0,
            max_relative_radius: 0.0,
            contraction_norm_inf: 0.0,
        });
    }

    let mut a_mid = Mat::<f64>::try_zeros(n, n)?;
    let mut b_mid = vec![0.0_f64; n];
    let mut a_del = vec![Interval::ZERO; n * n];
    let mut b_del = vec![Interval::ZERO; n];

    for i in 0..n {
        let bi = b[i];

        if !bi.is_bounded() {
            return Err(SolveError::NonFinite);
        }

        let bm = bi.midpoint().ok_or(SolveError::NonFinite)?;
        b_mid[i] = bm;
        b_del[i] = bi - Interval::point(bm).map_err(|_| SolveError::NonFinite)?;

        for j in 0..n {
            let aij = a[(i, j)];

            if !aij.is_bounded() {
                return Err(SolveError::NonFinite);
            }

            let am = aij.midpoint().ok_or(SolveError::NonFinite)?;
            a_mid[(i, j)] = am;
            a_del[i * n + j] = aij - Interval::point(am).map_err(|_| SolveError::NonFinite)?;
        }
    }

    let lu = Lu::new(a_mid.view())?;
    let r = lu.inverse()?;
    let b_mid_view = VectorView::from_slice(&b_mid);
    let x_col = lu.solve_vec(b_mid_view)?;
    let mut x_tilde: Vec<f64> = (0..n).map(|i| x_col[i]).collect();

    polish_point_solution(
        a_mid.view(),
        b_mid_view,
        &lu,
        &mut x_tilde,
        opts.refine_steps,
    );

    let mut r_iv = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();
        acc.add_point(b_mid[i]);
        acc.add_interval(b_del[i]);

        for j in 0..n {
            acc.add_prod(-a_mid[(i, j)], x_tilde[j]);

            let del = a_del[i * n + j];

            if del != Interval::ZERO {
                let neg_x = Interval::point(-x_tilde[j]).map_err(|_| SolveError::NonFinite)?;
                acc.add_interval(del * neg_x);
            }
        }

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        r_iv[i] = res;
    }

    let mut c_mat = vec![Interval::ZERO; n * n];

    for i in 0..n {
        let row_off = i * n;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            for k in 0..n {
                let rik = r[(i, k)];
                acc.add_prod(-rik, a_mid[(k, j)]);

                let del = a_del[k * n + j];

                if del != Interval::ZERO {
                    let neg_r = Interval::point(-rik).map_err(|_| SolveError::NonFinite)?;
                    acc.add_interval(neg_r * del);
                }
            }

            let entry = acc.finish();

            if !entry.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            c_mat[row_off + j] = entry;
        }
    }

    let contraction_norm_inf = matrix_inf_norm_upper(&c_mat, n)?;
    let z_rhs = mul_point_mat_interval_vec(r.view(), &r_iv)?;
    let (z_cert, iterations) = krawczyk_linear_loop(&z_rhs, &c_mat, opts)?;

    let mut enclosures = Vec::with_capacity(n);

    for i in 0..n {
        let enc = Interval::point(x_tilde[i]).map_err(|_| SolveError::NonFinite)? + z_cert[i];

        if !enc.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        enclosures.push(enc);
    }

    build_verified_linear_solution(enclosures, x_tilde, iterations, contraction_norm_inf)
}

fn build_eigen_jacobian(
    a: MatrixView<'_, f64>,
    lambda_tilde: f64,
    v_tilde: &[f64],
    m: usize,
) -> Result<Mat<f64>, SolveError> {
    let n = a.nrows();
    let mut jac = Mat::<f64>::try_zeros(n, n)?;

    for i in 0..n {
        for j in 0..n {
            if j == m {
                jac[(i, m)] = -v_tilde[i];
            } else if i == j {
                jac[(i, j)] = a[(i, j)] - lambda_tilde;
            } else {
                jac[(i, j)] = a[(i, j)];
            }
        }
    }

    Ok(jac)
}

fn check_eigen_jacobian_contraction(
    c_mat: &[Interval<f64>],
    r: MatrixView<'_, f64>,
    box_w: &[Interval<f64>],
    m: usize,
) -> Result<bool, SolveError> {
    let n = box_w.len();
    let wm = box_w[m];
    let mut weights = vec![0.0_f64; n];
    let mut weights_valid = true;

    for i in 0..n {
        let rad = box_w[i].radius().ok_or(SolveError::NonFinite)?;

        if rad > 0.0 && rad.is_finite() {
            weights[i] = rad;
        } else {
            weights_valid = false;
        }
    }

    let mut unweighted_max = 0.0_f64;
    let mut weighted_max = 0.0_f64;

    for i in 0..n {
        let row_off = i * n;
        let mut row_unweighted = Interval::ZERO;
        let mut row_weighted = Interval::ZERO;

        for j in 0..n {
            let entry = if j != m {
                let rij = Interval::point(r[(i, j)]).map_err(|_| SolveError::NonFinite)?;
                c_mat[row_off + j] + rij * wm
            } else {
                let mut col_m = c_mat[row_off + m];

                for k in 0..n {
                    if k != m {
                        let rik = Interval::point(r[(i, k)]).map_err(|_| SolveError::NonFinite)?;
                        col_m += rik * box_w[k];
                    }
                }

                col_m
            };

            let mag = entry.magnitude().ok_or(SolveError::NonFinite)?;

            if !mag.is_finite() {
                return Ok(false);
            }

            let mag_iv = Interval::point(mag).map_err(|_| SolveError::NonFinite)?;
            row_unweighted += mag_iv;

            if weights_valid {
                let wj = Interval::point(weights[j]).map_err(|_| SolveError::NonFinite)?;
                row_weighted += mag_iv * wj;
            }
        }

        if let Some(u) = row_unweighted.upper() {
            if u > unweighted_max {
                unweighted_max = u;
            }
        } else {
            unweighted_max = f64::INFINITY;
        }

        if weights_valid {
            let wi = Interval::point(weights[i]).map_err(|_| SolveError::NonFinite)?;

            match row_weighted.checked_div(wi) {
                Ok(q) => {
                    if let Some(u) = q.upper() {
                        if u > weighted_max {
                            weighted_max = u;
                        }
                    } else {
                        weighted_max = f64::INFINITY;
                    }
                }
                Err(_) => {
                    weighted_max = f64::INFINITY;
                }
            }
        }
    }

    Ok((unweighted_max.is_finite() && unweighted_max < 1.0)
        || (weights_valid && weighted_max.is_finite() && weighted_max < 1.0))
}

/// Certify a simple real eigenpair `(λ*, v*)` of a general (symmetric or non-symmetric)
/// real matrix `A` near `(approx_lambda, approx_vec)` via Rump's `verifyeig` Krawczyk
/// interval Newton operator.
///
/// Fixing the largest-magnitude coordinate `v_m = approx_vec[m]`, this solves the exact
/// `n × n` nonlinear system `F(u, μ) = A (ṽ + u) - (λ̃ + μ)(ṽ + u) = 0` (`u_m = 0`) and
/// proves both strict interior inclusion `G([Y]) ⊂ int([Y])` and Jacobian contraction
/// `ρ(I - R F'(w)) < 1` on `[Y]`, certifying both exact containment and algebraic simplicity
/// of `λ*`.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid or `approx_vec` is the zero
/// vector, [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`]
/// if `approx_vec.len() != a.nrows()`, [`SolveError::NonFinite`] if any input is non-finite,
/// or a numeric [`SolveError`] if the eigenpair is defective, multiple, or fails Krawczyk
/// verification within `opts.max_krawczyk_iters`.
pub fn verify_eigenpair(
    a: MatrixView<'_, f64>,
    approx_lambda: f64,
    approx_vec: VectorView<'_, f64>,
    opts: VerifiedOptions,
) -> Result<VerifiedEigenpair, SolveError> {
    opts.validate()?;

    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if approx_vec.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (approx_vec.len(), 1),
        });
    }

    if n == 0 {
        return Err(SolveError::DimensionMismatch {
            expected: (1, 1),
            actual: (0, 0),
        });
    }

    if !approx_lambda.is_finite() {
        return Err(SolveError::NonFinite);
    }

    for i in 0..n {
        if !approx_vec[i].is_finite() {
            return Err(SolveError::NonFinite);
        }

        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let mut m = 0usize;
    let mut v_max = 0.0_f64;

    for i in 0..n {
        let av = approx_vec[i].abs();

        if av > v_max {
            v_max = av;
            m = i;
        }
    }

    if v_max == 0.0 {
        return Err(SolveError::InvalidOption {
            name: "approx_vec",
            requirement: "non-zero vector",
        });
    }

    let mut lambda_tilde = approx_lambda;
    let mut v_tilde: Vec<f64> = (0..n).map(|i| approx_vec[i]).collect();

    // Polish (lambda_tilde, v_tilde) with compensated Newton steps while keeping v_tilde[m] fixed.
    for _ in 0..opts.refine_steps {
        let Ok(jac) = build_eigen_jacobian(a, lambda_tilde, &v_tilde, m) else {
            break;
        };

        let Ok(lu) = Lu::new(jac.view()) else {
            break;
        };

        let mut f0 = vec![0.0_f64; n];
        let mut max_f0 = 0.0_f64;

        for i in 0..n {
            let mut acc = CompIntervalAcc::new();

            for j in 0..n {
                acc.add_prod(a[(i, j)], v_tilde[j]);
            }

            acc.add_prod(-lambda_tilde, v_tilde[i]);

            let Some(mid) = acc.finish().midpoint() else {
                break;
            };

            f0[i] = mid;
            let fa = mid.abs();

            if fa > max_f0 {
                max_f0 = fa;
            }
        }

        if max_f0 == 0.0 {
            break;
        }

        let Ok(step) = lu.solve_vec(VectorView::from_slice(&f0)) else {
            break;
        };

        let mut max_step = 0.0_f64;
        let mut valid_step = true;

        for i in 0..n {
            let s = step[i];

            if !s.is_finite() {
                valid_step = false;
                break;
            }

            let sa = s.abs();

            if sa > max_step {
                max_step = sa;
            }
        }

        if !valid_step {
            break;
        }

        let scale = lambda_tilde.abs().max(v_max).max(1.0);

        if max_step > 0.5 * scale {
            break;
        }

        let new_lam = lambda_tilde - step[m];

        if !new_lam.is_finite() {
            break;
        }

        lambda_tilde = new_lam;

        for j in 0..n {
            if j != m {
                let nv = v_tilde[j] - step[j];

                if nv.is_finite() {
                    v_tilde[j] = nv;
                }
            }
        }

        if max_step <= 1e-16 * scale {
            break;
        }
    }

    let jac = build_eigen_jacobian(a, lambda_tilde, &v_tilde, m)?;
    let lu = Lu::new(jac.view())?;
    let r = lu.inverse()?;

    // Certified residual [f0] ∋ A ṽ - λ̃ ṽ.
    let mut f0_iv = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();

        for j in 0..n {
            acc.add_prod(a[(i, j)], v_tilde[j]);
        }

        acc.add_prod(-lambda_tilde, v_tilde[i]);

        let res = acc.finish();

        if !res.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        f0_iv[i] = res;
    }

    // Certified [neg_z] ∋ -R F(0).
    let z_pos = mul_point_mat_interval_vec(r.view(), &f0_iv)?;
    let neg_z: Vec<Interval<f64>> = z_pos.into_iter().map(|iv| -iv).collect();

    // Certified [C] ∋ I - R J using the exact algebraic definition of J without rounding A_jj - λ̃.
    let mut c_mat = vec![Interval::ZERO; n * n];

    for i in 0..n {
        let row_off = i * n;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(1.0);
            }

            if j != m {
                for k in 0..n {
                    acc.add_prod(-r[(i, k)], a[(k, j)]);
                }

                acc.add_prod(r[(i, j)], lambda_tilde);
            } else {
                for k in 0..n {
                    acc.add_prod(r[(i, k)], v_tilde[k]);
                }
            }

            let entry = acc.finish();

            if !entry.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            c_mat[row_off + j] = entry;
        }
    }

    // Krawczyk epsilon-inflation loop on G(w) = -R F(0) + (I - R J) w + R (μ u).
    let mut x = neg_z.clone();
    let mut y = vec![Interval::ZERO; n];
    let mut q_vec = vec![Interval::ZERO; n];
    let mut z_out = vec![Interval::ZERO; n];

    for iter in 0..opts.max_krawczyk_iters {
        for i in 0..n {
            y[i] = inflate_interval(x[i], opts.inflation_eps, opts.inflation_eta)?;
        }

        let ym = y[m];

        for j in 0..n {
            q_vec[j] = if j == m { Interval::ZERO } else { ym * y[j] };
        }

        let rq = mul_point_mat_interval_vec(r.view(), &q_vec)?;
        let mut all_strict = true;

        for i in 0..n {
            let row_off = i * n;
            let mut acc = neg_z[i] + rq[i];

            for j in 0..n {
                acc += c_mat[row_off + j] * y[j];
            }

            if !acc.is_bounded() {
                return Err(SolveError::Inaccurate);
            }

            z_out[i] = acc;

            if !strict_subset_of(acc, y[i]) {
                all_strict = false;
            }
        }

        if all_strict && check_eigen_jacobian_contraction(&c_mat, r.view(), &y, m)? {
            // One sound tightening pass: fixed point w* ∈ z_out satisfies w* = G(w*).
            let zm = z_out[m];

            for j in 0..n {
                q_vec[j] = if j == m {
                    Interval::ZERO
                } else {
                    zm * z_out[j]
                };
            }

            if let Ok(rq_tight) = mul_point_mat_interval_vec(r.view(), &q_vec) {
                let mut z_next = vec![Interval::ZERO; n];

                for i in 0..n {
                    let row_off = i * n;
                    let mut acc = neg_z[i] + rq_tight[i];

                    for j in 0..n {
                        acc += c_mat[row_off + j] * z_out[j];
                    }

                    let inter = z_out[i].intersection(acc);
                    z_next[i] = if !inter.is_empty() && inter.is_bounded() {
                        inter
                    } else {
                        z_out[i]
                    };
                }

                z_out = z_next;
            }

            let eigenvalue =
                Interval::point(lambda_tilde).map_err(|_| SolveError::NonFinite)? + z_out[m];

            if !eigenvalue.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            let mut eigenvector = Vec::with_capacity(n);

            for j in 0..n {
                let vj = if j == m {
                    Interval::point(v_tilde[m]).map_err(|_| SolveError::NonFinite)?
                } else {
                    Interval::point(v_tilde[j]).map_err(|_| SolveError::NonFinite)? + z_out[j]
                };

                if !vj.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                eigenvector.push(vj);
            }

            return Ok(VerifiedEigenpair {
                eigenvalue,
                eigenvector,
                iterations: iter + 1,
            });
        }

        x.copy_from_slice(&z_out);
    }

    Err(SolveError::ConvergenceFailure)
}

/// Compute mathematically certified enclosures for all `n` ordered real eigenvalues of a
/// real symmetric matrix `A = Aᵀ`.
///
/// Combines a rigorous global Weyl/polar-factor perturbation theorem (which holds for
/// arbitrary clustered or multiple eigenvalues, including Wilkinson matrices) with Rump
/// [`verify_eigenpair`] tightening on provably separated clusters and Krylov–Bogoliubov
/// per-column Rayleigh-quotient disks.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if any
/// entry is non-finite, [`SolveError::NotHermitian`] if `a[(i, j)] != a[(j, i)]`, or a
/// numeric [`SolveError`] if the underlying symmetric eigensolver fails or orthogonality
/// cannot be certified (`||Vᵀ V - I||_F >= 1`).
pub fn verify_symmetric_eigen(
    a: MatrixView<'_, f64>,
) -> Result<VerifiedSymmetricSpectrum, SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if n == 0 {
        return Ok(VerifiedSymmetricSpectrum {
            eigenvalues: Vec::new(),
            max_radius: 0.0,
        });
    }

    for i in 0..n {
        if !a[(i, i)].is_finite() {
            return Err(SolveError::NonFinite);
        }

        for j in (i + 1)..n {
            let aij = a[(i, j)];
            let aji = a[(j, i)];

            if !aij.is_finite() || !aji.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if aij != aji {
                return Err(SolveError::NotHermitian);
            }
        }
    }

    if n == 1 {
        let ev = Interval::point(a[(0, 0)]).map_err(|_| SolveError::NonFinite)?;

        return Ok(VerifiedSymmetricSpectrum {
            eigenvalues: vec![ev],
            max_radius: 0.0,
        });
    }

    let eig = HermitianEigen::new(a, Side::Lower)?;
    let lambdas = eig.eigenvalues();
    let v = eig.eigenvectors();

    // Rigorously bound ||A V - V Λ||_F and per-column residuals ||A v_j - λ_j v_j||_2.
    let mut res_sq_total = Interval::ZERO;
    let mut col_res_sq = vec![Interval::ZERO; n];

    for j in 0..n {
        let lam_j = lambdas[j];
        let mut col_sum = Interval::ZERO;

        for i in 0..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                acc.add_prod(a[(i, k)], v[(k, j)]);
            }

            acc.add_prod(-v[(i, j)], lam_j);

            let r_ij = acc.finish();

            if !r_ij.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            col_sum += r_ij.square();
        }

        col_res_sq[j] = col_sum;
        res_sq_total += col_sum;
    }

    // Rigorously bound ||Vᵀ V - I||_F and per-column norms ||v_j||_2.
    let mut orth_sq_total = Interval::ZERO;
    let mut col_norm_sq = vec![Interval::ZERO; n];

    for i in 0..n {
        for j in i..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                acc.add_prod(v[(k, i)], v[(k, j)]);
            }

            if i == j {
                let n2 = acc.finish();

                if !n2.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                col_norm_sq[i] = n2;
                acc.add_point(-1.0);
                let e_ii = acc.finish();

                if !e_ii.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                orth_sq_total += e_ii.square();
            } else {
                let e_ij = acc.finish();

                if !e_ij.is_bounded() {
                    return Err(SolveError::OutOfRange);
                }

                let sq = e_ij.square();
                orth_sq_total += sq + sq;
            }
        }
    }

    let rho_iv = res_sq_total.sqrt().map_err(|_| SolveError::NonFinite)?;
    let eps_iv = orth_sq_total.sqrt().map_err(|_| SolveError::NonFinite)?;
    let eps_hi = eps_iv.upper().ok_or(SolveError::NonFinite)?;

    if !eps_hi.is_finite() || eps_hi >= 1.0 {
        return Err(SolveError::Inaccurate);
    }

    // Exact Weyl bound on Qᵀ A Q - Λ where Q = V (I + E)^(-1/2) is exactly orthogonal:
    //   ||Qᵀ A Q - Λ||_2 <= ρ / sqrt(1 - ε) + sqrt(1 + ε) * (λ_max - λ_min) * ((1 - ε)^(-1/2) - 1).
    let eps_bound = Interval::from_bounds(0.0, eps_hi).map_err(|_| SolveError::NonFinite)?;
    let sqrt_one_minus = (Interval::ONE - eps_bound)
        .sqrt()
        .map_err(|_| SolveError::Inaccurate)?;
    let sqrt_one_plus = (Interval::ONE + eps_bound)
        .sqrt()
        .map_err(|_| SolveError::OutOfRange)?;
    let inv_sqrt_one_minus = Interval::ONE
        .checked_div(sqrt_one_minus)
        .map_err(|_| SolveError::Inaccurate)?;
    let t_norm = inv_sqrt_one_minus - Interval::ONE;

    let spread = Interval::point(lambdas[n - 1]).map_err(|_| SolveError::NonFinite)?
        - Interval::point(lambdas[0]).map_err(|_| SolveError::NonFinite)?;
    let term1 = rho_iv
        .checked_div(sqrt_one_minus)
        .map_err(|_| SolveError::Inaccurate)?;
    let term2 = sqrt_one_plus * spread * t_norm;
    let delta_hi = (term1 + term2).upper().ok_or(SolveError::OutOfRange)?;

    if !delta_hi.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    let delta_sym =
        Interval::from_bounds(-delta_hi, delta_hi).map_err(|_| SolveError::OutOfRange)?;
    let mut weyl = Vec::with_capacity(n);

    for &lam in lambdas {
        let iv = Interval::point(lam).map_err(|_| SolveError::NonFinite)? + delta_sym;

        if !iv.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        weyl.push(iv);
    }

    // Partition indices into maximal overlapping Weyl clusters so any tightening respects
    // exact eigenvalue counts and ordering by the pigeonhole principle.
    let mut enclosures = weyl.clone();
    let eigenpair_opts = VerifiedOptions::default();
    let mut col_buf = vec![0.0_f64; n];
    let mut start = 0usize;

    while start < n {
        let mut end = start;

        while end + 1 < n {
            let hi = weyl[end].upper().ok_or(SolveError::NonFinite)?;
            let next_lo = weyl[end + 1].lower().ok_or(SolveError::NonFinite)?;

            if hi >= next_lo {
                end += 1;
            } else {
                break;
            }
        }

        let left_bound = if start > 0 {
            weyl[start - 1].upper()
        } else {
            None
        };
        let right_bound = if end + 1 < n {
            weyl[end + 1].lower()
        } else {
            None
        };

        // For an isolated singleton cluster, Krylov-Bogoliubov gives an O(n^2) certified
        // tightening before attempting full Krawczyk verify_eigenpair.
        if start == end
            && let (Ok(r_norm), Ok(v_norm)) = (col_res_sq[start].sqrt(), col_norm_sq[start].sqrt())
            && let Ok(kb_rad_iv) = r_norm.checked_div(v_norm)
            && let Some(kb_hi) = kb_rad_iv.upper()
            && kb_hi.is_finite()
            && let Ok(kb_sym) = Interval::from_bounds(-kb_hi, kb_hi)
            && let Ok(lam_pt) = Interval::point(lambdas[start])
        {
            let kb_iv = lam_pt + kb_sym;
            let strictly_inside_gap = left_bound
                .is_none_or(|lb| kb_iv.lower().is_some_and(|lo| lo > lb))
                && right_bound.is_none_or(|rb| kb_iv.upper().is_some_and(|hi| hi < rb));

            if strictly_inside_gap {
                let inter = enclosures[start].intersection(kb_iv);

                if !inter.is_empty() && inter.is_bounded() {
                    enclosures[start] = inter;
                }
            }
        }

        // Attempt Rump verify_eigenpair on every member of the cluster (for tractable sizes).
        let cluster_len = end - start + 1;

        if n <= 64 {
            let mut verified_cluster: Vec<Interval<f64>> = Vec::with_capacity(cluster_len);
            let mut all_ok = true;

            for k in start..=end {
                for r_idx in 0..n {
                    col_buf[r_idx] = v[(r_idx, k)];
                }

                match verify_eigenpair(
                    a,
                    lambdas[k],
                    VectorView::from_slice(&col_buf),
                    eigenpair_opts,
                ) {
                    Ok(pair) => verified_cluster.push(pair.eigenvalue),
                    Err(_) => {
                        all_ok = false;
                        break;
                    }
                }
            }

            if all_ok {
                verified_cluster.sort_by(|x, y| {
                    let xl = x.lower().unwrap_or(f64::NAN);
                    let yl = y.lower().unwrap_or(f64::NAN);
                    xl.total_cmp(&yl)
                });

                let mut disjoint_and_separated = left_bound
                    .is_none_or(|lb| verified_cluster[0].lower().is_some_and(|lo| lo > lb))
                    && right_bound.is_none_or(|rb| {
                        verified_cluster[cluster_len - 1]
                            .upper()
                            .is_some_and(|hi| hi < rb)
                    });

                if disjoint_and_separated {
                    for t in 0..(cluster_len - 1) {
                        let t_hi = verified_cluster[t].upper();
                        let next_lo = verified_cluster[t + 1].lower();

                        if !matches!((t_hi, next_lo), (Some(h), Some(l)) if h < l) {
                            disjoint_and_separated = false;
                            break;
                        }
                    }
                }

                if disjoint_and_separated {
                    let mut tightened = Vec::with_capacity(cluster_len);
                    let mut all_nonempty = true;

                    for t in 0..cluster_len {
                        let inter = enclosures[start + t].intersection(verified_cluster[t]);

                        if inter.is_empty() || !inter.is_bounded() {
                            all_nonempty = false;
                            break;
                        }

                        tightened.push(inter);
                    }

                    if all_nonempty {
                        for (t, iv) in tightened.into_iter().enumerate() {
                            enclosures[start + t] = iv;
                        }
                    }
                }
            }
        }

        start = end + 1;
    }

    let mut max_radius = 0.0_f64;

    for &iv in &enclosures {
        let rad = iv.radius().ok_or(SolveError::NonFinite)?;

        if rad > max_radius {
            max_radius = rad;
        }
    }

    Ok(VerifiedSymmetricSpectrum {
        eigenvalues: enclosures,
        max_radius,
    })
}

/// Certify complex Gershgorin disks for `A` via a real candidate similarity pair `(x_mat, y_mat)`
/// (`y_mat ≈ x_mat⁻¹`), a block partition `blocks` (`size ∈ {1, 2}`), and positive per-block
/// diagonal similarity weights `block_weights`.
fn certify_similarity_gershgorin(
    a: MatrixView<'_, f64>,
    x_mat: MatrixView<'_, f64>,
    y_mat: MatrixView<'_, f64>,
    blocks: &[(usize, usize)],
    block_weights: &[f64],
) -> Result<VerifiedGeneralSpectrum, SolveError> {
    let n = a.nrows();

    // Expand per-block weights into length-n diagonal entries so D commutes with block-unitary U.
    let mut d_vec = vec![1.0_f64; n];

    for (&(start, size), &w) in blocks.iter().zip(block_weights) {
        if !w.is_finite() || w <= 0.0 {
            return Err(SolveError::OutOfRange);
        }

        for slot in d_vec.iter_mut().skip(start).take(size) {
            *slot = w;
        }
    }

    // Rigorous [F] ∋ Y X - I and scaled ||D⁻¹ F D||_∞.
    let mut f_scaled_max = 0.0_f64;

    for i in 0..n {
        let di = Interval::point(d_vec[i]).map_err(|_| SolveError::NonFinite)?;
        let mut row_sum = Interval::ZERO;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            if i == j {
                acc.add_point(-1.0);
            }

            for k in 0..n {
                acc.add_prod(y_mat[(i, k)], x_mat[(k, j)]);
            }

            let f_ij = acc.finish();

            if !f_ij.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            let dj = Interval::point(d_vec[j]).map_err(|_| SolveError::NonFinite)?;
            let ratio = dj.checked_div(di).map_err(|_| SolveError::OutOfRange)?;
            let term = (f_ij * ratio).abs();
            row_sum += term;
        }

        let hi = row_sum.upper().ok_or(SolveError::OutOfRange)?;

        if !hi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if hi > f_scaled_max {
            f_scaled_max = hi;
        }
    }

    if f_scaled_max >= 1.0 {
        return Err(SolveError::Inaccurate);
    }

    // Rigorous [P] ∋ A X.
    let mut p_mid = vec![0.0_f64; n * n];
    let mut p_del = vec![Interval::ZERO; n * n];

    for i in 0..n {
        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                acc.add_prod(a[(i, k)], x_mat[(k, j)]);
            }

            let pij = acc.finish();
            let mid = pij.midpoint().ok_or(SolveError::OutOfRange)?;
            p_mid[i * n + j] = mid;
            p_del[i * n + j] = pij - Interval::point(mid).map_err(|_| SolveError::NonFinite)?;
        }
    }

    // Rigorous [M_tilde] ∋ D⁻¹ (Y A X) D = D⁻¹ (Y P) D, plus ||M_tilde||_∞.
    let mut m_tilde = vec![Interval::ZERO; n * n];
    let mut m_norm_inf = 0.0_f64;

    for i in 0..n {
        let di = Interval::point(d_vec[i]).map_err(|_| SolveError::NonFinite)?;
        let mut row_sum = Interval::ZERO;

        for j in 0..n {
            let mut acc = CompIntervalAcc::new();

            for k in 0..n {
                let yik = y_mat[(i, k)];
                acc.add_prod(yik, p_mid[k * n + j]);

                let del = p_del[k * n + j];

                if del != Interval::ZERO {
                    let y_iv = Interval::point(yik).map_err(|_| SolveError::NonFinite)?;
                    acc.add_interval(y_iv * del);
                }
            }

            let m_ij = acc.finish();

            if !m_ij.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            let dj = Interval::point(d_vec[j]).map_err(|_| SolveError::NonFinite)?;
            let ratio = dj.checked_div(di).map_err(|_| SolveError::OutOfRange)?;
            let scaled = m_ij * ratio;

            if !scaled.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            m_tilde[i * n + j] = scaled;
            row_sum += scaled.abs();
        }

        let hi = row_sum.upper().ok_or(SolveError::OutOfRange)?;

        if !hi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if hi > m_norm_inf {
            m_norm_inf = hi;
        }
    }

    let has_2x2 = blocks.iter().any(|&(_, sz)| sz == 2);
    let u_factor = if has_2x2 {
        Interval::point(2.0).map_err(|_| SolveError::NonFinite)?
    } else {
        Interval::ONE
    };

    let phi_iv = Interval::from_bounds(0.0, f_scaled_max).map_err(|_| SolveError::NonFinite)?;
    let one_minus_phi = Interval::ONE - phi_iv;
    let m_norm_iv = Interval::from_bounds(0.0, m_norm_inf).map_err(|_| SolveError::NonFinite)?;
    let eta_sim_iv = (u_factor * phi_iv * m_norm_iv)
        .checked_div(one_minus_phi)
        .map_err(|_| SolveError::Inaccurate)?;

    let half = Interval::point(0.5).map_err(|_| SolveError::NonFinite)?;
    let sqrt2 = Interval::point(2.0)
        .map_err(|_| SolveError::NonFinite)?
        .sqrt()
        .map_err(|_| SolveError::NonFinite)?;
    let inv_sqrt2 = Interval::ONE
        .checked_div(sqrt2)
        .map_err(|_| SolveError::NonFinite)?;

    let mut disks = Vec::with_capacity(n);
    let mut max_radius = 0.0_f64;

    for &(r_start, r_size) in blocks {
        if r_size == 1 {
            let diag = m_tilde[r_start * n + r_start];
            let center_re = diag.midpoint().ok_or(SolveError::OutOfRange)?;
            let mut rad_iv =
                (diag - Interval::point(center_re).map_err(|_| SolveError::NonFinite)?).abs()
                    + eta_sim_iv;

            for &(c_start, c_size) in blocks {
                if c_start == r_start {
                    continue;
                }

                if c_size == 1 {
                    rad_iv += m_tilde[r_start * n + c_start].abs();
                } else {
                    let a0 = m_tilde[r_start * n + c_start];
                    let a1 = m_tilde[r_start * n + c_start + 1];
                    rad_iv += a0.hypot(a1) * sqrt2;
                }
            }

            let radius = rad_iv.upper().ok_or(SolveError::OutOfRange)?;

            if !radius.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if radius > max_radius {
                max_radius = radius;
            }

            disks.push(VerifiedComplexDisk {
                center_re,
                center_im: 0.0,
                radius,
            });
        } else {
            // Unitary 2x2 transformation U_2^* M_bb U_2 diagonalizes normal 2x2 real blocks.
            let a00 = m_tilde[r_start * n + r_start];
            let a01 = m_tilde[r_start * n + r_start + 1];
            let a10 = m_tilde[(r_start + 1) * n + r_start];
            let a11 = m_tilde[(r_start + 1) * n + r_start + 1];

            let re_iv = (a00 + a11) * half;
            let im_iv = (a01 - a10) * half;
            let off_re_iv = (a00 - a11) * half;
            let off_im_iv = (a01 + a10) * half;

            let center_re = re_iv.midpoint().ok_or(SolveError::OutOfRange)?;
            let center_im = im_iv.midpoint().ok_or(SolveError::OutOfRange)?;

            let center_err = (re_iv
                - Interval::point(center_re).map_err(|_| SolveError::NonFinite)?)
            .hypot(im_iv - Interval::point(center_im).map_err(|_| SolveError::NonFinite)?);
            let intra_off = off_re_iv.hypot(off_im_iv);
            let mut rad_iv = center_err + intra_off + eta_sim_iv;

            for &(c_start, c_size) in blocks {
                if c_start == r_start {
                    continue;
                }

                if c_size == 1 {
                    let b0 = m_tilde[r_start * n + c_start];
                    let b1 = m_tilde[(r_start + 1) * n + c_start];
                    rad_iv += b0.hypot(b1) * inv_sqrt2;
                } else {
                    let p = m_tilde[r_start * n + c_start];
                    let q = m_tilde[r_start * n + c_start + 1];
                    let s = m_tilde[(r_start + 1) * n + c_start];
                    let t = m_tilde[(r_start + 1) * n + c_start + 1];

                    let t1 = ((p + t) * half).hypot((q - s) * half);
                    let t2 = ((p - t) * half).hypot((q + s) * half);
                    rad_iv += t1 + t2;
                }
            }

            let radius = rad_iv.upper().ok_or(SolveError::OutOfRange)?;

            if !radius.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if radius > max_radius {
                max_radius = radius;
            }

            disks.push(VerifiedComplexDisk {
                center_re,
                center_im,
                radius,
            });
            disks.push(VerifiedComplexDisk {
                center_re,
                center_im: -center_im,
                radius,
            });
        }
    }

    Ok(VerifiedGeneralSpectrum { disks, max_radius })
}

/// Compute mathematically certified complex Gershgorin disks enclosing every eigenvalue of a
/// general (possibly non-symmetric or defective) real square matrix `A`.
///
/// Computes the real Schur decomposition `A ≈ Q T Qᵀ`, verifies similarity residuals and
/// orthogonality/invertibility defects in outward-rounded [`Interval<f64>`] arithmetic, and
/// certifies Gershgorin disks for both `1 × 1` real and `2 × 2` complex-conjugate blocks.
/// When a well-conditioned real eigenvector basis exists, block-diagonal similarity achieves
/// near-machine-precision disks; otherwise, diagonally scaled Schur-Gershgorin certification
/// still yields guaranteed enclosures even for defective Jordan blocks.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::NonFinite`] if any
/// entry is non-finite, or a numeric [`SolveError`] if the Schur decomposition fails or no
/// certified similarity bound with defect `< 1` can be established.
pub fn verify_general_eigenvalues(
    a: MatrixView<'_, f64>,
) -> Result<VerifiedGeneralSpectrum, SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    if n == 0 {
        return Ok(VerifiedGeneralSpectrum {
            disks: Vec::new(),
            max_radius: 0.0,
        });
    }

    for i in 0..n {
        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    if n == 1 {
        return Ok(VerifiedGeneralSpectrum {
            disks: vec![VerifiedComplexDisk {
                center_re: a[(0, 0)],
                center_im: 0.0,
                radius: 0.0,
            }],
            max_radius: 0.0,
        });
    }

    let schur = Schur::new(a)?;
    let q = schur.q();
    let t = schur.t();
    let blocks = schur_blocks(t);
    let num_blocks = blocks.len();
    let mut best: Option<VerifiedGeneralSpectrum> = None;

    // Strategy 1: real block-diagonalization from Schur right eigenvectors (tight ~1e-14 disks
    // whenever A has a well-conditioned eigenvector basis).
    if let Ok(vecs) = schur.right_eigenvectors() {
        let mut x_eig = Mat::<f64>::try_zeros(n, n)?;

        for &(start, size) in &blocks {
            if size == 1 {
                for r in 0..n {
                    x_eig[(r, start)] = vecs[(r, start)].re;
                }
            } else {
                for r in 0..n {
                    x_eig[(r, start)] = vecs[(r, start)].re;
                    x_eig[(r, start + 1)] = vecs[(r, start)].im;
                }
            }
        }

        if let Ok(lu_x) = Lu::new(x_eig.view())
            && let Ok(y_eig) = lu_x.inverse()
        {
            let unit_weights = vec![1.0_f64; num_blocks];

            if let Ok(spec) =
                certify_similarity_gershgorin(a, x_eig.view(), y_eig.view(), &blocks, &unit_weights)
            {
                best = Some(spec);
            }
        }
    }

    // Strategy 2: balanced real Schur similarity Q S with geometric block diagonal scaling
    // (always works, including on defective Jordan blocks).
    let mut x_schur = Mat::<f64>::try_zeros(n, n)?;
    let mut y_schur = Mat::<f64>::try_zeros(n, n)?;
    let mut s_diag = vec![1.0_f64; n];

    for &(start, size) in &blocks {
        if size == 2 {
            let b_val = t[(start, start + 1)].abs();
            let c_val = t[(start + 1, start)].abs();

            if b_val > 0.0 && c_val > 0.0 {
                let ratio = c_val / b_val;

                if ratio.is_finite() && ratio > 0.0 {
                    let s = gemmstone_core::Elementary::sqrt(ratio);

                    if s.is_finite() && s > 1e-100 && s < 1e100 {
                        s_diag[start + 1] = s;
                    }
                }
            }
        }
    }

    for i in 0..n {
        for j in 0..n {
            x_schur[(i, j)] = q[(i, j)] * s_diag[j];
            y_schur[(i, j)] = q[(j, i)] / s_diag[i];
        }
    }

    let step_shifts: &[i32] = if best.is_some() {
        &[0]
    } else {
        &[0, 1, 2, 4, 8, 12, 16, 20, 24]
    };

    for &shift in step_shifts {
        let mut weights = Vec::with_capacity(num_blocks);
        let mut ok_weights = true;
        let step_factor = if shift == 0 {
            1.0
        } else {
            let mut f = 1.0_f64;

            for _ in 0..shift {
                f *= 0.5;
            }

            f
        };
        let mut cur = 1.0_f64;

        for _ in 0..num_blocks {
            if cur < 1e-150 || !cur.is_finite() {
                ok_weights = false;
                break;
            }

            weights.push(cur);
            cur *= step_factor;
        }

        if !ok_weights {
            continue;
        }

        if let Ok(spec) =
            certify_similarity_gershgorin(a, x_schur.view(), y_schur.view(), &blocks, &weights)
        {
            let replace = match &best {
                None => true,
                Some(prev) => spec.max_radius < prev.max_radius,
            };

            if replace {
                best = Some(spec);
            }
        }
    }

    best.ok_or(SolveError::Inaccurate)
}
