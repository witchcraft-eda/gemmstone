//! Mathematically certified Rump `verifylss` / Krawczyk linear and eigenvalue enclosures.
//!
//! Every enclosure returned by this module is certified using IEEE-754 outward-rounded
//! [`Interval<f64>`] arithmetic paired with error-free [`two_prod`] / [`two_sum`] compensated
//! dot-product accumulation. By Brouwer's fixed-point theorem, strict interior inclusion
//! `K([Y]) ⊂ int([Y])` mathematically proves both nonsingularity and exact containment; if
//! verification does not succeed, an error is always returned rather than an uncertified bound.
#![forbid(unsafe_code)]

mod eigen;
mod general_eigen;
mod linear;

use crate::error::SolveError;
use alloc::{vec, vec::Vec};
use broomstick_core::compensated::{two_prod, two_sum};
use broomstick_interval::Interval;
use gemmstone_core::MatrixView;

pub use eigen::{verify_eigenpair, verify_symmetric_eigen};
pub use general_eigen::verify_general_eigenvalues;
pub use linear::{
    verify_linear_system, verify_linear_system_interval, verify_linear_system_with_options,
};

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
    pub(super) fn validate(self) -> Result<(), SolveError> {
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
pub(super) struct CompIntervalAcc {
    s0: f64,
    s1: f64,
    s2: f64,
    err: Interval<f64>,
}

impl CompIntervalAcc {
    #[inline]
    pub(super) fn new() -> Self {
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
    pub(super) fn add_point(&mut self, x: f64) {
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
    pub(super) fn add_prod(&mut self, a: f64, b: f64) {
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
    pub(super) fn add_interval(&mut self, iv: Interval<f64>) {
        self.err += iv;
    }

    #[inline]
    pub(super) fn finish(self) -> Interval<f64> {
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
pub(super) fn strict_subset_of(inner: Interval<f64>, outer: Interval<f64>) -> bool {
    if !inner.is_bounded() || !outer.is_bounded() {
        return false;
    }

    match (inner.bounds(), outer.bounds()) {
        (Some((ilo, ihi)), Some((olo, ohi))) => ilo > olo && ihi < ohi,
        _ => false,
    }
}

pub(super) fn inflate_interval(
    iv: Interval<f64>,
    eps: f64,
    eta: f64,
) -> Result<Interval<f64>, SolveError> {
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

pub(super) fn mul_point_mat_interval_vec(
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
