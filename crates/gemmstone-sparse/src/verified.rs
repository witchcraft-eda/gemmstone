//! Mathematically certified Rump `verifylss` / Krawczyk sparse linear-system enclosures.
//!
//! Uses [`SparseLu`] to obtain an approximate inverse `R ≈ A⁻¹` and iteratively refined
//! solution `x̃`, then computes certified sparse residuals `[r] ∋ b - A x̃` and iteration
//! matrices `[C] ∋ I - R A` via exact [`two_prod`] / [`two_sum`] compensated outward-rounded
//! [`Interval<f64>`] arithmetic. Strict Krawczyk interior inclusion `K([Y]) ⊂ int([Y])`
//! mathematically proves both nonsingularity of sparse `A` and exact containment `x* ∈ [x]`.
#![forbid(unsafe_code)]

use crate::{CompressedView, Major, SparseIndex, SparseLu};
use broomstick_core::compensated::{two_prod, two_sum};
use broomstick_interval::Interval;
use gemmstone_core::{
    ConjTrans, Executor, MemBuffer, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_matrix::Mat;

/// Safe lower threshold for exact `two_prod(a, b)` error-free splitting.
const TWO_PROD_MIN_NORMAL: f64 = 1e-290;

/// Safe upper magnitude threshold for overflow-free exact `two_sum(a, b)`.
const TWO_SUM_MAX_SAFE: f64 = 1e300;

/// Configuration for sparse Rump `verifylss` / Krawczyk certified linear solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifiedSparseOptions {
    /// Maximum number of Krawczyk epsilon-inflation iterations (default: `15`).
    pub max_krawczyk_iters: usize,
    /// Multiplicative epsilon-inflation factor applied during each iteration (default: `0.1`).
    pub inflation_eps: f64,
    /// Additive inflation floor used to escape zero-width points (default: `1e-300`).
    pub inflation_eta: f64,
    /// Number of compensated iterative refinement steps used to polish the approximate
    /// solution prior to Krawczyk verification (default: `4`).
    pub refine_steps: usize,
}

impl Default for VerifiedSparseOptions {
    fn default() -> Self {
        Self {
            max_krawczyk_iters: 15,
            inflation_eps: 0.1,
            inflation_eta: 1e-300,
            refine_steps: 4,
        }
    }
}

impl VerifiedSparseOptions {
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

/// Mathematically certified enclosure of the exact solution `x* = A⁻¹ b` of a sparse linear
/// system `A x = b`.
///
/// A successful result certifies via Brouwer's fixed-point theorem that `A` is nonsingular
/// and that `x*_i ∈ enclosures[i]` for every `0 <= i < n`.
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedSparseSolution {
    /// Certified componentwise intervals guaranteed to contain every exact solution entry `x*_i`.
    pub enclosures: Vec<Interval<f64>>,
    /// Polished floating-point approximate solution `x̃`.
    pub approximate: Vec<f64>,
    /// Number of Krawczyk inflation iterations executed until strict interior inclusion held.
    pub iterations: usize,
    /// Rigorous upper bound on `max_i rad(enclosures[i])`.
    pub max_radius: f64,
    /// Rigorous upper bound on the maximum relative radius across all components.
    pub max_relative_radius: f64,
    /// Rigorous outward-rounded upper bound on `||I - R A||_∞`.
    pub contraction_norm_inf: f64,
}

impl VerifiedSparseSolution {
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

/// Error-free 3-word compensated accumulator backed by an outward-rounded [`Interval<f64>`] tail.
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
    fn reset(&mut self) {
        self.s0 = 0.0;
        self.s1 = 0.0;
        self.s2 = 0.0;
        self.err = Interval::ZERO;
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

fn sparse_residual_intervals<I: SparseIndex>(
    a_csc: CompressedView<'_, f64, I>,
    b: &[f64],
    x: &[f64],
) -> Result<Vec<Interval<f64>>, SolveError> {
    let n = a_csc.nrows();
    let mut accs = vec![CompIntervalAcc::new(); n];

    for (i, acc) in accs.iter_mut().enumerate() {
        acc.add_point(b[i]);
    }

    for (j, &xj) in x.iter().enumerate().take(n) {
        let (rows, vals) = a_csc.lane(j);

        for (&row_i, &a_ij) in rows.iter().zip(vals) {
            accs[row_i.to_usize()].add_prod(-a_ij, xj);
        }
    }

    let mut out = Vec::with_capacity(n);

    for acc in accs {
        let iv = acc.finish();

        if !iv.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        out.push(iv);
    }

    Ok(out)
}

fn compute_sparse_c_matrix<I: SparseIndex>(
    r: &Mat<f64>,
    a_csc: CompressedView<'_, f64, I>,
) -> Result<Vec<Interval<f64>>, SolveError> {
    let n = a_csc.nrows();
    let mut c_mat = vec![Interval::ZERO; n * n];
    let mut col_accs = vec![CompIntervalAcc::new(); n];

    for j in 0..n {
        for acc in &mut col_accs {
            acc.reset();
        }

        col_accs[j].add_point(1.0);
        let (rows, vals) = a_csc.lane(j);

        for (&row_k, &a_kj) in rows.iter().zip(vals) {
            let k = row_k.to_usize();

            for (i, acc) in col_accs.iter_mut().enumerate() {
                acc.add_prod(-r[(i, k)], a_kj);
            }
        }

        for (i, &acc) in col_accs.iter().enumerate() {
            let entry = acc.finish();

            if !entry.is_bounded() {
                return Err(SolveError::OutOfRange);
            }

            c_mat[i * n + j] = entry;
        }
    }

    Ok(c_mat)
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

fn refine_sparse_inverse_once<I: SparseIndex>(
    a_csc: CompressedView<'_, f64, I>,
    lu: &SparseLu<f64, I>,
    r: &Mat<f64>,
    scratch: &mut MemBuffer,
) -> Result<Mat<f64>, SolveError> {
    let n = a_csc.nrows();
    let mut delta = Mat::<f64>::try_zeros(n, n)?;
    let mut col_accs = vec![CompIntervalAcc::new(); n];

    for j in 0..n {
        for acc in &mut col_accs {
            acc.reset();
        }

        col_accs[j].add_point(1.0);

        for k in 0..n {
            let r_kj = r[(k, j)];

            if r_kj == 0.0 {
                continue;
            }

            let (rows, vals) = a_csc.lane(k);

            for (&row_i, &a_ik) in rows.iter().zip(vals) {
                col_accs[row_i.to_usize()].add_prod(-a_ik, r_kj);
            }
        }

        for (i, &acc) in col_accs.iter().enumerate() {
            delta[(i, j)] = acc.finish().midpoint().ok_or(SolveError::NonFinite)?;
        }
    }

    lu.solve_in_place(delta.view_mut(), ConjTrans::NoTrans, Executor::Seq, scratch)?;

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

fn mul_r_interval_vec(r: &Mat<f64>, v: &[Interval<f64>]) -> Result<Vec<Interval<f64>>, SolveError> {
    let n = r.nrows();
    let mut v_mid = vec![0.0_f64; n];
    let mut v_del = vec![Interval::ZERO; n];

    for k in 0..n {
        let mid = v[k].midpoint().ok_or(SolveError::NonFinite)?;
        v_mid[k] = mid;
        v_del[k] = v[k] - Interval::point(mid).map_err(|_| SolveError::NonFinite)?;
    }

    let mut out = vec![Interval::ZERO; n];

    for i in 0..n {
        let mut acc = CompIntervalAcc::new();

        for k in 0..n {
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

fn verify_sparse_csc<I: SparseIndex>(
    a_csc: CompressedView<'_, f64, I>,
    b: &[f64],
    opts: VerifiedSparseOptions,
) -> Result<VerifiedSparseSolution, SolveError> {
    let n = a_csc.nrows();
    let lu = SparseLu::new(a_csc)?;
    let mut scratch = MemBuffer::new(StackReq::EMPTY);

    let x_col = lu.solve_vec(VectorView::from_slice(b))?;
    let mut x_tilde: Vec<f64> = (0..n).map(|i| x_col[i]).collect();

    // Compensated iterative refinement on the approximate sparse solution.
    let mut res_buf = vec![0.0_f64; n];

    for _ in 0..opts.refine_steps {
        let Ok(r_iv) = sparse_residual_intervals(a_csc, b, &x_tilde) else {
            break;
        };

        let mut max_res = 0.0_f64;

        for i in 0..n {
            let Some(mid) = r_iv[i].midpoint() else {
                max_res = f64::NAN;
                break;
            };

            res_buf[i] = mid;
            let ra = mid.abs();

            if ra > max_res {
                max_res = ra;
            }
        }

        if !max_res.is_finite() || max_res == 0.0 {
            break;
        }

        if lu
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut res_buf),
                ConjTrans::NoTrans,
                Executor::Seq,
                &mut scratch,
            )
            .is_err()
        {
            break;
        }

        let mut max_delta = 0.0_f64;
        let mut ok_update = true;

        for i in 0..n {
            let d = res_buf[i];

            if !d.is_finite() {
                ok_update = false;
                break;
            }

            let updated = x_tilde[i] + d;

            if !updated.is_finite() {
                ok_update = false;
                break;
            }

            x_tilde[i] = updated;
            let da = d.abs();

            if da > max_delta {
                max_delta = da;
            }
        }

        if !ok_update || max_delta == 0.0 {
            break;
        }
    }

    // Compute approximate inverse columns R ≈ A⁻¹ via batched SparseLu::solve_in_place.
    let mut r_mat = Mat::<f64>::try_identity(n)?;
    lu.solve_in_place(
        r_mat.view_mut(),
        ConjTrans::NoTrans,
        Executor::Seq,
        &mut scratch,
    )?;

    for i in 0..n {
        for j in 0..n {
            if !r_mat[(i, j)].is_finite() {
                return Err(SolveError::OutOfRange);
            }
        }
    }

    let mut c_mat = compute_sparse_c_matrix(&r_mat, a_csc)?;
    let mut contraction_norm_inf = matrix_inf_norm_upper(&c_mat, n)?;

    if contraction_norm_inf >= 0.25 && opts.refine_steps > 0 {
        for _ in 0..2 {
            let Ok(r_cand) = refine_sparse_inverse_once(a_csc, &lu, &r_mat, &mut scratch) else {
                break;
            };

            let Ok(c_cand) = compute_sparse_c_matrix(&r_cand, a_csc) else {
                break;
            };

            let Ok(norm_cand) = matrix_inf_norm_upper(&c_cand, n) else {
                break;
            };

            if norm_cand < contraction_norm_inf {
                r_mat = r_cand;
                c_mat = c_cand;
                contraction_norm_inf = norm_cand;
            } else {
                break;
            }
        }
    }

    let r_iv = sparse_residual_intervals(a_csc, b, &x_tilde)?;
    let z_rhs = mul_r_interval_vec(&r_mat, &r_iv)?;

    // Gauss-Seidel Krawczyk epsilon-inflation fixed-point proof.
    let mut x = z_rhs.clone();
    let mut y = vec![Interval::ZERO; n];
    let mut work = vec![Interval::ZERO; n];
    let mut z_out = vec![Interval::ZERO; n];
    let mut certified_iters = None;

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

            certified_iters = Some(iter + 1);
            break;
        }

        x.copy_from_slice(&z_out);
    }

    let Some(iterations) = certified_iters else {
        return Err(SolveError::ConvergenceFailure);
    };

    let mut enclosures = Vec::with_capacity(n);
    let mut max_radius = 0.0_f64;
    let mut max_relative_radius = 0.0_f64;

    for i in 0..n {
        let enc = Interval::point(x_tilde[i]).map_err(|_| SolveError::NonFinite)? + z_out[i];

        if !enc.is_bounded() {
            return Err(SolveError::OutOfRange);
        }

        let rad = enc.radius().ok_or(SolveError::NonFinite)?;

        if !rad.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        if rad > max_radius {
            max_radius = rad;
        }

        let mig = enc.mignitude().ok_or(SolveError::NonFinite)?;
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

        enclosures.push(enc);
    }

    Ok(VerifiedSparseSolution {
        enclosures,
        approximate: x_tilde,
        iterations,
        max_radius,
        max_relative_radius,
        contraction_norm_inf,
    })
}

/// Compute a mathematically certified enclosure of the exact solution `x* = A⁻¹ b` for a
/// sparse linear system `A x = b` (CSC or CSR) using default [`VerifiedSparseOptions`].
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `a` is not square, [`SolveError::DimensionMismatch`]
/// if `b.len() != a.nrows()`, [`SolveError::NonFinite`] if any entry of `a` or `b` is NaN or
/// infinite, [`SolveError::Structure`] if CSR-to-CSC conversion overflows index range `I`, or
/// a numeric [`SolveError`] if `a` is singular or strict Krawczyk verification does not
/// succeed.
pub fn verify_sparse_linear_system<I: SparseIndex>(
    a: CompressedView<'_, f64, I>,
    b: &[f64],
) -> Result<VerifiedSparseSolution, SolveError> {
    verify_sparse_linear_system_with_options(a, b, VerifiedSparseOptions::default())
}

/// Compute a mathematically certified enclosure of the exact solution `x* = A⁻¹ b` for a
/// sparse linear system `A x = b` (CSC or CSR) with explicit [`VerifiedSparseOptions`].
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `opts` is invalid, [`SolveError::NonSquare`] if
/// `a` is not square, [`SolveError::DimensionMismatch`] if `b.len() != a.nrows()`,
/// [`SolveError::NonFinite`] if any entry of `a` or `b` is NaN or infinite,
/// [`SolveError::Structure`] if CSR-to-CSC conversion overflows index range `I`, or a numeric
/// [`SolveError`] if `a` is singular or strict Krawczyk fixed-point inclusion fails within
/// `opts.max_krawczyk_iters`.
pub fn verify_sparse_linear_system_with_options<I: SparseIndex>(
    a: CompressedView<'_, f64, I>,
    b: &[f64],
    opts: VerifiedSparseOptions,
) -> Result<VerifiedSparseSolution, SolveError> {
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
        return Ok(VerifiedSparseSolution {
            enclosures: Vec::new(),
            approximate: Vec::new(),
            iterations: 0,
            max_radius: 0.0,
            max_relative_radius: 0.0,
            contraction_norm_inf: 0.0,
        });
    }

    if a.values().iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err(SolveError::NonFinite);
    }

    match a.major() {
        Major::Col => verify_sparse_csc(a, b, opts),
        Major::Row => {
            let csc = a.to_csc()?;
            verify_sparse_csc(csc.as_view(), b, opts)
        }
    }
}
