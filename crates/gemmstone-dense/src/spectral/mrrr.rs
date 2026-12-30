//! Multiple Relatively Robust Representations (`MRRR` / LAPACK `dsyevr` / `dstemr`,
//! Dhillon–Parlett–Vömel 2006) for full and partial-spectrum real symmetric / complex Hermitian
//! tridiagonal eigendecompositions in $O(n k)$ tridiagonal eigenvector time.
//!
//! Supports:
//! - Full spectrum ([`EigenRange::All`]),
//! - Value interval selection ([`EigenRange::Value`], closed interval `[low, high]`), and
//! - 0-based inclusive index range selection ([`EigenRange::Index`], `first..=last`).
//!
//! Algorithm:
//! 1. Splits the real symmetric tridiagonal `T` into unreduced subblocks.
//! 2. Isolates ONLY the `k` requested eigenvalues via Kahan's exact monotonic Sturm-sequence
//!    `LDL^T` inertia counting and bisection (`dstebz`).
//! 3. Builds a tree of shifted Relatively Robust Representations `T - sigma * I = L D L^T`
//!    (`dlarre` / `dlarrv`), computing well-separated eigenvectors in $O(n)$ each via optimal
//!    twisted factorizations `N_r D_r N_r^T` (`dlar1v`) with Rayleigh-quotient refinement,
//!    re-shifting tight clusters to child RRRs, and applying local Modified Gram–Schmidt only
//!    across numerically indistinguishable multiplicities.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::mat::Mat;
use alloc::{vec, vec::Vec};
use gemmstone_core::{Elementary, Executor, Float, KernelReal};

/// Eigenvalue subset specification for [`crate::HermitianEigen::compute_range`] and `MRRR`
/// (`dsyevr`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum EigenRange<R: KernelReal> {
    /// Compute all `n` eigenpairs (`0..n`).
    #[default]
    All,
    /// Compute all eigenpairs whose eigenvalues fall within the closed interval `[low, high]`.
    Value {
        /// Lower bound `vl` of the target interval (inclusive).
        low: R,
        /// Upper bound `vu` of the target interval (inclusive).
        high: R,
    },
    /// Compute the eigenpairs at 0-based ascending indices `first..=last` (inclusive).
    Index {
        /// First 0-based ascending eigenvalue index `il` (`0 <= first <= last < n`).
        first: usize,
        /// Last 0-based ascending eigenvalue index `iu` (`first <= last < n`).
        last: usize,
    },
}

/// Tuning parameters for the `MRRR` (`dsyevr` / `dstemr`) eigensolver.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MrrrOptions<R: KernelReal> {
    /// Absolute eigenvalue stopping tolerance (`None` uses `4 * EPSILON * ||T||`).
    pub abstol: Option<R>,
    /// Minimum relative eigenvalue gap required to declare an eigenpair well-separated inside the
    /// current RRR (`default = 2e-2`).
    pub rel_gap_tol: R,
}

impl<R: KernelReal> Default for MrrrOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            abstol: None,
            rel_gap_tol: R::from_f64(2e-2),
        }
    }
}

/// Validate [`EigenRange`] and [`MrrrOptions`] against matrix dimension `n`.
pub(super) fn validate_mrrr_args<R: KernelReal>(
    n: usize,
    range: EigenRange<R>,
    options: MrrrOptions<R>,
) -> Result<(), SolveError> {
    if let Some(abstol) = options.abstol
        && (!abstol.is_finite() || abstol < R::ZERO)
    {
        return Err(SolveError::InvalidOption {
            name: "abstol",
            requirement: "finite and nonnegative",
        });
    }

    if !options.rel_gap_tol.is_finite() || options.rel_gap_tol <= R::ZERO {
        return Err(SolveError::InvalidOption {
            name: "rel_gap_tol",
            requirement: "finite and positive",
        });
    }

    match range {
        EigenRange::All => Ok(()),
        EigenRange::Value { low, high } => {
            if !low.is_finite() || !high.is_finite() || low > high {
                return Err(SolveError::InvalidOption {
                    name: "range",
                    requirement: "finite interval with low <= high",
                });
            }

            Ok(())
        }
        EigenRange::Index { first, last } => {
            if n == 0 || first > last || last >= n {
                return Err(SolveError::InvalidOption {
                    name: "range",
                    requirement: "0 <= first <= last < n",
                });
            }

            Ok(())
        }
    }
}

/// Compute the selected eigenpairs `(eigenvalues, Z)` of a real symmetric tridiagonal matrix
/// `(d[0..n], e[0..n-1])` via `MRRR` (`dstemr`), returning ascending eigenvalues (length `k`) and
/// orthonormal tridiagonal eigenvectors `Z` (`n × k`).
pub(super) fn tridiag_mrrr<R: KernelReal>(
    d: &[R],
    e: &[R],
    range: EigenRange<R>,
    options: MrrrOptions<R>,
    exec: Executor<'_>,
) -> Result<(Vec<R>, Mat<R>), SolveError> {
    exec.check_cancelled()?;
    let n = d.len();
    validate_mrrr_args(n, range, options)?;

    if n == 0 {
        return Ok((Vec::new(), Mat::zeros(0, 0)));
    }

    // Work in `f64` internally for maximal Sturm & RRR accuracy across both `f32` and `f64`.
    let d64: Vec<f64> = d.iter().map(|&v| v.to_f64()).collect();
    let mut e64: Vec<f64> = vec![0.0; n.saturating_sub(1)];

    for i in 0..n.saturating_sub(1) {
        e64[i] = e[i].to_f64();
    }

    let eps = if R::IS_F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };

    // 1. Split `T` into unreduced subblocks `[start..end)`.
    let mut blocks: Vec<(usize, usize)> = Vec::new();
    let mut blk_start = 0usize;

    for i in 0..n.saturating_sub(1) {
        let thresh = eps * (Elementary::sqrt(d64[i].abs()) * Elementary::sqrt(d64[i + 1].abs()));

        if e64[i].abs() <= thresh || e64[i] == 0.0 {
            e64[i] = 0.0;
            blocks.push((blk_start, i + 1));
            blk_start = i + 1;
        }
    }

    blocks.push((blk_start, n));

    // Global Gershgorin spectral bounds `[g_min, g_max]` and matrix norm.
    let (g_min, g_max, t_norm) = gershgorin_bounds(&d64, &e64);
    let abstol = options
        .abstol
        .map(|a| a.to_f64())
        .unwrap_or(2.0 * eps * eps * t_norm.max(1e-300));
    let rel_gap_tol = options.rel_gap_tol.to_f64().clamp(1e-6, 0.25);

    // 2. Convert `Index { first, last }` into a tight global value bracket `[vl_eff, vu_eff]`
    //    via global Sturm bisection, so each block only extracts its contributing eigenvalues!
    let (sel_lo, sel_hi, idx_filter) = match range {
        EigenRange::All => (g_min, g_max, None),
        EigenRange::Value { low, high } => (low.to_f64(), high.to_f64(), None),
        EigenRange::Index { first, last } => {
            let e_sq_all: Vec<f64> = e64.iter().map(|&v| v * v).collect();
            let lo_val = bisect_kth_eigenvalue(&d64, &e_sq_all, g_min, g_max, first, abstol, eps);
            let hi_val = bisect_kth_eigenvalue(&d64, &e_sq_all, g_min, g_max, last, abstol, eps);
            let pad = (32.0 * eps * t_norm).max(4.0 * abstol);
            (lo_val - pad, hi_val + pad, Some((first, last)))
        }
    };

    // 3. Extract eigenvalues and MRRR eigenvectors independently for every unreduced block.
    let mut all_pairs: Vec<(f64, usize, Vec<f64>)> = Vec::new();

    for &(start, end) in &blocks {
        exec.check_cancelled()?;
        let nb = end - start;
        let db = &d64[start..end];
        let eb = &e64[start..end.saturating_sub(1)];

        if nb == 1 {
            let lam = db[0];

            if lam >= sel_lo && lam <= sel_hi {
                all_pairs.push((lam, start, vec![1.0]));
            }

            continue;
        }

        let (b_min, b_max, b_norm) = gershgorin_bounds(db, eb);

        if b_max < sel_lo || b_min > sel_hi {
            continue;
        }

        let b_lo = sel_lo.max(b_min);
        let b_hi = sel_hi.min(b_max);
        let eb_sq: Vec<f64> = eb.iter().map(|&v| v * v).collect();
        let b_tol = abstol.min(2.0 * eps * eps * b_norm.max(1e-300));

        let w_block = bisect_interval_eigenvalues(db, &eb_sq, b_lo, b_hi, b_tol, eps, exec)?;

        if w_block.is_empty() {
            continue;
        }

        let z_block = mrrr_block_eigenvectors(
            db,
            eb,
            &w_block,
            b_min,
            b_max,
            b_norm,
            rel_gap_tol,
            eps,
            exec,
        )?;

        for (j, &lam) in w_block.iter().enumerate() {
            all_pairs.push((lam, start, z_block[j].clone()));
        }
    }

    // 4. Sort globally ascending and apply exact index slicing if `EigenRange::Index`.
    all_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    if let Some((first, last)) = idx_filter {
        let e_sq_all: Vec<f64> = e64.iter().map(|&v| v * v).collect();
        let count_before = sturm_count_lt(&d64, &e_sq_all, sel_lo);
        let drop_front = first.saturating_sub(count_before);
        let want = last - first + 1;

        if drop_front < all_pairs.len() {
            all_pairs.drain(0..drop_front);
        }

        if all_pairs.len() > want {
            all_pairs.truncate(want);
        }
    } else if let EigenRange::Value { low, high } = range {
        let lo_f = low.to_f64();
        let hi_f = high.to_f64();
        all_pairs.retain(|p| p.0 >= lo_f && p.0 <= hi_f);
    }

    let k = all_pairs.len();
    let mut eigs_out = Vec::with_capacity(k);
    let mut z_out = Mat::<R>::zeros(n, k);

    for (col_idx, (lam, blk_start, vec_blk)) in all_pairs.into_iter().enumerate() {
        eigs_out.push(R::from_f64(lam));

        for (local_r, val) in vec_blk.into_iter().enumerate() {
            z_out[(blk_start + local_r, col_idx)] = R::from_f64(val);
        }
    }

    Ok((eigs_out, z_out))
}

/// Compute Gershgorin lower bound, upper bound, and infinity norm for symmetric tridiagonal `(d, e)`.
fn gershgorin_bounds(d: &[f64], e: &[f64]) -> (f64, f64, f64) {
    let n = d.len();
    let mut g_min = f64::INFINITY;
    let mut g_max = f64::NEG_INFINITY;
    let mut norm = 0.0_f64;

    for i in 0..n {
        let left = if i > 0 { e[i - 1].abs() } else { 0.0 };
        let right = if i + 1 < n { e[i].abs() } else { 0.0 };
        let rad = left + right;
        g_min = g_min.min(d[i] - rad);
        g_max = g_max.max(d[i] + rad);
        norm = norm.max(d[i].abs() + rad);
    }

    let pad = 64.0 * f64::EPSILON * norm.max(1.0);
    (g_min - pad, g_max + pad, norm)
}

/// Kahan's exact monotonic Sturm count: number of eigenvalues `<= sigma`.
#[inline]
fn sturm_count_le(d: &[f64], e_sq: &[f64], sigma: f64) -> usize {
    let n = d.len();
    let pivmin = 1e-300_f64;
    let mut count = 0usize;
    let mut d_cur = d[0] - sigma;

    if d_cur <= 0.0 {
        count += 1;
    }

    for i in 1..n {
        let denom = if d_cur == 0.0 { -pivmin } else { d_cur };
        d_cur = (d[i] - sigma) - e_sq[i - 1] / denom;

        if d_cur <= 0.0 {
            count += 1;
        }
    }

    count
}

/// Number of eigenvalues strictly `< sigma`.
#[inline]
fn sturm_count_lt(d: &[f64], e_sq: &[f64], sigma: f64) -> usize {
    let n = d.len();
    let pivmin = 1e-300_f64;
    let mut count = 0usize;
    let mut d_cur = d[0] - sigma;

    if d_cur < 0.0 {
        count += 1;
    }

    for i in 1..n {
        let denom = if d_cur == 0.0 { pivmin } else { d_cur };
        d_cur = (d[i] - sigma) - e_sq[i - 1] / denom;

        if d_cur < 0.0 {
            count += 1;
        }
    }

    count
}

/// Bisect the exact `k`-th (0-based ascending) eigenvalue of `(d, e_sq)` within `[g_min, g_max]`.
fn bisect_kth_eigenvalue(
    d: &[f64],
    e_sq: &[f64],
    g_min: f64,
    g_max: f64,
    k: usize,
    abstol: f64,
    eps: f64,
) -> f64 {
    let mut lo = g_min;
    let mut hi = g_max;
    let target = k + 1;

    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let width = hi - lo;
        let tol = (4.0 * eps * lo.abs().max(hi.abs())).max(abstol);

        if width <= tol || mid == lo || mid == hi {
            return mid;
        }

        if sturm_count_le(d, e_sq, mid) >= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    0.5 * (lo + hi)
}

/// Isolate all eigenvalues of unreduced tridiagonal `(d, e_sq)` in `[vl, vu]` via Sturm bisection.
fn bisect_interval_eigenvalues(
    d: &[f64],
    e_sq: &[f64],
    vl: f64,
    vu: f64,
    abstol: f64,
    eps: f64,
    exec: Executor<'_>,
) -> Result<Vec<f64>, SolveError> {
    let c_lo = sturm_count_lt(d, e_sq, vl);
    let c_hi = sturm_count_le(d, e_sq, vu);

    if c_hi <= c_lo {
        return Ok(Vec::new());
    }

    let mut stack: Vec<(f64, f64, usize, usize)> = vec![(vl, vu, c_lo, c_hi)];
    let mut eigs: Vec<f64> = Vec::with_capacity(c_hi - c_lo);

    while let Some((mut lo, mut hi, cl, mut ch)) = stack.pop() {
        exec.check_cancelled()?;

        loop {
            let count = ch - cl;

            if count == 0 {
                break;
            }

            let mid = 0.5 * (lo + hi);
            let tol = (4.0 * eps * lo.abs().max(hi.abs())).max(abstol);

            if (hi - lo) <= tol || mid == lo || mid == hi {
                for _ in 0..count {
                    eigs.push(mid);
                }

                break;
            }

            let cm = sturm_count_le(d, e_sq, mid);

            if cm == cl {
                lo = mid;
            } else if cm == ch {
                hi = mid;
            } else {
                // Push upper half, continue immediately on lower half (depth <= 64).
                stack.push((mid, hi, cm, ch));
                hi = mid;
                ch = cm;
            }
        }
    }

    eigs.sort_by(|a, b| a.total_cmp(b));
    Ok(eigs)
}

/// Shifted Relatively Robust Representation `T - sigma * I = L D L^T` of an unreduced tridiagonal.
struct Rrr {
    sigma: f64,
    l: Vec<f64>,
    d: Vec<f64>,
}

/// Factor `T - sigma * I = L D L^T`, returning `None` if an intermediate pivot is zero or grows
/// unstably (`> max_growth * t_norm`).
fn factor_shifted_ldl(d_orig: &[f64], e_orig: &[f64], sigma: f64, max_pivot: f64) -> Option<Rrr> {
    let n = d_orig.len();
    let mut l = vec![0.0_f64; n.saturating_sub(1)];
    let mut d = vec![0.0_f64; n];

    d[0] = d_orig[0] - sigma;

    if !d[0].is_finite() || d[0].abs() < 1e-300 || d[0].abs() > max_pivot {
        return None;
    }

    for i in 0..(n - 1) {
        let li = e_orig[i] / d[i];

        if !li.is_finite() {
            return None;
        }

        l[i] = li;
        let d_next = (d_orig[i + 1] - sigma) - li * e_orig[i];

        if !d_next.is_finite() || d_next.abs() < 1e-300 || d_next.abs() > max_pivot {
            return None;
        }

        d[i + 1] = d_next;
    }

    Some(Rrr { sigma, l, d })
}

/// Compute `k` orthonormal eigenvectors of unreduced tridiagonal `(d, e)` at eigenvalues `w`
/// using the Dhillon–Parlett MRRR representation tree + twisted factorizations (`dlar1v`).
#[allow(clippy::too_many_arguments)]
fn mrrr_block_eigenvectors(
    d: &[f64],
    e: &[f64],
    w: &[f64],
    b_min: f64,
    b_max: f64,
    b_norm: f64,
    rel_gap_tol: f64,
    eps: f64,
    exec: Executor<'_>,
) -> Result<Vec<Vec<f64>>, SolveError> {
    let n = d.len();
    let k = w.len();
    let mut vecs: Vec<Vec<f64>> = vec![Vec::new(); k];

    // Root RRR shifted strictly below `b_min` so `T - sigma_root * I` is SPD (optimal stability).
    let root_pad = (b_max - b_min).max(b_norm.max(1.0)) * 1e-3 + 64.0 * eps * b_norm.max(1.0);
    let root_rrr = factor_shifted_ldl(d, e, b_min - root_pad, f64::MAX)
        .or_else(|| factor_shifted_ldl(d, e, b_min - 1.0 - b_norm, f64::MAX));

    let Some(root_rrr) = root_rrr else {
        // Fallback: direct twisted inverse iteration on every eigenvalue + MGS.
        for (j, &lam) in w.iter().enumerate() {
            vecs[j] = direct_tridiag_eigenvector(d, e, lam, b_norm, eps);
        }

        orthonormalize_range(&mut vecs, 0..k);
        return Ok(vecs);
    };

    // Worklist of `(rrr, range_start, range_end, depth)`.
    let mut queue: Vec<(Rrr, usize, usize, usize)> = vec![(root_rrr, 0, k, 0)];

    while let Some((rrr, start, end, depth)) = queue.pop() {
        exec.check_cancelled()?;
        let count = end - start;

        if count == 0 {
            continue;
        }

        if count == 1 {
            let mu = w[start] - rrr.sigma;
            vecs[start] = twisted_eigenvector_from_rrr(&rrr, d, e, mu, w[start], b_norm, eps);
            continue;
        }

        // Partition `[start..end)` into well-separated singletons and tight clusters relative to
        // the current RRR shift `rrr.sigma`.
        let mut i = start;

        while i < end {
            let mu_i = w[i] - rrr.sigma;
            let scale_i = mu_i.abs().max(eps * b_norm.max(1.0));
            let gap_left = if i > start {
                (w[i] - w[i - 1]).abs() / scale_i
            } else {
                f64::INFINITY
            };
            let gap_right = if i + 1 < end {
                (w[i + 1] - w[i]).abs() / scale_i
            } else {
                f64::INFINITY
            };

            if gap_left >= rel_gap_tol && gap_right >= rel_gap_tol {
                vecs[i] = twisted_eigenvector_from_rrr(&rrr, d, e, mu_i, w[i], b_norm, eps);
                i += 1;
                continue;
            }

            // Collect contiguous cluster `[c_start..c_end)`.
            let c_start = i;
            let mut c_end = i + 1;

            while c_end < end {
                let mu_prev = w[c_end - 1] - rrr.sigma;
                let mu_cur = w[c_end] - rrr.sigma;
                let sc = mu_prev.abs().max(mu_cur.abs()).max(eps * b_norm.max(1.0));

                if (w[c_end] - w[c_end - 1]).abs() / sc < rel_gap_tol {
                    c_end += 1;
                } else {
                    break;
                }
            }

            let c_spread = (w[c_end - 1] - w[c_start]).abs();

            // Attempt to build a child RRR shifted close to the cluster to increase relative gaps.
            if depth < 8 && c_spread > 16.0 * eps * b_norm.max(1.0) {
                let tau_shift = c_spread.max(64.0 * eps * b_norm.max(1.0)) * 0.25;
                let max_piv = 1e2 * b_norm.max(1.0);
                let cand_left = w[c_start] - tau_shift;
                let cand_right = w[c_end - 1] + tau_shift;

                if let Some(child_rrr) = factor_shifted_ldl(d, e, cand_left, max_piv)
                    .or_else(|| factor_shifted_ldl(d, e, cand_right, max_piv))
                {
                    queue.push((child_rrr, c_start, c_end, depth + 1));
                    i = c_end;
                    continue;
                }
            }

            // Tight/degenerate cluster leaf: compute eigenvectors via twisted factorization
            // with deterministic micro-shifts or direct inverse iteration, then local MGS ONLY
            // across `[c_start..c_end)`.
            for j in c_start..c_end {
                let mu_j = w[j] - rrr.sigma;
                let mut v = twisted_eigenvector_from_rrr(&rrr, d, e, mu_j, w[j], b_norm, eps);

                // If the cluster has indistinguishable eigenvalues, verify residual and seed
                // orthogonal directions cleanly before local MGS.
                if j > c_start && (w[j] - w[j - 1]).abs() <= 64.0 * eps * b_norm.max(1.0) {
                    v = seeded_inverse_iteration(d, e, w[j], &vecs[c_start..j], b_norm, eps);
                }

                vecs[j] = v;
            }

            orthonormalize_range(&mut vecs, c_start..c_end);
            i = c_end;
        }
    }

    // Verify all vectors have length `n` (safety guard for any edge case).
    for v in &mut vecs {
        if v.len() != n {
            *v = vec![0.0; n];
            v[0] = 1.0;
        }
    }

    Ok(vecs)
}

/// Compute a single unit eigenvector in $O(n)$ using the Dhillon–Parlett twisted factorization
/// `N_r D_r N_r^T = L D L^T - mu * I` (`dlar1v`) with 1 Rayleigh-quotient refinement step.
fn twisted_eigenvector_from_rrr(
    rrr: &Rrr,
    d_orig: &[f64],
    e_orig: &[f64],
    mut mu: f64,
    lam_orig: f64,
    b_norm: f64,
    eps: f64,
) -> Vec<f64> {
    let n = rrr.d.len();
    let mut l_plus = vec![0.0_f64; n.saturating_sub(1)];
    let mut u_minus = vec![0.0_f64; n.saturating_sub(1)];
    let mut s_arr = vec![0.0_f64; n];
    let mut p_arr = vec![0.0_f64; n];
    let mut z = vec![0.0_f64; n];

    let mut best_z = vec![0.0_f64; n];
    let mut best_res = f64::INFINITY;

    for pass in 0..3 {
        // Forward dqds pass: `L D L^T - mu I = L_+ D_+ L_+^T`.
        let mut s = -mu;
        s_arr[0] = s;

        for i in 0..(n - 1) {
            let d_plus = rrr.d[i] + s;
            let li = rrr.l[i];
            let dl = rrr.d[i] * li;

            if d_plus == 0.0 || !d_plus.is_finite() {
                l_plus[i] = 0.0;
                s = -mu;
            } else {
                let lp = dl / d_plus;
                l_plus[i] = lp;
                s = lp * li * s - mu;
            }

            s_arr[i + 1] = s;
        }

        // Backward dqds pass: `L D L^T - mu I = U_- D_- U_-^T`.
        let mut p = rrr.d[n - 1] - mu;
        p_arr[n - 1] = p;

        for i in (0..(n - 1)).rev() {
            let li = rrr.l[i];
            let dl = rrr.d[i] * li;
            let d_minus = dl * li + p;

            if d_minus == 0.0 || !d_minus.is_finite() {
                u_minus[i] = 0.0;
                p = rrr.d[i] - mu;
            } else {
                let um = dl / d_minus;
                u_minus[i] = um;
                p = (rrr.d[i] / d_minus) * p - mu;
            }

            p_arr[i] = p;
        }

        // Select optimal twist index `r = argmin_i |gamma[i]|`, where `gamma[i] = s[i] + p[i] + mu`.
        let mut twist = 0usize;
        let mut best_gamma = 0.0_f64;
        let mut min_gamma = f64::INFINITY;

        for i in 0..n {
            let g_signed = s_arr[i] + p_arr[i] + mu;
            let g = g_signed.abs();

            if g < min_gamma {
                min_gamma = g;
                best_gamma = g_signed;
                twist = i;
            }
        }

        // Solve `N_r^T z = e_r` in O(n) with dynamic overflow/underflow rescaling.
        z[twist] = 1.0;

        for i in (0..twist).rev() {
            let val = -l_plus[i] * z[i + 1];
            z[i] = if val.is_finite() { val } else { 0.0 };

            if z[i].abs() > 1e100 {
                let inv = 1.0 / z[i].abs();

                for zj in &mut z[i..=twist] {
                    *zj *= inv;
                }
            }
        }

        for i in twist..(n - 1) {
            let val = -u_minus[i] * z[i];
            z[i + 1] = if val.is_finite() { val } else { 0.0 };

            if z[i + 1].abs() > 1e100 {
                let inv = 1.0 / z[i + 1].abs();

                for zj in &mut z[0..=(i + 1)] {
                    *zj *= inv;
                }
            }
        }

        normalize_f64(&mut z);
        let res = tridiag_residual_norm(d_orig, e_orig, &z, lam_orig);

        if res < best_res {
            best_res = res;
            best_z.copy_from_slice(&z);
        }

        if (pass >= 1 && best_res <= 4.0 * eps * b_norm.max(1.0)) || pass == 2 {
            break;
        }

        // Dhillon–Parlett exact shift-relative Rayleigh quotient correction (`dlar1v`):
        // `mu_new = mu + gamma[twist] * z_unit[twist]^2` (zero cancellation against `rrr.sigma`!).
        let rq_delta = best_gamma * z[twist] * z[twist];

        if rq_delta.is_finite() && rq_delta.abs() <= 0.25 * b_norm.max(1.0) {
            mu += rq_delta;
        } else {
            let rq = tridiag_rayleigh(d_orig, e_orig, &z);

            if rq.is_finite() {
                mu = rq - rrr.sigma;
            } else {
                break;
            }
        }
    }

    if best_res > 1e-6 * b_norm.max(1.0) {
        let refined = direct_tridiag_eigenvector(d_orig, e_orig, lam_orig, b_norm, eps);
        let ref_res = tridiag_residual_norm(d_orig, e_orig, &refined, lam_orig);

        if ref_res < best_res {
            return refined;
        }
    }

    best_z
}

/// Direct tridiagonal shifted inverse iteration (`O(n)` per step) used as a safeguard for extreme
/// element growth or degenerate clusters.
fn direct_tridiag_eigenvector(d: &[f64], e: &[f64], lam: f64, b_norm: f64, eps: f64) -> Vec<f64> {
    let n = d.len();
    let mut v = vec![0.0_f64; n];

    for (i, slot) in v.iter_mut().enumerate() {
        // Deterministic well-distributed seed.
        *slot = if i % 2 == 0 {
            1.0 + 0.01 * ((i % 17) as f64)
        } else {
            -(1.0 + 0.01 * ((i % 13) as f64))
        };
    }

    normalize_f64(&mut v);
    inverse_iter_tridiag(d, e, lam, &mut v, &[], b_norm, eps);
    v
}

/// Inverse iteration seeded orthogonally to existing cluster eigenvectors `prev`.
fn seeded_inverse_iteration(
    d: &[f64],
    e: &[f64],
    lam: f64,
    prev: &[Vec<f64>],
    b_norm: f64,
    eps: f64,
) -> Vec<f64> {
    let n = d.len();
    let seed_idx = prev.len();
    let mut v = vec![0.0_f64; n];

    for (i, slot) in v.iter_mut().enumerate() {
        let phase = ((i + 1) * (seed_idx + 3)) as f64;
        *slot = Float::fract(phase * 0.618_033_988_749_894_9) - 0.5;
    }

    project_out(&mut v, prev);
    normalize_f64(&mut v);
    inverse_iter_tridiag(d, e, lam, &mut v, prev, b_norm, eps);
    v
}

/// Solve `(T - lam * I) x = b` via partial-pivoted tridiagonal Gaussian elimination in `O(n)`
/// for up to 5 inverse iteration steps.
fn inverse_iter_tridiag(
    d: &[f64],
    e: &[f64],
    lam: f64,
    v: &mut [f64],
    orth: &[Vec<f64>],
    b_norm: f64,
    eps: f64,
) {
    let n = d.len();
    let piv_floor = (eps * b_norm.max(1.0)).max(1e-300);

    // Factor `(T - lam * I)` once with partial pivoting (`O(n)`).
    let mut diag = vec![0.0_f64; n];
    let mut sup1 = vec![0.0_f64; n];
    let mut sup2 = vec![0.0_f64; n];
    let mut mult = vec![0.0_f64; n];
    let mut swapped = vec![false; n];

    for i in 0..n {
        diag[i] = d[i] - lam;

        if i + 1 < n {
            sup1[i] = e[i];
        }
    }

    for i in 0..(n - 1) {
        let sub = e[i];

        if sub.abs() > diag[i].abs() {
            swapped[i] = true;
            let tmp_d = diag[i];
            diag[i] = sub;
            let next_d = diag[i + 1];
            let cur_s1 = sup1[i];
            sup1[i] = next_d;

            if i + 2 < n {
                sup2[i] = e[i + 1];
            }

            let piv = if diag[i].abs() < piv_floor {
                piv_floor
            } else {
                diag[i]
            };
            let m = tmp_d / piv;
            mult[i] = m;
            diag[i + 1] = cur_s1 - m * sup1[i];

            if i + 2 < n {
                sup1[i + 1] = -m * sup2[i];
            }
        } else {
            let piv = if diag[i].abs() < piv_floor {
                if diag[i] < 0.0 { -piv_floor } else { piv_floor }
            } else {
                diag[i]
            };
            diag[i] = piv;
            let m = sub / piv;
            mult[i] = m;
            diag[i + 1] -= m * sup1[i];
        }
    }

    if diag[n - 1].abs() < piv_floor {
        diag[n - 1] = if diag[n - 1] < 0.0 {
            -piv_floor
        } else {
            piv_floor
        };
    }

    for _ in 0..5 {
        for i in 0..(n - 1) {
            if swapped[i] {
                v.swap(i, i + 1);
            }

            v[i + 1] -= mult[i] * v[i];
        }

        for i in (0..n).rev() {
            let mut sum = v[i];

            if i + 1 < n {
                sum -= sup1[i] * v[i + 1];
            }

            if i + 2 < n {
                sum -= sup2[i] * v[i + 2];
            }

            v[i] = sum / diag[i];
        }

        if !orth.is_empty() {
            project_out(v, orth);
        }

        normalize_f64(v);

        if tridiag_residual_norm(d, e, v, lam) <= 16.0 * eps * b_norm.max(1.0) {
            break;
        }
    }
}

fn project_out(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for b in basis {
            let dot: f64 = v.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();

            for (x, &y) in v.iter_mut().zip(b.iter()) {
                *x -= dot * y;
            }
        }
    }
}

fn orthonormalize_range(vecs: &mut [Vec<f64>], range: core::ops::Range<usize>) {
    for j in range.clone() {
        for _ in 0..2 {
            for i in range.start..j {
                let dot: f64 = vecs[j]
                    .iter()
                    .zip(vecs[i].iter())
                    .map(|(&x, &y)| x * y)
                    .sum();

                for k in 0..vecs[j].len() {
                    vecs[j][k] -= dot * vecs[i][k];
                }
            }
        }

        normalize_f64(&mut vecs[j]);
    }
}

fn normalize_f64(v: &mut [f64]) {
    let mut max_abs = 0.0_f64;

    for &x in v.iter() {
        max_abs = max_abs.max(x.abs());
    }

    if max_abs == 0.0 || !max_abs.is_finite() {
        if !v.is_empty() {
            v.fill(0.0);
            v[0] = 1.0;
        }

        return;
    }

    let mut norm_sq = 0.0_f64;

    for x in v.iter_mut() {
        *x /= max_abs;
        norm_sq += *x * *x;
    }

    let inv_norm = 1.0 / Elementary::sqrt(norm_sq);

    for x in v.iter_mut() {
        *x *= inv_norm;
    }
}

fn tridiag_rayleigh(d: &[f64], e: &[f64], v: &[f64]) -> f64 {
    let n = d.len();
    let mut acc = 0.0_f64;

    for i in 0..n {
        let mut tv = d[i] * v[i];

        if i > 0 {
            tv += e[i - 1] * v[i - 1];
        }

        if i + 1 < n {
            tv += e[i] * v[i + 1];
        }

        acc += v[i] * tv;
    }

    acc
}

fn tridiag_residual_norm(d: &[f64], e: &[f64], v: &[f64], lam: f64) -> f64 {
    let n = d.len();
    let mut sum_sq = 0.0_f64;

    for i in 0..n {
        let mut r = (d[i] - lam) * v[i];

        if i > 0 {
            r += e[i - 1] * v[i - 1];
        }

        if i + 1 < n {
            r += e[i] * v[i + 1];
        }

        sum_sq += r * r;
    }

    Elementary::sqrt(sum_sq)
}
