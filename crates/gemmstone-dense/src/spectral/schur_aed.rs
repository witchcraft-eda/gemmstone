//! Level-3 Non-Symmetric Schur Acceleration:
//! - Exact power-of-2 balancing and permutation isolation (`dgebal` / `zgebal`),
//! - Blocked Level-3 Householder upper-Hessenberg reduction (`dgehrd` / `zgehrd`, LAPACK `dlahr2`),
//! - Braman–Byers–Mathias Aggressive Early Deflation (`AED` / `dlaqr3`) and Level-3 tightly-coupled
//!   multishift bulge chasing (`dlaqr5` / `dlaqr0`).
//!
//! All `dgehrd` and `dlaqr0` working storage is carved from [`MemStack`], ensuring **zero heap
//! allocations** on warm [`crate::SchurWorkspace`] calls.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::givens::Givens;
use crate::householder::{apply_householder_left, apply_householder_right, householder_small_real};
use crate::mat::Mat;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Arithmetic, Complex, Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN,
    Magnitude, MatrixView, MatrixViewMut, MemStack, One, StackReq, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req};

/// Panel width for blocked Level-3 Hessenberg reduction (`dgehrd` / `zgehrd`).
pub(super) const GEHRD_BLOCK: usize = 32;

/// Matrix dimension threshold at which blocked `dgehrd` and `dlaqr0` AED activate under `Auto`.
pub(super) const SCHUR_BLOCK_THRESHOLD: usize = 64;

/// Maximum AED / multishift diagonal window width (`<= 64`).
const AED_MAX_WIN: usize = 64;

/// Maximum simultaneous tightly-coupled multishift bulges in a single `dlaqr5` train.
const MAX_BULGES: usize = 16;

/// Balancing operation mode for [`balance_matrix`] (`LAPACK dgebal` / `zgebal`).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BalanceJob {
    /// Do not permute or scale.
    None,
    /// Isolate eigenvalues by exact orthogonal row/column permutations only.
    Permute,
    /// Apply exact power-of-2 diagonal similarity scaling `D^{-1} A D` only.
    Scale,
    /// Perform permutation isolation followed by exact power-of-2 diagonal scaling.
    #[default]
    Both,
}

/// Result of [`balance_matrix`] (`LAPACK dgebal` / `zgebal`), recording the isolated index
/// range `[ilo..=ihi]`, the exact row/column swap sequence, and exact power-of-2 diagonal scaling
/// exponents `D[i, i] = 2^{scale_exp[i]}` (`A_bal = D^{-1} P^T A P D`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatrixBalance<R: KernelReal> {
    job: BalanceJob,
    nrows: usize,
    ilo: usize,
    ihi: usize,
    swaps: Vec<(usize, usize)>,
    scale_exp: Vec<i32>,
    sweeps: usize,
    _marker: core::marker::PhantomData<R>,
}

impl<R: KernelReal> MatrixBalance<R> {
    /// Balancing policy used to construct this balance record.
    #[inline]
    pub fn job(&self) -> BalanceJob {
        self.job
    }

    /// Matrix dimension `n`.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Lower 0-based index of the active unreduced core `ilo..=ihi`.
    #[inline]
    pub fn ilo(&self) -> usize {
        self.ilo
    }

    /// Upper 0-based inclusive index of the active unreduced core `ilo..=ihi`.
    #[inline]
    pub fn ihi(&self) -> usize {
        self.ihi
    }

    /// Exact power-of-2 diagonal scaling factor `D[i, i] = 2^{scale_exp[i]}`.
    #[inline]
    pub fn scale(&self, i: usize) -> R {
        pow2_exact_real(self.scale_exp[i])
    }

    /// Exact base-2 diagonal scaling exponents (`D[i, i] = 2^{scale_exp[i]}`).
    #[inline]
    pub fn scale_exponents(&self) -> &[i32] {
        &self.scale_exp
    }

    /// Sequence of `(i, j)` symmetric row/column permutations applied during isolation.
    #[inline]
    pub fn swaps(&self) -> &[(usize, usize)] {
        &self.swaps
    }

    /// Number of diagonal scaling sweeps executed.
    #[inline]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// Returns `true` if no permutations and no scaling were applied.
    #[inline]
    pub fn is_identity(&self) -> bool {
        self.swaps.is_empty() && self.scale_exp.iter().all(|&e| e == 0)
    }
}

#[inline]
fn pow2_exact_real<R: KernelReal>(exp: i32) -> R {
    let clamped = if R::IS_F32 {
        exp.clamp(-126, 127)
    } else {
        exp.clamp(-1022, 1023)
    };

    R::from_f64(f64::from_bits(((clamped + 1023) as u64) << 52))
}

#[inline]
fn unbiased_exp2_f64(v: f64) -> i32 {
    debug_assert!(v > 0.0 && v.is_finite());
    let bits = v.to_bits();
    let biased = ((bits >> 52) & 0x7ff) as i32;

    if biased == 0 {
        let mant = bits & ((1u64 << 52) - 1);
        -1022 - (mant.leading_zeros() as i32 - 12)
    } else {
        biased - 1023
    }
}

/// Balance a square matrix `a` in place via permutation isolation and/or Parlett–Reinsch exact
/// power-of-2 diagonal similarity scaling (`LAPACK dgebal` / `zgebal`):
/// `A <- D^{-1} P^T A P D`.
///
/// Diagonal scaling multiplies strictly by exact powers of two (`0` ULP mantissa rounding error),
/// preserving all eigenvalues mathematically identically while compressing extreme scaling spreads.
///
/// # Errors
/// Returns [`SolveError::NonSquare`] if `a` is not square, or [`SolveError::NonFinite`] if `a`
/// contains a non-finite entry.
pub fn balance_matrix<T: KernelScalar>(
    mut a: MatrixViewMut<'_, T>,
    job: BalanceJob,
) -> Result<MatrixBalance<T::Real>, SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = a.nrows();

    for i in 0..n {
        for j in 0..n {
            if !a[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    let mut scale_exp = vec![0_i32; n];
    let mut swaps = Vec::new();

    if n <= 1 || matches!(job, BalanceJob::None) {
        return Ok(MatrixBalance {
            job,
            nrows: n,
            ilo: 0,
            ihi: n.saturating_sub(1),
            swaps,
            scale_exp,
            sweeps: 0,
            _marker: core::marker::PhantomData,
        });
    }

    let mut ilo = 0usize;
    let mut ihi = n - 1;

    // 1. Permutation isolation (`Permute` or `Both`).
    if matches!(job, BalanceJob::Permute | BalanceJob::Both) {
        // Isolate rows with zero off-diagonals into trailing positions `ihi`.
        'row_loop: loop {
            for r in (ilo..=ihi).rev() {
                let mut isolated = true;

                for c in ilo..=ihi {
                    if c != r && a[(r, c)] != T::ZERO {
                        isolated = false;
                        break;
                    }
                }

                if isolated {
                    if r != ihi {
                        swap_rows_cols(a.reborrow(), r, ihi);
                        swaps.push((r, ihi));
                    }

                    if ihi == ilo {
                        break 'row_loop;
                    }

                    ihi -= 1;
                    continue 'row_loop;
                }
            }

            break;
        }

        // Isolate columns with zero off-diagonals into leading positions `ilo`.
        if ilo < ihi {
            'col_loop: loop {
                let mut found_col = None;

                for c in ilo..=ihi {
                    let mut isolated = true;

                    for r in ilo..=ihi {
                        if r != c && a[(r, c)] != T::ZERO {
                            isolated = false;
                            break;
                        }
                    }

                    if isolated {
                        found_col = Some(c);
                        break;
                    }
                }

                if let Some(c) = found_col {
                    if c != ilo {
                        swap_rows_cols(a.reborrow(), c, ilo);
                        swaps.push((c, ilo));
                    }

                    if ilo == ihi {
                        break 'col_loop;
                    }

                    ilo += 1;
                    continue 'col_loop;
                }

                break;
            }
        }
    }

    // 2. Parlett–Reinsch exact power-of-2 diagonal similarity scaling (`Scale` or `Both`).
    let mut sweeps = 0usize;

    if matches!(job, BalanceJob::Scale | BalanceJob::Both) && ilo < ihi {
        let (exp_lim, step_lim) = if T::Real::IS_F32 {
            (100_i32, 40_i32)
        } else {
            (900_i32, 400_i32)
        };

        for _ in 0..64 {
            let mut converged = true;
            sweeps += 1;

            for i in ilo..=ihi {
                let mut c_norm = 0.0_f64;
                let mut r_norm = 0.0_f64;
                let mut col_max = 0.0_f64;
                let mut col_min = f64::INFINITY;
                let mut row_max = 0.0_f64;
                let mut row_min = f64::INFINITY;

                for j in ilo..=ihi {
                    if j != i {
                        let ca = a[(j, i)].abs().to_f64();
                        c_norm += ca;
                        col_max = col_max.max(ca);

                        if ca > 0.0 {
                            col_min = col_min.min(ca);
                        }

                        let ra = a[(i, j)].abs().to_f64();
                        r_norm += ra;
                        row_max = row_max.max(ra);

                        if ra > 0.0 {
                            row_min = row_min.min(ra);
                        }
                    }
                }

                if c_norm == 0.0 || r_norm == 0.0 || !c_norm.is_finite() || !r_norm.is_finite() {
                    continue;
                }

                // Target exact power of 2: `2^s` such that `c_norm * 2^s ≈ r_norm * 2^{-s}`.
                let e_c = unbiased_exp2_f64(c_norm);
                let e_r = unbiased_exp2_f64(r_norm);
                let mut s = (e_r - e_c) / 2;

                if s == 0 {
                    continue;
                }

                // Clamp `s` so neither column `i` nor row `i` can overflow or underflow.
                let mut all_col_max = col_max;
                let mut all_col_min = col_min;
                let mut all_row_max = row_max;
                let mut all_row_min = row_min;

                for r in 0..n {
                    if r != i {
                        let v = a[(r, i)].abs().to_f64();

                        if v > 0.0 {
                            all_col_max = all_col_max.max(v);
                            all_col_min = all_col_min.min(v);
                        }
                    }
                }

                for c in 0..n {
                    if c != i {
                        let v = a[(i, c)].abs().to_f64();

                        if v > 0.0 {
                            all_row_max = all_row_max.max(v);
                            all_row_min = all_row_min.min(v);
                        }
                    }
                }

                let hi_s = (exp_lim - unbiased_exp2_f64(all_col_max))
                    .min(exp_lim + unbiased_exp2_f64(all_row_min))
                    .min(step_lim);
                let lo_s = (-exp_lim - unbiased_exp2_f64(all_col_min))
                    .max(-exp_lim + unbiased_exp2_f64(all_row_max))
                    .max(-step_lim);

                if lo_s > hi_s {
                    continue;
                }

                s = s.clamp(lo_s, hi_s);

                if s == 0 {
                    continue;
                }

                let f = f64::from_bits(((s + 1023) as u64) << 52);
                let inv_f = f64::from_bits(((-s + 1023) as u64) << 52);
                let new_sum = c_norm * f + r_norm * inv_f;
                let old_sum = c_norm + r_norm;

                if new_sum < 0.95 * old_sum {
                    let sc_col = pow2_exact_real::<T::Real>(s);
                    let sc_row = pow2_exact_real::<T::Real>(-s);

                    for r in 0..n {
                        a[(r, i)] = a[(r, i)].scale(sc_col);
                    }

                    for c in 0..n {
                        a[(i, c)] = a[(i, c)].scale(sc_row);
                    }

                    scale_exp[i] = scale_exp[i].saturating_add(s);
                    converged = false;
                }
            }

            if converged {
                break;
            }
        }
    }

    Ok(MatrixBalance {
        job,
        nrows: n,
        ilo,
        ihi,
        swaps,
        scale_exp,
        sweeps,
        _marker: core::marker::PhantomData,
    })
}

/// Transform eigenvectors `vecs` (`n × k`) of a balanced matrix back into eigenvectors of the
/// original matrix (`LAPACK dgebak` / `zgebak`) and re-normalize columns to unit Euclidean norm.
///
/// Set `right_side = true` for right eigenvectors (`V <- P D V`) or `false` for left eigenvectors
/// (`U <- P D^{-1} U`).
///
/// # Errors
/// Returns [`SolveError::DimensionMismatch`] if `vecs.nrows() != balance.nrows()`.
pub fn unbalance_eigenvectors<R: KernelReal>(
    balance: &MatrixBalance<R>,
    mut vecs: MatrixViewMut<'_, Complex<R>>,
    right_side: bool,
) -> Result<(), SolveError> {
    let n = balance.nrows;

    if vecs.nrows() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, vecs.ncols()),
            actual: vecs.shape(),
        });
    }

    let k = vecs.ncols();

    if n == 0 || k == 0 {
        return Ok(());
    }

    // 1. Undo diagonal scaling `D` (right) or `D^{-1}` (left) on `ilo..=ihi`.
    if matches!(balance.job, BalanceJob::Scale | BalanceJob::Both) && balance.ilo <= balance.ihi {
        for i in balance.ilo..=balance.ihi {
            let exp = if right_side {
                balance.scale_exp[i]
            } else {
                -balance.scale_exp[i]
            };

            if exp != 0 {
                let sc = pow2_exact_real::<R>(exp);

                for j in 0..k {
                    let v = vecs[(i, j)];
                    vecs[(i, j)] = Complex::from_cartesian(v.re * sc, v.im * sc);
                }
            }
        }
    }

    // 2. Undo row permutations in reverse order.
    for &(r1, r2) in balance.swaps.iter().rev() {
        for j in 0..k {
            let tmp = vecs[(r1, j)];
            vecs[(r1, j)] = vecs[(r2, j)];
            vecs[(r2, j)] = tmp;
        }
    }

    // 3. Re-normalize each eigenvector column safely.
    for j in 0..k {
        let mut max_abs = R::ZERO;

        for i in 0..n {
            max_abs = max_abs.max(vecs[(i, j)].abs());
        }

        if max_abs > R::ZERO && max_abs.is_finite() {
            let mut sum_sq = R::ZERO;

            for i in 0..n {
                let sr = KernelScalar::div_fast(vecs[(i, j)].re, max_abs);
                let si = KernelScalar::div_fast(vecs[(i, j)].im, max_abs);
                sum_sq += sr * sr + si * si;
            }

            let scale = max_abs * sum_sq.sqrt();

            if scale > R::ZERO && scale.is_finite() {
                for i in 0..n {
                    vecs[(i, j)] = Complex::from_cartesian(
                        KernelScalar::div_fast(vecs[(i, j)].re, scale),
                        KernelScalar::div_fast(vecs[(i, j)].im, scale),
                    );
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn swap_rows_cols<T: Copy>(mut a: MatrixViewMut<'_, T>, p: usize, q: usize) {
    if p == q {
        return;
    }

    let n = a.nrows();

    for c in 0..n {
        let tmp = a[(p, c)];
        a[(p, c)] = a[(q, c)];
        a[(q, c)] = tmp;
    }

    for r in 0..n {
        let tmp = a[(r, p)];
        a[(r, p)] = a[(r, q)];
        a[(r, q)] = tmp;
    }
}

/// Scratch memory required for [`hessenberg_reduce_blocked`] (`dgehrd` / `zgehrd`).
pub(super) fn gehrd_blocked_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n < SCHUR_BLOCK_THRESHOLD {
        return StackReq::new_aligned::<T>(n, LANE_ALIGN);
    }

    let nb = GEHRD_BLOCK;
    let gemm_req = gemm_scratch_req::<T>(n, n, nb, exec).or(gemm_scratch_req::<T>(nb, n, n, exec));

    StackReq::new_aligned::<T>(n.saturating_mul(nb), LANE_ALIGN) // v_mat
        .and(StackReq::new_aligned::<T>(n.saturating_mul(nb), LANE_ALIGN)) // y_mat
        .and(StackReq::new_aligned::<T>(
            nb.saturating_mul(nb),
            LANE_ALIGN,
        )) // t_mat
        .and(StackReq::new_aligned::<T>(nb.saturating_mul(n), LANE_ALIGN)) // w1
        .and(StackReq::new_aligned::<T>(nb.saturating_mul(n), LANE_ALIGN)) // w2
        .and(StackReq::new_aligned::<T>(n, LANE_ALIGN)) // work_vec
        .and(gemm_req)
}

/// Blocked Level-3 Householder upper-Hessenberg reduction (`dgehrd` / `zgehrd` via LAPACK
/// `dlahr2` / `zlahr2`), reducing `h` (`n × n`) on `[ilo..=ihi]` and storing reflector tails
/// below the first subdiagonal in the exact layout expected by `apply_wy_sequence_left`.
pub(super) fn hessenberg_reduce_blocked<T: KernelScalar>(
    h: &mut Mat<T>,
    tau_buf: &mut [T],
    ilo: usize,
    ihi: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let active_len = ihi.saturating_sub(ilo) + 1;

    if active_len <= 2 {
        return Ok(());
    }

    if active_len < SCHUR_BLOCK_THRESHOLD
        || !stack.can_hold(gehrd_blocked_scratch_req::<T>(n, exec))
    {
        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        return hessenberg_reduce_unblocked(h, tau_buf, ilo, ihi, &mut work, exec);
    }

    let nb_max = GEHRD_BLOCK;
    let (mut v_buf, stack) = stack.make_aligned_with::<T>(n * nb_max, LANE_ALIGN, |_| T::ZERO);
    let (mut y_buf, stack) = stack.make_aligned_with::<T>(n * nb_max, LANE_ALIGN, |_| T::ZERO);
    let (mut t_buf, stack) = stack.make_aligned_with::<T>(nb_max * nb_max, LANE_ALIGN, |_| T::ZERO);
    let (mut w1_buf, stack) = stack.make_aligned_with::<T>(nb_max * n, LANE_ALIGN, |_| T::ZERO);
    let (mut w2_buf, stack) = stack.make_aligned_with::<T>(nb_max * n, LANE_ALIGN, |_| T::ZERO);
    let (mut work, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    let mut i0 = ilo;

    while ihi + 1 - i0 >= SCHUR_BLOCK_THRESHOLD {
        exec.check_cancelled()?;
        let nb = nb_max.min(ihi - i0 - 1);
        let v_rows = ihi - i0; // matrix rows `(i0 + 1)..=ihi`
        let y_rows = ihi + 1; // matrix rows `0..=ihi`

        v_buf[..v_rows * nb].fill(T::ZERO);
        y_buf[..y_rows * nb].fill(T::ZERO);
        t_buf[..nb * nb].fill(T::ZERO);

        // Panel factorization (`dlahr2` / `zlahr2`): `nb` reflectors + `V`, `T`, `Y = A * V * T`.
        for j in 0..nb {
            exec.check_cancelled()?;
            let k = i0 + j;

            // 1. Update column `k` (`H[0..=ihi, k]`) with previous `0..j` reflectors.
            if j > 0 {
                // Right update: `H[0..=ihi, k] -= Y[0..=ihi, 0..j] * conj(V[j - 1, 0..j])`.
                for p in 0..j {
                    let v_conj = v_buf[(j - 1) * nb + p].conj();

                    if v_conj != T::ZERO {
                        for r in 0..y_rows {
                            h[(r, k)] -= KernelScalar::mul_fast(y_buf[r * nb + p], v_conj);
                        }
                    }
                }

                // Left update on `H[(i0 + 1)..=ihi, k]`: `(I - V_j * T_j^H * V_j^H) * col`.
                for p in 0..j {
                    let mut dot = T::ZERO;

                    for r in p..v_rows {
                        dot =
                            Arithmetic::mul_add(v_buf[r * nb + p].conj(), h[(i0 + 1 + r, k)], dot);
                    }

                    w1_buf[p] = dot;
                }

                // `w2[0..j] = T_j^H * w1[0..j]` (`T_j` upper triangular => `T_j^H` lower).
                for p in 0..j {
                    let mut acc = T::ZERO;

                    for l in 0..=p {
                        acc = Arithmetic::mul_add(t_buf[l * nb + p].conj(), w1_buf[l], acc);
                    }

                    w2_buf[p] = acc;
                }

                for r in 0..v_rows {
                    let mut acc = h[(i0 + 1 + r, k)];
                    let lim = (r + 1).min(j);

                    for p in 0..lim {
                        acc -= KernelScalar::mul_fast(v_buf[r * nb + p], w2_buf[p]);
                    }

                    h[(i0 + 1 + r, k)] = acc;
                }
            }

            // 2. Generate left reflector `j` on `H[(k + 1)..=ihi, k]`.
            let tau_j = {
                let col_vec = h
                    .view_mut()
                    .into_column(k)?
                    .into_slice((k + 1)..(ihi + 1))?;
                let (_, tau) = crate::householder::householder_vector(col_vec)?;
                tau
            };
            tau_buf[k] = tau_j;

            v_buf[j * nb + j] = T::ONE;

            for r in (j + 1)..v_rows {
                v_buf[r * nb + j] = h[(i0 + 1 + r, k)];
            }

            // 3. Build column `j` of `T` and column `j` of `Y = A_orig * V * T`.
            let t_jj = tau_j.conj();

            if t_jj == T::ZERO {
                continue;
            }

            // `u[0..j] = V[:, 0..j]^H * v_j`.
            for p in 0..j {
                let mut dot = v_buf[j * nb + p].conj();

                for r in (j + 1)..v_rows {
                    dot = Arithmetic::mul_add(v_buf[r * nb + p].conj(), v_buf[r * nb + j], dot);
                }

                w1_buf[p] = dot;
            }

            // `T[0..j, j] = -t_jj * T[0..j, 0..j] * u[0..j]`, `T[j, j] = t_jj`.
            let neg_tjj = -t_jj;

            for p in 0..j {
                let mut sum = T::ZERO;

                for l in p..j {
                    sum = Arithmetic::mul_add(t_buf[p * nb + l], w1_buf[l], sum);
                }

                t_buf[p * nb + j] = KernelScalar::mul_fast(neg_tjj, sum);
            }

            t_buf[j * nb + j] = t_jj;

            // `Y[0..=ihi, j] = t_jj * (A_orig[0..=ihi, (k + 1)..=ihi] * v_j - Y[0..=ihi, 0..j] * u)`.
            for r in 0..y_rows {
                let mut av = h[(r, k + 1)];

                for c_off in (j + 1)..v_rows {
                    av = Arithmetic::mul_add(h[(r, i0 + 1 + c_off)], v_buf[c_off * nb + j], av);
                }

                for p in 0..j {
                    av -= KernelScalar::mul_fast(y_buf[r * nb + p], w1_buf[p]);
                }

                y_buf[r * nb + j] = KernelScalar::mul_fast(t_jj, av);
            }
        }

        // 4. Level-3 BLAS-3 trailing updates on `H`:
        let trail_col_start = i0 + nb;
        let trail_active_cols = ihi + 1 - trail_col_start;
        let trail_all_cols = n - trail_col_start;

        let v_view = MatrixView::from_row_major(&v_buf[..v_rows * nb], v_rows, nb)?;
        let y_view = MatrixView::from_row_major(&y_buf[..y_rows * nb], y_rows, nb)?;
        let t_view = MatrixView::from_row_major(&t_buf[..nb * nb], nb, nb)?;

        // Right update: `H[0..=ihi, (i0+nb)..=ihi] -= Y[0..=ihi, 0..nb] * V[(nb-1)..v_rows, 0..nb]^H`.
        if trail_active_cols > 0 {
            let v_right = v_view.slice((nb - 1)..v_rows, 0..nb)?;
            let h_right = h
                .view_mut()
                .into_slice(0..y_rows, trail_col_start..(ihi + 1))?;
            gemm_conj(
                y_view,
                Conj::No,
                v_right.transpose(),
                Conj::Yes,
                h_right,
                Accum::Add,
                -T::ONE,
                exec,
                stack,
            )?;
        }

        // Left update: `H[(i0+1)..=ihi, (i0+nb)..n] <- (I - V * T^H * V^H) * H[(i0+1)..=ihi, (i0+nb)..n]`.
        if trail_all_cols > 0 {
            let h_sub_view = h.view().slice((i0 + 1)..(ihi + 1), trail_col_start..n)?;

            {
                let w1_mut = MatrixViewMut::from_row_major(
                    &mut w1_buf[..nb * trail_all_cols],
                    nb,
                    trail_all_cols,
                )?;
                gemm_conj(
                    v_view.transpose(),
                    Conj::Yes,
                    h_sub_view,
                    Conj::No,
                    w1_mut,
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;
            }

            {
                let w1_view =
                    MatrixView::from_row_major(&w1_buf[..nb * trail_all_cols], nb, trail_all_cols)?;
                let w2_mut = MatrixViewMut::from_row_major(
                    &mut w2_buf[..nb * trail_all_cols],
                    nb,
                    trail_all_cols,
                )?;
                gemm_conj(
                    t_view.transpose(),
                    Conj::Yes,
                    w1_view,
                    Conj::No,
                    w2_mut,
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;
            }

            let w2_view =
                MatrixView::from_row_major(&w2_buf[..nb * trail_all_cols], nb, trail_all_cols)?;
            let h_sub_mut = h
                .view_mut()
                .into_slice((i0 + 1)..(ihi + 1), trail_col_start..n)?;
            gemm(v_view, w2_view, h_sub_mut, Accum::Add, -T::ONE, exec, stack)?;
        }

        i0 += nb;
    }

    // Finish the trailing `< SCHUR_BLOCK_THRESHOLD` columns with unblocked reduction.
    hessenberg_reduce_unblocked(h, tau_buf, i0, ihi, &mut work, exec)
}

fn hessenberg_reduce_unblocked<T: KernelScalar>(
    h: &mut Mat<T>,
    tau_buf: &mut [T],
    ilo: usize,
    ihi: usize,
    work: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = h.nrows();

    if ihi <= ilo + 1 {
        return Ok(());
    }

    for (k, tau_slot) in tau_buf.iter_mut().enumerate().take(ihi - 1).skip(ilo) {
        exec.check_cancelled()?;
        let tau = {
            let col_vec = h
                .view_mut()
                .into_column(k)?
                .into_slice((k + 1)..(ihi + 1))?;
            let (_, tau) = crate::householder::householder_vector(col_vec)?;
            tau
        };
        *tau_slot = tau;

        if tau == T::ZERO {
            continue;
        }

        let rem_cols = n - k - 1;
        {
            let (h_left, h_right) = h.view_mut().split_at_columns(k + 1)?;
            let v_tail = h_left
                .as_view()
                .slice((k + 2)..(ihi + 1), k..(k + 1))?
                .column(0)?;
            let dst = h_right.into_slice((k + 1)..(ihi + 1), 0..rem_cols)?;
            apply_householder_left(v_tail, tau, dst, &mut work[..rem_cols])?;
        }
        {
            let (h_left, h_right) = h.view_mut().split_at_columns(k + 1)?;
            let v_tail = h_left
                .as_view()
                .slice((k + 2)..(ihi + 1), k..(k + 1))?
                .column(0)?;
            let dst_h = h_right.into_slice(0..(ihi + 1), 0..(ihi - k))?;
            apply_householder_right(v_tail, tau.conj(), dst_h)?;
        }
    }

    Ok(())
}

/// Scratch requirement for [`schur_aed_multishift_in_place`] (`dlaqr0` / `zlaqr0`).
pub(super) fn dlaqr0_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n < SCHUR_BLOCK_THRESHOLD {
        return StackReq::EMPTY;
    }

    let nw = AED_MAX_WIN.min(n);
    let gemm_req =
        gemm_scratch_req::<T>(n, nw, nw, exec).or(gemm_scratch_req::<T>(nw, n, nw, exec));

    StackReq::new_aligned::<T>(nw.saturating_mul(nw), LANE_ALIGN) // w_h / u_acc
        .and(StackReq::new_aligned::<T>(
            nw.saturating_mul(nw),
            LANE_ALIGN,
        )) // w_u
        .and(StackReq::new_aligned::<T>(n.saturating_mul(nw), LANE_ALIGN)) // slab_tmp
        .and(StackReq::new_aligned::<T>(nw, LANE_ALIGN)) // spike
        .and(StackReq::new_aligned::<T>(nw, LANE_ALIGN)) // work_vec
        .and(StackReq::new_aligned::<Complex<T::Real>>(nw, LANE_ALIGN)) // shifts
        .and(gemm_req)
}

#[inline]
fn choose_aed_window(active_len: usize) -> usize {
    let target = if active_len < 128 {
        16
    } else if active_len < 256 {
        24
    } else if active_len < 512 {
        32
    } else if active_len < 1024 {
        48
    } else {
        AED_MAX_WIN
    };

    target.min(active_len / 2).clamp(6, AED_MAX_WIN)
}

/// Level-3 Braman–Byers–Mathias Aggressive Early Deflation (`AED` / `dlaqr3`) + tightly-coupled
/// multishift bulge chasing (`dlaqr5` / `dlaqr0`) for both real (`f32`/`f64`) and complex
/// (`Complex<f32>`/`Complex<f64>`) upper-Hessenberg matrices `h` on `[ilo..=ihi]`.
pub(super) fn schur_aed_multishift_in_place<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    ilo: usize,
    ihi_init: usize,
    max_abs: T::Real,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let nw_cap = AED_MAX_WIN.min(n);

    let (mut w_h_buf, stack) =
        stack.make_aligned_with::<T>(nw_cap * nw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut w_u_buf, stack) =
        stack.make_aligned_with::<T>(nw_cap * nw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut slab_buf, stack) = stack.make_aligned_with::<T>(n * nw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut spike, stack) = stack.make_aligned_with::<T>(nw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut work_vec, stack) = stack.make_aligned_with::<T>(nw_cap, LANE_ALIGN, |_| T::ZERO);
    let (mut shifts, stack) =
        stack.make_aligned_with::<Complex<T::Real>>(nw_cap, LANE_ALIGN, |_| Complex::ZERO);

    let eps = T::Real::EPSILON;
    let small_num = KernelScalar::div_fast(
        T::Real::MIN_POSITIVE * T::Real::from_usize(n.max(1)).unwrap_or(T::Real::ONE),
        eps,
    );

    let max_sweeps = 40 * n.max(10);
    let mut sweeps = 0usize;
    let mut ihi = ihi_init;
    let mut stagnated = 0usize;

    while ihi > ilo {
        exec.check_cancelled()?;

        // 1. Scan for subdiagonal deflations in `[ilo..=ihi]` to find active trailing block `[l..=ihi]`.
        let mut l = ilo;

        for i in ((ilo + 1)..=ihi).rev() {
            let sub = h[(i, i - 1)].abs();

            if sub <= small_num {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }

            let mut tst = h[(i - 1, i - 1)].abs() + h[(i, i)].abs();

            if tst == T::Real::ZERO {
                if i >= 2 {
                    tst += h[(i - 1, i - 2)].abs();
                }

                if i + 1 < n {
                    tst += h[(i + 1, i)].abs();
                }
            }

            if sub <= (eps * tst).max(small_num) {
                h[(i, i - 1)] = T::ZERO;
                l = i;
                break;
            }
        }

        if l == ihi {
            ihi -= 1;
            stagnated = 0;
            continue;
        }

        let active_len = ihi - l + 1;

        // Small active block: finish directly with exact unblocked `dlahqr` / `zlahqr`.
        if active_len <= 24 {
            super::schur::qr_submatrix_in_place(h, q, l, ihi, exec)?;

            if l <= ilo {
                break;
            }

            ihi = l - 1;
            stagnated = 0;
            continue;
        }

        sweeps += 1;

        if sweeps > max_sweeps {
            return Err(SolveError::ConvergenceFailure);
        }

        // 2. Braman–Byers–Mathias Aggressive Early Deflation (`AED` / `dlaqr3`).
        let nw = choose_aed_window(active_len).min(nw_cap);
        let (nd, n_shifts) = aggressive_early_deflation(
            h,
            q,
            l,
            ihi,
            nw,
            eps,
            small_num,
            &mut w_h_buf,
            &mut w_u_buf,
            &mut slab_buf,
            &mut spike,
            &mut work_vec,
            &mut shifts,
            exec,
            stack,
        )?;

        if nd > 0 {
            ihi = ihi.saturating_sub(nd);
            stagnated = 0;

            // If AED deflated a large chunk (>= 1/4 of window), immediately run another AED!
            if nd * 4 >= nw {
                continue;
            }

            if ihi <= l || ihi - l < 24 {
                continue;
            }
        } else {
            stagnated += 1;
        }

        // 3. Level-3 tightly-coupled multishift bulge chasing (`dlaqr5` / `zlaqr5`).
        let cur_active = ihi - l + 1;
        let max_sh = (2 * MAX_BULGES).min(nw_cap).min(cur_active / 2);
        let mut use_shifts = n_shifts.min(max_sh);

        // Exceptional shift injection if stalled for several sweeps.
        if stagnated > 0 && stagnated.is_multiple_of(6) {
            if T::IS_REAL {
                let s = h[(ihi, ihi - 1)].abs() + h[(ihi - 1, ihi - 2)].abs();
                let d1 = T::Real::from_f64(0.75) * s + h[(ihi, ihi)].real();
                let im = T::Real::from_f64(0.661_437_827) * s;
                shifts[0] = Complex::from_cartesian(d1, im);
                shifts[1] = Complex::from_cartesian(d1, -im);
                use_shifts = 2;
            } else {
                let s = h[(ihi, ihi - 1)].abs() + h[(ihi - 1, ihi - 2)].abs();
                let phase = Complex::from_cartesian(
                    T::Real::from_f64(0.736_512) * s,
                    T::Real::from_f64(0.676_424) * s,
                );
                let diag = Complex::from_cartesian(h[(ihi, ihi)].real(), h[(ihi, ihi)].imag());
                shifts[0] = diag + phase;
                use_shifts = 1;
            }
        }

        if T::IS_REAL {
            // Ensure an even number of shifts (with conjugate pairs intact).
            use_shifts = select_even_real_shifts(&mut shifts, use_shifts);

            if use_shifts < 2 {
                // Fall back to trailing 2x2 Francis shifts.
                let (e1, e2) = eigenvalues_2x2_real(
                    h[(ihi - 1, ihi - 1)].real(),
                    h[(ihi - 1, ihi)].real(),
                    h[(ihi, ihi - 1)].real(),
                    h[(ihi, ihi)].real(),
                );
                shifts[0] = e1;
                shifts[1] = e2;
                use_shifts = 2;
            }

            multishift_bulge_chase_real(
                h,
                q,
                l,
                ihi,
                &shifts[..use_shifts],
                eps,
                small_num,
                &mut w_h_buf,
                &mut slab_buf,
                exec,
                stack,
            )?;
        } else {
            if use_shifts == 0 {
                shifts[0] = Complex::from_cartesian(h[(ihi, ihi)].real(), h[(ihi, ihi)].imag());
                use_shifts = 1;
            }

            multishift_bulge_chase_complex(
                h,
                q,
                l,
                ihi,
                &shifts[..use_shifts],
                &mut w_h_buf,
                &mut slab_buf,
                exec,
                stack,
            )?;
        }
    }

    // Final cleanup of strict lower-triangular noise and rescaling by `max_abs`.
    for i in 0..n {
        for j in 0..n {
            let below = if T::IS_REAL { i > j + 1 } else { i > j };

            if below {
                h[(i, j)] = T::ZERO;
            } else {
                let scaled = h[(i, j)].scale(max_abs);

                if !scaled.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                h[(i, j)] = scaled;
            }
        }
    }

    if T::IS_REAL {
        let mut i = 0usize;

        while i + 1 < n {
            if h[(i + 1, i)] != T::ZERO {
                if h[(i, i + 1)] == T::ZERO {
                    super::schur::standardize_real_2x2_pub(h, q, i, n);
                }

                i += 2;
            } else {
                i += 1;
            }
        }
    }

    Ok(())
}

/// Braman–Byers–Mathias Aggressive Early Deflation (`dlaqr3` / `zlaqr3`) on trailing `nw × nw`
/// window `[kwtop..=ihi]`, returning `(num_deflated, num_extracted_shifts)`.
#[allow(clippy::too_many_arguments)]
fn aggressive_early_deflation<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    ilo: usize,
    ihi: usize,
    nw: usize,
    eps: T::Real,
    small_num: T::Real,
    w_h_buf: &mut [T],
    w_u_buf: &mut [T],
    slab_buf: &mut [T],
    spike: &mut [T],
    work_vec: &mut [T],
    shifts_out: &mut [Complex<T::Real>],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(usize, usize), SolveError> {
    let kwtop = ihi + 1 - nw;
    let s_spike = if kwtop > ilo {
        h[(kwtop, kwtop - 1)]
    } else {
        T::ZERO
    };

    // Copy trailing `nw × nw` window into `w_h_buf` and initialize `w_u_buf = I_nw`.
    for r in 0..nw {
        for c in 0..nw {
            w_h_buf[r * nw + c] = h[(kwtop + r, kwtop + c)];
            w_u_buf[r * nw + c] = if r == c { T::ONE } else { T::ZERO };
        }
    }

    // Solve tiny `nw × nw` Schur problem via unblocked `dlahqr`/`zlahqr` in place on `w_h_buf`.
    {
        let w_h_mut = MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
        let w_u_mut = MatrixViewMut::from_row_major(&mut w_u_buf[..nw * nw], nw, nw)?;
        super::schur::qr_view_in_place(w_h_mut, w_u_mut, 0, nw - 1, exec)?;
    }

    // Spike vector `spike[c] = s_spike * conj(W_u[0, c])`.
    for c in 0..nw {
        spike[c] = KernelScalar::mul_fast(s_spike, w_u_buf[c].conj());
    }

    // Scan trailing diagonal blocks of `W_h` from bottom up, accepting deflatable eigenvalues and
    // bubbling undeflated blocks to the top of the window (`0..ns_undef`) via `swap_adjacent_view`.
    let mut ns_top = 0usize;
    let mut cur = nw;

    while cur > ns_top {
        let is_2x2 =
            T::IS_REAL && cur >= ns_top + 2 && w_h_buf[(cur - 1) * nw + (cur - 2)] != T::ZERO;
        let b_sz = if is_2x2 { 2 } else { 1 };
        let b_start = cur - b_sz;

        let deflatable = if s_spike == T::ZERO {
            true
        } else if b_sz == 1 {
            let mut diag_scale = w_h_buf[b_start * nw + b_start].abs();

            if diag_scale == T::Real::ZERO {
                diag_scale = s_spike.abs();
            }

            spike[b_start].abs() <= (eps * diag_scale).max(small_num)
        } else {
            let a = w_h_buf[b_start * nw + b_start].abs();
            let b = w_h_buf[b_start * nw + b_start + 1].abs();
            let c = w_h_buf[(b_start + 1) * nw + b_start].abs();
            let d = w_h_buf[(b_start + 1) * nw + b_start + 1].abs();
            let mut block_scale = a.max(d) + (b * c).sqrt();

            if block_scale == T::Real::ZERO {
                block_scale = s_spike.abs();
            }

            spike[b_start].abs().max(spike[b_start + 1].abs()) <= (eps * block_scale).max(small_num)
        };

        if deflatable {
            cur = b_start;
        } else {
            // Bubble undeflated block at `b_start` up to `ns_top`.
            let mut pos = b_start;
            let mut swap_ok = true;

            while pos > ns_top {
                let prev_2x2 = T::IS_REAL
                    && pos >= ns_top + 2
                    && w_h_buf[(pos - 1) * nw + (pos - 2)] != T::ZERO;
                let prev_sz = if prev_2x2 { 2 } else { 1 };
                let prev_start = pos - prev_sz;

                let res = {
                    let w_h_mut = MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
                    let w_u_mut = MatrixViewMut::from_row_major(&mut w_u_buf[..nw * nw], nw, nw)?;
                    super::schur::swap_adjacent_schur_view(
                        w_h_mut, w_u_mut, prev_start, prev_sz, b_sz,
                    )
                };

                if res.is_err() {
                    swap_ok = false;
                    break;
                }

                // Refresh spike entries touched by the swap (`s_spike * conj(W_u[0, ...])`).
                for c in prev_start..(prev_start + prev_sz + b_sz) {
                    spike[c] = KernelScalar::mul_fast(s_spike, w_u_buf[c].conj());
                }

                pos = prev_start;
            }

            if swap_ok {
                ns_top += b_sz;
            } else {
                // Ill-conditioned swap: keep everything above `cur` undeflated and stop deflation.
                ns_top = cur;
                break;
            }
        }
    }

    let ns_undef = ns_top;
    let nd = nw - ns_undef;

    // Extract undeflated eigenvalues as optimal shifts BEFORE re-Hessenbergizing `0..ns_undef`.
    let mut n_shifts = 0usize;
    {
        let mut i = 0usize;

        while i < ns_undef {
            if T::IS_REAL && i + 1 < ns_undef && w_h_buf[(i + 1) * nw + i] != T::ZERO {
                let (e1, e2) = eigenvalues_2x2_real(
                    w_h_buf[i * nw + i].real(),
                    w_h_buf[i * nw + i + 1].real(),
                    w_h_buf[(i + 1) * nw + i].real(),
                    w_h_buf[(i + 1) * nw + i + 1].real(),
                );
                shifts_out[n_shifts] = e1;
                shifts_out[n_shifts + 1] = e2;
                n_shifts += 2;
                i += 2;
            } else {
                let d = w_h_buf[i * nw + i];
                shifts_out[n_shifts] = Complex::from_cartesian(d.real(), d.imag());
                n_shifts += 1;
                i += 1;
            }
        }
    }

    // If nothing deflated AND the matrix didn't split, skip modifying `H` and `Q` (just return
    // the exact AED shifts for `dlaqr5`!).
    if nd == 0 && s_spike != T::ZERO {
        return Ok((0, n_shifts));
    }

    // Re-reduce the undeflated spike + `W_h[0..ns_undef, 0..ns_undef]` back to upper Hessenberg
    // form so `H[kwtop..=ihi, kwtop..=ihi]` remains valid Hessenberg (with deflated Schur tail).
    let mut new_subdiag = T::ZERO;

    if ns_undef > 0 && s_spike != T::ZERO {
        if ns_undef == 1 {
            new_subdiag = spike[0];
        } else {
            // 1. Reduce `spike[0..ns_undef]` to `[alpha, 0, ..., 0]` via Householder reflector.
            let (alpha, tau0) = {
                let sp_vec = gemmstone_core::VectorViewMut::from_slice(&mut spike[..ns_undef]);
                crate::householder::householder_vector(sp_vec)?
            };
            new_subdiag = T::from_real(alpha);

            if tau0 != T::ZERO {
                let v_tail = gemmstone_core::VectorView::from_slice(&spike[1..ns_undef]);

                // Apply `(I - tau0 v v^H)` on left of `W_h[0..ns_undef, 0..nw]`.
                {
                    let w_h_mut = MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
                    let dst = w_h_mut.into_slice(0..ns_undef, 0..nw)?;
                    apply_householder_left(v_tail, tau0, dst, &mut work_vec[..nw])?;
                }

                // Apply `(I - conj(tau0) v v^H)` on right of `W_h[0..ns_undef, 0..ns_undef]` and `W_u[0..nw, 0..ns_undef]`.
                {
                    let w_h_mut = MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
                    let dst = w_h_mut.into_slice(0..ns_undef, 0..ns_undef)?;
                    apply_householder_right(v_tail, tau0.conj(), dst)?;
                }
                {
                    let w_u_mut = MatrixViewMut::from_row_major(&mut w_u_buf[..nw * nw], nw, nw)?;
                    let dst = w_u_mut.into_slice(0..nw, 0..ns_undef)?;
                    apply_householder_right(v_tail, tau0.conj(), dst)?;
                }
            }

            // 2. Reduce `W_h[0..ns_undef, 0..ns_undef]` back to upper Hessenberg (updating `W_h` and `W_u`).
            for k in 0..ns_undef.saturating_sub(2) {
                let tau_k = {
                    let w_h_mut = MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
                    let col_vec = w_h_mut.into_column(k)?.into_slice((k + 1)..ns_undef)?;
                    let (_, tau) = crate::householder::householder_vector(col_vec)?;
                    tau
                };

                if tau_k != T::ZERO {
                    let tail_len = ns_undef - (k + 2);

                    for idx in 0..tail_len {
                        spike[idx] = w_h_buf[(k + 2 + idx) * nw + k];
                    }

                    let v_tail = gemmstone_core::VectorView::from_slice(&spike[..tail_len]);

                    {
                        let w_h_mut =
                            MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
                        let dst = w_h_mut.into_slice((k + 1)..ns_undef, (k + 1)..nw)?;
                        apply_householder_left(v_tail, tau_k, dst, &mut work_vec[..(nw - k - 1)])?;
                    }
                    {
                        let w_h_mut =
                            MatrixViewMut::from_row_major(&mut w_h_buf[..nw * nw], nw, nw)?;
                        let dst = w_h_mut.into_slice(0..ns_undef, (k + 1)..ns_undef)?;
                        apply_householder_right(v_tail, tau_k.conj(), dst)?;
                    }
                    {
                        let w_u_mut =
                            MatrixViewMut::from_row_major(&mut w_u_buf[..nw * nw], nw, nw)?;
                        let dst = w_u_mut.into_slice(0..nw, (k + 1)..ns_undef)?;
                        apply_householder_right(v_tail, tau_k.conj(), dst)?;
                    }
                }

                for r in (k + 2)..ns_undef {
                    w_h_buf[r * nw + k] = T::ZERO;
                }
            }
        }
    }

    // Write transformed `W_h` back into `H[kwtop..=ihi, kwtop..=ihi]` and clean spike column.
    for r in 0..nw {
        for c in 0..nw {
            h[(kwtop + r, kwtop + c)] = w_h_buf[r * nw + c];
        }
    }

    if kwtop > ilo {
        h[(kwtop, kwtop - 1)] = new_subdiag;

        for r in (kwtop + 1)..=ihi {
            h[(r, kwtop - 1)] = T::ZERO;
        }
    }

    // Flush `W_u` (`nw × nw`) to off-diagonal slabs of `H` and `Q` via 3 Level-3 BLAS-3 GEMMs!
    let w_u_view = MatrixView::from_row_major(&w_u_buf[..nw * nw], nw, nw)?;
    flush_window_unitary(h, q, kwtop, ihi + 1, w_u_view, slab_buf, exec, stack)?;

    Ok((nd, n_shifts))
}

/// Apply `nw × nw` unitary window accumulator `U_win` to off-diagonal slabs of `H` and `Q` via
/// Level-3 BLAS-3 GEMM (`H_right <- U^H * H_right`, `H_top <- H_top * U`, `Q_win <- Q_win * U`).
#[allow(clippy::too_many_arguments)]
fn flush_window_unitary<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    win_lo: usize,
    win_hi: usize,
    u_win: MatrixView<'_, T>,
    slab_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = h.nrows();
    let nw = win_hi - win_lo;

    // 1. Left update: `H[win_lo..win_hi, win_hi..n] <- U_win^H * H[win_lo..win_hi, win_hi..n]`.
    let right_cols = n - win_hi;

    if right_cols > 0 {
        let h_right = h.view().slice(win_lo..win_hi, win_hi..n)?;
        let dst = MatrixViewMut::from_row_major(&mut slab_buf[..nw * right_cols], nw, right_cols)?;
        gemm_conj(
            u_win.transpose(),
            Conj::Yes,
            h_right,
            Conj::No,
            dst,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;

        for r in 0..nw {
            for c in 0..right_cols {
                h[(win_lo + r, win_hi + c)] = slab_buf[r * right_cols + c];
            }
        }
    }

    // 2. Right update on `H`: `H[0..win_lo, win_lo..win_hi] <- H[0..win_lo, win_lo..win_hi] * U_win`.
    if win_lo > 0 {
        let h_top = h.view().slice(0..win_lo, win_lo..win_hi)?;
        let dst = MatrixViewMut::from_row_major(&mut slab_buf[..win_lo * nw], win_lo, nw)?;
        gemm(h_top, u_win, dst, Accum::Replace, T::ONE, exec, stack)?;

        for r in 0..win_lo {
            for c in 0..nw {
                h[(r, win_lo + c)] = slab_buf[r * nw + c];
            }
        }
    }

    // 3. Right update on `Q`: `Q[0..n, win_lo..win_hi] <- Q[0..n, win_lo..win_hi] * U_win`.
    {
        let q_win = q.view().slice(0..n, win_lo..win_hi)?;
        let dst = MatrixViewMut::from_row_major(&mut slab_buf[..n * nw], n, nw)?;
        gemm(q_win, u_win, dst, Accum::Replace, T::ONE, exec, stack)?;

        for r in 0..n {
            for c in 0..nw {
                q[(r, win_lo + c)] = slab_buf[r * nw + c];
            }
        }
    }

    Ok(())
}

/// Level-3 tightly-coupled real multishift Francis double-shift bulge chasing (`dlaqr5`).
///
/// Chases a train of `n_bulges = shifts.len() / 2` `3 × 3` Francis bulges across `[ilo..=ihi]`
/// in diagonal windows of width `<= AED_MAX_WIN`, accumulating reflections into `U_acc` in L1
/// cache and flushing off-diagonal slabs of `H` and `Q` via BLAS-3 GEMM.
#[allow(clippy::too_many_arguments)]
fn multishift_bulge_chase_real<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    ilo: usize,
    ihi: usize,
    shifts: &[Complex<T::Real>],
    eps: T::Real,
    small_num: T::Real,
    u_acc_buf: &mut [T],
    slab_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let active_len = ihi - ilo + 1;
    let w_cap = AED_MAX_WIN.min(active_len);
    let max_fit_bulges = (w_cap.saturating_sub(8) / 4).clamp(1, MAX_BULGES);
    let n_bulges = (shifts.len() / 2).clamp(1, max_fit_bulges);

    // State per bulge: `pos[b]` is the leading row/col of the next 3x3 reflector to apply:
    // - `usize::MAX` => not yet introduced
    // - `ilo..ihi`   => active inside `[ilo..=ihi]`
    // - `ihi`        => finished (exited bottom)
    let mut pos = [usize::MAX; MAX_BULGES];
    let mut done_count = 0usize;

    while done_count < n_bulges {
        exec.check_cancelled()?;

        // Determine window `[win_lo..win_hi]` anchored behind the backmost active (or intro) bulge
        // so column `k - 1` of every bulge moved inside the window stays strictly inside `[win_lo..win_hi]`.
        let mut min_active = usize::MAX;
        let mut has_unintroduced = false;

        for &p in &pos[..n_bulges] {
            if p == usize::MAX {
                has_unintroduced = true;
            } else if p < ihi {
                min_active = min_active.min(p);
            }
        }

        let win_lo = if has_unintroduced {
            ilo
        } else if min_active > ilo {
            min_active - 1
        } else {
            ilo
        };
        let win_hi = (ihi + 1).min(win_lo + w_cap);
        // Never touch column `win_hi - 1` at an interior window boundary (`win_hi <= ihi`),
        // because row `win_hi` holds the nonzero Hessenberg subdiagonal `H[win_hi, win_hi - 1]`!
        let col_lim = if win_hi <= ihi { win_hi - 1 } else { win_hi };
        let nw = win_hi - win_lo;

        // Initialize `U_acc = I_nw`.
        for r in 0..nw {
            for c in 0..nw {
                u_acc_buf[r * nw + c] = if r == c { T::ONE } else { T::ZERO };
            }
        }

        let mut any_moved = false;

        // Chase all bulges inside `[win_lo..win_hi]` until none can advance further inside the window.
        loop {
            let mut moved_pass = false;

            for b in 0..n_bulges {
                let p = pos[b];

                if p == ihi {
                    continue;
                }

                if p == usize::MAX {
                    // Introduce bulge `b` at `ilo` if window starts at `ilo`, room `>= 3`, and
                    // bulge `b - 1` is at least 4 columns ahead so `{ilo, ilo+1, ilo+2}` is
                    // disjoint from bulge `b - 1`'s bulge column `pos[b - 1] - 1`.
                    let clear = b == 0 || pos[b - 1] >= ilo + 4;

                    if win_lo == ilo && clear && ilo + 3 <= col_lim {
                        let v =
                            francis_initial_vector_real(h, ilo, shifts[2 * b], shifts[2 * b + 1]);
                        let (refl, tau, _) = householder_small_real(&v, 3);

                        if tau != T::Real::ZERO {
                            apply_real_reflector_in_window(
                                h, u_acc_buf, nw, win_lo, win_hi, ilo, 3, refl, tau,
                            );
                        }

                        pos[b] = ilo + 1;
                        moved_pass = true;
                        any_moved = true;
                    }
                } else {
                    // Advance active bulge at `k = p` (bulge column is `k - 1`).
                    let nr = (ihi - p + 1).min(3);
                    let can_fit = p >= win_lo && (p + nr) <= col_lim && (p == ilo || p > win_lo);
                    let clear = b == 0 || pos[b - 1] == ihi || pos[b - 1] >= p + 4;

                    if can_fit && clear {
                        let v = [
                            h[(p, p - 1)].real(),
                            h[(p + 1, p - 1)].real(),
                            if nr == 3 {
                                h[(p + 2, p - 1)].real()
                            } else {
                                T::Real::ZERO
                            },
                        ];

                        // Vigilant interior deflation check (LAPACK `dlaqr5`).
                        if v[1].abs() == T::Real::ZERO && v[2].abs() == T::Real::ZERO {
                            let tst = h[(p - 1, p - 1)].abs() + h[(p, p)].abs();

                            if v[0].abs() <= (eps * tst).max(small_num) {
                                h[(p, p - 1)] = T::ZERO;
                            }
                        }

                        let (refl, tau, alpha) = householder_small_real(&v, nr);

                        if tau != T::Real::ZERO {
                            h[(p, p - 1)] = T::from_real(alpha);
                            h[(p + 1, p - 1)] = T::ZERO;

                            if nr == 3 {
                                h[(p + 2, p - 1)] = T::ZERO;
                            }

                            apply_real_reflector_in_window(
                                h, u_acc_buf, nw, win_lo, win_hi, p, nr, refl, tau,
                            );
                        }

                        let next_p = p + 1;
                        pos[b] = next_p;

                        if next_p == ihi {
                            done_count += 1;
                        }

                        moved_pass = true;
                        any_moved = true;
                    }
                }
            }

            if !moved_pass {
                break;
            }
        }

        if any_moved {
            let u_win = MatrixView::from_row_major(&u_acc_buf[..nw * nw], nw, nw)?;
            flush_window_unitary(h, q, win_lo, win_hi, u_win, slab_buf, exec, stack)?;
        } else {
            // Safety exit if all remaining bulges somehow stalled.
            break;
        }
    }

    Ok(())
}

/// Apply a `2`- or `3`-element real Householder reflector `(refl, tau)` at offset `k` INSIDE
/// window `[win_lo..win_hi]` to `H[k..k+nr, k..win_hi]`, `H[win_lo..win_hi, k..k+nr]`, and
/// `U_acc[0..nw, (k-win_lo)..(k-win_lo+nr)]`.
#[allow(clippy::too_many_arguments)]
fn apply_real_reflector_in_window<T: KernelScalar>(
    h: &mut Mat<T>,
    u_acc_buf: &mut [T],
    nw: usize,
    win_lo: usize,
    win_hi: usize,
    k: usize,
    nr: usize,
    refl: [T::Real; 3],
    tau: T::Real,
) {
    let loc = k - win_lo;

    if nr == 3 {
        let (v0, v1, v2) = (refl[0], refl[1], refl[2]);
        let (t0, t1, t2) = (tau * v0, tau * v1, tau * v2);

        for c in k..win_hi {
            let dot = h[(k, c)].scale(v0) + h[(k + 1, c)].scale(v1) + h[(k + 2, c)].scale(v2);
            h[(k, c)] -= dot.scale(t0);
            h[(k + 1, c)] -= dot.scale(t1);
            h[(k + 2, c)] -= dot.scale(t2);
        }

        let r_end = (k + 4).min(win_hi);

        for r in win_lo..r_end {
            let dot = h[(r, k)].scale(v0) + h[(r, k + 1)].scale(v1) + h[(r, k + 2)].scale(v2);
            h[(r, k)] -= dot.scale(t0);
            h[(r, k + 1)] -= dot.scale(t1);
            h[(r, k + 2)] -= dot.scale(t2);
        }

        for r in 0..nw {
            let off = r * nw + loc;
            let dot = u_acc_buf[off].scale(v0)
                + u_acc_buf[off + 1].scale(v1)
                + u_acc_buf[off + 2].scale(v2);
            u_acc_buf[off] -= dot.scale(t0);
            u_acc_buf[off + 1] -= dot.scale(t1);
            u_acc_buf[off + 2] -= dot.scale(t2);
        }
    } else {
        let (v0, v1) = (refl[0], refl[1]);
        let (t0, t1) = (tau * v0, tau * v1);

        for c in k..win_hi {
            let dot = h[(k, c)].scale(v0) + h[(k + 1, c)].scale(v1);
            h[(k, c)] -= dot.scale(t0);
            h[(k + 1, c)] -= dot.scale(t1);
        }

        for r in win_lo..win_hi {
            let dot = h[(r, k)].scale(v0) + h[(r, k + 1)].scale(v1);
            h[(r, k)] -= dot.scale(t0);
            h[(r, k + 1)] -= dot.scale(t1);
        }

        for r in 0..nw {
            let off = r * nw + loc;
            let dot = u_acc_buf[off].scale(v0) + u_acc_buf[off + 1].scale(v1);
            u_acc_buf[off] -= dot.scale(t0);
            u_acc_buf[off + 1] -= dot.scale(t1);
        }
    }
}

/// First column of `(H - s1 * I) * (H - s2 * I)` at top-left `ilo`, scaled to prevent overflow.
fn francis_initial_vector_real<T: KernelScalar>(
    h: &Mat<T>,
    ilo: usize,
    s1: Complex<T::Real>,
    s2: Complex<T::Real>,
) -> [T::Real; 3] {
    let h00 = h[(ilo, ilo)].real();
    let h01 = h[(ilo, ilo + 1)].real();
    let h10 = h[(ilo + 1, ilo)].real();
    let h11 = h[(ilo + 1, ilo + 1)].real();
    let h21 = h[(ilo + 2, ilo + 1)].real();

    // Real trace & determinant of `(s1, s2)` (either conjugate pair or two real shifts).
    let tr = s1.re + s2.re;
    let det = s1.re * s2.re - s1.im * s2.im;

    let scale = h00
        .abs()
        .max(h01.abs())
        .max(h10.abs())
        .max(h11.abs())
        .max(h21.abs())
        .max(s1.abs())
        .max(s2.abs());

    if scale == T::Real::ZERO || !scale.is_finite() {
        return [T::Real::ONE, T::Real::ZERO, T::Real::ZERO];
    }

    let inv = KernelScalar::div_fast(T::Real::ONE, scale);
    let a00 = h00 * inv;
    let a01 = h01 * inv;
    let a10 = h10 * inv;
    let a11 = h11 * inv;
    let a21 = h21 * inv;
    let tr_s = tr * inv;
    let det_s = det * inv * inv;

    let p = a00 * a00 - tr_s * a00 + det_s + a01 * a10;
    let q = a10 * (a00 + a11 - tr_s);
    let r = a10 * a21;
    let s = p.abs() + q.abs() + r.abs();

    if s == T::Real::ZERO || !s.is_finite() {
        [T::Real::ONE, T::Real::ZERO, T::Real::ZERO]
    } else {
        [
            KernelScalar::div_fast(p, s),
            KernelScalar::div_fast(q, s),
            KernelScalar::div_fast(r, s),
        ]
    }
}

/// Level-3 tightly-coupled complex multishift bulge chasing (`zlaqr5`).
#[allow(clippy::too_many_arguments)]
fn multishift_bulge_chase_complex<T: KernelScalar>(
    h: &mut Mat<T>,
    q: &mut Mat<T>,
    ilo: usize,
    ihi: usize,
    shifts: &[Complex<T::Real>],
    u_acc_buf: &mut [T],
    slab_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let active_len = ihi - ilo + 1;
    let w_cap = AED_MAX_WIN.min(active_len);
    let max_fit_bulges = (w_cap.saturating_sub(6) / 3).clamp(1, MAX_BULGES);
    let n_bulges = shifts.len().clamp(1, max_fit_bulges);

    let mut pos = [usize::MAX; MAX_BULGES];
    let mut done_count = 0usize;

    while done_count < n_bulges {
        exec.check_cancelled()?;

        let mut min_active = usize::MAX;
        let mut has_unintroduced = false;

        for &p in &pos[..n_bulges] {
            if p == usize::MAX {
                has_unintroduced = true;
            } else if p < ihi {
                min_active = min_active.min(p);
            }
        }

        let win_lo = if has_unintroduced {
            ilo
        } else if min_active > ilo {
            min_active - 1
        } else {
            ilo
        };
        let win_hi = (ihi + 1).min(win_lo + w_cap);
        // Never touch column `win_hi - 1` at an interior window boundary (`win_hi <= ihi`),
        // because row `win_hi` holds the nonzero Hessenberg subdiagonal `H[win_hi, win_hi - 1]`!
        let col_lim = if win_hi <= ihi { win_hi - 1 } else { win_hi };
        let nw = win_hi - win_lo;

        for r in 0..nw {
            for c in 0..nw {
                u_acc_buf[r * nw + c] = if r == c { T::ONE } else { T::ZERO };
            }
        }

        let mut any_moved = false;

        loop {
            let mut moved_pass = false;

            for b in 0..n_bulges {
                let p = pos[b];

                if p == ihi {
                    continue;
                }

                if p == usize::MAX {
                    let clear = b == 0 || pos[b - 1] >= ilo + 3;

                    if win_lo == ilo && clear && ilo + 2 <= col_lim {
                        let sh = T::from_real_imag(shifts[b].re, shifts[b].im);
                        let x0 = h[(ilo, ilo)] - sh;
                        let x1 = h[(ilo + 1, ilo)];
                        let (gl, _) = Givens::lartg(x0, x1);

                        if !gl.is_identity() {
                            gl.apply_rows(h.view_mut(), ilo, ilo + 1, ilo..win_hi);
                            let gl_adj = gl.adjoint();
                            let r_end = (ilo + 3).min(win_hi);
                            gl_adj.apply_cols(h.view_mut(), ilo, ilo + 1, win_lo..r_end);
                            let u_mut =
                                MatrixViewMut::from_row_major(&mut u_acc_buf[..nw * nw], nw, nw)?;
                            gl_adj.apply_cols(u_mut, ilo - win_lo, ilo + 1 - win_lo, 0..nw);
                        }

                        pos[b] = ilo + 1;
                        moved_pass = true;
                        any_moved = true;
                    }
                } else {
                    let can_fit = p >= win_lo && p + 2 <= col_lim && (p == ilo || p > win_lo);
                    let clear = b == 0 || pos[b - 1] == ihi || pos[b - 1] >= p + 3;

                    if can_fit && clear {
                        let x0 = h[(p, p - 1)];
                        let x1 = h[(p + 1, p - 1)];
                        let (gl, r_val) = Givens::lartg(x0, x1);
                        h[(p, p - 1)] = r_val;
                        h[(p + 1, p - 1)] = T::ZERO;

                        if !gl.is_identity() {
                            gl.apply_rows(h.view_mut(), p, p + 1, p..win_hi);
                            let gl_adj = gl.adjoint();
                            let r_end = (p + 3).min(win_hi);
                            gl_adj.apply_cols(h.view_mut(), p, p + 1, win_lo..r_end);
                            let u_mut =
                                MatrixViewMut::from_row_major(&mut u_acc_buf[..nw * nw], nw, nw)?;
                            gl_adj.apply_cols(u_mut, p - win_lo, p + 1 - win_lo, 0..nw);
                        }

                        let next_p = p + 1;
                        pos[b] = next_p;

                        if next_p == ihi {
                            done_count += 1;
                        }

                        moved_pass = true;
                        any_moved = true;
                    }
                }
            }

            if !moved_pass {
                break;
            }
        }

        if any_moved {
            let u_win = MatrixView::from_row_major(&u_acc_buf[..nw * nw], nw, nw)?;
            flush_window_unitary(h, q, win_lo, win_hi, u_win, slab_buf, exec, stack)?;
        } else {
            break;
        }
    }

    Ok(())
}

/// Ensure the prefix of `shifts` has an even count without splitting any complex conjugate pair.
fn select_even_real_shifts<R: KernelReal>(shifts: &mut [Complex<R>], count: usize) -> usize {
    if count < 2 {
        return 0;
    }

    let mut usable = 0usize;
    let mut i = 0usize;

    while i < count {
        if shifts[i].im != R::ZERO {
            if i + 1 < count {
                shifts[usable] = shifts[i];
                shifts[usable + 1] = shifts[i + 1];
                usable += 2;
                i += 2;
            } else {
                break;
            }
        } else {
            // Pair two real shifts together.
            let mut next_real = None;

            for (j, shift_j) in shifts.iter().enumerate().take(count).skip(i + 1) {
                if shift_j.im == R::ZERO {
                    next_real = Some(j);
                    break;
                }
            }

            if let Some(j) = next_real {
                let s_first = shifts[i];
                let s_second = shifts[j];
                shifts.swap(i + 1, j);
                shifts[usable] = s_first;
                shifts[usable + 1] = s_second;
                usable += 2;
                i += 2;
            } else {
                i += 1;
            }
        }
    }

    usable
}

#[inline]
fn eigenvalues_2x2_real<R: KernelReal>(a: R, b: R, c: R, d: R) -> (Complex<R>, Complex<R>) {
    let tr_half = a.midpoint(d);
    let diff_half = a.midpoint(-d);
    let scale = diff_half.abs().max(b.abs()).max(c.abs());

    if scale == R::ZERO {
        let z = Complex::from_cartesian(tr_half, R::ZERO);
        return (z, z);
    }

    let dh = KernelScalar::div_fast(diff_half, scale);
    let bs = KernelScalar::div_fast(b, scale);
    let cs = KernelScalar::div_fast(c, scale);
    let disc = dh * dh + bs * cs;

    if disc < R::ZERO {
        let imag = scale * (-disc).sqrt();
        (
            Complex::from_cartesian(tr_half, imag),
            Complex::from_cartesian(tr_half, -imag),
        )
    } else {
        let root = scale * disc.sqrt();
        (
            Complex::from_cartesian(tr_half + root, R::ZERO),
            Complex::from_cartesian(tr_half - root, R::ZERO),
        )
    }
}
