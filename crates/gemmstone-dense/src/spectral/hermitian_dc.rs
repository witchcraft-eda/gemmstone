//! Level-3 Divide-and-Conquer Symmetric Tridiagonal Eigensolver (`dstedc` / `dsyevd`,
//! Cuppen 1981 & Gu–Eisenstat 1995).
//!
//! Computes the eigendecomposition `T = Q * diag(lambda) * Q^T` of a real symmetric tridiagonal
//! matrix `(d[0..n], e[0..n-1])` via recursive rank-1 tearing, deflation, shift-exact secular
//! equation root finding with Gu–Eisenstat exact $\hat{z}$ recomputation guaranteeing
//! $O(n \varepsilon)$ orthogonality, and Level-3 BLAS-3 [`gemm`] eigenvector back-transformation.
//!
//! All temporary workspace is carved from [`MemStack`], ensuring **zero heap allocations** on warm
//! [`crate::HermitianEigenWorkspace`] calls.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use gemmstone_core::{
    Elementary, Executor, Float, KernelReal, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    StackReq,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

/// Base-case size at which `dstedc` solves tiny tridiagonal blocks via implicit QL/QR (`dsteqr`).
const SYEVD_SMLSIZ: usize = 25;

/// Scratch requirement for [`tridiag_eig_dc_into`] on an `n × n` real symmetric tridiagonal matrix.
pub(super) fn tridiag_dc_scratch_req<R: KernelReal>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= SYEVD_SMLSIZ {
        return StackReq::EMPTY;
    }

    let m = n / 2;
    let n2 = n - m;

    let children_hold = StackReq::new_aligned::<R>(m.saturating_mul(m), LANE_ALIGN) // q1
        .and(StackReq::new_aligned::<R>(
            n2.saturating_mul(n2),
            LANE_ALIGN,
        )) // q2
        .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)) // d_cat
        .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)); // z_vec

    let recurse_req =
        tridiag_dc_scratch_req::<R>(m, exec).or(tridiag_dc_scratch_req::<R>(n2, exec));

    let gemm_req = gemm_scratch_req::<R>(m, n, m, exec).or(gemm_scratch_req::<R>(n2, n, n2, exec));
    let merge_hold = StackReq::new_aligned::<R>(n.saturating_mul(n), LANE_ALIGN) // u_m
        .and(rank1_secular_scratch_req(n).or(gemm_req));

    children_hold.and(recurse_req.or(merge_hold))
}

fn rank1_secular_scratch_req(n: usize) -> StackReq {
    let f64_vecs = StackReq::new_aligned::<f64>(n, LANE_ALIGN) // d_s
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_s
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // d_ord
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_ord
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // d_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // lam_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // shift_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_hat
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // l_ord
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)); // u_col

    let idx_vecs = StackReq::new_aligned::<usize>(n, LANE_ALIGN) // perm
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)) // active_pos
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)) // deflated_pos
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)); // origin_act

    let rot_vec = StackReq::new_aligned::<(usize, usize, f64, f64)>(n, LANE_ALIGN);
    let mat = StackReq::new_aligned::<f64>(n.saturating_mul(n), LANE_ALIGN); // u_ord

    f64_vecs.and(idx_vecs).and(rot_vec).and(mat)
}

/// Compute the eigendecomposition `T = Q * diag(d) * Q^T` of a real symmetric tridiagonal matrix
/// `(d[0..n], e[0..n-1])` via Cuppen / Gu–Eisenstat Divide-and-Conquer (`dstedc`), writing
/// ascending eigenvalues into `d` and orthogonal eigenvectors into `q_out` (`n × n`) with
/// **zero heap allocations**.
pub(super) fn tridiag_eig_dc_into<R: KernelReal>(
    d: &mut [R],
    e: &mut [R],
    mut q_out: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let n = d.len();

    if n == 0 {
        return Ok(());
    }

    if n == 1 {
        q_out[(0, 0)] = R::ONE;
        return Ok(());
    }

    if n <= SYEVD_SMLSIZ {
        for r in 0..n {
            for c in 0..n {
                q_out[(r, c)] = if r == c { R::ONE } else { R::ZERO };
            }
        }

        super::hermitian_eigen::tridiag_ql_qr_real(d, e, q_out.reborrow(), exec)?;
        sort_eigenpairs_asc(d, q_out);
        return Ok(());
    }

    let m = n / 2;
    let n2 = n - m;
    let rho = e[m - 1];
    let beta = rho.abs();

    // Check if the split off-diagonal is already zero (decoupled block-diagonal subproblem).
    if beta == R::ZERO {
        let (d1, d2) = d.split_at_mut(m);
        let (e1, e_rest) = e.split_at_mut(m - 1);
        let e2 = &mut e_rest[1..];

        for r in 0..n {
            for c in 0..n {
                q_out[(r, c)] = R::ZERO;
            }
        }

        {
            let q1 = q_out.reborrow().into_slice(0..m, 0..m)?;
            tridiag_eig_dc_into(d1, e1, q1, exec, stack)?;
        }

        {
            let q2 = q_out.reborrow().into_slice(m..n, m..n)?;
            tridiag_eig_dc_into(d2, e2, q2, exec, stack)?;
        }

        sort_eigenpairs_asc(d, q_out);
        return Ok(());
    }

    // Rank-1 tear: `T = diag(T_1, T_2) + beta * v * v^T`,
    // where `v = e_{m-1} + sgn(rho) * e_m` (`beta = |rho| > 0`).
    let sgn = if rho >= R::ZERO { R::ONE } else { -R::ONE };
    d[m - 1] -= beta;
    d[m] -= beta;
    e[m - 1] = R::ZERO;

    let (mut q1_buf, stack) = stack.make_aligned_with::<R>(m * m, LANE_ALIGN, |_| R::ZERO);
    let (mut q2_buf, stack) = stack.make_aligned_with::<R>(n2 * n2, LANE_ALIGN, |_| R::ZERO);
    let (mut d_cat, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
    let (mut z_vec, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);

    {
        let (d1, d2) = d.split_at_mut(m);
        let (e1, e_rest) = e.split_at_mut(m - 1);
        let e2 = &mut e_rest[1..];

        {
            let q1_mut = MatrixViewMut::from_row_major(&mut q1_buf, m, m)?;
            tridiag_eig_dc_into(d1, e1, q1_mut, exec, stack)?;
        }

        {
            let q2_mut = MatrixViewMut::from_row_major(&mut q2_buf, n2, n2)?;
            tridiag_eig_dc_into(d2, e2, q2_mut, exec, stack)?;
        }
    }

    let q1 = MatrixView::from_row_major(&q1_buf, m, m)?;
    let q2 = MatrixView::from_row_major(&q2_buf, n2, n2)?;

    for i in 0..m {
        d_cat[i] = d[i];
        z_vec[i] = q1[(m - 1, i)];
    }

    for i in 0..n2 {
        d_cat[m + i] = d[m + i];
        z_vec[m + i] = sgn * q2[(0, i)];
    }

    let (mut u_m_buf, stack) = stack.make_aligned_with::<R>(n * n, LANE_ALIGN, |_| R::ZERO);

    {
        let u_m_mut = MatrixViewMut::from_row_major(&mut u_m_buf, n, n)?;
        solve_rank1_sym_eig_into(&d_cat, &z_vec, beta, d, u_m_mut, exec, stack)?;
    }

    let u_m = MatrixView::from_row_major(&u_m_buf, n, n)?;

    // Level-3 BLAS-3 GEMM back-transformation:
    //   Q_out[0..m, 0..n] = Q_1 * U_m[0..m, 0..n]
    //   Q_out[m..n, 0..n] = Q_2 * U_m[m..n, 0..n]
    {
        let u_top = u_m.slice(0..m, 0..n)?;
        let q_top = q_out.reborrow().into_slice(0..m, 0..n)?;
        gemm(q1, u_top, q_top, Accum::Replace, R::ONE, exec, stack)?;
    }

    {
        let u_bot = u_m.slice(m..n, 0..n)?;
        let q_bot = q_out.reborrow().into_slice(m..n, 0..n)?;
        gemm(q2, u_bot, q_bot, Accum::Replace, R::ONE, exec, stack)?;
    }

    Ok(())
}

/// Solve the symmetric rank-1 eigenproblem `M = diag(d_in) + beta * z_in * z_in^T` (`beta > 0`),
/// writing eigenvalues into `lam_out` (sorted ascending) and orthogonal eigenvectors into `u_out`
/// using shift-exact secular roots and Gu–Eisenstat exact $\hat{z}$ recomputation.
fn solve_rank1_sym_eig_into<R: KernelReal>(
    d_in: &[R],
    z_in: &[R],
    beta: R,
    lam_out: &mut [R],
    mut u_out: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = d_in.len();
    let beta_f64 = beta.to_f64();

    // Scale `M` to `O(1)` in `f64` for rock-solid secular root finding.
    let mut z_norm_sq = 0.0_f64;
    let mut d_max = 0.0_f64;

    for i in 0..n {
        let di = d_in[i].to_f64().abs();
        let zi = z_in[i].to_f64();
        d_max = d_max.max(di);
        z_norm_sq += zi * zi;
    }

    let z_norm = Elementary::sqrt(z_norm_sq);
    let scale = d_max.max(beta_f64 * z_norm_sq);

    if scale == 0.0 || z_norm == 0.0 {
        for r in 0..n {
            lam_out[r] = d_in[r];

            for c in 0..n {
                u_out[(r, c)] = if r == c { R::ONE } else { R::ZERO };
            }
        }

        sort_eigenpairs_asc(lam_out, u_out);
        return Ok(());
    }

    let rho_s = (beta_f64 * z_norm_sq) / scale;

    let (d_s, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |i| d_in[i].to_f64() / scale);
    let (z_s, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |i| z_in[i].to_f64() / z_norm);
    let (mut d_ord, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut z_ord, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut d_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut z_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut lam_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut shift_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut z_hat, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut l_ord, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut u_col, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);

    let (mut perm, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |i| i);
    let (mut active_pos, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);
    let (mut deflated_pos, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);
    let (mut origin_act, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);
    let (mut defl_rot, stack) =
        stack.make_aligned_with::<(usize, usize, f64, f64)>(n, LANE_ALIGN, |_| (0, 0, 1.0, 0.0));
    let (mut u_ord_buf, _) = stack.make_aligned_with::<f64>(n * n, LANE_ALIGN, |_| 0.0);

    // Sort `perm[0..n]` ascending by `d_s`.
    sort_perm_asc(&mut perm, &d_s);

    for (pos, &orig) in perm.iter().enumerate() {
        d_ord[pos] = d_s[orig];
        z_ord[pos] = z_s[orig];
    }

    let eps = if R::IS_F32 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    let tol = 8.0 * eps;

    let mut n_active = 0usize;
    let mut n_deflated = 0usize;
    let mut n_defl_rot = 0usize;

    // Deflation (`dlaed2`): drop tiny `|rho_s * z_k|` entries and merge repeated `d_k`.
    for k in 0..n {
        if (rho_s * z_ord[k]).abs() <= tol {
            z_ord[k] = 0.0;
            deflated_pos[n_deflated] = k;
            n_deflated += 1;
        } else if n_active > 0 && (d_ord[k] - d_ord[active_pos[n_active - 1]]) <= tol {
            let prev = active_pos[n_active - 1];
            let r = Float::hypot(z_ord[k], z_ord[prev]);
            let c = z_ord[k] / r;
            let s = z_ord[prev] / r;
            z_ord[k] = r;
            z_ord[prev] = 0.0;
            defl_rot[n_defl_rot] = (k, prev, c, s);
            n_defl_rot += 1;
            deflated_pos[n_deflated] = prev;
            n_deflated += 1;
            active_pos[n_active - 1] = k;
        } else {
            active_pos[n_active] = k;
            n_active += 1;
        }
    }

    for &pos in &deflated_pos[..n_deflated] {
        u_ord_buf[pos * n + pos] = 1.0;
        l_ord[pos] = d_ord[pos];
    }

    if n_active > 0 {
        for i in 0..n_active {
            let p = active_pos[i];
            d_act[i] = d_ord[p];
            z_act[i] = z_ord[p];
        }

        // Solve all `n_active` secular roots in shifted coordinates.
        for i in 0..n_active {
            exec.check_cancelled()?;
            let (lam, orig_idx, shift) =
                solve_secular_sym_root(&d_act[..n_active], &z_act[..n_active], rho_s, i);
            lam_act[i] = lam;
            origin_act[i] = orig_idx;
            shift_act[i] = shift;
        }

        // Gu–Eisenstat Theorem 3.2 exact `z_hat` recomputation:
        //   z_hat[k]^2 = (1 / rho_s) * (lam[last] - d[k])
        //     * prod_{j < k} ((lam[j] - d[k]) / (d[j] - d[k]))
        //     * prod_{j = k..last} ((lam[j] - d[k]) / (d[j + 1] - d[k]))
        let last = n_active - 1;

        for k in 0..n_active {
            let dk = d_act[k];
            let mut prod = ((d_act[origin_act[last]] - dk) + shift_act[last]) / rho_s;

            for j in 0..k {
                let num = (d_act[origin_act[j]] - dk) + shift_act[j];
                let den = d_act[j] - dk;
                prod *= num / den;
            }

            for j in k..last {
                let num = (d_act[origin_act[j]] - dk) + shift_act[j];
                let den = d_act[j + 1] - dk;
                prod *= num / den;
            }

            let mag = Elementary::sqrt(prod.max(0.0));
            z_hat[k] = if z_act[k] < 0.0 { -mag } else { mag };
        }

        // Assemble normalized active eigenvectors with zero-cancellation shifted denominators.
        for i in 0..n_active {
            let orig_i = origin_act[i];
            let shift_i = shift_act[i];
            let dst_col = active_pos[i];
            l_ord[dst_col] = lam_act[i];

            let mut u_max = 0.0_f64;

            for k in 0..n_active {
                let denom = (d_act[orig_i] - d_act[k]) + shift_i;
                let uk = if denom == 0.0 {
                    if k == i { 1.0 } else { 0.0 }
                } else {
                    z_hat[k] / denom
                };
                u_col[k] = uk;
                u_max = u_max.max(uk.abs());
            }

            if u_max == 0.0 || !u_max.is_finite() {
                u_col[..n_active].fill(0.0);
                u_col[i] = 1.0;
            } else {
                let mut norm_sq = 0.0_f64;

                for uk in &mut u_col[..n_active] {
                    *uk /= u_max;
                    norm_sq += *uk * *uk;
                }

                let inv_norm = 1.0 / Elementary::sqrt(norm_sq);

                for uk in &mut u_col[..n_active] {
                    *uk *= inv_norm;
                }
            }

            for k in 0..n_active {
                let row = active_pos[k];
                u_ord_buf[row * n + dst_col] = u_col[k];
            }
        }
    }

    // Undo deflation Givens rotations on rows of `U_ord` in reverse order.
    for &(keep, defl, c, s) in defl_rot[..n_defl_rot].iter().rev() {
        let k_off = keep * n;
        let d_off = defl * n;

        for col in 0..n {
            let uk = u_ord_buf[k_off + col];
            let ud = u_ord_buf[d_off + col];
            u_ord_buf[k_off + col] = c * uk - s * ud;
            u_ord_buf[d_off + col] = s * uk + c * ud;
        }
    }

    // Sort output columns by ascending `l_ord` and unpermute rows via `perm`.
    let mut col_order = active_pos;

    for i in 0..n {
        col_order[i] = i;
    }

    sort_perm_asc(&mut col_order, &l_ord);

    for (dst_c, &src_c) in col_order.iter().enumerate() {
        lam_out[dst_c] = R::from_f64(l_ord[src_c] * scale);
    }

    for (ord_row, &orig_row) in perm.iter().enumerate() {
        let off = ord_row * n;

        for (dst_c, &src_c) in col_order.iter().enumerate() {
            u_out[(orig_row, dst_c)] = R::from_f64(u_ord_buf[off + src_c]);
        }
    }

    Ok(())
}

/// Solve the `i`-th root of the symmetric rank-1 secular equation
/// `f(lam) = 1 + rho * sum_{k=0}^{n-1} z[k]^2 / (d[k] - lam) = 0` (`rho > 0`),
/// returning `(lam, origin_idx, shift)` where `lam = d[origin_idx] + shift` with zero
/// catastrophic cancellation near poles.
fn solve_secular_sym_root(d: &[f64], z: &[f64], rho: f64, i: usize) -> (f64, usize, f64) {
    let n = d.len();
    let z_norm_sq: f64 = z.iter().map(|&v| v * v).sum();

    if i == n - 1 {
        let dn = d[n - 1];
        let mut lo = 0.0_f64;
        let mut hi = rho * z_norm_sq;

        if hi <= 0.0 {
            return (dn, n - 1, 0.0);
        }

        let mut eta = (rho * z[n - 1] * z[n - 1]).clamp(1e-16 * hi, 0.5 * hi);

        if eta <= lo || eta >= hi {
            eta = 0.5 * (lo + hi);
        }

        for _ in 0..120 {
            let mut f = 1.0_f64;
            let mut df = 0.0_f64;
            let mut err_bound = 1.0_f64;

            for k in 0..n {
                let diff = (dn - d[k]) + eta; // lam - d[k] > 0
                let term = (rho * z[k] * z[k]) / diff;
                f -= term;
                df += term / diff;
                err_bound += term.abs();
            }

            if f.abs() <= 8.0 * f64::EPSILON * err_bound || (hi - lo) <= 4.0 * f64::EPSILON * eta {
                break;
            }

            if f < 0.0 {
                lo = eta;
            } else {
                hi = eta;
            }

            let cand = if df > 0.0 && df.is_finite() {
                eta - f / df
            } else {
                0.5 * (lo + hi)
            };

            eta = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        }

        return (dn + eta, n - 1, eta);
    }

    let di = d[i];
    let dip1 = d[i + 1];
    let delta = dip1 - di;
    let mid = 0.5 * (di + dip1);

    let mut f_mid = 1.0_f64;

    for k in 0..n {
        f_mid += (rho * z[k] * z[k]) / (d[k] - mid);
    }

    if f_mid >= 0.0 {
        // Root lies in `(d[i], mid]`; origin `d[i]`, shift `eta = lam - d[i] > 0`.
        let mut lo = 0.0_f64;
        let mut hi = 0.5 * delta;
        let mut eta = 0.5 * hi;

        for _ in 0..120 {
            let mut psi = 0.0_f64;
            let mut dpsi = 0.0_f64;
            let mut phi = 0.0_f64;
            let mut dphi = 0.0_f64;
            let mut err_bound = 1.0_f64;

            for k in 0..=i {
                let diff = (di - d[k]) + eta; // lam - d[k] > 0
                let term = (rho * z[k] * z[k]) / diff;
                psi -= term;
                dpsi += term / diff;
                err_bound += term.abs();
            }

            for k in (i + 1)..n {
                let diff = (d[k] - di) - eta; // d[k] - lam > 0
                let term = (rho * z[k] * z[k]) / diff;
                phi += term;
                dphi += term / diff;
                err_bound += term.abs();
            }

            let f = 1.0 + psi + phi;
            let df = dpsi + dphi;

            if f.abs() <= 8.0 * f64::EPSILON * err_bound || (hi - lo) <= 4.0 * f64::EPSILON * eta {
                break;
            }

            if f < 0.0 {
                lo = eta;
            } else {
                hi = eta;
            }

            let cand = if df > 0.0 && df.is_finite() {
                eta - f / df
            } else {
                0.5 * (lo + hi)
            };

            eta = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        }

        (di + eta, i, eta)
    } else {
        // Root lies in `(mid, d[i+1])`; origin `d[i+1]`, shift `-tau = lam - d[i+1] < 0`.
        let mut lo = 0.0_f64;
        let mut hi = 0.5 * delta;
        let mut tau = 0.5 * hi;

        for _ in 0..120 {
            let mut psi = 0.0_f64;
            let mut dpsi = 0.0_f64;
            let mut phi = 0.0_f64;
            let mut dphi = 0.0_f64;
            let mut err_bound = 1.0_f64;

            for k in 0..=i {
                let diff = (dip1 - d[k]) - tau; // lam - d[k] > 0
                let term = (rho * z[k] * z[k]) / diff;
                psi -= term;
                dpsi += term / diff;
                err_bound += term.abs();
            }

            for k in (i + 1)..n {
                let diff = (d[k] - dip1) + tau; // d[k] - lam > 0
                let term = (rho * z[k] * z[k]) / diff;
                phi += term;
                dphi += term / diff;
                err_bound += term.abs();
            }

            let f = 1.0 + psi + phi;
            let df_dlam = dpsi + dphi;

            if f.abs() <= 8.0 * f64::EPSILON * err_bound || (hi - lo) <= 4.0 * f64::EPSILON * tau {
                break;
            }

            if f > 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }

            let cand = if df_dlam > 0.0 && df_dlam.is_finite() {
                tau + f / df_dlam
            } else {
                0.5 * (lo + hi)
            };

            tau = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        }

        (dip1 - tau, i + 1, -tau)
    }
}

/// Sort eigenvalues ascending and permute columns of `q` in lockstep (zero heap allocations).
fn sort_eigenpairs_asc<R: KernelReal>(d: &mut [R], mut q: MatrixViewMut<'_, R>) {
    let n = d.len();
    let nrows = q.nrows();

    for i in 0..n.saturating_sub(1) {
        let mut min_idx = i;
        let mut min_val = d[i];

        for (j, &val) in d.iter().enumerate().take(n).skip(i + 1) {
            if val < min_val {
                min_idx = j;
                min_val = val;
            }
        }

        if min_idx != i {
            d.swap(i, min_idx);

            for r in 0..nrows {
                let tmp = q[(r, i)];
                q[(r, i)] = q[(r, min_idx)];
                q[(r, min_idx)] = tmp;
            }
        }
    }
}

/// Zero-allocation in-place heapsort of index slice `perm` ascending by `keys[idx]`.
fn sort_perm_asc(perm: &mut [usize], keys: &[f64]) {
    let len = perm.len();

    if len <= 1 {
        return;
    }

    for start in (0..(len / 2)).rev() {
        sift_down(perm, keys, start, len);
    }

    for end in (1..len).rev() {
        perm.swap(0, end);
        sift_down(perm, keys, 0, end);
    }
}

fn sift_down(perm: &mut [usize], keys: &[f64], mut root: usize, end: usize) {
    loop {
        let child = 2 * root + 1;

        if child >= end {
            break;
        }

        let mut swap_idx = root;

        if keys[perm[swap_idx]].total_cmp(&keys[perm[child]]).is_lt() {
            swap_idx = child;
        }

        if child + 1 < end
            && keys[perm[swap_idx]]
                .total_cmp(&keys[perm[child + 1]])
                .is_lt()
        {
            swap_idx = child + 1;
        }

        if swap_idx == root {
            break;
        }

        perm.swap(root, swap_idx);
        root = swap_idx;
    }
}
