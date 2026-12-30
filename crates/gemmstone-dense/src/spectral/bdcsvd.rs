//! Level-3 Divide-and-Conquer Bidiagonal SVD (`BDCSVD` / LAPACK `dlasd0..dlasd8`, Gu–Eisenstat 1995).
//!
//! Computes the singular value decomposition `B = U * diag(sigma) * V^T` of a real non-negative
//! `n × n` upper bidiagonal matrix `(d[0..n], e[0..n-1])` via recursive row-tearing into
//! `m × (m + 1)` and `(n - m - 1) × (n - m)` upper bidiagonal subproblems, broken-arrow secular
//! equation solving with shift-exact roots and Gu–Eisenstat exact $\hat{z}$ recomputation
//! (Theorem 3.2) guaranteeing $O(n \varepsilon)$ orthogonality, and Level-3 BLAS-3 [`gemm`]
//! singular-vector back-transformation.
//!
//! All temporary workspace is carved from [`MemStack`], ensuring **zero heap allocations** on warm
//! [`crate::SvdWorkspace`] calls.
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::givens::Givens;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelReal, KernelScalar, LANE_ALIGN, MatrixView,
    MatrixViewMut, MemStack, StackReq,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

/// Base-case size at which `BDCSVD` solves tiny bidiagonal blocks via Golub–Kahan QR.
const BDCSVD_SMLSIZ: usize = 25;

/// Scratch requirement for [`bidiagonal_svd_dc_into`] on an `n × n` upper bidiagonal matrix.
pub(super) fn bdcsvd_scratch_req<R: KernelReal>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= 1 {
        return StackReq::EMPTY;
    }

    let np1 = n + 1;

    StackReq::new_aligned::<R>(n, LANE_ALIGN) // d_ext
        .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)) // e_ext
        .and(StackReq::new_aligned::<R>(n.saturating_mul(n), LANE_ALIGN)) // u_raw
        .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)) // s_raw
        .and(StackReq::new_aligned::<R>(
            np1.saturating_mul(np1),
            LANE_ALIGN,
        )) // v_ext
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)) // order
        .and(dc_rect_scratch_req::<R>(n, exec))
}

fn dc_rect_scratch_req<R: KernelReal>(n: usize, exec: Executor<'_>) -> StackReq {
    if n <= BDCSVD_SMLSIZ {
        let np1 = n + 1;
        return StackReq::new_aligned::<R>(n, LANE_ALIGN) // d_work
            .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)) // e_work
            .and(StackReq::new_aligned::<R>(
                np1.saturating_mul(np1),
                LANE_ALIGN,
            )) // v_init
            .and(StackReq::new_aligned::<R>(n.saturating_mul(n), LANE_ALIGN)); // v_sq
    }

    let m = n / 2;
    let k2 = n - m - 1;
    let mp1 = m + 1;
    let k2p1 = k2 + 1;

    let children_hold = StackReq::new_aligned::<R>(m.saturating_mul(m), LANE_ALIGN) // u1
        .and(StackReq::new_aligned::<R>(m, LANE_ALIGN)) // s1
        .and(StackReq::new_aligned::<R>(
            mp1.saturating_mul(mp1),
            LANE_ALIGN,
        )) // v1
        .and(StackReq::new_aligned::<R>(
            k2.saturating_mul(k2),
            LANE_ALIGN,
        )) // u2
        .and(StackReq::new_aligned::<R>(k2, LANE_ALIGN)) // s2
        .and(StackReq::new_aligned::<R>(
            k2p1.saturating_mul(k2p1),
            LANE_ALIGN,
        )) // v2
        .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)) // d_arrow
        .and(StackReq::new_aligned::<R>(n, LANE_ALIGN)); // z_arrow

    let recurse_req = dc_rect_scratch_req::<R>(m, exec).or(dc_rect_scratch_req::<R>(k2, exec));

    let rhs_rows = mp1.max(k2p1);
    let gemm_req = gemm_scratch_req::<R>(m, n, m, exec)
        .or(gemm_scratch_req::<R>(k2, n, k2, exec))
        .or(gemm_scratch_req::<R>(mp1, n, mp1, exec))
        .or(gemm_scratch_req::<R>(k2p1, n, k2p1, exec));
    let merge_hold =
        StackReq::new_aligned::<R>(n.saturating_mul(n), LANE_ALIGN) // u_m
            .and(StackReq::new_aligned::<R>(n.saturating_mul(n), LANE_ALIGN)) // v_m
            .and(broken_arrow_scratch_req(n).or(
                StackReq::new_aligned::<R>(rhs_rows.saturating_mul(n), LANE_ALIGN).and(gemm_req),
            ));

    children_hold.and(recurse_req.or(merge_hold))
}

fn broken_arrow_scratch_req(n: usize) -> StackReq {
    let f64_vecs = StackReq::new_aligned::<f64>(n, LANE_ALIGN) // d_s
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_s
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // d_ord
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_ord
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // d_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // sigma_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // shift_act
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // z_hat
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // s_ord
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)) // u_col
        .and(StackReq::new_aligned::<f64>(n, LANE_ALIGN)); // v_col

    let idx_vecs = StackReq::new_aligned::<usize>(n, LANE_ALIGN) // perm
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)) // active_pos
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)) // deflated_pos
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)) // all_active
        .and(StackReq::new_aligned::<usize>(n, LANE_ALIGN)); // origin_act

    let rot_vecs = StackReq::new_aligned::<(usize, usize, f64, f64)>(n, LANE_ALIGN) // defl_rot
        .and(StackReq::new_aligned::<(usize, usize, f64, f64)>(
            n, LANE_ALIGN,
        )); // right_rot

    let mats = StackReq::new_aligned::<f64>(n.saturating_mul(n), LANE_ALIGN) // u_ord
        .and(StackReq::new_aligned::<f64>(
            n.saturating_mul(n),
            LANE_ALIGN,
        )); // v_ord

    f64_vecs.and(idx_vecs).and(rot_vecs).and(mats)
}

/// Scratch requirement for [`apply_real_right_gemm_into`] (`a` is `m × k`, `q_real` is `k × k`).
pub(super) fn apply_real_right_gemm_scratch_req<T: KernelScalar>(
    m: usize,
    k: usize,
    exec: Executor<'_>,
) -> StackReq {
    if m == 0 || k == 0 {
        return StackReq::EMPTY;
    }

    StackReq::new_aligned::<T>(m.saturating_mul(k), LANE_ALIGN)
        .and(StackReq::new_aligned::<T>(k.saturating_mul(k), LANE_ALIGN))
        .and(gemm_scratch_req::<T>(m, k, k, exec))
}

/// Compute the SVD of a real non-negative `n × n` upper bidiagonal matrix `B`
/// (`B[i, i] = d[i]`, `B[i, i+1] = e[i]`) via Gu–Eisenstat Divide-and-Conquer (`BDCSVD`)
/// into caller-provided `u_out` (`n × n`), `sigma_out` (`n`), and `v_out` (`n × n`), with
/// **zero heap allocations**.
pub(super) fn bidiagonal_svd_dc_into<R: KernelReal>(
    d: &[R],
    e: &[R],
    mut u_out: MatrixViewMut<'_, R>,
    sigma_out: &mut [R],
    mut v_out: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = d.len();

    if n == 0 {
        return Ok(());
    }

    if n == 1 {
        u_out[(0, 0)] = if d[0] < R::ZERO { -R::ONE } else { R::ONE };
        v_out[(0, 0)] = R::ONE;
        sigma_out[0] = d[0].abs();
        return Ok(());
    }

    let (mut d_ext, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |i| d[i]);
    let (mut e_ext, stack) =
        stack.make_aligned_with::<R>(n, LANE_ALIGN, |i| if i + 1 < n { e[i] } else { R::ZERO });
    let (mut u_raw_buf, stack) = stack.make_aligned_with::<R>(n * n, LANE_ALIGN, |_| R::ZERO);
    let (mut s_raw, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
    let (mut v_ext_buf, stack) =
        stack.make_aligned_with::<R>((n + 1) * (n + 1), LANE_ALIGN, |_| R::ZERO);
    let (mut order, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |i| i);

    {
        let u_raw = MatrixViewMut::from_row_major(&mut u_raw_buf, n, n)?;
        let v_ext = MatrixViewMut::from_row_major(&mut v_ext_buf, n + 1, n + 1)?;
        dc_upper_bidiag_rect_into(&d_ext, &e_ext, u_raw, &mut s_raw, v_ext, exec, stack)?;
    }

    // Sort singular values descending (insertion sort on `order` — zero heap allocations).
    for i in 1..n {
        let key = order[i];
        let key_val = s_raw[key].to_f64();
        let mut j = i;

        while j > 0 && s_raw[order[j - 1]].to_f64() < key_val {
            order[j] = order[j - 1];
            j -= 1;
        }

        order[j] = key;
    }

    let u_raw = MatrixView::from_row_major(&u_raw_buf, n, n)?;
    let v_ext = MatrixView::from_row_major(&v_ext_buf, n + 1, n + 1)?;

    for (dst_c, &src_c) in order.iter().enumerate() {
        sigma_out[dst_c] = s_raw[src_c];

        for r in 0..n {
            u_out[(r, dst_c)] = u_raw[(r, src_c)];
            v_out[(r, dst_c)] = v_ext[(r, src_c)];
        }
    }

    let _ = (&mut d_ext, &mut e_ext);

    Ok(())
}

/// Recursively compute the SVD of an `n × (n + 1)` real upper bidiagonal matrix `B_ext`
/// (`d[0..n]` on main diagonal, `e[0..n]` on superdiagonal):
/// `B_ext = U * [diag(sigma), 0] * V^T`, where `U` is `n × n`, `sigma` has length `n`, and
/// `V` is `(n + 1) × (n + 1)` with `V[:, n]` the exact unit right null vector of `B_ext`.
fn dc_upper_bidiag_rect_into<R: KernelReal>(
    d: &[R],
    e: &[R],
    mut u_out: MatrixViewMut<'_, R>,
    sigma_out: &mut [R],
    mut v_out: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;
    let n = d.len();
    debug_assert_eq!(e.len(), n);

    if n <= BDCSVD_SMLSIZ {
        return solve_small_bidiag_rect_into(d, e, u_out, sigma_out, v_out, exec, stack);
    }

    // Split at row `m`:
    //   B_1 = B_ext[0..m, 0..=m]          (m × (m + 1))
    //   row m has only alpha = d[m] at col m and beta = e[m] at col m + 1
    //   B_2 = B_ext[m+1..n, m+1..=n]      (k2 × (k2 + 1))
    let m = n / 2;
    let k2 = n - m - 1;
    let alpha = d[m];
    let beta = e[m];

    let (mut u1_buf, stack) = stack.make_aligned_with::<R>(m * m, LANE_ALIGN, |_| R::ZERO);
    let (mut s1, stack) = stack.make_aligned_with::<R>(m, LANE_ALIGN, |_| R::ZERO);
    let (mut v1_buf, stack) =
        stack.make_aligned_with::<R>((m + 1) * (m + 1), LANE_ALIGN, |_| R::ZERO);
    let (mut u2_buf, stack) = stack.make_aligned_with::<R>(k2 * k2, LANE_ALIGN, |_| R::ZERO);
    let (mut s2, stack) = stack.make_aligned_with::<R>(k2, LANE_ALIGN, |_| R::ZERO);
    let (mut v2_buf, stack) =
        stack.make_aligned_with::<R>((k2 + 1) * (k2 + 1), LANE_ALIGN, |_| R::ZERO);
    let (mut d_arrow, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);
    let (mut z_arrow, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |_| R::ZERO);

    {
        let u1_mut = MatrixViewMut::from_row_major(&mut u1_buf, m, m)?;
        let v1_mut = MatrixViewMut::from_row_major(&mut v1_buf, m + 1, m + 1)?;
        dc_upper_bidiag_rect_into(&d[..m], &e[..m], u1_mut, &mut s1, v1_mut, exec, stack)?;
    }

    {
        let u2_mut = MatrixViewMut::from_row_major(&mut u2_buf, k2, k2)?;
        let v2_mut = MatrixViewMut::from_row_major(&mut v2_buf, k2 + 1, k2 + 1)?;
        dc_upper_bidiag_rect_into(
            &d[(m + 1)..],
            &e[(m + 1)..],
            u2_mut,
            &mut s2,
            v2_mut,
            exec,
            stack,
        )?;
    }

    let u1 = MatrixView::from_row_major(&u1_buf, m, m)?;
    let v1 = MatrixView::from_row_major(&v1_buf, m + 1, m + 1)?;
    let u2 = MatrixView::from_row_major(&u2_buf, k2, k2)?;
    let v2 = MatrixView::from_row_major(&v2_buf, k2 + 1, k2 + 1)?;

    // Combine the two null vectors `V_1[:, m]` and `V_2[:, k2]` with one Givens rotation
    // eliminating row `m`'s projection onto the new global null vector `V_out[:, n]`.
    let r1 = alpha * v1[(m, m)];
    let r2 = beta * v2[(0, k2)];
    let (c0, s0, z0) = if r1 == R::ZERO && r2 == R::ZERO {
        (R::ONE, R::ZERO, R::ZERO)
    } else {
        let (rot, r) = Givens::<R>::lartg(r1, r2);
        (rot.c, rot.s, r)
    };

    // Assemble the `n × n` broken-arrow problem `(d_arrow, z_arrow)`:
    //   index 0         : d = 0,          z = z0
    //   indices 1..=m   : d = s1[0..m],   z = alpha * V_1[m, 0..m]
    //   indices m+1..n  : d = s2[0..k2],  z = beta  * V_2[0, 0..k2]
    d_arrow[0] = R::ZERO;
    z_arrow[0] = z0;

    for i in 0..m {
        d_arrow[1 + i] = s1[i];
        z_arrow[1 + i] = alpha * v1[(m, i)];
    }

    for i in 0..k2 {
        d_arrow[m + 1 + i] = s2[i];
        z_arrow[m + 1 + i] = beta * v2[(0, i)];
    }

    let (mut u_m_buf, stack) = stack.make_aligned_with::<R>(n * n, LANE_ALIGN, |_| R::ZERO);
    let (mut v_m_buf, stack) = stack.make_aligned_with::<R>(n * n, LANE_ALIGN, |_| R::ZERO);

    {
        let u_m_mut = MatrixViewMut::from_row_major(&mut u_m_buf, n, n)?;
        let v_m_mut = MatrixViewMut::from_row_major(&mut v_m_buf, n, n)?;
        solve_broken_arrow_svd_into(&d_arrow, &z_arrow, u_m_mut, sigma_out, v_m_mut, exec, stack)?;
    }

    let u_m = MatrixView::from_row_major(&u_m_buf, n, n)?;
    let v_m = MatrixView::from_row_major(&v_m_buf, n, n)?;

    // Level-3 BLAS-3 GEMM back-transformation of `U_out` (`n × n`).
    for j in 0..n {
        u_out[(m, j)] = u_m[(0, j)];
    }

    if m > 0 {
        let um_top = u_m.slice(1..(1 + m), 0..n)?;
        let uo_top = u_out.reborrow().into_slice(0..m, 0..n)?;
        gemm(u1, um_top, uo_top, Accum::Replace, R::ONE, exec, stack)?;
    }

    if k2 > 0 {
        let um_bot = u_m.slice((m + 1)..n, 0..n)?;
        let uo_bot = u_out.reborrow().into_slice((m + 1)..n, 0..n)?;
        gemm(u2, um_bot, uo_bot, Accum::Replace, R::ONE, exec, stack)?;
    }

    // Level-3 BLAS-3 GEMM back-transformation of `V_out` (`(n + 1) × (n + 1)`):
    //   V_out[0..=m, 0..n]    = V_1 * [V_m[1..=m, :]; c0 * V_m[0, :]]
    //   V_out[m+1..=n, 0..n]  = V_2 * [V_m[m+1..n, :]; s0 * V_m[0, :]]
    //   V_out[0..=m, n]       = -s0 * V_1[:, m]
    //   V_out[m+1..=n, n]     =  c0 * V_2[:, k2]
    let rhs_rows = (m + 1).max(k2 + 1);
    let (mut rhs_buf, stack) = stack.make_aligned_with::<R>(rhs_rows * n, LANE_ALIGN, |_| R::ZERO);

    {
        for i in 0..m {
            for j in 0..n {
                rhs_buf[i * n + j] = v_m[(1 + i, j)];
            }
        }

        for j in 0..n {
            rhs_buf[m * n + j] = c0 * v_m[(0, j)];
        }

        let rhs1 = MatrixView::from_row_major(&rhs_buf[..(m + 1) * n], m + 1, n)?;
        let vo_top = v_out.reborrow().into_slice(0..(m + 1), 0..n)?;
        gemm(v1, rhs1, vo_top, Accum::Replace, R::ONE, exec, stack)?;
    }

    {
        for i in 0..k2 {
            for j in 0..n {
                rhs_buf[i * n + j] = v_m[(m + 1 + i, j)];
            }
        }

        for j in 0..n {
            rhs_buf[k2 * n + j] = s0 * v_m[(0, j)];
        }

        let rhs2 = MatrixView::from_row_major(&rhs_buf[..(k2 + 1) * n], k2 + 1, n)?;
        let vo_bot = v_out.reborrow().into_slice((m + 1)..(n + 1), 0..n)?;
        gemm(v2, rhs2, vo_bot, Accum::Replace, R::ONE, exec, stack)?;
    }

    for r in 0..=m {
        v_out[(r, n)] = -s0 * v1[(r, m)];
    }

    for r in 0..=k2 {
        v_out[(m + 1 + r, n)] = c0 * v2[(r, k2)];
    }

    Ok(())
}

/// Base-case exact SVD of a small `n × (n + 1)` real upper bidiagonal matrix `(d[0..n], e[0..n])`
/// via right Givens zeroing of `e[n - 1]` followed by Golub–Kahan QR on the `n × n` core.
fn solve_small_bidiag_rect_into<R: KernelReal>(
    d: &[R],
    e: &[R],
    mut u_out: MatrixViewMut<'_, R>,
    sigma_out: &mut [R],
    mut v_out: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = d.len();
    let (mut d_work, stack) = stack.make_aligned_with::<R>(n, LANE_ALIGN, |i| d[i]);
    let (mut e_work, stack) =
        stack.make_aligned_with::<R>(n, LANE_ALIGN, |i| if i + 1 < n { e[i] } else { R::ZERO });
    let (mut v_init_buf, stack) =
        stack.make_aligned_with::<R>((n + 1) * (n + 1), LANE_ALIGN, |idx| {
            let r = idx / (n + 1);
            let c = idx % (n + 1);
            if r == c { R::ONE } else { R::ZERO }
        });
    let (mut v_sq_buf, _) = stack.make_aligned_with::<R>(n * n, LANE_ALIGN, |idx| {
        let r = idx / n;
        let c = idx % n;
        if r == c { R::ONE } else { R::ZERO }
    });

    let mut v_init = MatrixViewMut::from_row_major(&mut v_init_buf, n + 1, n + 1)?;
    let mut v_sq = MatrixViewMut::from_row_major(&mut v_sq_buf, n, n)?;

    // Initialize `u_out = I_n`.
    for r in 0..n {
        for c in 0..n {
            u_out[(r, c)] = if r == c { R::ONE } else { R::ZERO };
        }
    }

    // Chase out `B[n-1, n] = e[n-1]` upward using `n` right Givens rotations so col `n` vanishes.
    let mut bulge = e[n - 1];

    for i in (0..n).rev() {
        if bulge == R::ZERO {
            break;
        }

        let (rot, r) = Givens::<R>::lartg(d_work[i], bulge);
        d_work[i] = r;

        if i > 0 {
            let old_e = e_work[i - 1];
            e_work[i - 1] = rot.c * old_e;
            bulge = -rot.s * old_e;
        } else {
            bulge = R::ZERO;
        }

        for row in 0..(n + 1) {
            let vi = v_init[(row, i)];
            let vn = v_init[(row, n)];
            v_init[(row, i)] = Arithmetic::mul_add(rot.c, vi, rot.s * vn);
            v_init[(row, n)] = Arithmetic::mul_add(-rot.s, vi, rot.c * vn);
        }
    }

    // Normalize negative diagonal entries before Golub–Kahan.
    for i in 0..n {
        if d_work[i] < R::ZERO {
            d_work[i] = -d_work[i];

            for r in 0..n {
                u_out[(r, i)] = -u_out[(r, i)];
            }

            if i + 1 < n {
                e_work[i] = -e_work[i];
            }
        }
    }

    super::svd::golub_kahan_bidiag_qr_real(
        &mut d_work,
        &mut e_work,
        Some(u_out.reborrow()),
        Some(v_sq.reborrow()),
        exec,
    )?;

    for i in 0..n {
        if d_work[i] < R::ZERO {
            d_work[i] = -d_work[i];

            for r in 0..n {
                u_out[(r, i)] = -u_out[(r, i)];
            }
        }

        sigma_out[i] = d_work[i];
    }

    // Combine `V_out[:, 0..n] = V_init[:, 0..n] * V_sq`, `V_out[:, n] = V_init[:, n]`.
    for r in 0..(n + 1) {
        v_out[(r, n)] = v_init[(r, n)];

        for j in 0..n {
            let mut sum = R::ZERO;

            for p in 0..n {
                sum = Arithmetic::mul_add(v_init[(r, p)], v_sq[(p, j)], sum);
            }

            v_out[(r, j)] = sum;
        }
    }

    Ok(())
}

/// Solve the `n × n` broken-arrow SVD:
/// ```text
/// M = [ z_0   z_1  ...  z_{n-1} ]
///     [  0    d_1                ]
///     [ ...        ...           ]
///     [  0             d_{n-1}  ]
/// ```
/// returning orthogonal `U`, non-negative `sigma`, and orthogonal `V` (`M = U * diag(sigma) * V^T`)
/// with shift-exact secular roots and Gu–Eisenstat Theorem 3.2 exact $\hat{z}$ recomputation for
/// $O(n \varepsilon)$ orthogonality.
fn solve_broken_arrow_svd_into<R: KernelReal>(
    d_in: &[R],
    z_in: &[R],
    mut u_out: MatrixViewMut<'_, R>,
    sigma_out: &mut [R],
    mut v_out: MatrixViewMut<'_, R>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = d_in.len();
    let mut scale = R::ZERO;

    for i in 0..n {
        scale = scale.max(d_in[i].abs()).max(z_in[i].abs());
    }

    if scale == R::ZERO {
        for r in 0..n {
            sigma_out[r] = R::ZERO;

            for c in 0..n {
                let id = if r == c { R::ONE } else { R::ZERO };
                u_out[(r, c)] = id;
                v_out[(r, c)] = id;
            }
        }

        return Ok(());
    }

    let scale_f64 = scale.to_f64();

    let (d_s, stack) =
        stack.make_aligned_with::<f64>(n, LANE_ALIGN, |i| d_in[i].to_f64() / scale_f64);
    let (z_s, stack) =
        stack.make_aligned_with::<f64>(n, LANE_ALIGN, |i| z_in[i].to_f64() / scale_f64);
    let (mut d_ord, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut z_ord, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut d_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut z_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut sigma_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut shift_act, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut z_hat, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut s_ord, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut u_col, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);
    let (mut v_col, stack) = stack.make_aligned_with::<f64>(n, LANE_ALIGN, |_| 0.0);

    let (mut perm, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |i| i);
    let (mut active_pos, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);
    let (mut deflated_pos, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);
    let (mut all_active, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);
    let (mut origin_act, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |_| 0);

    let (mut defl_rot, stack) =
        stack.make_aligned_with::<(usize, usize, f64, f64)>(n, LANE_ALIGN, |_| (0, 0, 1.0, 0.0));
    let (mut right_rot, stack) =
        stack.make_aligned_with::<(usize, usize, f64, f64)>(n, LANE_ALIGN, |_| (0, 0, 1.0, 0.0));

    let (mut u_ord_buf, stack) = stack.make_aligned_with::<f64>(n * n, LANE_ALIGN, |_| 0.0);
    let (mut v_ord_buf, _) = stack.make_aligned_with::<f64>(n * n, LANE_ALIGN, |_| 0.0);

    // Sort `perm[1..n]` ascending by `d_s` using in-place heapsort (`O(n log n)`, zero alloc).
    sort_perm_by_asc(&mut perm[1..n], &d_s);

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
    let mut n_right_rot = 0usize;

    for k in 1..n {
        if z_ord[k].abs() <= tol {
            z_ord[k] = 0.0;
            deflated_pos[n_deflated] = k;
            n_deflated += 1;
        } else if d_ord[k] <= tol {
            let r = Float::hypot(z_ord[0], z_ord[k]);
            let c = z_ord[0] / r;
            let s = z_ord[k] / r;
            z_ord[0] = r;
            z_ord[k] = 0.0;
            d_ord[k] = 0.0;
            right_rot[n_right_rot] = (0, k, c, s);
            n_right_rot += 1;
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

    if n_active == 0 {
        for r in 0..n {
            u_ord_buf[r * n + r] = 1.0;
            v_ord_buf[r * n + r] = 1.0;
            s_ord[r] = d_ord[r];
        }

        if z_ord[0] < 0.0 {
            u_ord_buf[0] = -1.0;
        }
        s_ord[0] = z_ord[0].abs();

        apply_deflation_rotations_left(
            &mut u_ord_buf,
            &mut v_ord_buf,
            n,
            &defl_rot[..n_defl_rot],
            &right_rot[..n_right_rot],
        );
        unpermute_and_scale_uv(
            &u_ord_buf, &s_ord, &v_ord_buf, &perm, scale_f64, u_out, sigma_out, v_out,
        );
        return Ok(());
    }

    if z_ord[0].abs() <= tol {
        z_ord[0] = tol;
    }

    all_active[0] = 0;

    for i in 0..n_active {
        all_active[1 + i] = active_pos[i];
    }

    let k_act = 1 + n_active;

    for i in 0..k_act {
        let p = all_active[i];
        d_act[i] = d_ord[p];
        z_act[i] = z_ord[p];
    }

    // Solve all `k_act` roots in shifted coordinates for zero catastrophic cancellation.
    for i in 0..k_act {
        exec.check_cancelled()?;
        let (sig, orig_idx, shift) = solve_secular_svd_root(&d_act[..k_act], &z_act[..k_act], i);
        sigma_act[i] = sig;
        origin_act[i] = orig_idx;
        shift_act[i] = shift;
    }

    // Gu–Eisenstat Theorem 3.2: recompute `z_hat` from shift-exact differences
    // `sigma_j - d_k = (d[orig_j] - d[k]) + shift_j`.
    for k in 0..k_act {
        let dk = d_act[k];
        let last = k_act - 1;
        let diff_last = (d_act[origin_act[last]] - dk) + shift_act[last];
        let mut prod = diff_last * (sigma_act[last] + dk);

        for j in 0..k {
            let num = ((d_act[origin_act[j]] - dk) + shift_act[j]) * (sigma_act[j] + dk);
            let den = (d_act[j] - dk) * (d_act[j] + dk);
            prod *= num / den;
        }

        for j in k..last {
            let num = ((d_act[origin_act[j]] - dk) + shift_act[j]) * (sigma_act[j] + dk);
            let den = (d_act[j + 1] - dk) * (d_act[j + 1] + dk);
            prod *= num / den;
        }

        let mag = Elementary::sqrt(prod.max(0.0));
        z_hat[k] = if z_act[k] < 0.0 { -mag } else { mag };
    }

    for &pos in &deflated_pos[..n_deflated] {
        u_ord_buf[pos * n + pos] = 1.0;
        v_ord_buf[pos * n + pos] = 1.0;
        s_ord[pos] = d_ord[pos];
    }

    for i in 0..k_act {
        let sig = sigma_act[i];
        let orig_i = origin_act[i];
        let shift_i = shift_act[i];
        let dst_col = all_active[i];
        s_ord[dst_col] = sig;

        let mut v_max = 0.0_f64;

        for k in 0..k_act {
            let diff_lin = (d_act[orig_i] - d_act[k]) + shift_i;
            let denom = diff_lin * (sig + d_act[k]);
            let vk = if denom == 0.0 {
                if k == i { 1.0 } else { 0.0 }
            } else {
                z_hat[k] / denom
            };
            v_col[k] = vk;
            v_max = v_max.max(vk.abs());
        }

        if v_max == 0.0 || !v_max.is_finite() {
            v_col[..k_act].fill(0.0);
            v_col[i] = 1.0;
            u_col[..k_act].fill(0.0);
            u_col[i] = 1.0;
        } else {
            let mut v_norm_sq = 0.0_f64;

            for vk in &mut v_col[..k_act] {
                *vk /= v_max;
                v_norm_sq += *vk * *vk;
            }

            let v_norm = Elementary::sqrt(v_norm_sq);

            for vk in &mut v_col[..k_act] {
                *vk /= v_norm;
            }

            if sig > 0.0 {
                u_col[0] = 1.0 / (sig * v_max * v_norm);

                for k in 1..k_act {
                    u_col[k] = (d_act[k] * v_col[k]) / sig;
                }

                let mut u_max = 0.0_f64;

                for &uk in &u_col[..k_act] {
                    u_max = u_max.max(uk.abs());
                }

                if u_max > 0.0 && u_max.is_finite() {
                    let mut u_norm_sq = 0.0_f64;

                    for uk in &mut u_col[..k_act] {
                        *uk /= u_max;
                        u_norm_sq += *uk * *uk;
                    }

                    let u_norm = Elementary::sqrt(u_norm_sq);

                    for uk in &mut u_col[..k_act] {
                        *uk /= u_norm;
                    }
                }
            } else {
                u_col[..k_act].fill(0.0);
                u_col[0] = 1.0;
            }
        }

        for k in 0..k_act {
            let row = all_active[k];
            u_ord_buf[row * n + dst_col] = u_col[k];
            v_ord_buf[row * n + dst_col] = v_col[k];
        }
    }

    apply_deflation_rotations_left(
        &mut u_ord_buf,
        &mut v_ord_buf,
        n,
        &defl_rot[..n_defl_rot],
        &right_rot[..n_right_rot],
    );

    unpermute_and_scale_uv(
        &u_ord_buf, &s_ord, &v_ord_buf, &perm, scale_f64, u_out, sigma_out, v_out,
    );

    Ok(())
}

/// Zero-allocation in-place heapsort of index slice `perm` ascending by `keys[idx]`.
fn sort_perm_by_asc(perm: &mut [usize], keys: &[f64]) {
    let len = perm.len();

    if len <= 1 {
        return;
    }

    // Build max-heap.
    for start in (0..(len / 2)).rev() {
        sift_down(perm, keys, start, len);
    }

    // Extract elements.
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

/// Apply recorded deflation Givens rotations in reverse order to rows of `U_ord` and `V_ord`.
fn apply_deflation_rotations_left(
    u_ord: &mut [f64],
    v_ord: &mut [f64],
    n: usize,
    defl_rotations: &[(usize, usize, f64, f64)],
    right_only_rotations: &[(usize, usize, f64, f64)],
) {
    for &(keep, defl, c, s) in defl_rotations.iter().rev() {
        let k_off = keep * n;
        let d_off = defl * n;

        for col in 0..n {
            let uk = u_ord[k_off + col];
            let ud = u_ord[d_off + col];
            u_ord[k_off + col] = c * uk - s * ud;
            u_ord[d_off + col] = s * uk + c * ud;

            let vk = v_ord[k_off + col];
            let vd = v_ord[d_off + col];
            v_ord[k_off + col] = c * vk - s * vd;
            v_ord[d_off + col] = s * vk + c * vd;
        }
    }

    for &(keep, defl, c, s) in right_only_rotations.iter().rev() {
        let k_off = keep * n;
        let d_off = defl * n;

        for col in 0..n {
            let vk = v_ord[k_off + col];
            let vd = v_ord[d_off + col];
            v_ord[k_off + col] = c * vk - s * vd;
            v_ord[d_off + col] = s * vk + c * vd;
        }
    }
}

/// Undo sorting permutation `perm` on rows of `(U_ord, V_ord)` and rescale singular values back to `R`.
#[allow(clippy::too_many_arguments)]
fn unpermute_and_scale_uv<R: KernelReal>(
    u_ord: &[f64],
    s_ord: &[f64],
    v_ord: &[f64],
    perm: &[usize],
    scale: f64,
    mut u_out: MatrixViewMut<'_, R>,
    sigma_out: &mut [R],
    mut v_out: MatrixViewMut<'_, R>,
) {
    let n = perm.len();

    for j in 0..n {
        sigma_out[j] = R::from_f64(s_ord[j] * scale);
    }

    for (ord_row, &orig_row) in perm.iter().enumerate() {
        let off = ord_row * n;

        for j in 0..n {
            u_out[(orig_row, j)] = R::from_f64(u_ord[off + j]);
            v_out[(orig_row, j)] = R::from_f64(v_ord[off + j]);
        }
    }
}

/// Solve the `i`-th root of the SVD secular equation
/// `f(sigma) = 1 + sum_{k=0}^{n-1} z[k]^2 / ((d[k] - sigma) * (d[k] + sigma)) = 0`
/// returning `(sigma, origin_idx, shift)` where `sigma = d[origin_idx] + shift` with zero
/// catastrophic cancellation near poles.
fn solve_secular_svd_root(d: &[f64], z: &[f64], i: usize) -> (f64, usize, f64) {
    let n = d.len();
    let z_norm_sq: f64 = z.iter().map(|&v| v * v).sum();

    if i == n - 1 {
        let dn = d[n - 1];
        let mut lo = 0.0_f64;
        let z_norm = Elementary::sqrt(z_norm_sq);
        let mut hi = Float::hypot(dn, z_norm) - dn;

        if hi <= 0.0 {
            hi = z_norm;
        }

        let mut eta = if n >= 2 {
            let delta = dn - d[n - 2];
            let mid_shift = (z[n - 1] * z[n - 1]) / (2.0 * dn + hi).max(1e-300);
            mid_shift
                .clamp(1e-16 * hi, 0.5 * hi)
                .max(0.5 * delta.min(hi))
        } else {
            z[0].abs()
        };

        if eta <= lo || eta >= hi {
            eta = 0.5 * (lo + hi);
        }

        for _ in 0..120 {
            let mut f = 1.0_f64;
            let mut df = 0.0_f64;
            let mut err_bound = 1.0_f64;
            let sig = dn + eta;

            for k in 0..n {
                let dk = d[k];
                let diff = (dn - dk) + eta;
                let denom = diff * (sig + dk);
                let term = (z[k] * z[k]) / denom;
                f -= term;
                df += 2.0 * sig * term / denom;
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
        let dk = d[k];
        f_mid += (z[k] * z[k]) / ((dk - mid) * (dk + mid));
    }

    if f_mid >= 0.0 {
        // Root lies in `(d[i], mid]`; origin `d[i]`, shift `eta = sigma - d[i] > 0`.
        let mut lo = 0.0_f64;
        let mut hi = 0.5 * delta;
        let mut eta = 0.5 * hi;

        for _ in 0..120 {
            let mut psi = 0.0_f64;
            let mut dpsi = 0.0_f64;
            let mut phi = 0.0_f64;
            let mut dphi = 0.0_f64;
            let mut err_bound = 1.0_f64;
            let sig = di + eta;

            for k in 0..=i {
                let dk = d[k];
                let diff = (di - dk) + eta;
                let denom = diff * (sig + dk);
                let term = (z[k] * z[k]) / denom;
                psi -= term;
                dpsi += 2.0 * sig * term / denom;
                err_bound += term.abs();
            }

            for k in (i + 1)..n {
                let dk = d[k];
                let diff = (dk - di) - eta;
                let denom = diff * (dk + sig);
                let term = (z[k] * z[k]) / denom;
                phi += term;
                dphi += 2.0 * sig * term / denom;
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
        // Root lies in `(mid, d[i+1])`; origin `d[i+1]`, shift `-tau = sigma - d[i+1] < 0`.
        let mut lo = 0.0_f64;
        let mut hi = 0.5 * delta;
        let mut tau = 0.5 * hi;

        for _ in 0..120 {
            let mut psi = 0.0_f64;
            let mut dpsi = 0.0_f64;
            let mut phi = 0.0_f64;
            let mut dphi = 0.0_f64;
            let mut err_bound = 1.0_f64;
            let sig = dip1 - tau;

            for k in 0..=i {
                let dk = d[k];
                let diff = (dip1 - dk) - tau;
                let denom = diff * (sig + dk);
                let term = (z[k] * z[k]) / denom;
                psi -= term;
                dpsi += 2.0 * sig * term / denom;
                err_bound += term.abs();
            }

            for k in (i + 1)..n {
                let dk = d[k];
                let diff = (dk - dip1) + tau;
                let denom = diff * (dk + sig);
                let term = (z[k] * z[k]) / denom;
                phi += term;
                dphi += 2.0 * sig * term / denom;
                err_bound += term.abs();
            }

            let f = 1.0 + psi + phi;
            let df_dsigma = dpsi + dphi;

            if f.abs() <= 8.0 * f64::EPSILON * err_bound || (hi - lo) <= 4.0 * f64::EPSILON * tau {
                break;
            }

            if f > 0.0 {
                lo = tau;
            } else {
                hi = tau;
            }

            let cand = if df_dsigma > 0.0 && df_dsigma.is_finite() {
                tau + f / df_dsigma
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

/// Apply real orthogonal matrix `Q_real` (`k × k`) on the right of `A` (`m × k`, possibly complex)
/// using Level-3 BLAS-3 [`gemm`] (`A <- A * Q_real`) with **zero heap allocations**.
pub(super) fn apply_real_right_gemm_into<T: KernelScalar>(
    a: MatrixViewMut<'_, T>,
    q_real: MatrixView<'_, T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, k) = a.shape();

    if m == 0 || k == 0 {
        return Ok(());
    }

    let (a_copy_buf, stack) = stack.make_aligned_with::<T>(m * k, LANE_ALIGN, |idx| {
        let r = idx / k;
        let c = idx % k;
        a[(r, c)]
    });
    let (q_t_buf, stack) = stack.make_aligned_with::<T>(k * k, LANE_ALIGN, |idx| {
        let r = idx / k;
        let c = idx % k;
        T::from_real(q_real[(r, c)])
    });

    let a_copy = MatrixView::from_row_major(&a_copy_buf, m, k)?;
    let q_t = MatrixView::from_row_major(&q_t_buf, k, k)?;

    gemm(a_copy, q_t, a, Accum::Replace, T::ONE, exec, stack)?;

    Ok(())
}
