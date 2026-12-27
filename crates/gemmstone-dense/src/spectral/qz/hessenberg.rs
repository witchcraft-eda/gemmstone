//! Stage 1 Hessenberg–Triangular reduction (`DGGHD3` / `ZGGHD3` blocked Level-3 path for `n >= 64`
//! with fast unblocked Level-2 path for `n < 64`) and elementary QZ orthogonal/deflation
//! primitives.

use gemmstone_core::{
    Arithmetic, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut, MemStack,
    StackReq, Zero,
};
use gemmstone_kernels::{Accum, Conj, gemm, gemm_conj, gemm_scratch_req, panel::axpy_contiguous};

use crate::error::SolveError;
use crate::givens::Givens;
use crate::householder::{
    apply_householder_left, apply_householder_right, apply_wy_sequence_left, householder_column,
    wy_scratch_req,
};
use crate::mat::Mat;
use crate::qr::Qr;

/// Matrix dimension threshold at which Hessenberg–Triangular reduction switches from the
/// unblocked Level-2 path to the blocked Level-3 (`DGGHD3` / `ZGGHD3`) path.
pub(super) const QZ_HT_BLOCK_THRESHOLD: usize = 64;

/// Column panel width `nb` for blocked Hessenberg–Triangular reduction (`m_tile <= 2 * nb`).
const QZ_HT_PANEL_NB: usize = 32;

/// Maximum tile dimension `2 * QZ_HT_PANEL_NB` for stack-resident active-support metadata.
const QZ_HT_MAX_TILE: usize = 2 * QZ_HT_PANEL_NB;

/// Compact-WY block width for the initial Householder QR of `T`.
const QZ_HT_QR_NB: usize = 64;

/// Trailing column count finished directly by the unblocked Givens loop.
const QZ_HT_UNBLOCKED_TAIL: usize = 8;

/// Scratch memory required for [`reduce_to_hessenberg_triangular`].
pub(super) fn hessenberg_scratch_req<T: KernelScalar>(n: usize, exec: Executor<'_>) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }

    if n < QZ_HT_BLOCK_THRESHOLD {
        return StackReq::new_aligned::<T>(n, LANE_ALIGN);
    }

    let tau_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let qr_nb = QZ_HT_QR_NB.min(n);
    let stage0_req = tau_req
        .and(Qr::<T>::factor_scratch_req(n, n, exec).or(wy_scratch_req::<T>(n, qr_nb, n, exec)));

    let nb = QZ_HT_PANEL_NB.min(n.saturating_sub(2)).max(1);
    let max_tile = (2 * nb).min(n);
    let gl_req = StackReq::new::<Givens<T>>(nb.saturating_mul(n));
    let gr_req = StackReq::new::<Givens<T>>(nb.saturating_mul(n));
    let col_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let zvec_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let u_left_req = StackReq::new_aligned::<T>(max_tile.saturating_mul(max_tile), LANE_ALIGN);
    let u_right_req = StackReq::new_aligned::<T>(max_tile.saturating_mul(max_tile), LANE_ALIGN);
    let tmp_req = StackReq::new_aligned::<T>(max_tile.saturating_mul(n), LANE_ALIGN);
    let gemm_req = gemm_scratch_req::<T>(max_tile, max_tile, n, exec)
        .or(gemm_scratch_req::<T>(n, max_tile, max_tile, exec));

    let stage1_req = gl_req
        .and(gr_req)
        .and(col_req)
        .and(zvec_req)
        .and(u_left_req)
        .and(u_right_req)
        .and(tmp_req)
        .and(gemm_req);

    stage0_req.or(stage1_req)
}

/// Simultaneous reduction of `(S, T)` to `(H, R)` (`S` upper Hessenberg, `T` upper triangular)
/// maintaining `Q * S * Z^H = A_0` and `Q * T * Z^H = B_0`.
///
/// Expects `Q` and `Z` to be initialized to identity when `n >= QZ_HT_BLOCK_THRESHOLD`.
pub(super) fn reduce_to_hessenberg_triangular<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();

    if n == 0 {
        return Ok(());
    }

    if n < QZ_HT_BLOCK_THRESHOLD || !stack.can_hold(hessenberg_scratch_req::<T>(n, exec)) {
        let (mut work, _) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        return reduce_to_hessenberg_triangular_unblocked(s, t, q, z, &mut work, exec);
    }

    reduce_to_hessenberg_triangular_blocked(s, t, q, z, exec, stack)
}

/// Unblocked Level-2 Hessenberg–Triangular reduction used for small matrices (`n < 64`).
fn reduce_to_hessenberg_triangular_unblocked<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    work: &mut [T],
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();

    // 1. Householder QR on `T` from the left, applying `H_k` to `S` and `H_k^H` on the right of `Q`.
    for k in 0..n {
        exec.check_cancelled()?;

        let tau = householder_column(t.view_mut(), k, k)?;
        if tau != T::ZERO {
            if k + 1 < n {
                let (t_left, t_right) = t.view_mut().split_at_columns(k + 1)?;
                let v_tail = t_left.as_view().slice((k + 1)..n, k..(k + 1))?.column(0)?;
                let dst_t = t_right.into_slice(k..n, 0..(n - k - 1))?;
                apply_householder_left(v_tail, tau, dst_t, &mut work[..(n - k - 1)])?;
            }

            {
                let v_tail = t.view().slice((k + 1)..n, k..(k + 1))?.column(0)?;
                let dst_s = s.view_mut().into_slice(k..n, 0..n)?;
                apply_householder_left(v_tail, tau, dst_s, &mut work[..n])?;
                let dst_q = q.view_mut().into_slice(0..n, k..n)?;
                apply_householder_right(v_tail, tau.conj(), dst_q)?;
            }
        }

        for r in (k + 1)..n {
            t[(r, k)] = T::ZERO;
        }
    }

    for k in 0..n {
        normalize_t_diag_phase(s, t, q, k, n);
    }

    // 2. Givens elimination reducing `S` to upper Hessenberg while preserving upper-triangular `T`.
    reduce_givens_tail(s, t, q, z, 0, exec)
}

/// Blocked Level-3 Hessenberg–Triangular reduction (`DGGHD3` / `ZGGHD3`):
/// - Stage 0: Compact-WY blocked Householder QR on `T`, applying `Q_0^H` to `S` and forming
///   `Q_0` via BLAS-3 GEMM.
/// - Stage 1: Panel-blocked Givens elimination accumulating disjoint-commuting left and right
///   Givens sweeps into `m_tile × m_tile` (`m_tile <= 2 * nb`) unitary blocks and flushing `S`,
///   `T[0..=jcol, :]`, `Q`, and `Z` via BLAS-3 `gemm` / `gemm_conj`.
fn reduce_to_hessenberg_triangular_blocked<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let n = s.nrows();

    // Stage 0: Blocked Compact-WY Householder QR on `T`, updating `S <- Q_0^H S` and `Q <- Q_0`.
    {
        let (mut tau, stage0_stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        Qr::factor_in_place(t.view_mut(), &mut tau, exec, &mut *stage0_stack)?;

        let qr_nb = QZ_HT_QR_NB.min(n);
        apply_wy_sequence_left(
            t.view(),
            &tau,
            s.view_mut(),
            true,
            qr_nb,
            true,
            exec,
            stage0_stack,
        )?;
        apply_wy_sequence_left(
            t.view(),
            &tau,
            q.view_mut(),
            false,
            qr_nb,
            true,
            exec,
            stage0_stack,
        )?;

        for k in 0..n {
            for r in (k + 1)..n {
                t[(r, k)] = T::ZERO;
            }
        }
    }

    for k in 0..n {
        normalize_t_diag_phase(s, t, q, k, n);
    }

    // Stage 1: Panel-blocked Hessenberg–Triangular reduction (`DGGHD3` / `ZGGHD3`).
    let nb = QZ_HT_PANEL_NB.min(n.saturating_sub(2)).max(1);
    let max_tile = (2 * nb).min(n);

    let (mut gl_panel, stack) =
        stack.make_with::<Givens<T>>(nb.saturating_mul(n), |_| Givens::IDENTITY);
    let (mut gr_panel, stack) =
        stack.make_with::<Givens<T>>(nb.saturating_mul(n), |_| Givens::IDENTITY);
    let (mut col_buf, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut z_vec, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut u_left_buf, stack) =
        stack.make_aligned_with::<T>(max_tile * max_tile, LANE_ALIGN, |_| T::ZERO);
    let (mut u_right_buf, stack) =
        stack.make_aligned_with::<T>(max_tile * max_tile, LANE_ALIGN, |_| T::ZERO);
    let (mut tmp_buf, gemm_stack) =
        stack.make_aligned_with::<T>(max_tile * n, LANE_ALIGN, |_| T::ZERO);

    let mut jcol = 0usize;
    let limit = n.saturating_sub(2);

    while jcol + QZ_HT_UNBLOCKED_TAIL <= limit {
        exec.check_cancelled()?;

        let nnb = nb.min(limit - jcol);

        // 1. Panel factorization: compute exact Givens sweeps `G_L^{(jj)}, G_R^{(jj)}` for
        //    `jj = 0..nnb` using lazy column-wise `GEMV` on `S` while updating `T[(jcol+1)..n, :]`.
        for jj in 0..nnb {
            let c = jcol + jj;
            let row_start = jcol + 1;

            if jj == 0 {
                if let Some(s_data) = s.as_col_major_slice() {
                    let col_slice = &s_data[(c * n + row_start)..(c * n + n)];
                    col_buf[row_start..n].copy_from_slice(col_slice);
                } else {
                    for r in row_start..n {
                        col_buf[r] = s[(r, c)];
                    }
                }
            } else {
                // Reconstruct column `c` of `R^{(0)} ... R^{(jj - 1)}`.
                z_vec[row_start..n].fill(T::ZERO);
                z_vec[c] = T::ONE;

                for prev in (0..jj).rev() {
                    let r_min = jcol + prev + 2;
                    let gr_row = &gr_panel[(prev * n)..(prev * n + n)];

                    for r in r_min..n {
                        let gr = gr_row[r];
                        if !gr.is_identity() {
                            let (nx, ny) = gr.apply_2(z_vec[r - 1], z_vec[r]);
                            z_vec[r - 1] = nx;
                            z_vec[r] = ny;
                        }
                    }
                }

                // Compute `col_buf[row_start..n] = S[row_start..n, row_start..n] * z_vec[row_start..n]`.
                col_buf[row_start..n].fill(T::ZERO);

                if let Some(s_data) = s.as_col_major_slice() {
                    let dst = &mut col_buf[row_start..n];

                    for (p, &zp) in z_vec.iter().enumerate().take(n).skip(row_start) {
                        if zp != T::ZERO {
                            let s_col = &s_data[(p * n + row_start)..(p * n + n)];
                            axpy_contiguous(zp, s_col, dst)?;
                        }
                    }
                } else {
                    for (p, &zp) in z_vec.iter().enumerate().take(n).skip(row_start) {
                        if zp != T::ZERO {
                            for r in row_start..n {
                                col_buf[r] = Arithmetic::mul_add(zp, s[(r, p)], col_buf[r]);
                            }
                        }
                    }
                }

                // Apply previous left sweeps `L^{(0)}, ..., L^{(jj - 1)}` to `col_buf`.
                for prev in 0..jj {
                    let r_min = jcol + prev + 2;
                    let gl_row = &gl_panel[(prev * n)..(prev * n + n)];

                    for r in (r_min..n).rev() {
                        let gl = gl_row[r];
                        if !gl.is_identity() {
                            let (nx, ny) = gl.apply_2(col_buf[r - 1], col_buf[r]);
                            col_buf[r - 1] = nx;
                            col_buf[r] = ny;
                        }
                    }
                }
            }

            // Eliminate `col_buf[(c + 2)..n]` bottom-up and restore upper-triangular `T`.
            let panel_off = jj * n;

            for r in ((c + 2)..n).rev() {
                let y = col_buf[r];
                if y == T::ZERO {
                    gl_panel[panel_off + r] = Givens::IDENTITY;
                    gr_panel[panel_off + r] = Givens::IDENTITY;
                    continue;
                }

                let x = col_buf[r - 1];
                let (gl, rl) = Givens::lartg(x, y);
                col_buf[r - 1] = rl;
                col_buf[r] = T::ZERO;
                gl_panel[panel_off + r] = gl;

                apply_left_givens_rows_col_major(t, r - 1, r, r - 1, n, gl);

                let tx = t[(r, r - 1)];
                if tx != T::ZERO {
                    let ty = t[(r, r)];
                    let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
                    gr_panel[panel_off + r] = gr;

                    // Rows `0..=jcol` of `T` are never read during panel `jcol` and are deferred
                    // to the BLAS-3 GEMM flush below.
                    apply_right_givens_cols_col_major(t, r - 1, r, jcol + 1, r + 1, gr);
                    t[(r, r - 1)] = T::ZERO;
                    t[(r, r)] = rr;
                } else {
                    gr_panel[panel_off + r] = Givens::IDENTITY;
                }
            }
        }

        // 2. Blocked bottom-up tile flush: reorder disjoint-commuting panel rotations into
        //    `m_tile × m_tile` (`m_tile <= 2 * nb`) unitary blocks `U_L, U_R` and flush via GEMM.
        let step = nnb;
        let d_min = jcol + 2;
        let mut d_hi = n - 1;

        while d_hi >= d_min {
            let d_lo = d_hi.saturating_sub(step - 1).max(d_min);
            let top = d_lo - 1;
            let bot = (d_hi + nnb - 1).min(n - 1) + 1;
            let m_tile = bot - top;
            let tile_elems = m_tile * m_tile;

            let u_left = &mut u_left_buf[..tile_elems];
            let u_right = &mut u_right_buf[..tile_elems];
            u_left.fill(T::ZERO);
            u_right.fill(T::ZERO);

            let mut l_lo = [0usize; QZ_HT_MAX_TILE];
            let mut l_hi = [0usize; QZ_HT_MAX_TILE];
            let mut r_lo = [0usize; QZ_HT_MAX_TILE];
            let mut r_hi = [0usize; QZ_HT_MAX_TILE];

            for idx in 0..m_tile {
                u_left[idx * m_tile + idx] = T::ONE;
                u_right[idx * m_tile + idx] = T::ONE;
                l_lo[idx] = idx;
                l_hi[idx] = idx + 1;
                r_lo[idx] = idx;
                r_hi[idx] = idx + 1;
            }

            let mut any_left = false;
            let mut any_right = false;

            for jj in 0..nnb {
                let r_end = d_lo + jj;
                if r_end >= n {
                    break;
                }

                let r_start = (d_hi + jj).min(n - 1);
                let panel_off = jj * n;

                for r in (r_end..=r_start).rev() {
                    let gl = gl_panel[panel_off + r];
                    if !gl.is_identity() {
                        any_left = true;
                        let r1 = r - 1 - top;
                        let r2 = r - top;
                        let c_lo = l_lo[r1].min(l_lo[r2]);
                        let c_hi = l_hi[r1].max(l_hi[r2]);

                        apply_givens_rows_row_major_slice(u_left, m_tile, r1, r2, c_lo, c_hi, gl);

                        l_lo[r1] = c_lo;
                        l_hi[r1] = c_hi;
                        l_lo[r2] = c_lo;
                        l_hi[r2] = c_hi;
                    }

                    let gr = gr_panel[panel_off + r];
                    if !gr.is_identity() {
                        any_right = true;
                        let c1 = r - 1 - top;
                        let c2 = r - top;
                        let row_lo = r_lo[c1].min(r_lo[c2]);
                        let row_hi = r_hi[c1].max(r_hi[c2]);

                        apply_givens_cols_col_major_slice(
                            u_right, m_tile, c1, c2, row_lo, row_hi, gr,
                        );

                        r_lo[c1] = row_lo;
                        r_hi[c1] = row_hi;
                        r_lo[c2] = row_lo;
                        r_hi[c2] = row_hi;
                    }
                }
            }

            if any_left {
                let u_left_view = MatrixView::from_row_major(u_left, m_tile, m_tile)?;

                // S[top..bot, jcol..n] <- U_L * S[top..bot, jcol..n]
                apply_block_left_gemm(
                    u_left_view,
                    Conj::No,
                    s.view_mut().into_slice(top..bot, jcol..n)?,
                    &mut tmp_buf,
                    exec,
                    gemm_stack,
                )?;

                // Q[0..n, top..bot] <- Q[0..n, top..bot] * U_L^H
                apply_block_right_gemm(
                    q.view_mut().into_slice(0..n, top..bot)?,
                    u_left_view.transpose(),
                    Conj::Yes,
                    &mut tmp_buf,
                    exec,
                    gemm_stack,
                )?;
            }

            if any_right {
                let u_right_view = MatrixView::from_col_major(u_right, m_tile, m_tile)?;

                // S[0..n, top..bot] <- S[0..n, top..bot] * U_R
                apply_block_right_gemm(
                    s.view_mut().into_slice(0..n, top..bot)?,
                    u_right_view,
                    Conj::No,
                    &mut tmp_buf,
                    exec,
                    gemm_stack,
                )?;

                // T[0..=jcol, top..bot] <- T[0..=jcol, top..bot] * U_R
                apply_block_right_gemm(
                    t.view_mut().into_slice(0..(jcol + 1), top..bot)?,
                    u_right_view,
                    Conj::No,
                    &mut tmp_buf,
                    exec,
                    gemm_stack,
                )?;

                // Z[0..n, top..bot] <- Z[0..n, top..bot] * U_R
                apply_block_right_gemm(
                    z.view_mut().into_slice(0..n, top..bot)?,
                    u_right_view,
                    Conj::No,
                    &mut tmp_buf,
                    exec,
                    gemm_stack,
                )?;
            }

            if d_lo == d_min {
                break;
            }
            d_hi = d_lo - 1;
        }

        // Explicitly zero eliminated lower-Hessenberg entries in panel `jcol..jcol+nnb`.
        for c in jcol..(jcol + nnb) {
            for r in (c + 2)..n {
                s[(r, c)] = T::ZERO;
            }
        }

        jcol += nnb;
    }

    // Finish any remaining tail columns with the fast unblocked Givens loop.
    reduce_givens_tail(s, t, q, z, jcol, exec)
}

/// Unblocked Givens elimination reducing columns `j_start..(n - 2)` of `S` to upper Hessenberg.
fn reduce_givens_tail<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    j_start: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = s.nrows();

    for j in j_start..n.saturating_sub(2) {
        exec.check_cancelled()?;

        for i in ((j + 2)..n).rev() {
            let x = s[(i - 1, j)];
            let y = s[(i, j)];
            if y == T::ZERO {
                continue;
            }

            let (gl, rl) = Givens::lartg(x, y);
            apply_left_qz_givens(s, t, q, i - 1, i, gl, j, i - 1, n);
            s[(i - 1, j)] = rl;
            s[(i, j)] = T::ZERO;

            let tx = t[(i, i - 1)];
            if tx != T::ZERO {
                let ty = t[(i, i)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(tx, ty);
                apply_right_qz_givens(s, t, z, i - 1, i, gr, n, i, n);
                t[(i, i - 1)] = T::ZERO;
                t[(i, i)] = rr;
            }
        }
    }

    Ok(())
}

/// Compute `dst <- op(u) * dst` via BLAS-3 `gemm_conj` into column-major `tmp_buf` and copy back.
#[inline]
pub(super) fn apply_block_left_gemm<T: KernelScalar>(
    u: MatrixView<'_, T>,
    conj_u: Conj,
    dst: MatrixViewMut<'_, T>,
    tmp_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (m, nc) = dst.shape();
    if m == 0 || nc == 0 {
        return Ok(());
    }

    let tmp_slice = &mut tmp_buf[..(m * nc)];
    {
        let tmp_mut = MatrixViewMut::from_col_major(tmp_slice, m, nc)?;
        gemm_conj(
            u,
            conj_u,
            dst.as_view(),
            Conj::No,
            tmp_mut,
            Accum::Replace,
            T::ONE,
            exec,
            stack,
        )?;
    }

    let tmp_view = MatrixView::from_col_major(tmp_slice, m, nc)?;
    copy_view_fast(tmp_view, dst);

    Ok(())
}

/// Compute `dst <- dst * op(u)` via BLAS-3 `gemm_conj` into column-major `tmp_buf` and copy back.
#[inline]
pub(super) fn apply_block_right_gemm<T: KernelScalar>(
    dst: MatrixViewMut<'_, T>,
    u: MatrixView<'_, T>,
    conj_u: Conj,
    tmp_buf: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    let (nr, m) = dst.shape();
    if nr == 0 || m == 0 {
        return Ok(());
    }

    let tmp_slice = &mut tmp_buf[..(nr * m)];
    {
        let tmp_mut = MatrixViewMut::from_col_major(tmp_slice, nr, m)?;
        if conj_u == Conj::No {
            gemm(
                dst.as_view(),
                u,
                tmp_mut,
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;
        } else {
            gemm_conj(
                dst.as_view(),
                Conj::No,
                u,
                conj_u,
                tmp_mut,
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;
        }
    }

    let tmp_view = MatrixView::from_col_major(tmp_slice, nr, m)?;
    copy_view_fast(tmp_view, dst);

    Ok(())
}

/// Copy `src` into `dst` (identical shape) using contiguous column `memcpy` when both views are
/// column-major (`row_stride == 1`).
#[inline]
pub(super) fn copy_view_fast<T: KernelScalar>(
    src: MatrixView<'_, T>,
    mut dst: MatrixViewMut<'_, T>,
) {
    let (m, n) = dst.shape();

    if src.layout().row_stride() == 1 && dst.layout().row_stride() == 1 {
        for c in 0..n {
            if let (Ok(sc), Ok(mut dc)) = (src.column(c), dst.column_mut(c))
                && let (Some(ss), Some(ds)) = (sc.as_slice(), dc.as_mut_slice())
            {
                ds.copy_from_slice(ss);
                continue;
            }

            for r in 0..m {
                dst[(r, c)] = src[(r, c)];
            }
        }
        return;
    }

    for c in 0..n {
        for r in 0..m {
            dst[(r, c)] = src[(r, c)];
        }
    }
}

/// Apply left Givens rotation `g` to rows `(r1, r2)` across columns `c_lo..c_hi` of a row-major
/// `stride`-wide matrix buffer.
#[inline]
pub(super) fn apply_givens_rows_row_major_slice<T: KernelScalar>(
    buf: &mut [T],
    stride: usize,
    r1: usize,
    r2: usize,
    c_lo: usize,
    c_hi: usize,
    g: Givens<T>,
) {
    debug_assert!(r1 < r2);
    let (top_half, bot_half) = buf.split_at_mut(r2 * stride);
    let row1 = &mut top_half[(r1 * stride + c_lo)..(r1 * stride + c_hi)];
    let row2 = &mut bot_half[c_lo..c_hi];

    let c = g.c;
    let s = g.s;
    let neg_s_conj = -s.conj();

    for (x, y) in row1.iter_mut().zip(row2.iter_mut()) {
        let xv = *x;
        let yv = *y;
        *x = Arithmetic::mul_add(s, yv, xv.scale(c));
        *y = Arithmetic::mul_add(neg_s_conj, xv, yv.scale(c));
    }
}

/// Apply right Givens rotation `g` to columns `(c1, c2)` across rows `row_lo..row_hi` of a
/// column-major `stride`-tall matrix buffer.
#[inline]
pub(super) fn apply_givens_cols_col_major_slice<T: KernelScalar>(
    buf: &mut [T],
    stride: usize,
    c1: usize,
    c2: usize,
    row_lo: usize,
    row_hi: usize,
    g: Givens<T>,
) {
    debug_assert!(c1 < c2);
    let (left_half, right_half) = buf.split_at_mut(c2 * stride);
    let col1 = &mut left_half[(c1 * stride + row_lo)..(c1 * stride + row_hi)];
    let col2 = &mut right_half[row_lo..row_hi];

    let c = g.c;
    let s = g.s;
    let neg_s_conj = -s.conj();

    for (x, y) in col1.iter_mut().zip(col2.iter_mut()) {
        let xv = *x;
        let yv = *y;
        *x = Arithmetic::mul_add(neg_s_conj, yv, xv.scale(c));
        *y = Arithmetic::mul_add(s, xv, yv.scale(c));
    }
}

#[inline]
fn apply_left_givens_rows_col_major<T: KernelScalar>(
    mat: &mut Mat<T>,
    r1: usize,
    r2: usize,
    col_start: usize,
    col_end: usize,
    g: Givens<T>,
) {
    if g.is_identity() || col_start >= col_end {
        return;
    }

    let nrows = mat.nrows();
    if let Some(data) = mat.as_col_major_slice_mut() {
        let c = g.c;
        let s = g.s;
        let neg_s_conj = -s.conj();

        for col in col_start..col_end {
            let base = col * nrows;
            let x = data[base + r1];
            let y = data[base + r2];
            data[base + r1] = Arithmetic::mul_add(s, y, x.scale(c));
            data[base + r2] = Arithmetic::mul_add(neg_s_conj, x, y.scale(c));
        }
    } else {
        g.apply_rows(mat.view_mut(), r1, r2, col_start..col_end);
    }
}

#[inline]
fn apply_right_givens_cols_col_major<T: KernelScalar>(
    mat: &mut Mat<T>,
    c1: usize,
    c2: usize,
    row_start: usize,
    row_end: usize,
    g: Givens<T>,
) {
    if g.is_identity() || row_start >= row_end {
        return;
    }

    let nrows = mat.nrows();
    if let Some(data) = mat.as_col_major_slice_mut() {
        let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
        let (left_half, right_half) = data.split_at_mut(hi * nrows);
        let col_lo = &mut left_half[(lo * nrows + row_start)..(lo * nrows + row_end)];
        let col_hi = &mut right_half[row_start..row_end];
        let (col1, col2) = if c1 < c2 {
            (col_lo, col_hi)
        } else {
            (col_hi, col_lo)
        };

        let c = g.c;
        let s = g.s;
        let neg_s_conj = -s.conj();

        for (x, y) in col1.iter_mut().zip(col2.iter_mut()) {
            let xv = *x;
            let yv = *y;
            *x = Arithmetic::mul_add(neg_s_conj, yv, xv.scale(c));
            *y = Arithmetic::mul_add(s, xv, yv.scale(c));
        }
    } else {
        g.apply_cols(mat.view_mut(), c1, c2, row_start..row_end);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn apply_left_qz_givens<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    r1: usize,
    r2: usize,
    gl: Givens<T>,
    s_col_start: usize,
    t_col_start: usize,
    n: usize,
) {
    if gl.is_identity() {
        return;
    }

    apply_left_givens_rows_col_major(s, r1, r2, s_col_start, n, gl);
    apply_left_givens_rows_col_major(t, r1, r2, t_col_start, n, gl);
    apply_right_givens_cols_col_major(q, r1, r2, 0, n, gl.adjoint());
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn apply_right_qz_givens<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    z: &mut Mat<T>,
    c1: usize,
    c2: usize,
    gr: Givens<T>,
    s_row_end: usize,
    t_row_end: usize,
    n: usize,
) {
    if gr.is_identity() {
        return;
    }

    apply_right_givens_cols_col_major(s, c1, c2, 0, s_row_end, gr);
    apply_right_givens_cols_col_major(t, c1, c2, 0, t_row_end + 1, gr);
    apply_right_givens_cols_col_major(z, c1, c2, 0, n, gr);
}

#[inline]
pub(super) fn apply_right_givens_cols_view<T: KernelScalar>(
    mut mat: MatrixViewMut<'_, T>,
    c1: usize,
    c2: usize,
    row_start: usize,
    row_end: usize,
    g: Givens<T>,
) {
    if g.is_identity() || row_start >= row_end || c1 == c2 {
        return;
    }

    if mat.layout().row_stride() == 1
        && c1 < c2
        && let Ok((mut left, mut right)) = mat.reborrow().split_at_columns(c2)
        && let (Ok(mut col1_v), Ok(mut col2_v)) = (left.column_mut(c1), right.column_mut(0))
        && let (Some(col1_full), Some(col2_full)) = (col1_v.as_mut_slice(), col2_v.as_mut_slice())
    {
        let col1 = &mut col1_full[row_start..row_end];
        let col2 = &mut col2_full[row_start..row_end];
        let c = g.c;
        let s = g.s;
        let neg_s_conj = -s.conj();

        for (x, y) in col1.iter_mut().zip(col2.iter_mut()) {
            let xv = *x;
            let yv = *y;
            *x = Arithmetic::mul_add(neg_s_conj, yv, xv.scale(c));
            *y = Arithmetic::mul_add(s, xv, yv.scale(c));
        }
        return;
    }

    g.apply_cols(mat, c1, c2, row_start..row_end);
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn apply_left_qz_givens_view<T: KernelScalar>(
    s: MatrixViewMut<'_, T>,
    t: MatrixViewMut<'_, T>,
    q: MatrixViewMut<'_, T>,
    r1: usize,
    r2: usize,
    gl: Givens<T>,
    s_col_start: usize,
    t_col_start: usize,
    n: usize,
) {
    if gl.is_identity() {
        return;
    }

    gl.apply_rows(s, r1, r2, s_col_start..n);
    gl.apply_rows(t, r1, r2, t_col_start..n);
    apply_right_givens_cols_view(q, r1, r2, 0, n, gl.adjoint());
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn apply_right_qz_givens_view<T: KernelScalar>(
    s: MatrixViewMut<'_, T>,
    t: MatrixViewMut<'_, T>,
    z: MatrixViewMut<'_, T>,
    c1: usize,
    c2: usize,
    gr: Givens<T>,
    s_row_end: usize,
    t_row_end: usize,
    n: usize,
) {
    if gr.is_identity() {
        return;
    }

    apply_right_givens_cols_view(s, c1, c2, 0, s_row_end, gr);
    apply_right_givens_cols_view(t, c1, c2, 0, t_row_end + 1, gr);
    apply_right_givens_cols_view(z, c1, c2, 0, n, gr);
}

/// Rotate row `k` via diagonal unitary phase on `Q` so `T[(k, k)]` becomes real and non-negative.
#[inline]
pub(super) fn normalize_t_diag_phase<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    k: usize,
    n: usize,
) {
    normalize_t_diag_phase_view(s.view_mut(), t.view_mut(), q.view_mut(), k, n);
}

/// View-based diagonal phase normalization making `T[(k, k)]` real and non-negative.
#[inline]
pub(super) fn normalize_t_diag_phase_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    k: usize,
    n: usize,
) {
    let tkk = t[(k, k)];
    let abs_t = tkk.abs();
    if abs_t == T::Real::ZERO {
        t[(k, k)] = T::ZERO;
        return;
    }

    if tkk.imag() == T::Real::ZERO && tkk.real() >= T::Real::ZERO {
        return;
    }

    let phi = if abs_t.is_subnormal() {
        Givens::lartg(T::ZERO, tkk).0.s.conj()
    } else {
        KernelScalar::div_fast(tkk, T::from_real(abs_t))
    };
    let phi_conj = phi.conj();

    t[(k, k)] = T::from_real(abs_t);
    for col in (k + 1)..n {
        t[(k, col)] = KernelScalar::mul_fast(phi_conj, t[(k, col)]);
    }

    for col in 0..n {
        s[(k, col)] = KernelScalar::mul_fast(phi_conj, s[(k, col)]);
    }

    if q.layout().row_stride() == 1
        && let Ok(mut q_col) = q.column_mut(k)
        && let Some(slice) = q_col.as_mut_slice()
    {
        for val in slice.iter_mut().take(n) {
            *val = KernelScalar::mul_fast(*val, phi);
        }
    } else {
        for row in 0..n {
            q[(row, k)] = KernelScalar::mul_fast(q[(row, k)], phi);
        }
    }
}

/// Chase a zero diagonal entry `T[k, k] == 0` (`l <= k <= iu`) down to `(iu, iu)` and deflate
/// `S[iu, iu - 1] = 0` without dividing by zero (Moler–Stewart infinite-eigenvalue deflation).
pub(super) fn deflate_zero_t_diagonal<T: KernelScalar>(
    s: &mut Mat<T>,
    t: &mut Mat<T>,
    q: &mut Mat<T>,
    z: &mut Mat<T>,
    l: usize,
    k: usize,
    iu: usize,
) {
    deflate_zero_t_diagonal_view(
        s.view_mut(),
        t.view_mut(),
        q.view_mut(),
        z.view_mut(),
        l,
        k,
        iu,
    );
}

/// View-based Moler–Stewart infinite-eigenvalue deflation chasing `T[k, k] == 0` to `(iu, iu)`.
pub(super) fn deflate_zero_t_diagonal_view<T: KernelScalar>(
    mut s: MatrixViewMut<'_, T>,
    mut t: MatrixViewMut<'_, T>,
    mut q: MatrixViewMut<'_, T>,
    mut z: MatrixViewMut<'_, T>,
    l: usize,
    k: usize,
    iu: usize,
) {
    let n = s.nrows();
    t[(k, k)] = T::ZERO;

    for j in k..iu {
        let t_top = t[(j, j + 1)];
        let t_bot = t[(j + 1, j + 1)];
        if t_bot != T::ZERO {
            let (gl, rl) = Givens::lartg(t_top, t_bot);
            let s_start = j.saturating_sub(1);
            apply_left_qz_givens_view(
                s.reborrow(),
                t.reborrow(),
                q.reborrow(),
                j,
                j + 1,
                gl,
                s_start,
                j + 1,
                n,
            );
            t[(j, j + 1)] = rl;
            t[(j + 1, j + 1)] = T::ZERO;
        }

        if j > l {
            let bulge = s[(j + 1, j - 1)];
            if bulge != T::ZERO {
                let target = s[(j + 1, j)];
                let (gr, rr) = Givens::lartg_eliminate_first_col(bulge, target);
                apply_right_qz_givens_view(
                    s.reborrow(),
                    t.reborrow(),
                    z.reborrow(),
                    j - 1,
                    j,
                    gr,
                    (j + 2).min(n),
                    j - 1,
                    n,
                );
                s[(j + 1, j - 1)] = T::ZERO;
                s[(j + 1, j)] = rr;
            }
        }
    }

    if iu > l {
        let sub = s[(iu, iu - 1)];
        if sub != T::ZERO {
            let diag = s[(iu, iu)];
            let (gr, rr) = Givens::lartg_eliminate_first_col(sub, diag);
            apply_right_qz_givens_view(
                s.reborrow(),
                t.reborrow(),
                z.reborrow(),
                iu - 1,
                iu,
                gr,
                (iu + 1).min(n),
                iu - 1,
                n,
            );
            s[(iu, iu - 1)] = T::ZERO;
            s[(iu, iu)] = rr;
        }
    }

    t[(iu, iu)] = T::ZERO;
}

#[inline]
pub(super) fn make_complex_field<T: KernelScalar>(re: T::Real, im: T::Real) -> T {
    T::from_real_imag(re, im)
}

/// Normalize IEEE-754 signed negative zero (`-0.0`) to `+0.0` so downstream sign checks
/// (such as LAPACK `dlctes` / `slctes` using `SIGN(1.0, alpha)`) treat zero consistently.
#[inline]
pub(super) fn canonicalize_zero<T: KernelScalar>(v: T) -> T {
    if v == T::ZERO {
        T::ZERO
    } else if v.real() == T::Real::ZERO || v.imag() == T::Real::ZERO {
        let re = if v.real() == T::Real::ZERO {
            T::Real::ZERO
        } else {
            v.real()
        };
        let im = if v.imag() == T::Real::ZERO {
            T::Real::ZERO
        } else {
            v.imag()
        };
        make_complex_field(re, im)
    } else {
        v
    }
}
