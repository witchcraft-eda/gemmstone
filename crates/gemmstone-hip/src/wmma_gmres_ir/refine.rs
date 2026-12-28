//! Working-precision (`FP64`) classical iterative refinement and two-pass DGKS
//! right-preconditioned GMRES-IR with SIMD BLAS-2 kernels and componentwise backward-error
//! certification.
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{Accum, MatrixView, VectorView, VectorViewMut};
use gemmstone_dense::{ConjTrans, componentwise_backward_error};
use gemmstone_kernels::panel::{dot_conj_contiguous, gemv as panel_gemv, gemv_row_streaming};

use super::workspace::HipWmmaGmresIrWorkspace;
use super::{HipWmmaGmresIrOptions, HipWmmaGmresIrReport, HipWmmaGmresMode, HipWmmaPrecision};

/// Daniel–Gragg–Kaufman–Stewart (DGKS) reorthogonalization threshold `1 / sqrt(2)`.
const DGKS_ETA: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// Overflow-safe Euclidean norm `||v||_2` using SIMD `dot_conj_contiguous` on normal scales.
#[inline]
fn vec_norm2_f64(v: &[f64]) -> f64 {
    let mut max_abs = 0.0_f64;

    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }

        let ax = x.abs();

        if ax > max_abs {
            max_abs = ax;
        }
    }

    if max_abs == 0.0 {
        return 0.0;
    }

    if (1.0e-150..=1.0e150).contains(&max_abs) {
        dot_conj_contiguous(v, v).sqrt()
    } else {
        let inv = 1.0 / max_abs;
        let mut s = 0.0_f64;

        for &x in v {
            let t = x * inv;
            s = t.mul_add(t, s);
        }

        max_abs * s.sqrt()
    }
}

/// Overflow-safe residual 2-norm `||b_hat - ax_hat||_2` using SIMD `vec_norm2_f64` via `r_tmp`.
#[inline]
fn residual_norm_f64_into(b_hat: &[f64], ax_hat: &[f64], r_tmp: &mut [f64]) -> f64 {
    for ((dst, &bi), &axi) in r_tmp.iter_mut().zip(b_hat).zip(ax_hat) {
        *dst = bi - axi;
    }
    vec_norm2_f64(r_tmp)
}

/// AVX-512F 4-row streaming (`8` ZMM accumulators) / NEON SIMD row-major `FP64` GEMV `out = a_rm * x`.
#[inline]
fn gemv_row_major_f64(a_rm: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    let _ = gemv_row_streaming(a_rm, n, n, x, out, false, Accum::Replace, 1.0);
}

/// SIMD BLAS-2 `FP64` triangular preconditioner apply `out = U^{-1} L^{-1} P rhs` on row-major
/// widened `lu64`, executing every lower- and upper-triangular row reduction through contiguous
/// AVX-512F / AVX2 / NEON `gemmstone_kernels::panel::dot_conj_contiguous` with zero scalar
/// sub-view fallback and division-free `inv_diag` back-substitution.
fn apply_precond_blocked_f64(
    lu64: &[f64],
    piv: &[usize],
    inv_diag: &[f64],
    n: usize,
    rhs: &[f64],
    out: &mut [f64],
) -> bool {
    for (dst, &p) in out.iter_mut().zip(piv) {
        *dst = rhs[p];
    }

    // 1. Unit lower-triangular forward solve `L y = P rhs` via contiguous SIMD row dots.
    for r in 1..n {
        let row = &lu64[r * n..r * n + r];
        out[r] -= dot_conj_contiguous(row, &out[..r]);
    }

    // 2. Non-unit upper-triangular backward solve `U x = y` via contiguous SIMD row dots + `inv_diag`.
    for k in (0..n).rev() {
        let mut s = out[k];

        if k + 1 < n {
            let row = &lu64[k * n + (k + 1)..k * n + n];
            s -= dot_conj_contiguous(row, &out[k + 1..n]);
        }

        out[k] = s * inv_diag[k];
    }

    out.iter().all(|v| v.is_finite())
}

/// Two-pass Daniel–Gragg–Kaufman–Stewart (DGKS) orthogonalization of `w` (`len == n`) against
/// the `count = j + 1` contiguous column-major orthonormal vectors stored in `v_prev`, using
/// BLAS-2 `gemmstone_kernels::panel::gemv` with zero heap allocations.
///
/// Writes projections into `h[i * m_sub + j]` for `i in 0..count` and `h_next` into
/// `h[count * m_sub + j]`, normalizing `w` in place into `v_{j + 1}` when `h_next > 0`.
pub(super) fn dgks_orthogonalize_column(
    v_prev: &[f64],
    n: usize,
    j: usize,
    m_sub: usize,
    w: &mut [f64],
    h: &mut [f64],
    dgks_corr: &mut [f64],
) -> Option<f64> {
    let count = j + 1;
    let w_norm0 = vec_norm2_f64(w);

    if !w_norm0.is_finite() {
        return None;
    }

    let v_cols = MatrixView::from_col_major(v_prev, n, count).expect("valid Arnoldi V basis");
    let corr = &mut dgks_corr[..count];

    // Pass 1: Classical Gram–Schmidt via BLAS-2 GEMV (`c = V^T w`, `w -= V c`).
    let _ = panel_gemv(
        v_cols,
        ConjTrans::Trans,
        VectorView::from_slice(w),
        VectorViewMut::from_slice(corr),
        Accum::Replace,
        1.0,
    );

    if corr.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let _ = panel_gemv(
        v_cols,
        ConjTrans::NoTrans,
        VectorView::from_slice(corr),
        VectorViewMut::from_slice(w),
        Accum::Add,
        -1.0,
    );

    for (i, &ci) in corr.iter().enumerate() {
        h[i * m_sub + j] = ci;
    }

    let mut h_next = vec_norm2_f64(w);

    if !h_next.is_finite() {
        return None;
    }

    // Pass 2 (DGKS reorthogonalization): whenever cancellation exceeds `1 / sqrt(2)`,
    // re-project `w` against `V` to restore machine-precision Krylov orthogonality.
    if w_norm0 > 0.0 && h_next < DGKS_ETA * w_norm0 {
        let _ = panel_gemv(
            v_cols,
            ConjTrans::Trans,
            VectorView::from_slice(w),
            VectorViewMut::from_slice(corr),
            Accum::Replace,
            1.0,
        );

        if corr.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let _ = panel_gemv(
            v_cols,
            ConjTrans::NoTrans,
            VectorView::from_slice(corr),
            VectorViewMut::from_slice(w),
            Accum::Add,
            -1.0,
        );

        for (i, &ci) in corr.iter().enumerate() {
            h[i * m_sub + j] += ci;
        }

        h_next = vec_norm2_f64(w);

        if !h_next.is_finite() {
            return None;
        }
    }

    h[count * m_sub + j] = h_next;

    if h_next > 0.0 {
        let inv = 1.0 / h_next;

        if inv.is_finite() && inv > 0.0 {
            for wi in w.iter_mut() {
                *wi *= inv;
            }
        } else {
            for wi in w.iter_mut() {
                *wi /= h_next;
            }
        }
    } else {
        w.fill(0.0);
    }

    Some(h_next)
}

#[derive(Clone, Copy)]
struct ScaledSystemRef<'a> {
    a_orig: MatrixView<'a, f64>,
    b_orig: &'a [f64],
    col_scales: &'a [f64],
    a_hat_rm: &'a [f64],
    abs_a_hat_rm: &'a [f64],
    b_hat: &'a [f64],
    abs_b_hat: &'a [f64],
}

struct ScaledBerrScratch<'a> {
    x_out: &'a mut [f64],
    ax_hat: &'a mut [f64],
    abs_x_hat: &'a mut [f64],
    abs_ax_hat: &'a mut [f64],
}

/// Fast `AVX-512F` componentwise backward error using the exact power-of-two Ruiz scaling
/// identity `|b_i - (A x)_i| / (|A| |x| + |b|)_i == |b_hat_i - (A_hat x_hat)_i| / (|A_hat| |x_hat| + |b_hat|)_i`,
/// also outputting `ax_hat = A_hat * x_hat` for immediate residual reuse (`r_hat = b_hat - ax_hat`).
fn fast_scaled_berr_f64(
    sys: ScaledSystemRef<'_>,
    x_hat: &[f64],
    scratch: ScaledBerrScratch<'_>,
) -> f64 {
    let ScaledSystemRef {
        a_orig,
        b_orig,
        col_scales,
        a_hat_rm,
        abs_a_hat_rm,
        b_hat,
        abs_b_hat,
    } = sys;
    let ScaledBerrScratch {
        x_out,
        ax_hat,
        abs_x_hat,
        abs_ax_hat,
    } = scratch;
    let n = b_hat.len();

    for i in 0..n {
        let xh = x_hat[i];
        let xo = xh / col_scales[i];

        if !xh.is_finite() || !xo.is_finite() || !b_orig[i].is_finite() {
            return f64::INFINITY;
        }

        x_out[i] = xo;
        abs_x_hat[i] = xh.abs();
    }

    gemv_row_major_f64(a_hat_rm, n, x_hat, ax_hat);
    gemv_row_major_f64(abs_a_hat_rm, n, abs_x_hat, abs_ax_hat);

    let mut worst = 0.0_f64;
    let mut needs_exact = false;

    for r in 0..n {
        let den = abs_ax_hat[r] + abs_b_hat[r];
        let num = (b_hat[r] - ax_hat[r]).abs();

        if !den.is_finite() || !num.is_finite() || den > 1e250 || (den > 0.0 && den < 1e-250) {
            needs_exact = true;
            break;
        }

        if den > 0.0 {
            worst = worst.max(num / den);
        } else if num > 0.0 {
            return f64::INFINITY;
        }
    }

    if needs_exact {
        return componentwise_backward_error(
            a_orig,
            VectorView::from_slice(b_orig),
            VectorView::from_slice(x_out),
        )
        .unwrap_or(f64::INFINITY);
    }

    worst
}

/// Fast cache-friendly `FP64` componentwise backward error `max_i |b_i - (Ax)_i| / (|A||x| + |b|)_i`,
/// falling back to exact adaptive [`componentwise_backward_error`] only when overflow/underflow
/// or zero denominator could compromise IEEE-754 `f64` evaluation.
pub(super) fn fast_componentwise_berr_f64(
    a: MatrixView<'_, f64>,
    b: &[f64],
    x: &[f64],
    ax_buf: &mut [f64],
    abs_ax_buf: &mut [f64],
) -> f64 {
    let n = b.len();

    for i in 0..n {
        if !x[i].is_finite() || !b[i].is_finite() {
            return f64::INFINITY;
        }
    }

    ax_buf.fill(0.0);

    for (dst, &bi) in abs_ax_buf.iter_mut().zip(b) {
        *dst = bi.abs();
    }

    if let Some(data) = a.as_col_major_slice() {
        for (c, &xc) in x.iter().enumerate().take(n) {
            let axc = xc.abs();

            if axc == 0.0 {
                continue;
            }

            let col = &data[c * n..(c + 1) * n];

            for r in 0..n {
                let arc = col[r];
                ax_buf[r] = arc.mul_add(xc, ax_buf[r]);
                abs_ax_buf[r] = arc.abs().mul_add(axc, abs_ax_buf[r]);
            }
        }
    } else if let Some(data) = a.as_row_major_slice() {
        for r in 0..n {
            let row = &data[r * n..(r + 1) * n];
            let mut ax = 0.0_f64;
            let mut abs_ax = b[r].abs();

            for c in 0..n {
                let arc = row[c];
                ax = arc.mul_add(x[c], ax);
                abs_ax = arc.abs().mul_add(x[c].abs(), abs_ax);
            }

            ax_buf[r] = ax;
            abs_ax_buf[r] = abs_ax;
        }
    } else {
        for (c, &xc) in x.iter().enumerate().take(n) {
            let axc = xc.abs();

            if axc == 0.0 {
                continue;
            }

            for r in 0..n {
                let arc = a[(r, c)];
                ax_buf[r] = arc.mul_add(xc, ax_buf[r]);
                abs_ax_buf[r] = arc.abs().mul_add(axc, abs_ax_buf[r]);
            }
        }
    }

    let mut worst = 0.0_f64;
    let mut needs_exact = false;

    for r in 0..n {
        let den = abs_ax_buf[r];
        let num = (b[r] - ax_buf[r]).abs();

        if !den.is_finite() || !num.is_finite() || den > 1e250 || (den > 0.0 && den < 1e-250) {
            needs_exact = true;
            break;
        }

        if den > 0.0 {
            worst = worst.max(num / den);
        } else if num > 0.0 {
            return f64::INFINITY;
        }
    }

    if needs_exact {
        return componentwise_backward_error(
            a,
            VectorView::from_slice(b),
            VectorView::from_slice(x),
        )
        .unwrap_or(f64::INFINITY);
    }

    worst
}

/// Zero-allocation equilibrated `FP64` iterative refinement + preallocated `V`/`Z` two-pass DGKS
/// right-preconditioned GMRES-IR with `x_hat = 0` overshoot reset, writing the certified solution
/// directly into `x_out` and reusing all workspace slices in `ws`.
pub(super) fn refine_equilibrated_gmres_ir_into(
    a: MatrixView<'_, f64>,
    b: &[f64],
    x_out: &mut [f64],
    ws: &mut HipWmmaGmresIrWorkspace,
    options: HipWmmaGmresIrOptions,
    target_tol: f64,
    used_wmma: bool,
) -> Option<HipWmmaGmresIrReport> {
    let n = b.len();
    let m_sub = options.gmres_subspace.clamp(1, n);
    let a_hat_rm = &ws.a_hat_rm[..n * n];
    let abs_a_hat_rm = &mut ws.abs_a_hat_rm[..n * n];
    for (dst, &src) in abs_a_hat_rm.iter_mut().zip(a_hat_rm) {
        *dst = src.abs();
    }
    let abs_a_hat_rm: &[f64] = abs_a_hat_rm;
    let b_hat = &ws.b_hat[..n];
    let abs_b_hat = &mut ws.abs_b_hat[..n];
    for (dst, &src) in abs_b_hat.iter_mut().zip(b_hat) {
        *dst = src.abs();
    }
    let abs_b_hat: &[f64] = abs_b_hat;
    let col_scales = &ws.col_scales[..n];
    let lu64 = &ws.lu64[..n * n];
    let piv = &ws.piv[..n];
    let inv_diag = &ws.inv_diag[..n];

    let ax_buf = &mut ws.ax_buf[..n];
    let abs_x_buf = &mut ws.abs_x_buf[..n];
    let abs_ax_buf = &mut ws.abs_ax_buf[..n];
    let x_hat = &mut ws.x_hat[..n];
    let r_hat = &mut ws.r_hat[..n];
    let dx_hat = &mut ws.dx_hat[..n];
    let x_cand = &mut ws.x_cand[..n];
    let cand_ax_buf = &mut ws.cand_ax_buf[..n];

    // Tighten internal stop slightly (0.5 * target_tol) so exact Shewchuk verification is
    // strictly guaranteed `<= target_tol` even after FP64 residual rounding.
    let internal_tol = 0.5 * target_tol;
    let b_hat_norm = vec_norm2_f64(b_hat);

    if !b_hat_norm.is_finite() {
        return None;
    }

    let mut reset_to_zero = false;
    let mut berr: f64;
    let mut r_best_norm: f64;

    let scaled_sys = ScaledSystemRef {
        a_orig: a,
        b_orig: b,
        col_scales,
        a_hat_rm,
        abs_a_hat_rm,
        b_hat,
        abs_b_hat,
    };

    if apply_precond_blocked_f64(lu64, piv, inv_diag, n, b_hat, x_hat) {
        berr = fast_scaled_berr_f64(
            scaled_sys,
            x_hat,
            ScaledBerrScratch {
                x_out,
                ax_hat: ax_buf,
                abs_x_hat: abs_x_buf,
                abs_ax_hat: abs_ax_buf,
            },
        );
        r_best_norm = residual_norm_f64_into(b_hat, ax_buf, r_hat);

        // First-step overshoot guard: if initial low-precision solve blows up or exceeds
        // `2 * ||b_hat||_2` (worse than `x_hat = 0`), reset `x_hat = 0` before GMRES-IR.
        if !berr.is_finite()
            || !r_best_norm.is_finite()
            || berr > 1.0
            || r_best_norm > 2.0 * b_hat_norm
        {
            x_hat.fill(0.0);
            ax_buf.fill(0.0);
            r_best_norm = b_hat_norm;
            berr = if b_hat_norm > 0.0 { 1.0 } else { 0.0 };
            reset_to_zero = true;
        }
    } else {
        x_hat.fill(0.0);
        ax_buf.fill(0.0);
        r_best_norm = b_hat_norm;
        berr = if b_hat_norm > 0.0 { 1.0 } else { 0.0 };
        reset_to_zero = true;
    }

    if berr <= internal_tol {
        if reset_to_zero {
            x_out.fill(0.0);
        }

        return Some(HipWmmaGmresIrReport {
            mode: HipWmmaGmresMode::WmmaIterativeRefinement,
            wmma_precision: options.wmma_precision,
            used_hip_wmma: used_wmma,
            ir_iterations: 0,
            gmres_iterations: 0,
            backward_error: berr,
            converged: true,
        });
    }

    // 3a. Classical FP64 iterative refinement (reuses `ax_buf` computed by `fast_scaled_berr_f64`).
    let mut ir_iters = 0usize;

    if !reset_to_zero {
        for step in 0..options.max_ir_steps {
            for i in 0..n {
                r_hat[i] = b_hat[i] - ax_buf[i];
            }

            if !apply_precond_blocked_f64(lu64, piv, inv_diag, n, r_hat, dx_hat) {
                break;
            }

            for i in 0..n {
                x_cand[i] = x_hat[i] + dx_hat[i];
            }

            let cand_berr = fast_scaled_berr_f64(
                scaled_sys,
                x_cand,
                ScaledBerrScratch {
                    x_out,
                    ax_hat: cand_ax_buf,
                    abs_x_hat: abs_x_buf,
                    abs_ax_hat: abs_ax_buf,
                },
            );
            let cand_r_norm = residual_norm_f64_into(b_hat, cand_ax_buf, r_hat);
            ir_iters = step + 1;

            // Overshoot guard: reject non-finite candidates or residual blowup `> 2 * ||r_best||`.
            if !cand_berr.is_finite() || !cand_r_norm.is_finite() || cand_r_norm > 2.0 * r_best_norm
            {
                break;
            }

            if cand_berr < berr {
                x_hat.copy_from_slice(x_cand);
                ax_buf.copy_from_slice(cand_ax_buf);
                berr = cand_berr;
                r_best_norm = cand_r_norm;

                if berr <= internal_tol {
                    return Some(HipWmmaGmresIrReport {
                        mode: HipWmmaGmresMode::WmmaIterativeRefinement,
                        wmma_precision: options.wmma_precision,
                        used_hip_wmma: used_wmma,
                        ir_iterations: ir_iters,
                        gmres_iterations: 0,
                        backward_error: berr,
                        converged: true,
                    });
                }
            } else {
                break;
            }
        }
    }

    // 3b. Escalate to Carson–Higham right-preconditioned GMRES-IR (`A_hat * M^{-1} y = r_hat`)
    //     with contiguous preallocated `V`/`Z`, BLAS-2 `gemv`, and two-pass DGKS orthogonalization.
    let v_buf = &mut ws.v_buf[..n * (m_sub + 1)];
    let z_buf = &mut ws.z_buf[..n * m_sub];
    let h = &mut ws.h[..(m_sub + 1) * m_sub];
    let cs = &mut ws.cs[..m_sub];
    let sn = &mut ws.sn[..m_sub];
    let g = &mut ws.g[..m_sub + 1];
    let y = &mut ws.y[..m_sub];
    let dgks_corr = &mut ws.dgks_corr[..m_sub + 1];
    let mut total_gmres = 0usize;
    let mut stagnant_restarts = 0usize;
    let mut tried_zero_reset = reset_to_zero;

    for _restart in 0..options.max_gmres_restarts {
        for i in 0..n {
            r_hat[i] = b_hat[i] - ax_buf[i];
        }

        let beta = vec_norm2_f64(r_hat);

        if beta == 0.0 || !beta.is_finite() {
            break;
        }

        // Write `v_0 = r_hat / beta` into column 0 of preallocated `v_buf`.
        let inv_beta = 1.0 / beta;

        if inv_beta.is_finite() && inv_beta > 0.0 {
            for (dst, &rv) in v_buf[..n].iter_mut().zip(r_hat.iter()) {
                *dst = rv * inv_beta;
            }
        } else {
            for (dst, &rv) in v_buf[..n].iter_mut().zip(r_hat.iter()) {
                *dst = rv / beta;
            }
        }

        h.fill(0.0);
        cs.fill(0.0);
        sn.fill(0.0);
        g.fill(0.0);
        g[0] = beta;

        let mut k_done = 0usize;
        let mut arnoldi_failed = false;

        for j in 0..m_sub {
            let (v_prev, v_rest) = v_buf.split_at_mut((j + 1) * n);
            let vj = &v_prev[j * n..(j + 1) * n];
            let zj = &mut z_buf[j * n..(j + 1) * n];
            let w = &mut v_rest[..n];

            if !apply_precond_blocked_f64(lu64, piv, inv_diag, n, vj, zj) {
                arnoldi_failed = true;
                break;
            }

            gemv_row_major_f64(a_hat_rm, n, zj, w);

            let Some(h_next) = dgks_orthogonalize_column(v_prev, n, j, m_sub, w, h, dgks_corr)
            else {
                arnoldi_failed = true;
                break;
            };

            for i in 0..j {
                let t1 = cs[i] * h[i * m_sub + j] + sn[i] * h[(i + 1) * m_sub + j];
                let t2 = -sn[i] * h[i * m_sub + j] + cs[i] * h[(i + 1) * m_sub + j];
                h[i * m_sub + j] = t1;
                h[(i + 1) * m_sub + j] = t2;
            }

            let a_g = h[j * m_sub + j];
            let b_g = h[(j + 1) * m_sub + j];
            let r_g = a_g.hypot(b_g);

            if r_g > 0.0 {
                cs[j] = a_g / r_g;
                sn[j] = b_g / r_g;
                h[j * m_sub + j] = r_g;
                h[(j + 1) * m_sub + j] = 0.0;
                let g1 = cs[j] * g[j] + sn[j] * g[j + 1];
                let g2 = -sn[j] * g[j] + cs[j] * g[j + 1];
                g[j] = g1;
                g[j + 1] = g2;
            }

            k_done = j + 1;
            total_gmres += 1;

            if g[j + 1].abs() <= 1e-14 * beta || h_next == 0.0 {
                break;
            }
        }

        if arnoldi_failed || k_done == 0 {
            break;
        }

        let mut solve_ok = true;

        for i in (0..k_done).rev() {
            let mut s = g[i];

            for col in (i + 1)..k_done {
                s -= h[i * m_sub + col] * y[col];
            }

            let d = h[i * m_sub + i];

            if !d.is_finite() || d == 0.0 {
                solve_ok = false;
                break;
            }

            let yi = s / d;

            if !yi.is_finite() {
                solve_ok = false;
                break;
            }

            y[i] = yi;
        }

        if !solve_ok {
            break;
        }

        x_cand.copy_from_slice(x_hat);
        let z_cols = MatrixView::from_col_major(&z_buf[..k_done * n], n, k_done)
            .expect("valid Arnoldi Z basis");
        let _ = panel_gemv(
            z_cols,
            ConjTrans::NoTrans,
            VectorView::from_slice(&y[..k_done]),
            VectorViewMut::from_slice(x_cand),
            Accum::Add,
            1.0,
        );

        let cand_berr = fast_scaled_berr_f64(
            scaled_sys,
            x_cand,
            ScaledBerrScratch {
                x_out,
                ax_hat: cand_ax_buf,
                abs_x_hat: abs_x_buf,
                abs_ax_hat: abs_ax_buf,
            },
        );
        let cand_r_norm = residual_norm_f64_into(b_hat, cand_ax_buf, r_hat);

        // Overshoot guard: reject `x_cand` if non-finite or `||r_cand|| > 2.0 * ||r_best||`.
        if !cand_berr.is_finite() || !cand_r_norm.is_finite() || cand_r_norm > 2.0 * r_best_norm {
            if !tried_zero_reset && berr > 1.0 {
                x_hat.fill(0.0);
                ax_buf.fill(0.0);
                r_best_norm = b_hat_norm;
                berr = if b_hat_norm > 0.0 { 1.0 } else { 0.0 };
                tried_zero_reset = true;
                continue;
            }

            break;
        }

        if cand_berr < berr || (cand_berr == berr && cand_r_norm < 0.5 * r_best_norm) {
            let prev_berr = berr;
            let prev_r = r_best_norm;
            x_hat.copy_from_slice(x_cand);
            ax_buf.copy_from_slice(cand_ax_buf);
            berr = cand_berr;
            r_best_norm = cand_r_norm;

            if berr <= internal_tol {
                return Some(HipWmmaGmresIrReport {
                    mode: HipWmmaGmresMode::WmmaGmresIr,
                    wmma_precision: options.wmma_precision,
                    used_hip_wmma: used_wmma,
                    ir_iterations: ir_iters,
                    gmres_iterations: total_gmres,
                    backward_error: berr,
                    converged: true,
                });
            }

            // Early escalation on slow FP8 residual decay (< 1.5x reduction per GMRES cycle)
            // so ill-conditioned systems transition rapidly to FP16 -> FP64!
            if options.wmma_precision == HipWmmaPrecision::Fp8E4m3 && berr > prev_berr * 0.67 {
                break;
            }

            if berr > 0.9 * prev_berr && r_best_norm > 0.9 * prev_r {
                stagnant_restarts += 1;

                if stagnant_restarts >= 2 {
                    break;
                }
            } else {
                stagnant_restarts = 0;
            }
        } else {
            break;
        }
    }

    if berr <= target_tol {
        for i in 0..n {
            x_out[i] = x_hat[i] / col_scales[i];
        }

        return Some(HipWmmaGmresIrReport {
            mode: if total_gmres > 0 {
                HipWmmaGmresMode::WmmaGmresIr
            } else {
                HipWmmaGmresMode::WmmaIterativeRefinement
            },
            wmma_precision: options.wmma_precision,
            used_hip_wmma: used_wmma,
            ir_iterations: ir_iters,
            gmres_iterations: total_gmres,
            backward_error: berr,
            converged: true,
        });
    }

    // Did not reach O(n * eps_64) in low-precision WMMA GMRES-IR -> escalate to FP64 direct LU.
    None
}
