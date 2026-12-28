//! Cache-friendly CPU `FP64` fallback BLAS-3 and blocked Cholesky/LU routines for
//! [`super::MetalFrontalOffload`].
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{NumericError, SolveError};

pub(super) fn cpu_potrf_blocked_in_place(
    work: &mut [f64],
    n: usize,
    panel_w: usize,
    global_pivot_offset: usize,
) -> Result<usize, SolveError> {
    let mut l11 = vec![0.0_f64; panel_w * panel_w];
    let mut a21 = Vec::<f64>::new();
    let mut cpu_fallbacks = 0usize;

    let mut k = 0usize;
    while k < n {
        let rem = n - k;
        let nb = panel_w.min(rem);
        let trail = rem - nb;

        cpu_potrf_lower_diag_block(work, n, k, nb, global_pivot_offset)?;

        if trail > 0 {
            for r in 0..nb {
                for c in 0..=r {
                    l11[r * nb + c] = work[(k + r) * n + (k + c)];
                }
                for c in (r + 1)..nb {
                    l11[r * nb + c] = 0.0;
                }
            }

            a21.resize(trail * nb, 0.0);
            for r in 0..trail {
                let src_row = (k + nb + r) * n + k;
                a21[r * nb..(r + 1) * nb].copy_from_slice(&work[src_row..src_row + nb]);
            }

            cpu_trsm_right_lower_trans_rm(trail, nb, &l11[..nb * nb], &mut a21[..trail * nb])?;

            for r in 0..trail {
                let dst_row = (k + nb + r) * n + k;
                work[dst_row..dst_row + nb].copy_from_slice(&a21[r * nb..(r + 1) * nb]);
            }

            cpu_syrk_lower_submatrix(work, n, k + nb, trail, nb, &a21);
            cpu_fallbacks += 1;
        }

        k += nb;
    }

    Ok(cpu_fallbacks)
}

pub(super) fn cpu_potrf_lower_diag_block(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    nb: usize,
    global_pivot_offset: usize,
) -> Result<(), SolveError> {
    for j in 0..nb {
        let g_j = offset + j;
        let row_j = g_j * ld;

        let mut diag = work[row_j + g_j];
        if !diag.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }

        for p in 0..j {
            let l_jp = work[row_j + offset + p];
            diag = (-l_jp).mul_add(l_jp, diag);
        }

        if !diag.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }
        if diag <= 0.0 {
            return Err(SolveError::Numeric(NumericError::NotPositiveDefinite {
                pivot: global_pivot_offset + g_j,
            }));
        }

        let l_jj = diag.sqrt();
        let inv_l_jj = 1.0_f64 / l_jj;
        work[row_j + g_j] = l_jj;

        for i in (j + 1)..nb {
            let g_i = offset + i;
            let row_i = g_i * ld;
            let mut sum = work[row_i + g_j];
            for p in 0..j {
                sum = (-work[row_i + offset + p]).mul_add(work[row_j + offset + p], sum);
            }
            let val = sum * inv_l_jj;
            if !val.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            work[row_i + g_j] = val;
        }
    }

    Ok(())
}

pub(super) fn cpu_lu_panel_in_place(
    panel: &mut [f64],
    rem: usize,
    nb: usize,
    k: usize,
    piv: &mut [usize],
) -> Result<(), SolveError> {
    for j in 0..nb {
        let mut piv_local = j;
        let v0 = panel[j * nb + j];
        if !v0.is_finite() {
            return Err(SolveError::Numeric(NumericError::NonFinite));
        }
        let mut max_abs = v0.abs();

        for r in (j + 1)..rem {
            let vc = panel[r * nb + j];
            if !vc.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            let cand = vc.abs();
            if cand > max_abs {
                max_abs = cand;
                piv_local = r;
            }
        }

        if max_abs == 0.0 {
            return Err(SolveError::Numeric(NumericError::Singular { pivot: k + j }));
        }

        piv[k + j] = k + piv_local;

        if piv_local != j {
            let (top, bot) = panel.split_at_mut(piv_local * nb);
            top[j * nb..(j + 1) * nb].swap_with_slice(&mut bot[..nb]);
        }

        let inv_diag = 1.0_f64 / panel[j * nb + j];
        if !inv_diag.is_finite() {
            return Err(SolveError::Numeric(NumericError::Singular { pivot: k + j }));
        }

        let (piv_part, rem_part) = panel.split_at_mut((j + 1) * nb);
        let piv_tail = &piv_part[j * nb + j + 1..j * nb + nb];

        for row in rem_part.chunks_exact_mut(nb) {
            let l_rj = row[j] * inv_diag;
            if !l_rj.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            row[j] = l_rj;

            let neg_l = -l_rj;
            for (dst, &u) in row[j + 1..nb].iter_mut().zip(piv_tail.iter()) {
                *dst = neg_l.mul_add(u, *dst);
            }
        }
    }

    Ok(())
}

pub(super) fn cpu_lu_solve_u12(panel: &[f64], nb: usize, trail: usize, u12: &mut [f64]) {
    for i in 1..nb {
        let (top, bot) = u12.split_at_mut(i * trail);
        let dst = &mut bot[..trail];
        let l_row = &panel[i * nb..i * nb + i];
        let mut p = 0usize;

        while p + 4 <= i {
            let l0 = -l_row[p];
            let l1 = -l_row[p + 1];
            let l2 = -l_row[p + 2];
            let l3 = -l_row[p + 3];
            let s0 = &top[p * trail..(p + 1) * trail];
            let s1 = &top[(p + 1) * trail..(p + 2) * trail];
            let s2 = &top[(p + 2) * trail..(p + 3) * trail];
            let s3 = &top[(p + 3) * trail..(p + 4) * trail];

            for c in 0..trail {
                let v = l0.mul_add(s0[c], dst[c]);
                let v = l1.mul_add(s1[c], v);
                let v = l2.mul_add(s2[c], v);
                dst[c] = l3.mul_add(s3[c], v);
            }
            p += 4;
        }

        while p < i {
            let l_ip = -l_row[p];
            if l_ip != 0.0 {
                let s = &top[p * trail..(p + 1) * trail];
                for (d, &sv) in dst.iter_mut().zip(s.iter()) {
                    *d = l_ip.mul_add(sv, *d);
                }
            }
            p += 1;
        }
    }
}

pub(super) fn cpu_lu_blocked_from(
    work: &mut [f64],
    n: usize,
    panel_w: usize,
    start_k: usize,
    piv: &mut [usize],
) -> Result<usize, SolveError> {
    let mut l21 = Vec::<f64>::new();
    let mut u12 = Vec::<f64>::new();
    let mut cpu_fallbacks = 0usize;

    let mut k = start_k;
    while k < n {
        let rem = n - k;
        let nb = panel_w.min(rem);
        let trail = rem - nb;

        for j in 0..nb {
            let col = k + j;
            let mut piv_row = col;
            let v0 = work[col * n + col];
            if !v0.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            let mut max_abs = v0.abs();

            for r in (col + 1)..n {
                let vc = work[r * n + col];
                if !vc.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                let cand = vc.abs();
                if cand > max_abs {
                    max_abs = cand;
                    piv_row = r;
                }
            }

            if max_abs == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: col }));
            }

            piv[col] = piv_row;

            if piv_row != col {
                let (top, bot) = work.split_at_mut(piv_row * n);
                top[col * n..(col + 1) * n].swap_with_slice(&mut bot[..n]);
            }

            let inv_diag = 1.0_f64 / work[col * n + col];
            if !inv_diag.is_finite() {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: col }));
            }

            let (piv_part, rem_part) = work.split_at_mut((col + 1) * n);
            let piv_tail = &piv_part[col * n + col + 1..col * n + (k + nb)];

            for row in rem_part.chunks_exact_mut(n) {
                let l_rc = row[col] * inv_diag;
                if !l_rc.is_finite() {
                    return Err(SolveError::Numeric(NumericError::NonFinite));
                }
                row[col] = l_rc;

                let neg_l = -l_rc;
                for (dst, &u) in row[col + 1..k + nb].iter_mut().zip(piv_tail.iter()) {
                    *dst = neg_l.mul_add(u, *dst);
                }
            }
        }

        if trail > 0 {
            for i in 1..nb {
                let (top, bot) = work.split_at_mut((k + i) * n);
                let (l_part, u_part) = bot[..n].split_at_mut(k + nb);
                let l_row = &l_part[k..k + i];
                let dst = &mut u_part[..trail];
                let mut p = 0usize;

                while p + 4 <= i {
                    let l0 = -l_row[p];
                    let l1 = -l_row[p + 1];
                    let l2 = -l_row[p + 2];
                    let l3 = -l_row[p + 3];
                    let s0 = &top[(k + p) * n + (k + nb)..(k + p) * n + n];
                    let s1 = &top[(k + p + 1) * n + (k + nb)..(k + p + 1) * n + n];
                    let s2 = &top[(k + p + 2) * n + (k + nb)..(k + p + 2) * n + n];
                    let s3 = &top[(k + p + 3) * n + (k + nb)..(k + p + 3) * n + n];

                    for c in 0..trail {
                        let v = l0.mul_add(s0[c], dst[c]);
                        let v = l1.mul_add(s1[c], v);
                        let v = l2.mul_add(s2[c], v);
                        dst[c] = l3.mul_add(s3[c], v);
                    }
                    p += 4;
                }

                while p < i {
                    let l_ip = -l_row[p];
                    if l_ip != 0.0 {
                        let src = &top[(k + p) * n + (k + nb)..(k + p) * n + n];
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = l_ip.mul_add(s, *d);
                        }
                    }
                    p += 1;
                }
            }

            l21.resize(trail * nb, 0.0);
            for r in 0..trail {
                let src = (k + nb + r) * n + k;
                l21[r * nb..(r + 1) * nb].copy_from_slice(&work[src..src + nb]);
            }

            u12.resize(nb * trail, 0.0);
            for r in 0..nb {
                let src = (k + r) * n + (k + nb);
                u12[r * trail..(r + 1) * trail].copy_from_slice(&work[src..src + trail]);
            }

            cpu_gemm_submatrix(work, n, k + nb, trail, nb, &l21, &u12);
            cpu_fallbacks += 1;
        }

        k += nb;
    }

    Ok(cpu_fallbacks)
}

pub(super) fn cpu_trsm_right_lower_trans_rm(
    m: usize,
    k: usize,
    l_rm: &[f64],
    b_rm: &mut [f64],
) -> Result<(), SolveError> {
    for r in 0..m {
        let b_row = &mut b_rm[r * k..(r + 1) * k];
        for j in 0..k {
            let l_row = &l_rm[j * k..j * k + j + 1];
            let mut sum = b_row[j];
            for q in 0..j {
                sum = (-b_row[q]).mul_add(l_row[q], sum);
            }
            let diag = l_row[j];
            if !diag.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            if diag == 0.0 {
                return Err(SolveError::Numeric(NumericError::Singular { pivot: j }));
            }
            let x = sum / diag;
            if !x.is_finite() {
                return Err(SolveError::Numeric(NumericError::NonFinite));
            }
            b_row[j] = x;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn cpu_gemm_rm(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a_rm: &[f64],
    b_rm: &[f64],
    beta: f64,
    c_rm: &mut [f64],
) {
    const BK: usize = 64;

    if beta == 0.0 {
        c_rm[..m * n].fill(0.0);
    } else if beta != 1.0 {
        for v in &mut c_rm[..m * n] {
            *v *= beta;
        }
    }

    let mut p0 = 0usize;
    while p0 < k {
        let p_end = (p0 + BK).min(k);
        for i in 0..m {
            let c_row = &mut c_rm[i * n..(i + 1) * n];
            let a_row = &a_rm[i * k..(i + 1) * k];
            for p in p0..p_end {
                let a_ip = alpha * a_row[p];
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = &b_rm[p * n..(p + 1) * n];
                for j in 0..n {
                    c_row[j] = a_ip.mul_add(b_row[j], c_row[j]);
                }
            }
        }
        p0 = p_end;
    }
}

pub(super) fn cpu_syrk_lower_rm(
    m: usize,
    k: usize,
    alpha: f64,
    a_rm: &[f64],
    beta: f64,
    c_rm: &mut [f64],
) {
    for r in 0..m {
        let c_row = &mut c_rm[r * m..r * m + r + 1];
        let a_r = &a_rm[r * k..(r + 1) * k];

        for col in 0..=r {
            let a_c = &a_rm[col * k..(col + 1) * k];
            let mut acc = 0.0_f64;
            for p in 0..k {
                acc = a_r[p].mul_add(a_c[p], acc);
            }
            c_row[col] = if beta == 0.0 {
                alpha * acc
            } else {
                alpha.mul_add(acc, beta * c_row[col])
            };
        }
    }
}

fn cpu_syrk_lower_submatrix(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    trail: usize,
    nb: usize,
    l21: &[f64],
) {
    for r in 0..trail {
        let w_row = (offset + r) * ld + offset;
        let a_r = &l21[r * nb..(r + 1) * nb];
        let mut col = 0usize;

        while col + 4 <= r + 1 {
            let a_c0 = &l21[col * nb..(col + 1) * nb];
            let a_c1 = &l21[(col + 1) * nb..(col + 2) * nb];
            let a_c2 = &l21[(col + 2) * nb..(col + 3) * nb];
            let a_c3 = &l21[(col + 3) * nb..(col + 4) * nb];
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            let mut acc2 = 0.0_f64;
            let mut acc3 = 0.0_f64;

            for p in 0..nb {
                let ar = a_r[p];
                acc0 = ar.mul_add(a_c0[p], acc0);
                acc1 = ar.mul_add(a_c1[p], acc1);
                acc2 = ar.mul_add(a_c2[p], acc2);
                acc3 = ar.mul_add(a_c3[p], acc3);
            }

            work[w_row + col] -= acc0;
            work[w_row + col + 1] -= acc1;
            work[w_row + col + 2] -= acc2;
            work[w_row + col + 3] -= acc3;
            col += 4;
        }

        while col <= r {
            let a_c = &l21[col * nb..(col + 1) * nb];
            let mut acc = 0.0_f64;
            for p in 0..nb {
                acc = a_r[p].mul_add(a_c[p], acc);
            }
            work[w_row + col] -= acc;
            col += 1;
        }
    }
}

fn cpu_gemm_submatrix(
    work: &mut [f64],
    ld: usize,
    offset: usize,
    trail: usize,
    nb: usize,
    l21: &[f64],
    u12: &[f64],
) {
    for r in 0..trail {
        let c_row = &mut work[(offset + r) * ld + offset..(offset + r) * ld + offset + trail];
        let a_row = &l21[r * nb..(r + 1) * nb];
        let mut p = 0usize;

        while p + 4 <= nb {
            let a0 = -a_row[p];
            let a1 = -a_row[p + 1];
            let a2 = -a_row[p + 2];
            let a3 = -a_row[p + 3];
            let b0 = &u12[p * trail..(p + 1) * trail];
            let b1 = &u12[(p + 1) * trail..(p + 2) * trail];
            let b2 = &u12[(p + 2) * trail..(p + 3) * trail];
            let b3 = &u12[(p + 3) * trail..(p + 4) * trail];

            for col in 0..trail {
                let v = a0.mul_add(b0[col], c_row[col]);
                let v = a1.mul_add(b1[col], v);
                let v = a2.mul_add(b2[col], v);
                c_row[col] = a3.mul_add(b3[col], v);
            }
            p += 4;
        }

        while p < nb {
            let a_rp = -a_row[p];
            if a_rp != 0.0 {
                let b_row = &u12[p * trail..(p + 1) * trail];
                for (c, &b) in c_row.iter_mut().zip(b_row.iter()) {
                    *c = a_rp.mul_add(b, *c);
                }
            }
            p += 1;
        }
    }
}
