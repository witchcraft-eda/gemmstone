//! CPU fallback dense partial-pivoted LU solvers and `f64`/`Complex<f64>` iterative refinement
//! polish routines for [`super::MetalBatchedDenseLu`].
#![deny(unsafe_op_in_unsafe_fn)]

use gemmstone_core::{Complex, ProductAccumulator};

use crate::batched_harness::{FALLBACK_BERR_TOL, IR_MAX_ITERS, IR_TARGET_BERR, IR_TARGET_REL};

use super::DenseHostBatch;

#[derive(Clone, Copy)]
pub(super) struct DensePolishDims {
    pub(super) n: usize,
    pub(super) nrhs: usize,
    pub(super) batch_size: usize,
    pub(super) stride: usize,
    pub(super) min_pivot: f64,
}

impl DensePolishDims {
    #[inline]
    pub(super) const fn new(
        n: usize,
        nrhs: usize,
        batch_size: usize,
        stride: usize,
        min_pivot: f64,
    ) -> Self {
        Self {
            n,
            nrhs,
            batch_size,
            stride,
            min_pivot,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DenseGpuStatus<'a> {
    pub(super) status: &'a [u32],
    pub(super) piv_soa: &'a [u32],
}

struct DenseLaneScratch<T> {
    lu: Vec<T>,
    piv: Vec<usize>,
    x: Vec<T>,
    r: Vec<T>,
    dx: Vec<T>,
    x_cand: Vec<T>,
    r_cand: Vec<T>,
}

impl<T: Copy> DenseLaneScratch<T> {
    fn new(n: usize, nrhs: usize, zero: T) -> Self {
        Self {
            lu: vec![zero; n * n],
            piv: vec![0usize; n],
            x: vec![zero; n * nrhs],
            r: vec![zero; n],
            dx: vec![zero; n],
            x_cand: vec![zero; n],
            r_cand: vec![zero; n],
        }
    }
}

pub(super) fn cpu_batched_dense_lu_f32(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[f32],
    rhs: &mut [f32],
    min_pivot: f32,
    ok_lanes: &mut [bool],
) -> usize {
    let nn = n * n;
    let nr = n * nrhs;
    let mut work = vec![0.0_f32; nn];
    let mut piv = vec![0usize; n];
    let mut b_work = vec![0.0_f32; nr];
    let mut stable = 0usize;

    for t in 0..batch_size {
        work.copy_from_slice(&matrices[t * nn..(t + 1) * nn]);
        b_work.copy_from_slice(&rhs[t * nr..(t + 1) * nr]);

        let mut ok = true;
        for k in 0..n {
            let mut pr = k;
            let mut max_abs = work[k * n + k].abs();
            if !max_abs.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let c = work[r * n + k].abs();
                if !c.is_finite() {
                    ok = false;
                    break;
                }
                if c > max_abs {
                    max_abs = c;
                    pr = r;
                }
            }
            if !ok || max_abs == 0.0 || max_abs < min_pivot {
                ok = false;
                break;
            }
            piv[k] = pr;
            if pr != k {
                for c in 0..n {
                    work.swap(k * n + c, pr * n + c);
                }
            }
            let inv = 1.0_f32 / work[k * n + k];
            if !inv.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let l_rk = work[r * n + k] * inv;
                if !l_rk.is_finite() {
                    ok = false;
                    break;
                }
                work[r * n + k] = l_rk;
                for c in (k + 1)..n {
                    work[r * n + c] = (-l_rk).mul_add(work[k * n + c], work[r * n + c]);
                }
            }
            if !ok {
                break;
            }
        }

        if ok {
            for col in 0..nrhs {
                let base = col * n;
                for (k, &pr) in piv.iter().enumerate() {
                    if pr != k {
                        b_work.swap(base + k, base + pr);
                    }
                }
                for r in 1..n {
                    let mut sum = b_work[base + r];
                    for c in 0..r {
                        sum = (-work[r * n + c]).mul_add(b_work[base + c], sum);
                    }
                    b_work[base + r] = sum;
                }
                for k in (0..n).rev() {
                    let mut sum = b_work[base + k];
                    for c in (k + 1)..n {
                        sum = (-work[k * n + c]).mul_add(b_work[base + c], sum);
                    }
                    let d = work[k * n + k];
                    let xk = sum / d;
                    if !d.is_finite() || d == 0.0 || d.abs() < min_pivot || !xk.is_finite() {
                        ok = false;
                        break;
                    }
                    b_work[base + k] = xk;
                }
                if !ok {
                    break;
                }
            }
        }

        ok_lanes[t] = ok;
        if ok {
            stable += 1;
            rhs[t * nr..(t + 1) * nr].copy_from_slice(&b_work);
        }
    }

    stable
}

pub(super) fn cpu_batched_dense_lu_f64(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[f64],
    rhs: &mut [f64],
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> usize {
    let nn = n * n;
    let nr = n * nrhs;
    let mut work = vec![0.0_f64; nn];
    let mut piv = vec![0usize; n];
    let mut b_work = vec![0.0_f64; nr];
    let mut stable = 0usize;

    for t in 0..batch_size {
        work.copy_from_slice(&matrices[t * nn..(t + 1) * nn]);
        b_work.copy_from_slice(&rhs[t * nr..(t + 1) * nr]);

        let mut ok = true;
        for k in 0..n {
            let mut pr = k;
            let mut max_abs = work[k * n + k].abs();
            if !max_abs.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let c = work[r * n + k].abs();
                if !c.is_finite() {
                    ok = false;
                    break;
                }
                if c > max_abs {
                    max_abs = c;
                    pr = r;
                }
            }
            if !ok || max_abs == 0.0 || max_abs < min_pivot {
                ok = false;
                break;
            }
            piv[k] = pr;
            if pr != k {
                for c in 0..n {
                    work.swap(k * n + c, pr * n + c);
                }
            }
            let inv = 1.0_f64 / work[k * n + k];
            if !inv.is_finite() {
                ok = false;
                break;
            }
            for r in (k + 1)..n {
                let l_rk = work[r * n + k] * inv;
                if !l_rk.is_finite() {
                    ok = false;
                    break;
                }
                work[r * n + k] = l_rk;
                for c in (k + 1)..n {
                    work[r * n + c] = (-l_rk).mul_add(work[k * n + c], work[r * n + c]);
                }
            }
            if !ok {
                break;
            }
        }

        if ok {
            for col in 0..nrhs {
                let base = col * n;
                for (k, &pr) in piv.iter().enumerate() {
                    if pr != k {
                        b_work.swap(base + k, base + pr);
                    }
                }
                for r in 1..n {
                    let mut sum = b_work[base + r];
                    for c in 0..r {
                        sum = (-work[r * n + c]).mul_add(b_work[base + c], sum);
                    }
                    b_work[base + r] = sum;
                }
                for k in (0..n).rev() {
                    let mut sum = b_work[base + k];
                    for c in (k + 1)..n {
                        sum = (-work[k * n + c]).mul_add(b_work[base + c], sum);
                    }
                    let d = work[k * n + k];
                    let xk = sum / d;
                    if !d.is_finite() || d == 0.0 || d.abs() < min_pivot || !xk.is_finite() {
                        ok = false;
                        break;
                    }
                    b_work[base + k] = xk;
                }
                if !ok {
                    break;
                }
            }
        }

        ok_lanes[t] = ok;
        if ok {
            stable += 1;
            rhs[t * nr..(t + 1) * nr].copy_from_slice(&b_work);
        }
    }

    stable
}

fn dense_complex_norm_inf(n: usize, a_row_major: &[Complex<f64>]) -> f64 {
    let mut norm = 0.0_f64;

    for r in 0..n {
        let row = &a_row_major[r * n..(r + 1) * n];
        let mut row_sum = 0.0_f64;
        for &v in row {
            row_sum += v.norm();
        }
        if row_sum > norm {
            norm = row_sum;
        }
    }

    norm
}

fn compute_dense_complex_residual(
    n: usize,
    a_row_major: &[Complex<f64>],
    a_inf: f64,
    b: &[Complex<f64>],
    x: &[Complex<f64>],
    r_out: &mut [Complex<f64>],
) -> (f64, f64, f64) {
    let mut r_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;

    for &xj in x {
        let m = xj.norm();
        if m > x_inf {
            x_inf = m;
        }
    }

    for &bi in b {
        let bm = bi.norm();
        if bm > b_inf {
            b_inf = bm;
        }
    }

    let safe_fast = a_inf.is_finite()
        && x_inf.is_finite()
        && b_inf.is_finite()
        && a_inf <= 1e100
        && x_inf <= 1e100
        && b_inf <= 1e200
        && (a_inf == 0.0 || a_inf >= 1e-100)
        && (x_inf == 0.0 || x_inf >= 1e-100);

    for i in 0..n {
        let bi = b[i];
        let row = &a_row_major[i * n..(i + 1) * n];

        let ri = if safe_fast {
            let mut re = bi.re;
            let mut im = bi.im;
            for (aij, &xj) in row.iter().zip(x.iter()) {
                re = (-aij.re).mul_add(xj.re, aij.im.mul_add(xj.im, re));
                im = (-aij.re).mul_add(xj.im, (-aij.im).mul_add(xj.re, im));
            }
            Complex::new(re, im)
        } else {
            let mut acc = ProductAccumulator::<Complex<f64>>::new();
            acc.add_term(bi);
            for (aij, &xj) in row.iter().zip(x.iter()) {
                acc.sub_product(*aij, xj);
            }
            acc.rounded()
        };

        r_out[i] = ri;

        let rm = ri.norm();
        if !rm.is_finite() {
            return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        }
        if rm > r_inf {
            r_inf = rm;
        }
    }

    if r_inf == 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let denom = a_inf.mul_add(x_inf, b_inf);
    let berr = if denom > 0.0 && denom.is_finite() {
        r_inf / denom
    } else {
        f64::INFINITY
    };
    let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

    (r_inf, berr, rel_res)
}

fn solve_dense_complex_from_lu(
    n: usize,
    lu: &[Complex<f64>],
    piv: &[usize],
    rhs: &mut [Complex<f64>],
    min_pivot: f64,
) -> bool {
    for (k, &pr) in piv.iter().enumerate().take(n) {
        if pr >= n {
            return false;
        }
        if pr != k {
            rhs.swap(k, pr);
        }
    }

    for r in 1..n {
        let mut sum = rhs[r];
        for c in 0..r {
            sum -= lu[r * n + c] * rhs[c];
        }
        rhs[r] = sum;
    }

    for k in (0..n).rev() {
        let mut sum = rhs[k];
        for c in (k + 1)..n {
            sum -= lu[k * n + c] * rhs[c];
        }
        let diag = lu[k * n + k];
        let diag_abs = diag.norm();
        if !diag.is_finite() || !diag_abs.is_finite() || diag_abs == 0.0 || diag_abs < min_pivot {
            return false;
        }
        let xk = sum / diag;
        if !xk.is_finite() {
            return false;
        }
        rhs[k] = xk;
    }

    true
}

fn cpu_dense_lu_factor_complex64(
    n: usize,
    a_orig: &[Complex<f64>],
    lu_out: &mut [Complex<f64>],
    piv_out: &mut [usize],
    min_pivot: f64,
) -> bool {
    lu_out.copy_from_slice(a_orig);

    for k in 0..n {
        let mut pr = k;
        let v0 = lu_out[k * n + k];
        if !v0.is_finite() {
            return false;
        }
        let mut max_abs = v0.norm();
        if !max_abs.is_finite() {
            return false;
        }

        for r in (k + 1)..n {
            let vc = lu_out[r * n + k];
            if !vc.is_finite() {
                return false;
            }
            let cand = vc.norm();
            if !cand.is_finite() {
                return false;
            }
            if cand > max_abs {
                max_abs = cand;
                pr = r;
            }
        }

        if max_abs == 0.0 || max_abs < min_pivot {
            return false;
        }

        piv_out[k] = pr;

        if pr != k {
            for c in 0..n {
                lu_out.swap(k * n + c, pr * n + c);
            }
        }

        let diag = lu_out[k * n + k];

        for r in (k + 1)..n {
            let l_rk = lu_out[r * n + k] / diag;
            if !l_rk.is_finite() {
                return false;
            }
            lu_out[r * n + k] = l_rk;

            for c in (k + 1)..n {
                lu_out[r * n + c] -= l_rk * lu_out[k * n + c];
            }
        }
    }

    true
}

fn cpu_dense_lu_lane_complex64(
    n: usize,
    nrhs: usize,
    a_orig: &[Complex<f64>],
    b_orig: &[Complex<f64>],
    min_pivot: f64,
    scratch: &mut DenseLaneScratch<Complex<f64>>,
) -> (bool, bool, f64) {
    if !cpu_dense_lu_factor_complex64(n, a_orig, &mut scratch.lu, &mut scratch.piv, min_pivot) {
        return (false, false, 0.0);
    }

    if nrhs == 0 {
        return (true, false, 0.0);
    }

    let a_inf = dense_complex_norm_inf(n, a_orig);
    let mut refined = false;
    let mut lane_max_berr = 0.0_f64;

    for col in 0..nrhs {
        let b = &b_orig[col * n..(col + 1) * n];
        let x = &mut scratch.x[col * n..(col + 1) * n];
        x.copy_from_slice(b);

        if !solve_dense_complex_from_lu(n, &scratch.lu, &scratch.piv, x, min_pivot) {
            return (false, false, 0.0);
        }

        let (mut r_inf, mut berr, mut rel_res) =
            compute_dense_complex_residual(n, a_orig, a_inf, b, x, &mut scratch.r);
        if !r_inf.is_finite() || !berr.is_finite() {
            return (false, false, 0.0);
        }

        if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
            for iter in 0..IR_MAX_ITERS {
                scratch.dx.copy_from_slice(&scratch.r);
                if !solve_dense_complex_from_lu(
                    n,
                    &scratch.lu,
                    &scratch.piv,
                    &mut scratch.dx,
                    min_pivot,
                ) {
                    break;
                }

                let mut finite = true;
                for i in 0..n {
                    let v = x[i] + scratch.dx[i];
                    if !v.is_finite() {
                        finite = false;
                        break;
                    }
                    scratch.x_cand[i] = v;
                }
                if !finite {
                    break;
                }

                let (r_inf_new, berr_new, rel_res_new) = compute_dense_complex_residual(
                    n,
                    a_orig,
                    a_inf,
                    b,
                    &scratch.x_cand,
                    &mut scratch.r_cand,
                );
                if r_inf_new < r_inf && berr_new.is_finite() {
                    let prev_r_inf = r_inf;
                    x.copy_from_slice(&scratch.x_cand);
                    scratch.r.copy_from_slice(&scratch.r_cand);
                    r_inf = r_inf_new;
                    berr = berr_new;
                    rel_res = rel_res_new;
                    refined = true;

                    if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                        break;
                    }
                    if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        if berr > lane_max_berr {
            lane_max_berr = berr;
        }
    }

    (true, refined, lane_max_berr)
}

pub(super) fn polish_and_finalize_complex64_batch(
    dims: DensePolishDims,
    batch: DenseHostBatch<'_, Complex<f64>>,
    gpu: DenseGpuStatus<'_>,
    read_rhs: impl Fn(usize, usize, &mut [Complex<f64>]),
    read_lu: impl Fn(usize, &mut [Complex<f64>]),
) -> (usize, usize, usize, f64) {
    let DensePolishDims {
        n,
        nrhs,
        batch_size,
        stride,
        min_pivot,
    } = dims;
    let DenseHostBatch {
        matrices_row_major,
        rhs_col_major,
        ok_lanes,
    } = batch;
    let DenseGpuStatus { status, piv_soa } = gpu;
    let nn = n * n;
    let nr = n * nrhs;

    let mut scratch = DenseLaneScratch::new(n, nrhs, Complex::<f64>::ZERO);

    let mut stable_lanes = 0usize;
    let mut refined_lanes = 0usize;
    let mut fallback_lanes = 0usize;
    let mut max_berr = 0.0_f64;

    for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let a_orig = &matrices_row_major[t * nn..(t + 1) * nn];
        let b_orig = &rhs_col_major[t * nr..(t + 1) * nr];

        if status[t] == 1 {
            if nrhs == 0 {
                *ok_slot = true;
                stable_lanes += 1;
                continue;
            }

            let a_inf = dense_complex_norm_inf(n, a_orig);
            let mut lu_loaded = false;
            let mut lane_refined = false;
            let mut lane_ok = true;
            let mut lane_berr = 0.0_f64;

            for col in 0..nrhs {
                let b = &b_orig[col * n..(col + 1) * n];
                let x = &mut scratch.x[col * n..(col + 1) * n];
                read_rhs(t, col, x);

                if !x.iter().all(Complex::is_finite) {
                    lane_ok = false;
                    break;
                }

                let (mut r_inf, mut berr, mut rel_res) =
                    compute_dense_complex_residual(n, a_orig, a_inf, b, x, &mut scratch.r);
                if !r_inf.is_finite() || !berr.is_finite() {
                    lane_ok = false;
                    break;
                }

                if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                    if !lu_loaded {
                        read_lu(t, &mut scratch.lu);
                        for (k, slot) in scratch.piv.iter_mut().enumerate() {
                            *slot = piv_soa[k * stride + t] as usize;
                        }
                        lu_loaded = true;
                    }

                    for iter in 0..IR_MAX_ITERS {
                        scratch.dx.copy_from_slice(&scratch.r);
                        if !solve_dense_complex_from_lu(
                            n,
                            &scratch.lu,
                            &scratch.piv,
                            &mut scratch.dx,
                            min_pivot,
                        ) {
                            break;
                        }

                        let mut finite = true;
                        for i in 0..n {
                            let v = x[i] + scratch.dx[i];
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            scratch.x_cand[i] = v;
                        }
                        if !finite {
                            break;
                        }

                        let (r_inf_new, berr_new, rel_res_new) = compute_dense_complex_residual(
                            n,
                            a_orig,
                            a_inf,
                            b,
                            &scratch.x_cand,
                            &mut scratch.r_cand,
                        );
                        if r_inf_new < r_inf && berr_new.is_finite() {
                            let prev_r_inf = r_inf;
                            x.copy_from_slice(&scratch.x_cand);
                            scratch.r.copy_from_slice(&scratch.r_cand);
                            r_inf = r_inf_new;
                            berr = berr_new;
                            rel_res = rel_res_new;
                            lane_refined = true;

                            if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                                break;
                            }
                            if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }

                if berr > FALLBACK_BERR_TOL || rel_res > FALLBACK_BERR_TOL {
                    lane_ok = false;
                    break;
                }

                if berr > lane_berr {
                    lane_berr = berr;
                }
            }

            if lane_ok {
                *ok_slot = true;
                stable_lanes += 1;
                if lane_refined {
                    refined_lanes += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
                rhs_col_major[t * nr..(t + 1) * nr].copy_from_slice(&scratch.x);
                continue;
            }
        }

        let (cpu_ok, cpu_refined, cpu_berr) =
            cpu_dense_lu_lane_complex64(n, nrhs, a_orig, b_orig, min_pivot, &mut scratch);

        *ok_slot = cpu_ok;
        if cpu_ok {
            stable_lanes += 1;
            fallback_lanes += 1;
            if cpu_refined {
                refined_lanes += 1;
            }
            if cpu_berr > max_berr {
                max_berr = cpu_berr;
            }
            if nr > 0 {
                rhs_col_major[t * nr..(t + 1) * nr].copy_from_slice(&scratch.x);
            }
        }
    }

    (stable_lanes, refined_lanes, fallback_lanes, max_berr)
}

fn dense_real_norm_inf(n: usize, a_row_major: &[f64]) -> f64 {
    let mut norm = 0.0_f64;

    for r in 0..n {
        let row = &a_row_major[r * n..(r + 1) * n];
        let mut row_sum = 0.0_f64;
        for &v in row {
            row_sum += v.abs();
        }
        if row_sum > norm {
            norm = row_sum;
        }
    }

    norm
}

fn compute_dense_real_residual(
    n: usize,
    a_row_major: &[f64],
    a_inf: f64,
    b: &[f64],
    x: &[f64],
    r_out: &mut [f64],
) -> (f64, f64, f64) {
    let mut r_inf = 0.0_f64;
    let mut b_inf = 0.0_f64;
    let mut x_inf = 0.0_f64;

    for &xj in x {
        let m = xj.abs();
        if m > x_inf {
            x_inf = m;
        }
    }

    for &bi in b {
        let bm = bi.abs();
        if bm > b_inf {
            b_inf = bm;
        }
    }

    let safe_fast = a_inf.is_finite()
        && x_inf.is_finite()
        && b_inf.is_finite()
        && a_inf <= 1e100
        && x_inf <= 1e100
        && b_inf <= 1e200
        && (a_inf == 0.0 || a_inf >= 1e-100)
        && (x_inf == 0.0 || x_inf >= 1e-100);

    for i in 0..n {
        let bi = b[i];
        let row = &a_row_major[i * n..(i + 1) * n];

        let ri = if safe_fast {
            let mut sum = bi;
            for (&aij, &xj) in row.iter().zip(x.iter()) {
                sum = (-aij).mul_add(xj, sum);
            }
            sum
        } else {
            let mut acc = ProductAccumulator::<f64>::new();
            acc.add_term(bi);
            for (&aij, &xj) in row.iter().zip(x.iter()) {
                acc.sub_product(aij, xj);
            }
            acc.rounded()
        };

        r_out[i] = ri;

        let rm = ri.abs();
        if !rm.is_finite() {
            return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        }
        if rm > r_inf {
            r_inf = rm;
        }
    }

    if r_inf == 0.0 {
        return (0.0, 0.0, 0.0);
    }

    let denom = a_inf.mul_add(x_inf, b_inf);
    let berr = if denom > 0.0 && denom.is_finite() {
        r_inf / denom
    } else {
        f64::INFINITY
    };
    let rel_res = if b_inf > 0.0 { r_inf / b_inf } else { r_inf };

    (r_inf, berr, rel_res)
}

fn solve_dense_real_from_lu(
    n: usize,
    lu: &[f64],
    piv: &[usize],
    rhs: &mut [f64],
    min_pivot: f64,
) -> bool {
    for (k, &pr) in piv.iter().enumerate().take(n) {
        if pr >= n {
            return false;
        }
        if pr != k {
            rhs.swap(k, pr);
        }
    }

    for r in 1..n {
        let mut sum = rhs[r];
        for c in 0..r {
            sum = (-lu[r * n + c]).mul_add(rhs[c], sum);
        }
        rhs[r] = sum;
    }

    for k in (0..n).rev() {
        let mut sum = rhs[k];
        for c in (k + 1)..n {
            sum = (-lu[k * n + c]).mul_add(rhs[c], sum);
        }
        let diag = lu[k * n + k];
        if !diag.is_finite() || diag == 0.0 || diag.abs() < min_pivot {
            return false;
        }
        let xk = sum / diag;
        if !xk.is_finite() {
            return false;
        }
        rhs[k] = xk;
    }

    true
}

fn cpu_dense_lu_factor_real64(
    n: usize,
    a_orig: &[f64],
    lu_out: &mut [f64],
    piv_out: &mut [usize],
    min_pivot: f64,
) -> bool {
    lu_out.copy_from_slice(a_orig);

    for k in 0..n {
        let mut pr = k;
        let v0 = lu_out[k * n + k];
        if !v0.is_finite() {
            return false;
        }
        let mut max_abs = v0.abs();

        for r in (k + 1)..n {
            let vc = lu_out[r * n + k];
            if !vc.is_finite() {
                return false;
            }
            let cand = vc.abs();
            if cand > max_abs {
                max_abs = cand;
                pr = r;
            }
        }

        if max_abs == 0.0 || max_abs < min_pivot {
            return false;
        }

        piv_out[k] = pr;

        if pr != k {
            for c in 0..n {
                lu_out.swap(k * n + c, pr * n + c);
            }
        }

        let inv = 1.0_f64 / lu_out[k * n + k];
        if !inv.is_finite() {
            return false;
        }

        for r in (k + 1)..n {
            let l_rk = lu_out[r * n + k] * inv;
            if !l_rk.is_finite() {
                return false;
            }
            lu_out[r * n + k] = l_rk;

            for c in (k + 1)..n {
                lu_out[r * n + c] = (-l_rk).mul_add(lu_out[k * n + c], lu_out[r * n + c]);
            }
        }
    }

    true
}

fn cpu_dense_lu_lane_real64(
    n: usize,
    nrhs: usize,
    a_orig: &[f64],
    b_orig: &[f64],
    min_pivot: f64,
    scratch: &mut DenseLaneScratch<f64>,
) -> (bool, bool, f64) {
    if !cpu_dense_lu_factor_real64(n, a_orig, &mut scratch.lu, &mut scratch.piv, min_pivot) {
        return (false, false, 0.0);
    }

    if nrhs == 0 {
        return (true, false, 0.0);
    }

    let a_inf = dense_real_norm_inf(n, a_orig);
    let mut refined = false;
    let mut lane_max_berr = 0.0_f64;

    for col in 0..nrhs {
        let b = &b_orig[col * n..(col + 1) * n];
        let x = &mut scratch.x[col * n..(col + 1) * n];
        x.copy_from_slice(b);

        if !solve_dense_real_from_lu(n, &scratch.lu, &scratch.piv, x, min_pivot) {
            return (false, false, 0.0);
        }

        let (mut r_inf, mut berr, mut rel_res) =
            compute_dense_real_residual(n, a_orig, a_inf, b, x, &mut scratch.r);
        if !r_inf.is_finite() || !berr.is_finite() {
            return (false, false, 0.0);
        }

        if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
            for iter in 0..IR_MAX_ITERS {
                scratch.dx.copy_from_slice(&scratch.r);
                if !solve_dense_real_from_lu(
                    n,
                    &scratch.lu,
                    &scratch.piv,
                    &mut scratch.dx,
                    min_pivot,
                ) {
                    break;
                }

                let mut finite = true;
                for i in 0..n {
                    let v = x[i] + scratch.dx[i];
                    if !v.is_finite() {
                        finite = false;
                        break;
                    }
                    scratch.x_cand[i] = v;
                }
                if !finite {
                    break;
                }

                let (r_inf_new, berr_new, rel_res_new) = compute_dense_real_residual(
                    n,
                    a_orig,
                    a_inf,
                    b,
                    &scratch.x_cand,
                    &mut scratch.r_cand,
                );
                if r_inf_new < r_inf && berr_new.is_finite() {
                    let prev_r_inf = r_inf;
                    x.copy_from_slice(&scratch.x_cand);
                    scratch.r.copy_from_slice(&scratch.r_cand);
                    r_inf = r_inf_new;
                    berr = berr_new;
                    rel_res = rel_res_new;
                    refined = true;

                    if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                        break;
                    }
                    if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        if berr > lane_max_berr {
            lane_max_berr = berr;
        }
    }

    (true, refined, lane_max_berr)
}

pub(super) fn polish_and_finalize_real64_batch(
    dims: DensePolishDims,
    batch: DenseHostBatch<'_, f64>,
    gpu: DenseGpuStatus<'_>,
    read_rhs: impl Fn(usize, usize, &mut [f64]),
    read_lu: impl Fn(usize, &mut [f64]),
) -> (usize, usize, usize, f64) {
    let DensePolishDims {
        n,
        nrhs,
        batch_size,
        stride,
        min_pivot,
    } = dims;
    let DenseHostBatch {
        matrices_row_major,
        rhs_col_major,
        ok_lanes,
    } = batch;
    let DenseGpuStatus { status, piv_soa } = gpu;
    let nn = n * n;
    let nr = n * nrhs;

    let mut scratch = DenseLaneScratch::new(n, nrhs, 0.0_f64);

    let mut stable_lanes = 0usize;
    let mut refined_lanes = 0usize;
    let mut fallback_lanes = 0usize;
    let mut max_berr = 0.0_f64;

    for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let a_orig = &matrices_row_major[t * nn..(t + 1) * nn];
        let b_orig = &rhs_col_major[t * nr..(t + 1) * nr];

        if status[t] == 1 {
            if nrhs == 0 {
                *ok_slot = true;
                stable_lanes += 1;
                continue;
            }

            let a_inf = dense_real_norm_inf(n, a_orig);
            let mut lu_loaded = false;
            let mut lane_refined = false;
            let mut lane_ok = true;
            let mut lane_berr = 0.0_f64;

            for col in 0..nrhs {
                let b = &b_orig[col * n..(col + 1) * n];
                let x = &mut scratch.x[col * n..(col + 1) * n];
                read_rhs(t, col, x);

                if !x.iter().all(|v| v.is_finite()) {
                    lane_ok = false;
                    break;
                }

                let (mut r_inf, mut berr, mut rel_res) =
                    compute_dense_real_residual(n, a_orig, a_inf, b, x, &mut scratch.r);
                if !r_inf.is_finite() || !berr.is_finite() {
                    lane_ok = false;
                    break;
                }

                if berr > IR_TARGET_BERR || rel_res > IR_TARGET_REL {
                    if !lu_loaded {
                        read_lu(t, &mut scratch.lu);
                        for (k, slot) in scratch.piv.iter_mut().enumerate() {
                            *slot = piv_soa[k * stride + t] as usize;
                        }
                        lu_loaded = true;
                    }

                    for iter in 0..IR_MAX_ITERS {
                        scratch.dx.copy_from_slice(&scratch.r);
                        if !solve_dense_real_from_lu(
                            n,
                            &scratch.lu,
                            &scratch.piv,
                            &mut scratch.dx,
                            min_pivot,
                        ) {
                            break;
                        }

                        let mut finite = true;
                        for i in 0..n {
                            let v = x[i] + scratch.dx[i];
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            scratch.x_cand[i] = v;
                        }
                        if !finite {
                            break;
                        }

                        let (r_inf_new, berr_new, rel_res_new) = compute_dense_real_residual(
                            n,
                            a_orig,
                            a_inf,
                            b,
                            &scratch.x_cand,
                            &mut scratch.r_cand,
                        );
                        if r_inf_new < r_inf && berr_new.is_finite() {
                            let prev_r_inf = r_inf;
                            x.copy_from_slice(&scratch.x_cand);
                            scratch.r.copy_from_slice(&scratch.r_cand);
                            r_inf = r_inf_new;
                            berr = berr_new;
                            rel_res = rel_res_new;
                            lane_refined = true;

                            if berr <= IR_TARGET_BERR && rel_res <= IR_TARGET_REL {
                                break;
                            }
                            if iter >= 2 && r_inf > 0.5 * prev_r_inf {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }

                if berr > FALLBACK_BERR_TOL || rel_res > FALLBACK_BERR_TOL {
                    lane_ok = false;
                    break;
                }

                if berr > lane_berr {
                    lane_berr = berr;
                }
            }

            if lane_ok {
                *ok_slot = true;
                stable_lanes += 1;
                if lane_refined {
                    refined_lanes += 1;
                }
                if lane_berr > max_berr {
                    max_berr = lane_berr;
                }
                rhs_col_major[t * nr..(t + 1) * nr].copy_from_slice(&scratch.x);
                continue;
            }
        }

        let (cpu_ok, cpu_refined, cpu_berr) =
            cpu_dense_lu_lane_real64(n, nrhs, a_orig, b_orig, min_pivot, &mut scratch);

        *ok_slot = cpu_ok;
        if cpu_ok {
            stable_lanes += 1;
            fallback_lanes += 1;
            if cpu_refined {
                refined_lanes += 1;
            }
            if cpu_berr > max_berr {
                max_berr = cpu_berr;
            }
            if nr > 0 {
                rhs_col_major[t * nr..(t + 1) * nr].copy_from_slice(&scratch.x);
            }
        }
    }

    (stable_lanes, refined_lanes, fallback_lanes, max_berr)
}

pub(super) fn cpu_batched_dense_lu_f64_refined(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[f64],
    rhs: &mut [f64],
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> (usize, usize, f64) {
    let nn = n * n;
    let nr = n * nrhs;
    let mut scratch = DenseLaneScratch::new(n, nrhs, 0.0_f64);

    let mut stable = 0usize;
    let mut refined = 0usize;
    let mut max_berr = 0.0_f64;

    for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let a_orig = &matrices[t * nn..(t + 1) * nn];
        let b_orig = &rhs[t * nr..(t + 1) * nr];

        let (ok, lane_refined, lane_berr) =
            cpu_dense_lu_lane_real64(n, nrhs, a_orig, b_orig, min_pivot, &mut scratch);

        *ok_slot = ok;
        if ok {
            stable += 1;
            if lane_refined {
                refined += 1;
            }
            if lane_berr > max_berr {
                max_berr = lane_berr;
            }
            if nr > 0 {
                rhs[t * nr..(t + 1) * nr].copy_from_slice(&scratch.x);
            }
        }
    }

    (stable, refined, max_berr)
}

pub(super) fn cpu_batched_dense_lu_complex32(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[Complex<f32>],
    rhs: &mut [Complex<f32>],
    min_pivot: f32,
    ok_lanes: &mut [bool],
) -> usize {
    let nn = n * n;
    let nr = n * nrhs;
    let mut work = vec![Complex::<f32>::ZERO; nn];
    let mut piv = vec![0usize; n];
    let mut b_work = vec![Complex::<f32>::ZERO; nr];
    let mut stable = 0usize;

    for t in 0..batch_size {
        work.copy_from_slice(&matrices[t * nn..(t + 1) * nn]);
        b_work.copy_from_slice(&rhs[t * nr..(t + 1) * nr]);

        let mut ok = true;

        for k in 0..n {
            let mut pr = k;
            let v0 = work[k * n + k];
            if !v0.is_finite() {
                ok = false;
                break;
            }
            let mut max_abs = v0.norm();
            if !max_abs.is_finite() {
                ok = false;
                break;
            }

            for r in (k + 1)..n {
                let vc = work[r * n + k];
                if !vc.is_finite() {
                    ok = false;
                    break;
                }
                let cand = vc.norm();
                if !cand.is_finite() {
                    ok = false;
                    break;
                }
                if cand > max_abs {
                    max_abs = cand;
                    pr = r;
                }
            }

            if !ok || max_abs == 0.0 || max_abs < min_pivot {
                ok = false;
                break;
            }

            piv[k] = pr;

            if pr != k {
                for c in 0..n {
                    work.swap(k * n + c, pr * n + c);
                }
            }

            let diag = work[k * n + k];

            for r in (k + 1)..n {
                let l_rk = work[r * n + k] / diag;
                if !l_rk.is_finite() {
                    ok = false;
                    break;
                }
                work[r * n + k] = l_rk;

                for c in (k + 1)..n {
                    let u_kc = work[k * n + c];
                    work[r * n + c] -= l_rk * u_kc;
                }
            }

            if !ok {
                break;
            }
        }

        if ok {
            for col in 0..nrhs {
                let base = col * n;

                for (k, &pr) in piv.iter().enumerate() {
                    if pr != k {
                        b_work.swap(base + k, base + pr);
                    }
                }

                for r in 1..n {
                    let mut sum = b_work[base + r];
                    for c in 0..r {
                        sum -= work[r * n + c] * b_work[base + c];
                    }
                    b_work[base + r] = sum;
                }

                for k in (0..n).rev() {
                    let mut sum = b_work[base + k];
                    for c in (k + 1)..n {
                        sum -= work[k * n + c] * b_work[base + c];
                    }
                    let d = work[k * n + k];
                    let d_abs = d.norm();
                    let xk = sum / d;
                    if !d.is_finite()
                        || !d_abs.is_finite()
                        || d_abs == 0.0
                        || d_abs < min_pivot
                        || !xk.is_finite()
                    {
                        ok = false;
                        break;
                    }
                    b_work[base + k] = xk;
                }

                if !ok {
                    break;
                }
            }
        }

        ok_lanes[t] = ok;
        if ok {
            stable += 1;
            rhs[t * nr..(t + 1) * nr].copy_from_slice(&b_work);
        }
    }

    stable
}

pub(super) fn cpu_batched_dense_lu_complex64(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[Complex<f64>],
    rhs: &mut [Complex<f64>],
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> (usize, usize) {
    let (stable, refined, _) = cpu_batched_dense_lu_complex64_with_berr(
        n, nrhs, batch_size, matrices, rhs, min_pivot, ok_lanes,
    );
    (stable, refined)
}

pub(super) fn cpu_batched_dense_lu_complex64_with_berr(
    n: usize,
    nrhs: usize,
    batch_size: usize,
    matrices: &[Complex<f64>],
    rhs: &mut [Complex<f64>],
    min_pivot: f64,
    ok_lanes: &mut [bool],
) -> (usize, usize, f64) {
    let nn = n * n;
    let nr = n * nrhs;
    let mut scratch = DenseLaneScratch::new(n, nrhs, Complex::<f64>::ZERO);

    let mut stable = 0usize;
    let mut refined = 0usize;
    let mut max_berr = 0.0_f64;

    for (t, ok_slot) in ok_lanes.iter_mut().enumerate().take(batch_size) {
        let a_orig = &matrices[t * nn..(t + 1) * nn];
        let b_orig = &rhs[t * nr..(t + 1) * nr];

        let (ok, lane_refined, lane_berr) =
            cpu_dense_lu_lane_complex64(n, nrhs, a_orig, b_orig, min_pivot, &mut scratch);

        *ok_slot = ok;
        if ok {
            stable += 1;
            if lane_refined {
                refined += 1;
            }
            if lane_berr > max_berr {
                max_berr = lane_berr;
            }
            if nr > 0 {
                rhs[t * nr..(t + 1) * nr].copy_from_slice(&scratch.x);
            }
        }
    }

    (stable, refined, max_berr)
}
