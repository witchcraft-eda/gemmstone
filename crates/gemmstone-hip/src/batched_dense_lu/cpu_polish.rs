//! Zen 5 FP64 iterative-refinement polish and CPU LU fallback for batched dense LU.

use super::*;

#[inline]
fn cabs_fast(z: Complex64) -> f64 {
    let ax = z.re.abs();
    let ay = z.im.abs();
    let m = ax.max(ay);
    if (1e-150..1e150).contains(&m) {
        (z.re * z.re + z.im * z.im).sqrt()
    } else {
        z.re.hypot(z.im)
    }
}

pub(super) fn real_backward_error(n: usize, a: &[f64], b: &[f64], x: &[f64]) -> f64 {
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        let mut ax = 0.0_f64;
        let mut abs_ax = b[r].abs();
        let row = &a[r * n..(r + 1) * n];
        for c in 0..n {
            ax = row[c].mul_add(x[c], ax);
            abs_ax = row[c].abs().mul_add(x[c].abs(), abs_ax);
        }
        let res = (b[r] - ax).abs();
        if abs_ax > 0.0 {
            max_rel = max_rel.max(res / abs_ax);
        }
    }
    max_rel
}

#[derive(Clone, Copy)]
pub(super) struct PolishParams {
    pub(super) n: usize,
    pub(super) steps: usize,
    pub(super) berr: f64,
    pub(super) target: f64,
}

#[derive(Clone, Copy)]
pub(super) struct PolishSystem<'a, T> {
    pub(super) a: &'a [T],
    pub(super) b: &'a [T],
    pub(super) lu: &'a [T],
    pub(super) piv: &'a [u32],
}

pub(super) struct PolishScratch<'a, T> {
    pub(super) r_vec: &'a mut [T],
    pub(super) dx: &'a mut [T],
    pub(super) x_cand: &'a mut [T],
}

pub(super) fn polish_real_f64_scratch(
    params: PolishParams,
    sys: PolishSystem<'_, f64>,
    x: &mut [f64],
    scratch: PolishScratch<'_, f64>,
) -> f64 {
    let PolishParams {
        n,
        steps,
        mut berr,
        target,
    } = params;
    let PolishSystem { a, b, lu, piv } = sys;
    let PolishScratch { r_vec, dx, x_cand } = scratch;
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = 0.0_f64;
            let row = &a[r * n..(r + 1) * n];
            for c in 0..n {
                ax = row[c].mul_add(x[c], ax);
            }
            r_vec[r] = b[r] - ax;
        }
        for i in 0..n {
            dx[i] = r_vec[piv[i] as usize];
        }
        for r in 1..n {
            let mut s = dx[r];
            let row = &lu[r * n..(r + 1) * n];
            for c in 0..r {
                s = (-row[c]).mul_add(dx[c], s);
            }
            dx[r] = s;
        }
        for k in (0..n).rev() {
            let mut s = dx[k];
            let row = &lu[k * n..(k + 1) * n];
            for c in (k + 1)..n {
                s = (-row[c]).mul_add(dx[c], s);
            }
            let d = row[k];
            if !d.is_finite() || d == 0.0 {
                break;
            }
            dx[k] = s / d;
        }
        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }
        let new_berr = real_backward_error(n, a, b, x_cand);
        if new_berr < berr {
            x.copy_from_slice(x_cand);
            berr = new_berr;
        } else {
            break;
        }
    }
    berr
}

pub(super) fn complex_backward_error_fast(
    n: usize,
    a: &[Complex64],
    b: &[Complex64],
    x: &[Complex64],
    x_abs: &mut [f64],
) -> f64 {
    for c in 0..n {
        x_abs[c] = cabs_fast(x[c]);
    }
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        let mut ax_re = 0.0_f64;
        let mut ax_im = 0.0_f64;
        let mut abs_ax = cabs_fast(b[r]);
        let row = &a[r * n..(r + 1) * n];
        for c in 0..n {
            let ac = row[c];
            let xc = x[c];
            ax_re = ac.re.mul_add(xc.re, ax_re) - ac.im * xc.im;
            ax_im = ac.re.mul_add(xc.im, ax_im) + ac.im * xc.re;
            abs_ax = cabs_fast(ac).mul_add(x_abs[c], abs_ax);
        }
        let res = cabs_fast(Complex64::new(b[r].re - ax_re, b[r].im - ax_im));
        if abs_ax > 0.0 {
            max_rel = max_rel.max(res / abs_ax);
        }
    }
    max_rel
}

pub(super) fn polish_complex_f64_scratch(
    params: PolishParams,
    sys: PolishSystem<'_, Complex64>,
    x: &mut [Complex64],
    scratch: PolishScratch<'_, Complex64>,
    x_abs: &mut [f64],
) -> f64 {
    let PolishParams {
        n,
        steps,
        mut berr,
        target,
    } = params;
    let PolishSystem { a, b, lu, piv } = sys;
    let PolishScratch { r_vec, dx, x_cand } = scratch;
    for _ in 0..steps {
        if berr <= target {
            break;
        }
        for r in 0..n {
            let mut ax = Complex64::new(0.0, 0.0);
            let row = &a[r * n..(r + 1) * n];
            for c in 0..n {
                ax += row[c] * x[c];
            }
            r_vec[r] = b[r] - ax;
        }
        for i in 0..n {
            dx[i] = r_vec[piv[i] as usize];
        }
        for r in 1..n {
            let mut s = dx[r];
            let row = &lu[r * n..(r + 1) * n];
            for c in 0..r {
                s -= row[c] * dx[c];
            }
            dx[r] = s;
        }
        for k in (0..n).rev() {
            let mut s = dx[k];
            let row = &lu[k * n..(k + 1) * n];
            for c in (k + 1)..n {
                s -= row[c] * dx[c];
            }
            let d = row[k];
            if !d.re.is_finite() || !d.im.is_finite() || (d.re.abs() + d.im.abs()) == 0.0 {
                break;
            }
            dx[k] = s / d;
        }
        for i in 0..n {
            x_cand[i] = x[i] + dx[i];
        }
        let new_berr = complex_backward_error_fast(n, a, b, x_cand, x_abs);
        if new_berr < berr {
            x.copy_from_slice(x_cand);
            berr = new_berr;
        } else {
            break;
        }
    }
    berr
}

pub(super) fn cpu_lu_solve_real(
    n: usize,
    a: &mut [f64],
    x: &mut [f64],
    piv: &mut [u32],
    min_pivot: f64,
) -> bool {
    for (i, p) in piv.iter_mut().enumerate() {
        *p = i as u32;
    }
    for k in 0..n {
        let mut p_row = k;
        let mut max_v = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > max_v {
                max_v = v;
                p_row = r;
            }
        }
        if !max_v.is_finite() || max_v <= min_pivot {
            return false;
        }
        if p_row != k {
            for c in 0..n {
                a.swap(k * n + c, p_row * n + c);
            }
            x.swap(k, p_row);
            piv.swap(k, p_row);
        }
        let inv_p = 1.0 / a[k * n + k];
        for r in (k + 1)..n {
            let mult = a[r * n + k] * inv_p;
            a[r * n + k] = mult;
            for c in (k + 1)..n {
                let ukc = a[k * n + c];
                a[r * n + c] = (-mult).mul_add(ukc, a[r * n + c]);
            }
            x[r] = (-mult).mul_add(x[k], x[r]);
        }
    }
    for k in (0..n).rev() {
        let mut s = x[k];
        for c in (k + 1)..n {
            s = (-a[k * n + c]).mul_add(x[c], s);
        }
        let d = a[k * n + k];
        if !d.is_finite() || d.abs() <= min_pivot {
            return false;
        }
        x[k] = s / d;
    }
    true
}

pub(super) fn cpu_lu_solve_complex(
    n: usize,
    a: &mut [Complex64],
    x: &mut [Complex64],
    piv: &mut [u32],
    min_pivot: f64,
) -> bool {
    for (i, p) in piv.iter_mut().enumerate() {
        *p = i as u32;
    }
    for k in 0..n {
        let mut p_row = k;
        let mut max_v = a[k * n + k].re.abs() + a[k * n + k].im.abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].re.abs() + a[r * n + k].im.abs();
            if v > max_v {
                max_v = v;
                p_row = r;
            }
        }
        if !max_v.is_finite() || max_v <= min_pivot {
            return false;
        }
        if p_row != k {
            for c in 0..n {
                a.swap(k * n + c, p_row * n + c);
            }
            x.swap(k, p_row);
            piv.swap(k, p_row);
        }
        let pv = a[k * n + k];
        for r in (k + 1)..n {
            let mult = a[r * n + k] / pv;
            a[r * n + k] = mult;
            for c in (k + 1)..n {
                let ukc = a[k * n + c];
                a[r * n + c] -= mult * ukc;
            }
            let xk = x[k];
            x[r] -= mult * xk;
        }
    }
    for k in (0..n).rev() {
        let mut s = x[k];
        for c in (k + 1)..n {
            s -= a[k * n + c] * x[c];
        }
        let d = a[k * n + k];
        let dm = d.re.abs() + d.im.abs();
        if !dm.is_finite() || dm <= min_pivot {
            return false;
        }
        x[k] = s / d;
    }
    true
}
