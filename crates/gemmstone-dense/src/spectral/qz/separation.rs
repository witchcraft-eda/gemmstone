//! Deflating subspace separation (`Dif`) and block-triangular generalized Sylvester solvers
//! (`TGSYL`).

use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Elementary, Float, KernelReal, KernelScalar, Magnitude, One, Zero,
};

use crate::mat::Mat;
use crate::spectral::sylvester::schur_blocks;

use super::GeneralizedSchur;
use super::reorder::{qz_scale_down, solve_small_complete_pivot_scaled};

fn frob_pair<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> T::Real {
    let nrows = a.nrows();
    let ncols = a.ncols();
    let mut scale = T::Real::ZERO;

    for i in 0..nrows {
        for j in 0..ncols {
            scale = scale.max(a[(i, j)].abs()).max(b[(i, j)].abs());
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let mut sum = T::Real::ZERO;
    for i in 0..nrows {
        for j in 0..ncols {
            let va = qz_scale_down(a[(i, j)], scale);
            let vb = qz_scale_down(b[(i, j)], scale);
            sum += va.abs_sq() + vb.abs_sq();
        }
    }

    scale * sum.sqrt()
}

/// Forward block-triangular generalized Sylvester solve (`TGSYL`, NoTrans):
/// `S₁₁ R − L S₂₂ = scale · E`, `T₁₁ R − L T₂₂ = scale · F` (scaled by `pencil_scale`),
/// overwriting `(x_e, x_f)` in place with `(R, L)`.
fn tgsyl_notrans<T: KernelScalar>(
    qz: &GeneralizedSchur<T>,
    m: usize,
    blocks1: &[(usize, usize)],
    blocks2: &[(usize, usize)],
    pencil_scale: T::Real,
    x_e: &mut Mat<T>,
    x_f: &mut Mat<T>,
) -> (T::Real, bool) {
    let n1 = x_e.nrows();
    let n2 = x_e.ncols();
    let big_cap = if T::Real::IS_F32 {
        T::Real::from_f64(1e6)
    } else {
        T::Real::from_f64(1e30)
    };
    let mut global_scale = T::Real::ONE;

    for &(l, nb) in blocks2 {
        for &(k, na) in blocks1.iter().rev() {
            let nab = na * nb;
            let d = 2 * nab;
            let mut sys = [[T::ZERO; 8]; 8];
            let mut rhs = [T::ZERO; 8];

            for q in 0..nb {
                for p in 0..na {
                    let eq1 = q * na + p;
                    let eq2 = nab + eq1;

                    let mut ve = x_e[(k + p, l + q)];
                    let mut vf = x_f[(k + p, l + q)];

                    for i in (k + na)..n1 {
                        let s_ki = qz_scale_down(qz.s[(k + p, i)], pencil_scale);
                        let t_ki = qz_scale_down(qz.t[(k + p, i)], pencil_scale);
                        let r_iq = x_e[(i, l + q)];
                        ve = Arithmetic::mul_add(-s_ki, r_iq, ve);
                        vf = Arithmetic::mul_add(-t_ki, r_iq, vf);
                    }

                    for j in 0..l {
                        let s_jl = qz_scale_down(qz.s[(m + j, m + l + q)], pencil_scale);
                        let t_jl = qz_scale_down(qz.t[(m + j, m + l + q)], pencil_scale);
                        let l_pj = x_f[(k + p, j)];
                        ve = Arithmetic::mul_add(l_pj, s_jl, ve);
                        vf = Arithmetic::mul_add(l_pj, t_jl, vf);
                    }

                    rhs[eq1] = ve;
                    rhs[eq2] = vf;

                    for r in 0..na {
                        sys[eq1][q * na + r] += qz_scale_down(qz.s[(k + p, k + r)], pencil_scale);
                        sys[eq2][q * na + r] += qz_scale_down(qz.t[(k + p, k + r)], pencil_scale);
                    }

                    for s_i in 0..nb {
                        sys[eq1][nab + s_i * na + p] -=
                            qz_scale_down(qz.s[(m + l + s_i, m + l + q)], pencil_scale);
                        sys[eq2][nab + s_i * na + p] -=
                            qz_scale_down(qz.t[(m + l + s_i, m + l + q)], pencil_scale);
                    }
                }
            }

            let (sol, local_scale, exact_zero) =
                solve_small_complete_pivot_scaled::<T, 8>(sys, rhs, d);
            if exact_zero {
                return (T::Real::ZERO, true);
            }

            if local_scale != T::Real::ONE {
                global_scale *= local_scale;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_e[(r, c)] = x_e[(r, c)].scale(local_scale);
                        x_f[(r, c)] = x_f[(r, c)].scale(local_scale);
                    }
                }
            }

            let mut blk_max = T::Real::ZERO;
            for q in 0..nb {
                for p in 0..na {
                    let idx = q * na + p;
                    let r_val = sol[idx];
                    let l_val = sol[nab + idx];
                    x_e[(k + p, l + q)] = r_val;
                    x_f[(k + p, l + q)] = l_val;
                    blk_max = blk_max.max(r_val.abs()).max(l_val.abs());
                }
            }

            if blk_max > big_cap {
                let inv = KernelScalar::div_fast(T::Real::ONE, blk_max);
                global_scale *= inv;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_e[(r, c)] = x_e[(r, c)].scale(inv);
                        x_f[(r, c)] = x_f[(r, c)].scale(inv);
                    }
                }
            }
        }
    }

    (global_scale, false)
}

/// Adjoint block-triangular generalized Sylvester solve (`TGSYL`, ConjTrans):
/// `S₁₁ᴴ U + T₁₁ᴴ V = scale · G`, `−U S₂₂ᴴ − V T₂₂ᴴ = scale · H` (scaled by `pencil_scale`),
/// overwriting `(x_g, x_h)` in place with `(U, V)`.
fn tgsyl_adjoint<T: KernelScalar>(
    qz: &GeneralizedSchur<T>,
    m: usize,
    blocks1: &[(usize, usize)],
    blocks2: &[(usize, usize)],
    pencil_scale: T::Real,
    x_g: &mut Mat<T>,
    x_h: &mut Mat<T>,
) -> (T::Real, bool) {
    let n1 = x_g.nrows();
    let n2 = x_g.ncols();
    let big_cap = if T::Real::IS_F32 {
        T::Real::from_f64(1e6)
    } else {
        T::Real::from_f64(1e30)
    };
    let mut global_scale = T::Real::ONE;

    for &(l, nb) in blocks2.iter().rev() {
        for &(k, na) in blocks1 {
            let nab = na * nb;
            let d = 2 * nab;
            let mut sys = [[T::ZERO; 8]; 8];
            let mut rhs = [T::ZERO; 8];

            for q in 0..nb {
                for p in 0..na {
                    let eq1 = q * na + p;
                    let eq2 = nab + eq1;

                    let mut vg = x_g[(k + p, l + q)];
                    let mut vh = x_h[(k + p, l + q)];

                    for i in 0..k {
                        let s_ik_h = qz_scale_down(qz.s[(i, k + p)], pencil_scale).conj();
                        let t_ik_h = qz_scale_down(qz.t[(i, k + p)], pencil_scale).conj();
                        vg = Arithmetic::mul_add(-s_ik_h, x_g[(i, l + q)], vg);
                        vg = Arithmetic::mul_add(-t_ik_h, x_h[(i, l + q)], vg);
                    }

                    for j in (l + nb)..n2 {
                        let s_lj_h = qz_scale_down(qz.s[(m + l + q, m + j)], pencil_scale).conj();
                        let t_lj_h = qz_scale_down(qz.t[(m + l + q, m + j)], pencil_scale).conj();
                        vh = Arithmetic::mul_add(x_g[(k + p, j)], s_lj_h, vh);
                        vh = Arithmetic::mul_add(x_h[(k + p, j)], t_lj_h, vh);
                    }

                    rhs[eq1] = vg;
                    rhs[eq2] = vh;

                    for r in 0..na {
                        sys[eq1][q * na + r] +=
                            qz_scale_down(qz.s[(k + r, k + p)], pencil_scale).conj();
                        sys[eq1][nab + q * na + r] +=
                            qz_scale_down(qz.t[(k + r, k + p)], pencil_scale).conj();
                    }

                    for s_i in 0..nb {
                        sys[eq2][s_i * na + p] -=
                            qz_scale_down(qz.s[(m + l + q, m + l + s_i)], pencil_scale).conj();
                        sys[eq2][nab + s_i * na + p] -=
                            qz_scale_down(qz.t[(m + l + q, m + l + s_i)], pencil_scale).conj();
                    }
                }
            }

            let (sol, local_scale, exact_zero) =
                solve_small_complete_pivot_scaled::<T, 8>(sys, rhs, d);
            if exact_zero {
                return (T::Real::ZERO, true);
            }

            if local_scale != T::Real::ONE {
                global_scale *= local_scale;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_g[(r, c)] = x_g[(r, c)].scale(local_scale);
                        x_h[(r, c)] = x_h[(r, c)].scale(local_scale);
                    }
                }
            }

            let mut blk_max = T::Real::ZERO;
            for q in 0..nb {
                for p in 0..na {
                    let idx = q * na + p;
                    let u_val = sol[idx];
                    let v_val = sol[nab + idx];
                    x_g[(k + p, l + q)] = u_val;
                    x_h[(k + p, l + q)] = v_val;
                    blk_max = blk_max.max(u_val.abs()).max(v_val.abs());
                }
            }

            if blk_max > big_cap {
                let inv = KernelScalar::div_fast(T::Real::ONE, blk_max);
                global_scale *= inv;
                for r in 0..n1 {
                    for c in 0..n2 {
                        x_g[(r, c)] = x_g[(r, c)].scale(inv);
                        x_h[(r, c)] = x_h[(r, c)].scale(inv);
                    }
                }
            }
        }
    }

    (global_scale, false)
}

pub(super) fn qz_deflating_subspace_sep<T: KernelScalar>(
    qz: &GeneralizedSchur<T>,
    m: usize,
) -> T::Real {
    let n = qz.s.nrows();
    let n1 = m;
    let n2 = n - m;

    // Common scale across (S11, T11) and (S22, T22) so Dif scales linearly without overflow.
    let mut pencil_scale = T::Real::ZERO;
    for i in 0..n1 {
        for j in 0..n1 {
            pencil_scale = pencil_scale.max(qz.s[(i, j)].abs()).max(qz.t[(i, j)].abs());
        }
    }
    for i in m..n {
        for j in m..n {
            pencil_scale = pencil_scale.max(qz.s[(i, j)].abs()).max(qz.t[(i, j)].abs());
        }
    }

    if pencil_scale == T::Real::ZERO || !pencil_scale.is_finite() {
        return T::Real::ZERO;
    }

    // Exact closed-form smallest singular value for the 1 × 1 vs 1 × 1 (2 × 2 Kronecker) case.
    if n1 == 1 && n2 == 1 {
        let s11 = qz_scale_down(qz.s[(0, 0)], pencil_scale);
        let s22 = qz_scale_down(qz.s[(1, 1)], pencil_scale);
        let t11 = qz_scale_down(qz.t[(0, 0)], pencil_scale);
        let t22 = qz_scale_down(qz.t[(1, 1)], pencil_scale);

        let frob2 = s11.abs_sq() + s22.abs_sq() + t11.abs_sq() + t22.abs_sq();
        if frob2 == T::Real::ZERO {
            return T::Real::ZERO;
        }

        let det = KernelScalar::mul_fast(s11, -t22) - KernelScalar::mul_fast(-s22, t11);
        let det_abs = det.abs();
        let four = T::Real::from_f64(4.0);
        let half = T::Real::from_f64(0.5);
        let disc = (frob2 * frob2 - four * det_abs * det_abs)
            .max(T::Real::ZERO)
            .sqrt();
        let smax = ((frob2 + disc) * half).sqrt();
        if smax == T::Real::ZERO {
            return T::Real::ZERO;
        }

        return KernelScalar::div_fast(det_abs, smax) * pencil_scale;
    }

    let all_blocks = schur_blocks(qz.s.view());
    let mut blocks1 = Vec::new();
    let mut blocks2 = Vec::new();
    for (start, sz) in all_blocks {
        if start < m {
            blocks1.push((start, sz));
        } else {
            blocks2.push((start - m, sz));
        }
    }

    let mut best_est = T::Real::MAX;
    let mut x_e = Mat::<T>::zeros(n1, n2);
    let mut x_f = Mat::<T>::zeros(n1, n2);
    let conv_tol = T::Real::from_f64(1e-4);

    for trial in 0..2usize {
        for i in 0..n1 {
            for j in 0..n2 {
                let (re_e, im_e, re_f, im_f) = if trial == 0 {
                    let a = ((3 * i + 7 * j + 1) % 11 + 1) as f64;
                    let b = ((5 * i + 11 * j + 2) % 13 + 1) as f64;
                    let sgn = if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 };
                    (sgn * a, 0.37 * b, -sgn * b, 0.53 * a)
                } else {
                    let a = ((7 * i + 3 * j + 2) % 13 + 1) as f64;
                    let b = ((11 * i + 5 * j + 1) % 11 + 1) as f64;
                    let sgn = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                    (sgn * a, -0.41 * b, sgn * b, 0.61 * a)
                };
                x_e[(i, j)] = T::from_real_imag(T::Real::from_f64(re_e), T::Real::from_f64(im_e));
                x_f[(i, j)] = T::from_real_imag(T::Real::from_f64(re_f), T::Real::from_f64(im_f));
            }
        }

        let init_norm = frob_pair(&x_e, &x_f);
        if init_norm == T::Real::ZERO {
            continue;
        }
        for i in 0..n1 {
            for j in 0..n2 {
                x_e[(i, j)] = qz_scale_down(x_e[(i, j)], init_norm);
                x_f[(i, j)] = qz_scale_down(x_f[(i, j)], init_norm);
            }
        }

        let mut prev_est = T::Real::MAX;
        let max_iters = if trial == 0 { 10 } else { 6 };

        for iter in 0..max_iters {
            let (scale1, exact_zero1) =
                tgsyl_notrans(qz, m, &blocks1, &blocks2, pencil_scale, &mut x_e, &mut x_f);
            if exact_zero1 || scale1 == T::Real::ZERO {
                return T::Real::ZERO;
            }

            let norm1 = frob_pair(&x_e, &x_f);
            if norm1 == T::Real::ZERO || !norm1.is_finite() {
                break;
            }

            let est1 = KernelScalar::div_fast(scale1, norm1);
            if est1 < best_est {
                best_est = est1;
            }

            for i in 0..n1 {
                for j in 0..n2 {
                    x_e[(i, j)] = qz_scale_down(x_e[(i, j)], norm1);
                    x_f[(i, j)] = qz_scale_down(x_f[(i, j)], norm1);
                }
            }

            let (scale2, exact_zero2) =
                tgsyl_adjoint(qz, m, &blocks1, &blocks2, pencil_scale, &mut x_e, &mut x_f);
            if exact_zero2 || scale2 == T::Real::ZERO {
                return T::Real::ZERO;
            }

            let norm2 = frob_pair(&x_e, &x_f);
            if norm2 == T::Real::ZERO || !norm2.is_finite() {
                break;
            }

            let est2 = KernelScalar::div_fast(scale2, norm2);
            if est2 < best_est {
                best_est = est2;
            }

            for i in 0..n1 {
                for j in 0..n2 {
                    x_e[(i, j)] = qz_scale_down(x_e[(i, j)], norm2);
                    x_f[(i, j)] = qz_scale_down(x_f[(i, j)], norm2);
                }
            }

            let cur_est = est1.min(est2);
            if iter >= 2 && (prev_est - cur_est).abs() <= conv_tol * cur_est {
                break;
            }
            prev_est = cur_est;
        }
    }

    if !best_est.is_finite() {
        T::Real::ZERO
    } else {
        best_est * pencil_scale
    }
}
