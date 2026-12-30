//! Compact `#![no_std]`, zero-allocation small dense Hermitian linear algebra routines
//! (cyclic Hermitian Jacobi eigensolver, Cholesky factorization, and generalized Hermitian
//! eigensolver `S g = ν K g`) used by recycled Krylov solvers ([`crate::RecycledPcg`] and
//! [`crate::RecycledMinres`]).
#![forbid(unsafe_code)]

use gemmstone_core::{
    Arithmetic, Elementary, Float, KernelScalar, LANE_ALIGN, Magnitude, MemStack, One, Zero,
};

/// Compute the full Hermitian eigendecomposition `A = Q diag(evals) Qᴴ` in place via cyclic
/// Hermitian Jacobi rotations (zero heap allocations, `#![no_std]`).
///
/// - `a`: column-major `m × m` Hermitian matrix (overwritten with diagonalized matrix).
/// - `q`: column-major `m × m` output unitary/orthogonal eigenvector matrix (`Qᴴ Q = I`).
/// - `evals`: length `m` output real eigenvalues sorted in ascending order.
pub(crate) fn small_hermitian_jacobi_eig<T: KernelScalar>(
    a: &mut [T],
    q: &mut [T],
    evals: &mut [T::Real],
    m: usize,
) {
    q[..m * m].fill(T::ZERO);

    for i in 0..m {
        q[i * m + i] = T::ONE;
    }

    if m == 0 {
        return;
    }

    // Symmetrize Hermitian matrix explicitly and make diagonals strictly real.
    let half = T::Real::from_f64(0.5);

    for j in 0..m {
        a[j * m + j] = T::from_real(a[j * m + j].real());

        for i in (j + 1)..m {
            let avg = (a[j * m + i] + a[i * m + j].conj()).scale(half);
            a[j * m + i] = avg;
            a[i * m + j] = avg.conj();
        }
    }

    let eps = T::Real::EPSILON;
    let max_sweeps = 64usize;

    for _sweep in 0..max_sweeps {
        let mut max_off = T::Real::ZERO;
        let mut diag_scale = T::Real::ZERO;

        for i in 0..m {
            let d = a[i * m + i].real().abs();

            if d > diag_scale {
                diag_scale = d;
            }
        }

        for p in 0..m {
            for q_idx in (p + 1)..m {
                let off = a[q_idx * m + p].abs();

                if off > max_off {
                    max_off = off;
                }
            }
        }

        if max_off <= eps * diag_scale.max(T::Real::ONE) * T::Real::from_f64(4.0) {
            break;
        }

        let thresh = max_off * T::Real::from_f64(1e-3);

        for p in 0..m {
            for q_idx in (p + 1)..m {
                let apq = a[q_idx * m + p];
                let r = apq.abs();

                if r <= thresh || r == T::Real::ZERO {
                    continue;
                }

                // Unit phase `phase = apq / |apq|` so `conj(phase) * apq = |apq| = r` (real).
                let phase = apq.scale(KernelScalar::div_fast(T::Real::ONE, r));
                let phase_conj = phase.conj();

                let app = a[p * m + p].real();
                let aqq = a[q_idx * m + q_idx].real();
                let tau = KernelScalar::div_fast(aqq - app, T::Real::from_f64(2.0) * r);
                let t = if tau >= T::Real::ZERO {
                    KernelScalar::div_fast(T::Real::ONE, tau + (T::Real::ONE + tau * tau).sqrt())
                } else {
                    -KernelScalar::div_fast(T::Real::ONE, -tau + (T::Real::ONE + tau * tau).sqrt())
                };
                let c = KernelScalar::div_fast(T::Real::ONE, (T::Real::ONE + t * t).sqrt());
                let s = t * c;

                // Apply 2x2 unitary Givens rotation G with:
                //   G = [[c, s * phase], [-s * phase_conj, c]]
                // such that G^H A G zeroes (p, q_idx).
                let s_ph = phase.scale(s);
                let s_phc = phase_conj.scale(s);

                // Update diagonal elements explicitly.
                let new_app = app - t * r;
                let new_aqq = aqq + t * r;
                a[p * m + p] = T::from_real(new_app);
                a[q_idx * m + q_idx] = T::from_real(new_aqq);
                a[q_idx * m + p] = T::ZERO;
                a[p * m + q_idx] = T::ZERO;

                // Update remaining rows/columns k != p, q_idx.
                for k in 0..m {
                    if k == p || k == q_idx {
                        continue;
                    }

                    let akp = a[p * m + k];
                    let akq = a[q_idx * m + k];
                    let new_kp = akp.scale(c) - KernelScalar::mul_fast(akq, s_phc);
                    let new_kq = KernelScalar::mul_fast(akp, s_ph) + akq.scale(c);

                    a[p * m + k] = new_kp;
                    a[k * m + p] = new_kp.conj();
                    a[q_idx * m + k] = new_kq;
                    a[k * m + q_idx] = new_kq.conj();
                }

                // Accumulate eigenvectors Q <- Q * G.
                for k in 0..m {
                    let qkp = q[p * m + k];
                    let qkq = q[q_idx * m + k];
                    q[p * m + k] = qkp.scale(c) - KernelScalar::mul_fast(qkq, s_phc);
                    q[q_idx * m + k] = KernelScalar::mul_fast(qkp, s_ph) + qkq.scale(c);
                }
            }
        }
    }

    for i in 0..m {
        evals[i] = a[i * m + i].real();
    }

    // Sort eigenvalues ascending and permute eigenvector columns identically.
    for i in 0..m {
        let mut min_idx = i;

        for j in (i + 1)..m {
            if evals[j] < evals[min_idx] {
                min_idx = j;
            }
        }

        if min_idx != i {
            evals.swap(i, min_idx);

            for r in 0..m {
                q.swap(i * m + r, min_idx * m + r);
            }
        }
    }
}

/// In-place lower-triangular Cholesky factorization `A = L Lᴴ` of a small column-major `m × m`
/// Hermitian positive-definite matrix `a`. Returns `false` if `A` is not positive definite.
pub(crate) fn small_hermitian_cholesky_lower<T: KernelScalar>(a: &mut [T], m: usize) -> bool {
    for j in 0..m {
        let mut sum = a[j * m + j].real();

        for k in 0..j {
            sum -= a[k * m + j].abs_sq();
        }

        if !sum.is_finite() || sum <= T::Real::ZERO {
            return false;
        }

        let diag = sum.sqrt();
        a[j * m + j] = T::from_real(diag);
        let inv_diag = KernelScalar::div_fast(T::Real::ONE, diag);

        for i in (j + 1)..m {
            let mut dot = a[j * m + i];

            for k in 0..j {
                dot = Arithmetic::mul_add(-a[k * m + i], a[k * m + j].conj(), dot);
            }

            a[j * m + i] = dot.scale(inv_diag);
        }

        for i in 0..j {
            a[j * m + i] = T::ZERO;
        }
    }

    true
}

/// Solve the small generalized Hermitian eigenproblem `S g = ν K g` where `S` is Hermitian and
/// `K` is strictly Hermitian positive definite (both column-major `m × m`), returning real
/// eigenvalues `evals` sorted ascending and `K`-orthonormal eigenvectors `g_out` (`Gᴴ K G = I`).
///
/// Returns `false` if `K` fails Cholesky factorization even after tiny relative regularization.
pub(crate) fn small_generalized_hermitian_eig<T: KernelScalar>(
    s_mat: &[T],
    k_mat: &[T],
    g_out: &mut [T],
    evals: &mut [T::Real],
    m: usize,
    stack: &mut MemStack,
) -> bool {
    if m == 0 {
        return true;
    }

    let mm = m * m;
    let (mut l_mat, stack) = stack.make_aligned_with::<T>(mm, LANE_ALIGN, |i| k_mat[i]);
    let (mut work, stack) = stack.make_aligned_with::<T>(mm, LANE_ALIGN, |_| T::ZERO);
    let (mut c_mat, _) = stack.make_aligned_with::<T>(mm, LANE_ALIGN, |_| T::ZERO);

    let mut factored = small_hermitian_cholesky_lower(&mut l_mat, m);

    if !factored {
        let mut max_diag = T::Real::ZERO;

        for i in 0..m {
            let d = k_mat[i * m + i].real().abs();

            if d > max_diag {
                max_diag = d;
            }
        }

        let scale = max_diag.max(T::Real::ONE);

        for &rel in &[1e-12_f64, 1e-10, 1e-8, 1e-6] {
            l_mat.copy_from_slice(&k_mat[..mm]);
            let shift = T::from_real(scale * T::Real::from_f64(rel));

            for i in 0..m {
                l_mat[i * m + i] += shift;
            }

            if small_hermitian_cholesky_lower(&mut l_mat, m) {
                factored = true;
                break;
            }
        }
    }

    if !factored {
        return false;
    }

    // 1. Solve L * work = S (forward substitution on each column of S).
    for col in 0..m {
        for row in 0..m {
            let mut sum = s_mat[col * m + row];

            for k in 0..row {
                sum = Arithmetic::mul_add(-l_mat[k * m + row], work[col * m + k], sum);
            }

            let diag = l_mat[row * m + row].real();
            work[col * m + row] = sum.scale(KernelScalar::div_fast(T::Real::ONE, diag));
        }
    }

    // 2. Solve L * C^H = work^H => C = L^{-1} S L^{-H}.
    for row in 0..m {
        for col in 0..m {
            let mut sum = work[col * m + row];

            for k in 0..col {
                sum = Arithmetic::mul_add(-c_mat[k * m + row], l_mat[k * m + col].conj(), sum);
            }

            let diag = l_mat[col * m + col].real();
            c_mat[col * m + row] = sum.scale(KernelScalar::div_fast(T::Real::ONE, diag));
        }
    }

    // 3. Diagonalize Hermitian C = U diag(evals) U^H.
    small_hermitian_jacobi_eig(&mut c_mat, g_out, evals, m);

    // 4. Back-transform eigenvectors: solve L^H G = U in place on `g_out`.
    for col in 0..m {
        for row in (0..m).rev() {
            let mut sum = g_out[col * m + row];

            for k in (row + 1)..m {
                sum = Arithmetic::mul_add(-l_mat[row * m + k].conj(), g_out[col * m + k], sum);
            }

            let diag = l_mat[row * m + row].real();
            g_out[col * m + row] = sum.scale(KernelScalar::div_fast(T::Real::ONE, diag));
        }
    }

    true
}
