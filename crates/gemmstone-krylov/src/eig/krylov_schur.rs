//! Matrix-free Stewart (2001) Krylov–Schur (`IRAM`) eigensolver supporting both forward
//! `matvec(v)` and adjoint/transpose `rmatvec(w)` callbacks for computing exact right and left
//! eigenvectors (such as oscillator Perturbation Projection Vectors `PPV`) as well as eigenvalues
//! largest in magnitude or closest to a shift `σ`.
#![forbid(unsafe_code)]

use super::EigenWhich;
use super::basis::{
    DetRng, basis_axpy_sub_tiled_exec, basis_dot_conj_tiled_exec, generate_orthogonal_unit,
    initialize_start_vector, scale_div_slice_real_exec,
};
use super::ira::{KrylovSchurStep, krylov_schur_lock_and_truncate};
use super::schur::{
    SmallOrderedSchur, SmallSchurEigenpairs, compare_complex_target,
    small_schur_and_order_with_shift, small_schur_right_eigenvectors, to_complex,
};
use crate::norm2 as vec_norm2;
use crate::vec_ops::par_norm2;
use alloc::{vec, vec::Vec};
use gemmstone_core::{
    Accum, Arithmetic, Complex, ConjTrans, Elementary, Executor, Float, KernelReal, KernelScalar,
    LinOp, Magnitude, MemBuffer, MemStack, One, SolveError, VectorView, VectorViewMut, Zero,
};
use gemmstone_matrix::Mat;

/// Configuration options for [`KrylovSchur`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KrylovSchurOptions<R: KernelReal> {
    /// Number of wanted eigenpairs `k` (`1 <= nev <= dim`).
    pub nev: usize,
    /// Krylov subspace dimension `m` (`0` selects `min(dim, max(2 * nev + 2, 20))`).
    pub ncv: usize,
    /// Maximum number of Krylov–Schur implicit restart cycles.
    pub max_restarts: usize,
    /// Relative residual convergence tolerance.
    pub tol: R,
    /// Spectral selection rule when `shift` is `None`.
    pub which: EigenWhich,
    /// Optional target shift `σ`: when `Some(sigma)`, prioritizes eigenvalues closest to `σ`
    /// (`min |λ - σ|`).
    pub shift: Option<Complex<R>>,
}

impl<R: KernelReal> Default for KrylovSchurOptions<R> {
    #[inline]
    fn default() -> Self {
        Self::new(6)
    }
}

impl<R: KernelReal> KrylovSchurOptions<R> {
    /// Create default options requesting `nev` eigenpairs.
    #[inline]
    pub fn new(nev: usize) -> Self {
        Self {
            nev,
            ncv: 0,
            max_restarts: 300,
            tol: R::from_f64(if R::IS_F32 { 1e-5 } else { 1e-12 }),
            which: EigenWhich::LargestMagnitude,
            shift: None,
        }
    }

    /// Return a copy with [`Self::nev`] updated.
    #[inline]
    pub fn with_nev(mut self, nev: usize) -> Self {
        self.nev = nev;
        self
    }

    /// Return a copy with [`Self::ncv`] updated.
    #[inline]
    pub fn with_ncv(mut self, ncv: usize) -> Self {
        self.ncv = ncv;
        self
    }

    /// Return a copy with [`Self::max_restarts`] updated.
    #[inline]
    pub fn with_max_restarts(mut self, max_restarts: usize) -> Self {
        self.max_restarts = max_restarts;
        self
    }

    /// Return a copy with [`Self::tol`] updated.
    #[inline]
    pub fn with_tol(mut self, tol: R) -> Self {
        self.tol = tol;
        self
    }

    /// Return a copy with [`Self::which`] updated.
    #[inline]
    pub fn with_which(mut self, which: EigenWhich) -> Self {
        self.which = which;
        self
    }

    /// Return a copy with target shift [`Self::shift`] set to `Some(sigma)` (prioritizing
    /// eigenvalues closest to `sigma`).
    #[inline]
    pub fn with_shift(mut self, sigma: Complex<R>) -> Self {
        self.shift = Some(sigma);
        self
    }

    fn validate_and_choose_ncv(&self, n: usize, nev: usize) -> Result<usize, SolveError> {
        if n == 0 {
            return Err(SolveError::InvalidOption {
                name: "dim",
                requirement: "at least one",
            });
        }

        if nev == 0 || nev > n {
            return Err(SolveError::InvalidOption {
                name: "nev",
                requirement: "between 1 and operator dimension",
            });
        }

        if !self.tol.is_finite() || self.tol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "tol",
                requirement: "finite and nonnegative",
            });
        }

        if let Some(sigma) = self.shift
            && !sigma.is_finite()
        {
            return Err(SolveError::NonFinite);
        }

        let m = if self.ncv == 0 {
            n.min((2 * nev + 2).max(20))
        } else {
            if self.ncv < nev || (nev < n && self.ncv <= nev) {
                return Err(SolveError::InvalidOption {
                    name: "ncv",
                    requirement: "greater than nev (or equal to operator dimension)",
                });
            }
            self.ncv.min(n)
        };

        Ok(m)
    }
}

/// Eigenpairs returned by [`KrylovSchur`], including optional unit-norm left eigenvectors paired
/// with each eigenvalue (`u_jᴴ A = λ_j u_jᴴ`, equivalently `Aᴴ u_j = conj(λ_j) u_j`).
#[derive(Clone, Debug)]
pub struct KrylovSchurResult<T: KernelScalar> {
    /// Computed complex eigenvalues `λ_j` ordered according to options.
    pub eigenvalues: Vec<Complex<T::Real>>,
    /// `n × k` matrix whose columns are unit-norm right eigenvectors (`A v_j = λ_j v_j`).
    pub right_eigenvectors: Mat<Complex<T::Real>>,
    /// Optional `n × k` matrix whose columns are unit-norm left eigenvectors (`u_jᴴ A = λ_j u_jᴴ`),
    /// aligned column-for-column with `eigenvalues` and `right_eigenvectors`.
    pub left_eigenvectors: Option<Mat<Complex<T::Real>>>,
    /// True Euclidean residual norms `||A v_j - λ_j v_j||_2` for right eigenpairs.
    pub right_residuals: Vec<T::Real>,
    /// True Euclidean residual norms `||Aᴴ u_j - conj(λ_j) u_j||_2` for left eigenpairs
    /// (empty when left eigenvectors were not requested).
    pub left_residuals: Vec<T::Real>,
    /// Number of right eigenpairs meeting tolerance.
    pub converged_right: usize,
    /// Number of left eigenpairs meeting tolerance (`0` if left eigenvectors were not requested).
    pub converged_left: usize,
    /// Restart cycles executed by the right Krylov–Schur solve.
    pub restarts_right: usize,
    /// Restart cycles executed by the left/adjoint Krylov–Schur solve.
    pub restarts_left: usize,
}

impl<T: KernelScalar> KrylovSchurResult<T> {
    /// Whether all requested right (and, if requested, left) eigenpairs met tolerance.
    #[inline]
    pub fn all_converged(&self) -> bool {
        let k = self.eigenvalues.len();
        let right_ok = self.converged_right >= k;
        let left_ok = self.left_eigenvectors.is_none() || self.converged_left >= k;
        right_ok && left_ok
    }
}

/// Matrix-free Stewart (2001) Krylov–Schur (`IRAM`) eigensolver supporting both `matvec(v)` and
/// adjoint/transpose `rmatvec(w)` for exact right and left eigenvectors.
#[derive(Clone, Copy, Debug, Default)]
pub struct KrylovSchur;

struct RawSideEigen<R: KernelReal> {
    eigenvalues: Vec<Complex<R>>,
    eigenvectors: Mat<Complex<R>>,
    residuals: Vec<R>,
    converged: usize,
    restarts: usize,
}

fn eval_complex_residual_fn<T, F>(
    matvec: &mut F,
    x: &[Complex<T::Real>],
    lambda: Complex<T::Real>,
) -> Result<T::Real, SolveError>
where
    T: KernelScalar,
    F: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
{
    let n = x.len();

    if T::IS_REAL {
        let x_re: Vec<T> = x.iter().map(|z| T::from_real(z.re)).collect();
        let x_im: Vec<T> = x.iter().map(|z| T::from_real(z.im)).collect();
        let mut ax_re = vec![T::ZERO; n];
        let mut ax_im = vec![T::ZERO; n];

        matvec(&x_re, &mut ax_re)?;
        matvec(&x_im, &mut ax_im)?;

        let mut res = vec![Complex::<T::Real>::ZERO; n];
        for i in 0..n {
            let ax = Complex::from_cartesian(ax_re[i].real(), ax_im[i].real());
            res[i] = ax - lambda * x[i];
        }

        Ok(vec_norm2(&res))
    } else {
        let x_t: Vec<T> = x.iter().map(|z| T::from_real_imag(z.re, z.im)).collect();
        let mut ax_t = vec![T::ZERO; n];

        matvec(&x_t, &mut ax_t)?;

        let lam_t = T::from_real_imag(lambda.re, lambda.im);
        for i in 0..n {
            ax_t[i] = Arithmetic::mul_add(-lam_t, x_t[i], ax_t[i]);
        }

        Ok(vec_norm2(&ax_t))
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_and_order_shifted<T: KernelScalar>(
    h_mat: &[T],
    m: usize,
    active_m: usize,
    locked: usize,
    nev: usize,
    beta_m: T::Real,
    h_norm: T::Real,
    which: EigenWhich,
    shift: Option<Complex<T::Real>>,
    shift_invert: bool,
    tol: T::Real,
) -> Result<KrylovSchurStep<T>, SolveError> {
    let m_act = active_m - locked;
    let mut t22 = vec![T::ZERO; m_act * m_act];

    for c in 0..m_act {
        for r in 0..m_act {
            t22[c * m_act + r] = h_mat[(locked + c) * m + (locked + r)];
        }
    }

    let extra = ((active_m.saturating_sub(nev)) / 2).max(1);
    let k_total_want = if active_m > nev {
        (nev + extra).min(active_m - 1)
    } else {
        active_m
    };
    let k_want_act = if m_act > 1 && active_m > nev {
        k_total_want
            .saturating_sub(locked)
            .max(1)
            .min(m_act.saturating_sub(1))
    } else {
        m_act
    };

    let SmallOrderedSchur {
        u: u2,
        k_keep: k_keep_act,
    } = small_schur_and_order_with_shift(&mut t22, m_act, k_want_act, which, shift)?;

    let mut t_full = vec![T::ZERO; active_m * active_m];
    let mut u_full = vec![T::ZERO; active_m * active_m];

    for c in 0..locked {
        u_full[c * active_m + c] = T::ONE;

        for r in 0..locked {
            t_full[c * active_m + r] = h_mat[c * m + r];
        }
    }

    for c2 in 0..m_act {
        let fc = locked + c2;

        for r in 0..locked {
            let mut sum = T::ZERO;

            for p in 0..m_act {
                sum = Arithmetic::mul_add(h_mat[(locked + p) * m + r], u2[c2 * m_act + p], sum);
            }

            t_full[fc * active_m + r] = sum;
        }

        for r2 in 0..m_act {
            t_full[fc * active_m + (locked + r2)] = t22[c2 * m_act + r2];
            u_full[fc * active_m + (locked + r2)] = u2[c2 * m_act + r2];
        }
    }

    let SmallSchurEigenpairs {
        eigenvalues: eigs,
        eigenvectors: z_ritz,
    } = small_schur_right_eigenvectors(&t_full, &u_full, active_m);

    let mut order: Vec<usize> = (0..active_m).collect();
    order.sort_by(|&a, &b| compare_complex_target(eigs[a], eigs[b], which, shift));

    let mut converged_count = 0usize;

    for &idx in order.iter().take(nev) {
        let last_comp = z_ritz[idx * active_m + (active_m - 1)];
        let est_res = beta_m * last_comp.abs();
        let scale = if shift_invert {
            eigs[idx].abs().max(T::Real::MIN_POSITIVE)
        } else {
            eigs[idx].abs().max(h_norm)
        };

        if est_res <= tol * scale {
            converged_count += 1;
        }
    }

    Ok(KrylovSchurStep {
        t22,
        u2,
        m_act,
        k_keep_act,
        eigs,
        z_ritz,
        order,
        converged_count,
    })
}

fn run_single_side_krylov_schur<T, F>(
    n: usize,
    matvec: &mut F,
    nev: usize,
    options: KrylovSchurOptions<T::Real>,
    shift_invert: bool,
    seed: u64,
    exec: Executor<'_>,
) -> Result<RawSideEigen<T::Real>, SolveError>
where
    T: KernelScalar,
    F: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
{
    exec.check_cancelled()?;
    let m = options.validate_and_choose_ncv(n, nev)?;
    let eps = T::Real::EPSILON;
    let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);

    let mut rng = DetRng::new(seed);
    let mut v_basis = vec![T::ZERO; (m + 1) * n];
    let mut v_scratch = vec![T::ZERO; m * n];
    let mut w = vec![T::ZERO; n];
    let mut proj_buf = vec![T::ZERO; m];
    let mut h_mat = vec![T::ZERO; m * m];

    initialize_start_vector(None, n, &mut v_basis[0..n], &mut rng)?;

    let mut locked = 0usize;
    let mut start_step = 0usize;
    let mut restarts = 0usize;
    let mut best_eigs = vec![Complex::<T::Real>::ZERO; nev];
    let mut best_vecs = Mat::zeros(n, nev);
    let mut best_res = vec![T::Real::MAX; nev];
    let mut best_converged = 0usize;

    loop {
        exec.check_cancelled()?;

        let mut active_m = m;
        let mut beta_m = T::Real::ZERO;

        for j in start_step..m {
            exec.check_cancelled()?;

            let vj = &v_basis[j * n..(j + 1) * n];
            matvec(vj, &mut w)?;

            let w_norm = par_norm2(&w, exec);
            if !w_norm.is_finite() {
                return Err(SolveError::NonFinite);
            }

            h_mat[j * m..j * m + j + 1].fill(T::ZERO);

            let mut cur_norm = w_norm;
            let mut beta_next = T::Real::ZERO;

            for _pass in 0..3 {
                basis_dot_conj_tiled_exec(
                    &v_basis,
                    n,
                    j + 1,
                    &w,
                    (T::Real::ONE, T::Real::ONE),
                    cur_norm,
                    &mut proj_buf[..=j],
                    exec,
                )?;

                if proj_buf[..=j].iter().any(|val| !val.is_finite()) {
                    return Err(SolveError::NonFinite);
                }

                for i in 0..=j {
                    h_mat[j * m + i] += proj_buf[i];
                }

                basis_axpy_sub_tiled_exec(&v_basis, n, j + 1, &proj_buf[..=j], &mut w, exec);

                beta_next = par_norm2(&w, exec);
                if !beta_next.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if beta_next >= dgks_eta * cur_norm || beta_next <= eps * w_norm {
                    break;
                }

                cur_norm = beta_next;
            }

            let invariant = beta_next <= eps * w_norm.max(T::Real::ONE) * T::Real::from_f64(16.0);

            if j + 1 < m {
                if invariant {
                    h_mat[j * m + (j + 1)] = T::ZERO;
                    let (prefix, rest) = v_basis.split_at_mut((j + 1) * n);
                    let ok = generate_orthogonal_unit(prefix, n, j + 1, &mut rest[..n], &mut rng)?;

                    if !ok {
                        active_m = j + 1;
                        beta_m = T::Real::ZERO;
                        break;
                    }
                } else {
                    h_mat[j * m + (j + 1)] = T::from_real(beta_next);
                    scale_div_slice_real_exec(
                        &w,
                        beta_next,
                        &mut v_basis[(j + 1) * n..(j + 2) * n],
                        exec,
                    );
                }
            } else if invariant {
                beta_m = T::Real::ZERO;
            } else {
                beta_m = beta_next;
                scale_div_slice_real_exec(&w, beta_next, &mut v_basis[m * n..(m + 1) * n], exec);
            }
        }

        let mut h_norm_sq = T::Real::ZERO;
        for c in 0..active_m {
            for r in 0..active_m {
                h_norm_sq += h_mat[c * m + r].abs_sq();
            }
        }
        let h_norm = h_norm_sq.sqrt().max(T::Real::ONE);

        let mut step = analyze_and_order_shifted(
            &h_mat,
            m,
            active_m,
            locked,
            nev,
            beta_m,
            h_norm,
            options.which,
            options.shift,
            shift_invert,
            options.tol,
        )?;

        let must_stop = active_m < m
            || m == n
            || restarts >= options.max_restarts
            || step.k_keep_act == 0
            || step.k_keep_act >= step.m_act;

        if step.converged_count == nev || must_stop {
            let out_count = nev.min(active_m);
            let mut out_eigs = Vec::with_capacity(out_count);
            let mut out_vecs = Mat::zeros(n, out_count);
            let mut out_res = Vec::with_capacity(out_count);
            let mut true_converged = 0usize;

            for (out_j, &idx) in step.order.iter().take(out_count).enumerate() {
                let lambda = step.eigs[idx];
                out_eigs.push(lambda);

                let mut vec_c = vec![Complex::<T::Real>::ZERO; n];
                for i in 0..active_m {
                    let coeff = step.z_ritz[idx * active_m + i];
                    let vi = &v_basis[i * n..(i + 1) * n];

                    for r in 0..n {
                        vec_c[r] = Arithmetic::mul_add(coeff, to_complex(vi[r]), vec_c[r]);
                    }
                }

                let vn = vec_norm2(&vec_c);
                if vn > T::Real::ZERO {
                    let inv = KernelScalar::div_fast(T::Real::ONE, vn);
                    for entry in &mut vec_c {
                        *entry = entry.scale(inv);
                    }
                }

                for (r, &val) in vec_c.iter().enumerate() {
                    out_vecs[(r, out_j)] = val;
                }

                let res = eval_complex_residual_fn(matvec, &vec_c, lambda)?;
                out_res.push(res);

                let scale = if shift_invert {
                    lambda.abs().max(T::Real::MIN_POSITIVE)
                } else {
                    lambda.abs().max(h_norm)
                };

                if res <= options.tol * scale {
                    true_converged += 1;
                }
            }

            best_eigs = out_eigs;
            best_vecs = out_vecs;
            best_res = out_res;
            best_converged = true_converged;

            if true_converged == nev || must_stop {
                return Ok(RawSideEigen {
                    eigenvalues: best_eigs,
                    eigenvectors: best_vecs,
                    residuals: best_res,
                    converged: best_converged,
                    restarts,
                });
            }
        }

        let Some(next_start) = krylov_schur_lock_and_truncate(
            &mut v_basis,
            &mut v_scratch,
            &mut h_mat,
            &mut step,
            n,
            m,
            nev,
            &mut locked,
            beta_m,
            h_norm,
            shift_invert,
            false,
            options.tol,
            &mut rng,
        )?
        else {
            restarts += 1;
            break;
        };

        start_step = next_start;
        restarts += 1;
    }

    Ok(RawSideEigen {
        eigenvalues: best_eigs,
        eigenvectors: best_vecs,
        residuals: best_res,
        converged: best_converged,
        restarts,
    })
}

type AlignedLeftEigenvectors<R> = (Mat<Complex<R>>, Vec<R>, usize);

/// Pair left eigenpairs `(μ_l, u_l)` of `Aᴴ` (where `μ_l ≈ conj(λ_j)`) against right eigenpairs
/// `(λ_j, v_j)` of `A`, aligning columns and recomputing true adjoint residuals against `conj(λ_j)`.
fn align_left_eigenvectors<T, G>(
    n: usize,
    right_eigs: &[Complex<T::Real>],
    right_vecs: &Mat<Complex<T::Real>>,
    left_raw: &RawSideEigen<T::Real>,
    rmatvec: &mut G,
    tol: T::Real,
) -> Result<AlignedLeftEigenvectors<T::Real>, SolveError>
where
    T: KernelScalar,
    G: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
{
    let k = right_eigs.len();
    let k_left = left_raw.eigenvalues.len();
    let mut used = vec![false; k_left];
    let mut aligned_vecs = Mat::zeros(n, k);
    let mut aligned_res = Vec::with_capacity(k);
    let mut converged_left = 0usize;
    let mut u_col = vec![Complex::<T::Real>::ZERO; n];

    for (j, &lambda) in right_eigs.iter().enumerate() {
        let target = lambda.conj();
        let mut best_idx = None;
        let mut best_dist = T::Real::MAX;
        let mut best_overlap = T::Real::ZERO;

        for (l, &mu) in left_raw.eigenvalues.iter().enumerate() {
            if used[l] {
                continue;
            }

            let dist = (mu - target).abs();

            // Compute biorthogonality overlap `|u_lᴴ v_j|` to break ties on clustered eigenvalues.
            let mut dot = Complex::<T::Real>::ZERO;
            for r in 0..n {
                dot = Arithmetic::mul_add(
                    left_raw.eigenvectors[(r, l)].conj(),
                    right_vecs[(r, j)],
                    dot,
                );
            }
            let overlap = dot.abs();

            let tie_tol = target.abs().max(T::Real::ONE) * T::Real::from_f64(1e-7);
            let better = if best_idx.is_none() {
                true
            } else if dist <= tie_tol && best_dist <= tie_tol {
                overlap > best_overlap
            } else {
                dist < best_dist
            };

            if better {
                best_idx = Some(l);
                best_dist = dist;
                best_overlap = overlap;
            }
        }

        let Some(chosen) = best_idx else {
            aligned_res.push(T::Real::MAX);
            continue;
        };

        used[chosen] = true;

        for (r, slot) in u_col.iter_mut().enumerate() {
            let val = left_raw.eigenvectors[(r, chosen)];
            *slot = val;
            aligned_vecs[(r, j)] = val;
        }

        let res = eval_complex_residual_fn(rmatvec, &u_col, target)?;
        aligned_res.push(res);

        if res <= tol * lambda.abs().max(T::Real::ONE) {
            converged_left += 1;
        }
    }

    Ok((aligned_vecs, aligned_res, converged_left))
}

impl KrylovSchur {
    /// Compute `options.nev` eigenpairs using matrix-free `matvec(v)` and optional adjoint /
    /// transpose `rmatvec(w)` (`w -> Aᴴ w`, or `Aᵀ w` for real matrices).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `dim == 0`, options are invalid, execution is cancelled, a
    /// non-finite vector is produced, or either callback returns an error.
    pub fn solve_with_closures<T, F, G>(
        dim: usize,
        mut matvec: F,
        rmatvec: Option<G>,
        options: KrylovSchurOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<KrylovSchurResult<T>, SolveError>
    where
        T: KernelScalar,
        F: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
        G: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
    {
        let right = run_single_side_krylov_schur(
            dim,
            &mut matvec,
            options.nev,
            options,
            false,
            0x7c3e_29a1_8b45_d617,
            exec,
        )?;

        if let Some(mut r_fn) = rmatvec {
            let mut left_opts = options;
            left_opts.shift = options.shift.map(|s| s.conj());

            let extra_nev =
                if options.nev + 2 <= dim && (options.ncv == 0 || options.ncv > options.nev + 2) {
                    options.nev + 2
                } else {
                    options.nev
                };
            left_opts.nev = extra_nev;

            let left_raw = run_single_side_krylov_schur(
                dim,
                &mut r_fn,
                extra_nev,
                left_opts,
                false,
                0x3b1f_94c2_61a0_e853,
                exec,
            )?;

            let (left_vecs, left_res, converged_left) = align_left_eigenvectors(
                dim,
                &right.eigenvalues,
                &right.eigenvectors,
                &left_raw,
                &mut r_fn,
                options.tol,
            )?;

            Ok(KrylovSchurResult {
                eigenvalues: right.eigenvalues,
                right_eigenvectors: right.eigenvectors,
                left_eigenvectors: Some(left_vecs),
                right_residuals: right.residuals,
                left_residuals: left_res,
                converged_right: right.converged,
                converged_left,
                restarts_right: right.restarts,
                restarts_left: left_raw.restarts,
            })
        } else {
            Ok(KrylovSchurResult {
                eigenvalues: right.eigenvalues,
                right_eigenvectors: right.eigenvectors,
                left_eigenvectors: None,
                right_residuals: right.residuals,
                left_residuals: Vec::new(),
                converged_right: right.converged,
                converged_left: 0,
                restarts_right: right.restarts,
                restarts_left: 0,
            })
        }
    }

    /// Compute `options.nev` eigenvalues together with both right eigenvectors (`A v = λ v`) and
    /// left eigenvectors (`uᴴ A = λ uᴴ`) using matrix-free `matvec` and `rmatvec`.
    ///
    /// # Errors
    ///
    /// Propagates [`SolveError`] from [`Self::solve_with_closures`].
    pub fn solve_right_and_left<T, F, G>(
        dim: usize,
        matvec: F,
        rmatvec: G,
        options: KrylovSchurOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<KrylovSchurResult<T>, SolveError>
    where
        T: KernelScalar,
        F: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
        G: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
    {
        Self::solve_with_closures(dim, matvec, Some(rmatvec), options, exec)
    }

    /// Compute `options.nev` eigenvalues closest to shift `sigma` together with right and left
    /// eigenvectors using shift-invert Krylov–Schur on `(A - σ I)⁻¹` and `(A - σ I)⁻ᴴ`.
    ///
    /// Transforms shift-invert eigenvalues `μ` back via `λ = σ + 1 / μ` and verifies true
    /// residuals `||A v - λ v||_2` and `||Aᴴ u - conj(λ) u||_2` directly against `matvec` and
    /// `rmatvec`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `sigma` is non-finite, `dim == 0`, options are invalid, execution
    /// is cancelled, a shift-invert eigenvalue is zero, or any callback returns an error.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_shift_invert<T, F, G, FI, GI>(
        dim: usize,
        mut matvec: F,
        mut rmatvec: G,
        mut shift_inv_matvec: FI,
        mut shift_inv_rmatvec: GI,
        sigma: Complex<T::Real>,
        options: KrylovSchurOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<KrylovSchurResult<T>, SolveError>
    where
        T: KernelScalar,
        F: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
        G: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
        FI: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
        GI: FnMut(&[T], &mut [T]) -> Result<(), SolveError>,
    {
        if !sigma.is_finite() {
            return Err(SolveError::NonFinite);
        }

        let si_opts = KrylovSchurOptions {
            nev: options.nev,
            ncv: options.ncv,
            max_restarts: options.max_restarts,
            tol: options.tol,
            which: EigenWhich::LargestMagnitude,
            shift: None,
        };

        let right_si = run_single_side_krylov_schur(
            dim,
            &mut shift_inv_matvec,
            options.nev,
            si_opts,
            true,
            0x5a4c_7219_d3e8_4011,
            exec,
        )?;

        let k = right_si.eigenvalues.len();
        let mut eigenvalues = Vec::with_capacity(k);
        let mut right_res = Vec::with_capacity(k);
        let mut converged_right = 0usize;
        let mut v_col = vec![Complex::<T::Real>::ZERO; dim];

        for (j, &mu) in right_si.eigenvalues.iter().enumerate() {
            if mu == Complex::<T::Real>::ZERO {
                return Err(SolveError::OutOfRange);
            }

            let inv_mu = KernelScalar::div_fast(Complex::<T::Real>::ONE, mu);
            let lambda = sigma + inv_mu;
            eigenvalues.push(lambda);

            for (r, slot) in v_col.iter_mut().enumerate() {
                *slot = right_si.eigenvectors[(r, j)];
            }

            let res = eval_complex_residual_fn(&mut matvec, &v_col, lambda)?;
            right_res.push(res);

            if res <= options.tol * lambda.abs().max(T::Real::ONE) {
                converged_right += 1;
            }
        }

        let extra_nev =
            if options.nev + 2 <= dim && (options.ncv == 0 || options.ncv > options.nev + 2) {
                options.nev + 2
            } else {
                options.nev
            };
        let mut left_si_opts = si_opts;
        left_si_opts.nev = extra_nev;

        let mut left_si = run_single_side_krylov_schur(
            dim,
            &mut shift_inv_rmatvec,
            extra_nev,
            left_si_opts,
            true,
            0x91e4_28b7_0a6f_3c25,
            exec,
        )?;

        // Map adjoint shift-invert eigenvalues `ν` of `(Aᴴ - conj(σ) I)⁻¹` back to `conj(σ) + 1/ν`.
        let sigma_conj = sigma.conj();
        for mu in &mut left_si.eigenvalues {
            if *mu == Complex::<T::Real>::ZERO {
                return Err(SolveError::OutOfRange);
            }
            *mu = sigma_conj + KernelScalar::div_fast(Complex::<T::Real>::ONE, *mu);
        }

        let (left_vecs, left_res, converged_left) = align_left_eigenvectors(
            dim,
            &eigenvalues,
            &right_si.eigenvectors,
            &left_si,
            &mut rmatvec,
            options.tol,
        )?;

        Ok(KrylovSchurResult {
            eigenvalues,
            right_eigenvectors: right_si.eigenvectors,
            left_eigenvectors: Some(left_vecs),
            right_residuals: right_res,
            left_residuals: left_res,
            converged_right,
            converged_left,
            restarts_right: right_si.restarts,
            restarts_left: left_si.restarts,
        })
    }

    /// Compute `options.nev` eigenpairs of any square [`LinOp<T>`] `op`, optionally computing
    /// left eigenvectors via `op.apply_trans(ConjTrans::ConjTrans, ...)`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `op` is not square, or propagates [`SolveError`] from
    /// [`Self::solve_with_closures`].
    pub fn solve_op<T, A>(
        op: &A,
        compute_left: bool,
        options: KrylovSchurOptions<T::Real>,
        exec: Executor<'_>,
    ) -> Result<KrylovSchurResult<T>, SolveError>
    where
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
    {
        if op.nrows() != op.ncols() {
            return Err(SolveError::NonSquare);
        }

        let dim = op.nrows();
        let mut buf_f = MemBuffer::new(op.apply_scratch_req(exec));

        let matvec = |v: &[T], out: &mut [T]| -> Result<(), SolveError> {
            op.apply(
                VectorView::from_slice(v),
                VectorViewMut::from_slice(out),
                Accum::Replace,
                T::ONE,
                exec,
                MemStack::new(&mut buf_f),
            )
        };

        if compute_left {
            let mut buf_r = MemBuffer::new(op.apply_scratch_req(exec));
            let rmatvec = |w: &[T], out: &mut [T]| -> Result<(), SolveError> {
                op.apply_trans(
                    ConjTrans::ConjTrans,
                    VectorView::from_slice(w),
                    VectorViewMut::from_slice(out),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    MemStack::new(&mut buf_r),
                )
            };

            Self::solve_with_closures(dim, matvec, Some(rmatvec), options, exec)
        } else {
            Self::solve_with_closures::<T, _, fn(&[T], &mut [T]) -> Result<(), SolveError>>(
                dim, matvec, None, options, exec,
            )
        }
    }
}
