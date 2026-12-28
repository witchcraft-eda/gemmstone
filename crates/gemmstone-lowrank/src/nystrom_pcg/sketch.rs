use super::factor::NystromFactor;
use super::options::NystromPcgOptions;
use super::solver::NystromPcg;
use crate::rng::DeterministicRng;
use alloc::vec::Vec;
use gemmstone_core::{
    Accum, Conj, ConjTrans, Diag, Elementary, Executor, Float, KernelScalar, LinOp, MatrixView,
    MemBuffer, MemStack, OpSide, ShapeError, Side, SolveError, Zero,
};
use gemmstone_dense::{Cholesky, Qr, Svd, SvdJob};
use gemmstone_kernels::panel::axpy_contiguous;
use gemmstone_kernels::{gemm_conj, gemm_scratch_req, trsm, trsm_scratch_req};
use gemmstone_matrix::Mat;

/// Incremental randomized sketch state `(Ω, Y = K Ω)` preserved across both internal tail-ratio
/// doubling and outer CG rank-doubling retries so previously sketched columns are never recomputed.
pub(super) struct IncrementalSketchState<T: KernelScalar> {
    n: usize,
    inv_sqrt_n: T::Real,
    rng: DeterministicRng,
    omega: Mat<T>,
    y: Mat<T>,
}

impl<T: KernelScalar> IncrementalSketchState<T> {
    pub(super) fn new(n: usize, seed: u64) -> Result<Self, SolveError> {
        let inv_sqrt_n = if n > 0 {
            T::Real::from_f64(1.0 / Elementary::sqrt(n as f64))
        } else {
            T::Real::ZERO
        };

        Ok(Self {
            n,
            inv_sqrt_n,
            rng: DeterministicRng::new(seed),
            omega: Mat::try_zeros(n, 0)?,
            y: Mat::try_zeros(n, 0)?,
        })
    }

    pub(super) fn fit_from_rank<O: LinOp<T> + ?Sized>(
        &mut self,
        op: &O,
        mu: T::Real,
        start_rank: usize,
        options: NystromPcgOptions,
        exec: Executor<'_>,
    ) -> Result<NystromPcg<T>, SolveError> {
        let n = self.n;

        if n == 0 || start_rank == 0 {
            return Ok(NystromPcg {
                approx: NystromFactor {
                    eigenvectors: Mat::try_zeros(n, 0)?,
                    eigenvalues: Vec::new(),
                },
                mu,
                tail_lambda: T::Real::ZERO,
                scales: Vec::new(),
                options,
                sketch_rank_used: 0,
            });
        }

        let max_rank = if options.adaptive_rank_doubling {
            options.max_sketch_rank.min(n)
        } else {
            start_rank.min(n)
        };

        let mut rank = start_rank.min(n);
        let mu_f64 = mu.to_f64();

        loop {
            exec.check_cancelled()?;

            let target_cols = rank.saturating_add(options.oversampling).min(n);

            if target_cols > self.omega.ncols() {
                let delta = target_cols - self.omega.ncols();
                let omega_delta =
                    draw_scaled_gaussian::<T>(&mut self.rng, n, delta, self.inv_sqrt_n)?;
                let y_delta = apply_sketch_block(op, omega_delta.view(), exec)?;

                let prev_omega = core::mem::replace(&mut self.omega, Mat::zeros(0, 0));
                let prev_y = core::mem::replace(&mut self.y, Mat::zeros(0, 0));
                self.omega = append_columns(prev_omega, omega_delta)?;
                self.y = append_columns(prev_y, y_delta)?;

                // Orthonormalize `omega` and apply the matching right transform to `y` so
                // `Y = K * Omega` holds identically without re-applying `K` to earlier columns.
                orthonormalize_sketch_pair(&mut self.omega, &mut self.y, op, exec)?;
            }

            let approx = finish_stabilized_nystrom(
                self.omega.view(),
                self.y.view(),
                rank,
                options.shift,
                exec,
            )?;

            let retained = approx.rank();
            let tail_lambda = if retained > 0 && retained == rank {
                approx.eigenvalues()[retained - 1]
            } else {
                T::Real::ZERO
            };

            let tail_ratio = if retained < n {
                tail_lambda.to_f64() / mu_f64
            } else {
                0.0
            };

            if options.adaptive_rank_doubling
                && rank < max_rank
                && retained == rank
                && retained < n
                && tail_ratio > options.max_tail_ratio
            {
                let next_rank = rank.saturating_mul(2).min(max_rank);

                if next_rank > rank {
                    rank = next_rank;
                    continue;
                }
            }

            let scales = build_ftu_scales::<T>(approx.eigenvalues(), tail_lambda, mu)?;

            return Ok(NystromPcg {
                approx,
                mu,
                tail_lambda,
                scales,
                options,
                sketch_rank_used: rank,
            });
        }
    }
}

fn draw_scaled_gaussian<T: KernelScalar>(
    rng: &mut DeterministicRng,
    nrows: usize,
    ncols: usize,
    scale: T::Real,
) -> Result<Mat<T>, SolveError> {
    let mat = Mat::try_from_fn(nrows, ncols, |_, _| rng.next_gaussian::<T>().scale(scale))?;

    Ok(mat)
}

fn apply_sketch_block<T: KernelScalar, O: LinOp<T> + ?Sized>(
    op: &O,
    omega: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let n = op.nrows();
    let l = omega.ncols();
    let mut y = Mat::try_zeros(n, l)?;

    if n == 0 || l == 0 {
        return Ok(y);
    }

    let req = op.apply_block_scratch_req(ConjTrans::NoTrans, l, exec);
    let mut buf = MemBuffer::new(req);

    op.apply_block(
        ConjTrans::NoTrans,
        omega,
        y.view_mut(),
        Accum::Replace,
        T::ONE,
        exec,
        MemStack::new(&mut buf),
    )?;

    Ok(y)
}

fn append_columns<T: KernelScalar>(left: Mat<T>, right: Mat<T>) -> Result<Mat<T>, SolveError> {
    let n = left.nrows();
    let c1 = left.ncols();
    let c2 = right.ncols();

    if c1 == 0 {
        return Ok(right);
    }

    if c2 == 0 {
        return Ok(left);
    }

    let mut out = Mat::try_zeros(n, c1 + c2)?;

    for j in 0..c1 {
        let src = left.view().column(j)?;
        let mut dst = out.view_mut().into_column(j)?;

        if let (Some(s), Some(d)) = (src.as_slice(), dst.as_mut_slice()) {
            d.copy_from_slice(s);
        } else {
            for i in 0..n {
                dst[i] = src[i];
            }
        }
    }

    for j in 0..c2 {
        let src = right.view().column(j)?;
        let mut dst = out.view_mut().into_column(c1 + j)?;

        if let (Some(s), Some(d)) = (src.as_slice(), dst.as_mut_slice()) {
            d.copy_from_slice(s);
        } else {
            for i in 0..n {
                dst[i] = src[i];
            }
        }
    }

    Ok(out)
}

/// Orthonormalize `omega` in place (`omega <- omega * R⁻¹`) and apply the exact same right
/// triangular transform to `y` (`y <- y * R⁻¹`) so `y == K * omega` is preserved without
/// re-multiplying `K`. Uses 1-2 passes of BLAS-3 CholeskyQR with automatic Householder QR fallback
/// when `omega` is nearly square or ill-conditioned.
fn orthonormalize_sketch_pair<T: KernelScalar, O: LinOp<T> + ?Sized>(
    omega: &mut Mat<T>,
    y: &mut Mat<T>,
    op: &O,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let (n, l) = omega.shape();

    if n == 0 || l == 0 {
        return Ok(());
    }

    if l <= n / 2 {
        let mut well_conditioned = true;

        for pass in 0..2 {
            let mut gram = gemm_alloc_exec(
                omega.view(),
                ConjTrans::ConjTrans,
                omega.view(),
                ConjTrans::NoTrans,
                T::ONE,
                exec,
            )?;

            symmetrize_hermitian_in_place(&mut gram);

            let chol_req = Cholesky::<T>::factor_scratch_req(l, exec);
            let mut chol_buf = MemBuffer::new(chol_req);

            let Ok(chol) = Cholesky::factor(gram.view(), Side::Lower, exec, &mut chol_buf) else {
                well_conditioned = false;
                break;
            };

            let ratio = cholesky_diag_ratio(chol.factors());

            if !ratio.is_finite() || ratio < 1e-3 {
                well_conditioned = false;
                break;
            }

            let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, exec);
            let mut trsm_buf = MemBuffer::new(trsm_req);

            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                chol.factors(),
                omega.view_mut(),
                exec,
                MemStack::new(&mut trsm_buf),
            )?;
            trsm(
                OpSide::Right,
                Side::Lower,
                Diag::NonUnit,
                ConjTrans::ConjTrans,
                chol.factors(),
                y.view_mut(),
                exec,
                MemStack::new(&mut trsm_buf),
            )?;

            if pass == 0 && ratio >= 0.25 {
                // Single pass on a well-conditioned Gaussian sketch already achieves
                // `||Q^H Q - I|| <= O(eps * cond^2) <= 16 * eps`.
                return Ok(());
            }

            if pass == 1 && ratio < 0.5 {
                well_conditioned = false;
                break;
            }
        }

        if well_conditioned {
            return Ok(());
        }
    }

    // Householder QR fallback for nearly square (`l > n / 2`) or ill-conditioned sketches.
    let q = thin_qr_q_exec(omega.view(), exec)?;
    let y_q = apply_sketch_block(op, q.view(), exec)?;
    *omega = q;
    *y = y_q;

    Ok(())
}

fn finish_stabilized_nystrom<T: KernelScalar>(
    omega: MatrixView<'_, T>,
    y: MatrixView<'_, T>,
    target_rank: usize,
    shift: Option<f64>,
    exec: Executor<'_>,
) -> Result<NystromFactor<T>, SolveError> {
    let (n, l) = y.shape();
    let y_norm = matrix_norm_frobenius_f64(y);

    if !y_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }

    if y_norm == 0.0 || target_rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues: Vec::new(),
        });
    }

    let eps = T::Real::EPSILON.to_f64();
    let mut nu = shift.unwrap_or(eps * y_norm);
    let (chol, mut z) = factor_shifted_gram_exec(omega, y, y_norm, &mut nu, exec)?;

    let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, exec);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    trsm(
        OpSide::Right,
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::ConjTrans,
        chol.factors(),
        z.view_mut(),
        exec,
        MemStack::new(&mut trsm_buf),
    )?;

    fast_tall_nystrom_svd(z, target_rank, nu, exec)
}

fn factor_shifted_gram_exec<T: KernelScalar>(
    omega: MatrixView<'_, T>,
    y: MatrixView<'_, T>,
    y_norm: f64,
    nu: &mut f64,
    exec: Executor<'_>,
) -> Result<(Cholesky<T>, Mat<T>), SolveError> {
    let (_n, l) = y.shape();
    let eps = T::Real::EPSILON.to_f64();
    let min_step = (eps * y_norm).max(T::Real::MIN_POSITIVE.to_f64() * 1024.0);
    let chol_req = Cholesky::<T>::factor_scratch_req(l, exec);
    let mut chol_buf = MemBuffer::new(chol_req);

    for attempt in 0..12 {
        exec.check_cancelled()?;

        let nu_real = T::Real::from_f64(*nu);
        let y_nu = add_scaled_matrix(y, omega, nu_real)?;

        let mut b = gemm_alloc_exec(
            omega,
            ConjTrans::ConjTrans,
            y_nu.view(),
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?;

        symmetrize_hermitian_in_place(&mut b);

        match Cholesky::factor(b.view(), Side::Lower, exec, &mut chol_buf) {
            Ok(chol) => return Ok((chol, y_nu)),
            Err(SolveError::Numeric(gemmstone_core::NumericError::NotPositiveDefinite {
                pivot,
            })) => {
                if attempt == 11 {
                    return Err(SolveError::not_positive_definite(pivot));
                }

                *nu = if *nu <= 0.0 {
                    min_step
                } else {
                    (*nu * 10.0).max(min_step)
                };
            }
            Err(err) => return Err(err),
        }
    }

    Err(SolveError::not_positive_definite(0))
}

/// Fast backward-stable thin SVD of tall-skinny `Z ∈ F^{n × l}` for stabilized Nyström:
///
/// - For small or nearly square shapes (`n <= 2 * l` or `l <= 16`), computes `Svd::compute`
///   directly.
/// - For tall-skinny shapes (`n > 2 * l` and `l > 16`), computes `Z = Q * R` via BLAS-3
///   Shifted-CholeskyQR2/3 (falling back seamlessly to blocked Householder `Qr` if `Z` is
///   numerically rank-deficient), runs `Svd::compute` on the tiny `l × l` matrix `R`, and
///   forms `U = Q * U_R[:, 0..r]` in a single BLAS-3 GEMM.
fn fast_tall_nystrom_svd<T: KernelScalar>(
    z: Mat<T>,
    target_rank: usize,
    nu: f64,
    exec: Executor<'_>,
) -> Result<NystromFactor<T>, SolveError> {
    let (n, l) = z.shape();

    if n == 0 || l == 0 || target_rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues: Vec::new(),
        });
    }

    if n <= l.saturating_mul(2) || l <= 16 {
        let req = Svd::<T>::compute_scratch_req(n, l, SvdJob::Thin, exec);
        let mut buf = MemBuffer::new(req);
        let svd = Svd::compute(z.view(), SvdJob::Thin, exec, &mut buf)?;

        return extract_nystrom_from_svd(svd.u(), svd.singular_values(), target_rank, nu);
    }

    if let Some((q, r_mat)) = try_cholesky_qr_tall(z.view(), exec)? {
        let req = Svd::<T>::compute_scratch_req(l, l, SvdJob::Thin, exec);
        let mut buf = MemBuffer::new(req);
        let svd_r = Svd::compute(r_mat.view(), SvdJob::Thin, exec, &mut buf)?;
        let eigenvalues =
            extract_nystrom_eigenvalues::<T>(svd_r.singular_values(), target_rank, nu);
        let rank = eigenvalues.len();

        if rank == 0 {
            return Ok(NystromFactor {
                eigenvectors: Mat::try_zeros(n, 0)?,
                eigenvalues,
            });
        }

        let u_r = svd_r.u().slice(0..l, 0..rank)?;
        let eigenvectors = gemm_alloc_exec(
            q.view(),
            ConjTrans::NoTrans,
            u_r,
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?;

        return Ok(NystromFactor {
            eigenvectors,
            eigenvalues,
        });
    }

    // Householder R-SVD fallback (always succeeds even for rank-deficient `Z`).
    let qr_req = Qr::<T>::factor_scratch_req(n, l, exec);
    let mut qr_buf = MemBuffer::new(qr_req);
    let qr = Qr::factor(z.view(), exec, &mut qr_buf)?;
    let factors = qr.factors();
    let mut r_mat = Mat::try_zeros(l, l)?;

    for col in 0..l {
        for row in 0..=col {
            r_mat[(row, col)] = factors[(row, col)];
        }
    }

    let svd_req = Svd::<T>::compute_scratch_req(l, l, SvdJob::Thin, exec);
    let mut svd_buf = MemBuffer::new(svd_req);
    let svd_r = Svd::compute(r_mat.view(), SvdJob::Thin, exec, &mut svd_buf)?;
    let eigenvalues = extract_nystrom_eigenvalues::<T>(svd_r.singular_values(), target_rank, nu);
    let rank = eigenvalues.len();

    if rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues,
        });
    }

    let mut u_out = Mat::try_zeros(n, rank)?;
    let u_r = svd_r.u();

    for col in 0..rank {
        for row in 0..l {
            u_out[(row, col)] = u_r[(row, col)];
        }
    }

    let apply_req = Qr::<T>::solve_scratch_req(n, l, rank, exec);
    let mut apply_buf = MemBuffer::new(apply_req);

    qr.apply_q_in_place(u_out.view_mut(), exec, MemStack::new(&mut apply_buf))?;

    Ok(NystromFactor {
        eigenvectors: u_out,
        eigenvalues,
    })
}

type ThinQrPair<T> = (Mat<T>, Mat<T>);

/// Attempt BLAS-3 Shifted-CholeskyQR2/3 factorization `Z = Q * R` (`Q^H Q = I` to machine
/// precision, `R = Q^H Z`). Returns `Ok(None)` to trigger Householder QR fallback if `Z` is
/// numerically rank-deficient.
fn try_cholesky_qr_tall<T: KernelScalar>(
    z: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Option<ThinQrPair<T>>, SolveError> {
    let (n, l) = z.shape();
    let chol_req = Cholesky::<T>::factor_scratch_req(l, exec);
    let mut chol_buf = MemBuffer::new(chol_req);
    let trsm_req = trsm_scratch_req::<T>(OpSide::Right, n, l, exec);
    let mut trsm_buf = MemBuffer::new(trsm_req);

    let mut q = Mat::try_from_view(z)?;
    let mut g1 = gemm_alloc_exec(
        q.view(),
        ConjTrans::ConjTrans,
        q.view(),
        ConjTrans::NoTrans,
        T::ONE,
        exec,
    )?;

    symmetrize_hermitian_in_place(&mut g1);

    let mut shifted = false;
    let chol1 = match Cholesky::factor(g1.view(), Side::Lower, exec, &mut chol_buf) {
        Ok(c) => c,
        Err(SolveError::Numeric(gemmstone_core::NumericError::NotPositiveDefinite { .. })) => {
            // Shifted CholeskyQR3 preconditioning pass (Fukaya et al. 2020).
            let z_norm = matrix_norm_frobenius_f64(z);

            if !z_norm.is_finite() || z_norm == 0.0 {
                return Ok(None);
            }

            let shift = 11.0 * T::Real::EPSILON.to_f64() * (z_norm * z_norm);

            if !shift.is_finite() || shift <= 0.0 {
                return Ok(None);
            }

            let shift_t = T::from_real(T::Real::from_f64(shift));

            for i in 0..l {
                g1[(i, i)] += shift_t;
            }

            let Ok(c) = Cholesky::factor(g1.view(), Side::Lower, exec, &mut chol_buf) else {
                return Ok(None);
            };

            shifted = true;
            c
        }
        Err(err) => return Err(err),
    };

    trsm(
        OpSide::Right,
        Side::Lower,
        Diag::NonUnit,
        ConjTrans::ConjTrans,
        chol1.factors(),
        q.view_mut(),
        exec,
        MemStack::new(&mut trsm_buf),
    )?;

    // Pass 2 (and Pass 3 when Pass 1 was shifted or Pass 2 still saw moderate non-orthogonality).
    let mut fast_r: Option<Mat<T>> = None;

    for pass in 0..2 {
        let mut g = gemm_alloc_exec(
            q.view(),
            ConjTrans::ConjTrans,
            q.view(),
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?;

        symmetrize_hermitian_in_place(&mut g);

        let Ok(chol) = Cholesky::factor(g.view(), Side::Lower, exec, &mut chol_buf) else {
            return Ok(None);
        };

        let ratio = cholesky_diag_ratio(chol.factors());

        trsm(
            OpSide::Right,
            Side::Lower,
            Diag::NonUnit,
            ConjTrans::ConjTrans,
            chol.factors(),
            q.view_mut(),
            exec,
            MemStack::new(&mut trsm_buf),
        )?;

        if pass == 0 && !shifted && ratio >= 0.5 {
            // `Q = Z * L1^{-H} * L2^{-H}` => `Z = Q * (L2^H * L1^H)` with exact upper-triangular R.
            let l1 = copy_lower_triangle(chol1.factors())?;
            let l2 = copy_lower_triangle(chol.factors())?;
            let r_prod = gemm_alloc_exec(
                l2.view(),
                ConjTrans::ConjTrans,
                l1.view(),
                ConjTrans::ConjTrans,
                T::ONE,
                exec,
            )?;

            fast_r = Some(r_prod);
            break;
        }

        if pass == 1 && ratio < 0.9 {
            // Still not orthogonally converged — fall back to Householder QR.
            return Ok(None);
        }
    }

    let r_mat = match fast_r {
        Some(r) => r,
        None => gemm_alloc_exec(
            q.view(),
            ConjTrans::ConjTrans,
            z,
            ConjTrans::NoTrans,
            T::ONE,
            exec,
        )?,
    };

    Ok(Some((q, r_mat)))
}

fn extract_nystrom_eigenvalues<T: KernelScalar>(
    singular_values: &[T::Real],
    target_rank: usize,
    nu: f64,
) -> Vec<T::Real> {
    let k_max = target_rank.min(singular_values.len());
    let mut eigenvalues = Vec::with_capacity(k_max);

    for &s in &singular_values[..k_max] {
        let s_f64 = s.to_f64();
        let lam = (s_f64 * s_f64 - nu).max(0.0);

        if lam > 0.0 {
            eigenvalues.push(T::Real::from_f64(lam));
        } else {
            break;
        }
    }

    eigenvalues
}

fn extract_nystrom_from_svd<T: KernelScalar>(
    u_full: MatrixView<'_, T>,
    singular_values: &[T::Real],
    target_rank: usize,
    nu: f64,
) -> Result<NystromFactor<T>, SolveError> {
    let n = u_full.nrows();
    let eigenvalues = extract_nystrom_eigenvalues::<T>(singular_values, target_rank, nu);
    let rank = eigenvalues.len();

    if rank == 0 {
        return Ok(NystromFactor {
            eigenvectors: Mat::try_zeros(n, 0)?,
            eigenvalues,
        });
    }

    let u_slice = u_full.slice(0..n, 0..rank)?;
    let eigenvectors = Mat::try_from_view(u_slice)?;

    Ok(NystromFactor {
        eigenvectors,
        eigenvalues,
    })
}

fn cholesky_diag_ratio<T: KernelScalar>(factors: MatrixView<'_, T>) -> f64 {
    let l = factors.nrows();

    if l == 0 {
        return 1.0;
    }

    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;

    for i in 0..l {
        let d = factors[(i, i)].real().to_f64();

        if !d.is_finite() || d <= 0.0 {
            return 0.0;
        }

        if d < min_d {
            min_d = d;
        }

        if d > max_d {
            max_d = d;
        }
    }

    min_d / max_d
}

fn thin_qr_q_exec<T: KernelScalar>(
    mat: MatrixView<'_, T>,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (m, n) = mat.shape();
    let k = m.min(n);

    if k == 0 {
        return Ok(Mat::try_zeros(m, 0)?);
    }

    let factor_req = Qr::<T>::factor_scratch_req(m, n, exec);
    let mut factor_buf = MemBuffer::new(factor_req);
    let qr = Qr::factor(mat, exec, &mut factor_buf)?;

    let mut q = Mat::try_zeros(m, k)?;

    for i in 0..k {
        q[(i, i)] = T::ONE;
    }

    let solve_req = Qr::<T>::solve_scratch_req(m, n, k, exec);
    let mut solve_buf = MemBuffer::new(solve_req);

    qr.apply_q_in_place(q.view_mut(), exec, MemStack::new(&mut solve_buf))?;

    Ok(q)
}

fn symmetrize_hermitian_in_place<T: KernelScalar>(mat: &mut Mat<T>) {
    let n = mat.nrows();
    let half = T::Real::from_f64(0.5);

    for i in 0..n {
        let diag = mat[(i, i)].real();
        mat[(i, i)] = T::from_real(diag);

        for j in (i + 1)..n {
            let avg = (mat[(i, j)] + mat[(j, i)].conj()).scale(half);
            mat[(i, j)] = avg;
            mat[(j, i)] = avg.conj();
        }
    }
}

pub(super) fn gemm_alloc_exec<T: KernelScalar>(
    a: MatrixView<'_, T>,
    trans_a: ConjTrans,
    b: MatrixView<'_, T>,
    trans_b: ConjTrans,
    alpha: T,
    exec: Executor<'_>,
) -> Result<Mat<T>, SolveError> {
    let (a_view, conj_a) = match trans_a {
        ConjTrans::NoTrans => (a, Conj::No),
        ConjTrans::Trans => (a.transpose(), Conj::No),
        ConjTrans::ConjTrans => (a.transpose(), Conj::Yes),
    };
    let (b_view, conj_b) = match trans_b {
        ConjTrans::NoTrans => (b, Conj::No),
        ConjTrans::Trans => (b.transpose(), Conj::No),
        ConjTrans::ConjTrans => (b.transpose(), Conj::Yes),
    };

    let m = a_view.nrows();
    let k = a_view.ncols();
    let n = b_view.ncols();

    if k != b_view.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (k, n),
            actual: b_view.shape(),
        });
    }

    let mut out = Mat::try_zeros(m, n)?;

    if m == 0 || n == 0 || k == 0 || alpha == T::ZERO {
        return Ok(out);
    }

    let req = gemm_scratch_req::<T>(m, k, n, exec);
    let mut buf = MemBuffer::new(req);

    gemm_conj(
        a_view,
        conj_a,
        b_view,
        conj_b,
        out.view_mut(),
        Accum::Replace,
        alpha,
        exec,
        MemStack::new(&mut buf),
    )?;

    Ok(out)
}

fn add_scaled_matrix<T: KernelScalar>(
    y: MatrixView<'_, T>,
    omega: MatrixView<'_, T>,
    nu: T::Real,
) -> Result<Mat<T>, SolveError> {
    let mut out = Mat::try_from_view(y)?;

    if nu == T::Real::ZERO {
        return Ok(out);
    }

    let nu_t = T::from_real(nu);

    if let (Some(src), Some(dst)) = (omega.as_col_major_slice(), out.as_col_major_slice_mut()) {
        axpy_contiguous(nu_t, src, dst)?;

        return Ok(out);
    }

    let (n, l) = y.shape();

    for j in 0..l {
        for i in 0..n {
            out[(i, j)] += omega[(i, j)].scale(nu);
        }
    }

    Ok(out)
}

fn copy_lower_triangle<T: KernelScalar>(mat: MatrixView<'_, T>) -> Result<Mat<T>, SolveError> {
    let l = mat.nrows();
    let mut out = Mat::try_zeros(l, l)?;

    for j in 0..l {
        for i in j..l {
            out[(i, j)] = mat[(i, j)];
        }
    }

    Ok(out)
}

fn build_ftu_scales<T: KernelScalar>(
    eigenvalues: &[T::Real],
    tail_lambda: T::Real,
    mu: T::Real,
) -> Result<Vec<T::Real>, SolveError> {
    let mut scales = Vec::new();
    scales.try_reserve_exact(eigenvalues.len()).map_err(|_| {
        SolveError::from(ShapeError::AllocationFailed {
            elements: eigenvalues.len(),
        })
    })?;

    let mf = mu.to_f64();
    let tf = tail_lambda.to_f64();
    let min_scale = T::Real::MIN_POSITIVE.to_f64();

    for &lam in eigenvalues {
        let lf = lam.to_f64();
        let s = ((tf + mf) / (lf + mf)).clamp(min_scale, 1.0);
        scales.push(T::Real::from_f64(s));
    }

    Ok(scales)
}

fn matrix_norm_frobenius_f64<T: KernelScalar>(mat: MatrixView<'_, T>) -> f64 {
    let mut max_abs = 0.0_f64;

    if let Some(slice) = mat
        .as_col_major_slice()
        .or_else(|| mat.as_row_major_slice())
    {
        for &x in slice {
            let a = x.abs().to_f64();

            if !a.is_finite() {
                return a;
            }

            if a > max_abs {
                max_abs = a;
            }
        }

        if max_abs == 0.0 {
            return 0.0;
        }

        let inv = 1.0 / max_abs;
        let mut sum_sq = 0.0_f64;

        for &x in slice {
            let s = x.abs().to_f64() * inv;
            sum_sq += s * s;
        }

        return max_abs * Elementary::sqrt(sum_sq);
    }

    let (m, n) = mat.shape();

    for j in 0..n {
        for i in 0..m {
            let a = mat[(i, j)].abs().to_f64();

            if !a.is_finite() {
                return a;
            }

            if a > max_abs {
                max_abs = a;
            }
        }
    }

    if max_abs == 0.0 {
        return 0.0;
    }

    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0_f64;

    for j in 0..n {
        for i in 0..m {
            let s = mat[(i, j)].abs().to_f64() * inv;
            sum_sq += s * s;
        }
    }

    max_abs * Elementary::sqrt(sum_sq)
}
