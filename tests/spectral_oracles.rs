//! In-repo Spectral Oracle test suite cross-checking matrix-free Krylov eigensolvers
//! against dense spectral decompositions (`HermitianEigen`, `GeneralizedHermitianEigen`,
//! `Schur`, `Eigen`, `Qz`, and `GeneralizedEigen`).
#![cfg(all(feature = "dense", feature = "iterative"))]
#![forbid(unsafe_code)]

use gemmstone::dense::{
    Cholesky, Eigen, GeneralizedEigen, GeneralizedHermitianEigen, HermitianEigen, Lu, Mat, Qz,
    Schur,
};
use gemmstone::execution::LANE_ALIGN;
use gemmstone::iterative::{
    EigenWhich, SparseEigenOptions, implicitly_restarted_arnoldi,
    implicitly_restarted_arnoldi_generalized, thick_restart_lanczos,
    thick_restart_lanczos_generalized,
};
use gemmstone::{
    Accum, Arithmetic, Complex32, Complex64, Elementary, Executor, Factorization, Float, Inverse,
    KernelReal, KernelScalar, LinOp, Magnitude, MatrixView, MemBuffer, MemStack, One,
    Preconditioner, Side, SolveError, StackReq, VectorView, VectorViewMut, Zero,
};

/// Deterministic SplitMix64 generator for reproducible dense test matrices.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

/// Adapts any [`Factorization<T>`] (via [`Inverse`]) into a [`LinOp<T>`] applying `F⁻¹`.
struct FactorInverseOp<'a, F> {
    inv: Inverse<'a, F>,
}

impl<'a, F> FactorInverseOp<'a, F> {
    fn new(factor: &'a F) -> Self {
        Self {
            inv: Inverse::new(factor),
        }
    }
}

impl<T: KernelScalar, F: Factorization<T>> LinOp<T> for FactorInverseOp<'_, F> {
    fn nrows(&self) -> usize {
        Preconditioner::<T>::dim(&self.inv)
    }

    fn ncols(&self) -> usize {
        Preconditioner::<T>::dim(&self.inv)
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        let n = Preconditioner::<T>::dim(&self.inv);
        let prec_req = Preconditioner::<T>::apply_scratch_req(&self.inv, exec);

        StackReq::new_aligned::<T>(n, LANE_ALIGN).and(prec_req)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        if accum == Accum::Replace && alpha == T::ONE {
            return Preconditioner::<T>::apply(&self.inv, x, y, exec, scratch);
        }

        let n = Preconditioner::<T>::dim(&self.inv);
        let (mut tmp, rest) = scratch.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        Preconditioner::<T>::apply(
            &self.inv,
            x,
            VectorViewMut::from_slice(&mut tmp),
            exec,
            rest,
        )?;

        match accum {
            Accum::Replace => {
                for (yi, &ti) in y.iter_mut().zip(tmp.iter()) {
                    *yi = KernelScalar::mul_fast(alpha, ti);
                }
            }
            Accum::Add => {
                for (yi, &ti) in y.iter_mut().zip(tmp.iter()) {
                    *yi = Arithmetic::mul_add(alpha, ti, *yi);
                }
            }
        }

        Ok(())
    }
}

/// Build a dense deterministic orthogonal (real) or unitary (complex) matrix via Householder
/// reflectors.
fn random_unitary<T: KernelScalar>(n: usize, seed: u64) -> Mat<T> {
    let mut rng = SplitMix64::new(seed);
    let mut q = Mat::<T>::identity(n);
    let two = T::Real::from_f64(2.0);
    let reflectors = n.min(16);

    for k in 0..reflectors {
        let mut u = vec![T::ZERO; n];
        let mut norm_sq = T::Real::ZERO;

        for (i, slot) in u.iter_mut().enumerate() {
            let re = T::Real::from_f64(rng.next_unit());
            let val = if T::IS_REAL {
                T::from_real(re)
            } else {
                let im = T::Real::from_f64(rng.next_unit());
                T::from_real_imag(re, im)
            };

            let boosted = if i == k { val + T::from_real(two) } else { val };
            *slot = boosted;
            norm_sq += boosted.abs_sq();
        }

        let inv_norm = KernelScalar::div_fast(T::Real::ONE, norm_sq.sqrt());
        for slot in &mut u {
            *slot = slot.scale(inv_norm);
        }

        for c in 0..n {
            let mut dot = T::ZERO;
            for (r, &ur) in u.iter().enumerate() {
                dot = Arithmetic::mul_add(ur.conj(), q[(r, c)], dot);
            }

            let coeff = dot.scale(two);
            for (r, &ur) in u.iter().enumerate() {
                q[(r, c)] = Arithmetic::mul_add(-ur, coeff, q[(r, c)]);
            }
        }
    }

    q
}

/// Construct an exact Hermitian/symmetric matrix `Q diag(spectrum) Q^H` with zero diagonal
/// imaginary parts.
fn hermitian_from_spectrum<T: KernelScalar>(q: &Mat<T>, spectrum: &[T::Real]) -> Mat<T> {
    let n = spectrum.len();
    let mut a = Mat::<T>::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let mut sum = T::ZERO;
            for (k, &lam) in spectrum.iter().enumerate() {
                let term = q[(i, k)].scale(lam);
                sum = Arithmetic::mul_add(term, q[(j, k)].conj(), sum);
            }

            if i == j {
                a[(i, i)] = T::from_real(sum.real());
            } else {
                a[(i, j)] = sum;
                a[(j, i)] = sum.conj();
            }
        }
    }

    a
}

/// Construct an exact Hermitian Gram matrix `L L^H` with zero diagonal imaginary parts.
fn hermitian_gram<T: KernelScalar>(l: &Mat<T>) -> Mat<T> {
    let n = l.nrows();
    let mut m = Mat::<T>::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let mut sum = T::ZERO;
            for k in 0..n {
                sum = Arithmetic::mul_add(l[(i, k)], l[(j, k)].conj(), sum);
            }

            if i == j {
                m[(i, i)] = T::from_real(sum.real());
            } else {
                m[(i, j)] = sum;
                m[(j, i)] = sum.conj();
            }
        }
    }

    m
}

/// Construct an exact Hermitian congruence `L C L^H` with zero diagonal imaginary parts.
fn hermitian_congruence<T: KernelScalar>(l: &Mat<T>, c: &Mat<T>) -> Mat<T> {
    let n = l.nrows();
    let lc = l * c;
    let mut out = Mat::<T>::zeros(n, n);

    for i in 0..n {
        for j in 0..=i {
            let mut sum = T::ZERO;
            for k in 0..n {
                sum = Arithmetic::mul_add(lc[(i, k)], l[(j, k)].conj(), sum);
            }

            if i == j {
                out[(i, i)] = T::from_real(sum.real());
            } else {
                out[(i, j)] = sum;
                out[(j, i)] = sum.conj();
            }
        }
    }

    out
}

/// Form `Q U Q^H` for general (non-normal) matrices `U`.
fn similarity_transform<T: KernelScalar>(q: &Mat<T>, u: &Mat<T>) -> Mat<T> {
    let n = q.nrows();
    let qu = q * u;

    Mat::from_fn(n, n, |r, c| {
        let mut sum = T::ZERO;
        for k in 0..n {
            sum = Arithmetic::mul_add(qu[(r, k)], q[(c, k)].conj(), sum);
        }
        sum
    })
}

/// Form `A - sigma * B`.
fn mat_sub_scaled<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>, sigma: T) -> Mat<T> {
    Mat::from_fn(a.nrows(), a.ncols(), |r, c| {
        Arithmetic::mul_add(-sigma, b[(r, c)], a[(r, c)])
    })
}

fn sort_real_by_which<R: KernelReal>(vals: &[R], which: EigenWhich) -> Vec<R> {
    let mut out = vals.to_vec();
    out.sort_by(|&a, &b| {
        let key_a = match which {
            EigenWhich::LargestMagnitude => -a.abs(),
            EigenWhich::SmallestMagnitude => a.abs(),
            EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -a,
            EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => a,
        };
        let key_b = match which {
            EigenWhich::LargestMagnitude => -b.abs(),
            EigenWhich::SmallestMagnitude => b.abs(),
            EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -b,
            EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => b,
        };

        key_a.partial_cmp(&key_b).expect("finite real eigenvalue")
    });

    out
}

fn sort_real_by_distance<R: KernelReal>(vals: &[R], sigma: R) -> Vec<R> {
    let mut out = vals.to_vec();
    out.sort_by(|&a, &b| {
        (a - sigma)
            .abs()
            .partial_cmp(&(b - sigma).abs())
            .expect("finite distance")
    });

    out
}

fn sort_complex_by_which(vals: &[Complex64], which: EigenWhich) -> Vec<Complex64> {
    let mut out = vals.to_vec();
    out.sort_by(|&a, &b| {
        let key_a = match which {
            EigenWhich::LargestMagnitude => -a.abs(),
            EigenWhich::SmallestMagnitude => a.abs(),
            EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -a.re,
            EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => a.re,
        };
        let key_b = match which {
            EigenWhich::LargestMagnitude => -b.abs(),
            EigenWhich::SmallestMagnitude => b.abs(),
            EigenWhich::LargestReal | EigenWhich::LargestAlgebraic => -b.re,
            EigenWhich::SmallestReal | EigenWhich::SmallestAlgebraic => b.re,
        };

        key_a
            .total_cmp(&key_b)
            .then_with(|| b.im.abs().total_cmp(&a.im.abs()))
            .then_with(|| b.im.total_cmp(&a.im))
    });

    out
}

fn sort_complex_by_distance(vals: &[Complex64], sigma: Complex64) -> Vec<Complex64> {
    let mut out = vals.to_vec();
    out.sort_by(|&a, &b| {
        (a - sigma)
            .abs()
            .total_cmp(&(b - sigma).abs())
            .then_with(|| b.im.abs().total_cmp(&a.im.abs()))
            .then_with(|| b.im.total_cmp(&a.im))
    });

    out
}

fn standard_hermitian_residual<T: KernelScalar>(
    a: &Mat<T>,
    v: MatrixView<'_, T>,
    col: usize,
    lambda: T::Real,
) -> T::Real {
    let n = a.nrows();
    let mut sum_sq = T::Real::ZERO;

    for r in 0..n {
        let mut av_r = T::ZERO;
        for c in 0..n {
            av_r = Arithmetic::mul_add(a[(r, c)], v[(c, col)], av_r);
        }

        let diff = av_r - v[(r, col)].scale(lambda);
        sum_sq += diff.abs_sq();
    }

    sum_sq.sqrt()
}

fn orthonormality_frobenius_err<T: KernelScalar>(v: MatrixView<'_, T>) -> T::Real {
    let n = v.nrows();
    let k = v.ncols();
    let mut err_sq = T::Real::ZERO;

    for i in 0..k {
        for j in 0..k {
            let mut dot = T::ZERO;
            for r in 0..n {
                dot = Arithmetic::mul_add(v[(r, i)].conj(), v[(r, j)], dot);
            }

            let expected = if i == j { T::ONE } else { T::ZERO };
            err_sq += (dot - expected).abs_sq();
        }
    }

    err_sq.sqrt()
}

fn generalized_hermitian_residual<T: KernelScalar>(
    a: &Mat<T>,
    m: &Mat<T>,
    v: MatrixView<'_, T>,
    col: usize,
    lambda: T::Real,
) -> T::Real {
    let n = a.nrows();
    let mut sum_sq = T::Real::ZERO;

    for r in 0..n {
        let mut av_r = T::ZERO;
        let mut mv_r = T::ZERO;
        for c in 0..n {
            let vc = v[(c, col)];
            av_r = Arithmetic::mul_add(a[(r, c)], vc, av_r);
            mv_r = Arithmetic::mul_add(m[(r, c)], vc, mv_r);
        }

        let diff = av_r - mv_r.scale(lambda);
        sum_sq += diff.abs_sq();
    }

    sum_sq.sqrt()
}

fn m_orthonormality_frobenius_err<T: KernelScalar>(v: MatrixView<'_, T>, m: &Mat<T>) -> T::Real {
    let n = v.nrows();
    let k = v.ncols();
    let mut mv = Mat::<T>::zeros(n, k);

    for col in 0..k {
        for r in 0..n {
            let mut sum = T::ZERO;
            for c in 0..n {
                sum = Arithmetic::mul_add(m[(r, c)], v[(c, col)], sum);
            }
            mv[(r, col)] = sum;
        }
    }

    let mut err_sq = T::Real::ZERO;
    for i in 0..k {
        for j in 0..k {
            let mut dot = T::ZERO;
            for r in 0..n {
                dot = Arithmetic::mul_add(v[(r, i)].conj(), mv[(r, j)], dot);
            }

            let expected = if i == j { T::ONE } else { T::ZERO };
            err_sq += (dot - expected).abs_sq();
        }
    }

    err_sq.sqrt()
}

fn complex_standard_residual<T: KernelScalar<Real = f64>>(
    a: &Mat<T>,
    v: MatrixView<'_, Complex64>,
    col: usize,
    lambda: Complex64,
) -> f64 {
    let n = a.nrows();
    let mut sum_sq = 0.0_f64;

    for r in 0..n {
        let mut av_r = Complex64::ZERO;
        for c in 0..n {
            let a_rc = Complex64::new(a[(r, c)].real(), a[(r, c)].imag());
            av_r = Arithmetic::mul_add(a_rc, v[(c, col)], av_r);
        }

        let diff = av_r - lambda * v[(r, col)];
        sum_sq += diff.abs_sq();
    }

    sum_sq.sqrt()
}

fn complex_generalized_residual<T: KernelScalar<Real = f64>>(
    a: &Mat<T>,
    b: &Mat<T>,
    v: MatrixView<'_, Complex64>,
    col: usize,
    lambda: Complex64,
) -> f64 {
    let n = a.nrows();
    let mut sum_sq = 0.0_f64;

    for r in 0..n {
        let mut av_r = Complex64::ZERO;
        let mut bv_r = Complex64::ZERO;
        for c in 0..n {
            let vc = v[(c, col)];
            let a_rc = Complex64::new(a[(r, c)].real(), a[(r, c)].imag());
            let b_rc = Complex64::new(b[(r, c)].real(), b[(r, c)].imag());
            av_r = Arithmetic::mul_add(a_rc, vc, av_r);
            bv_r = Arithmetic::mul_add(b_rc, vc, bv_r);
        }

        let diff = av_r - lambda * bv_r;
        sum_sq += diff.abs_sq();
    }

    sum_sq.sqrt()
}

fn commutator_frobenius_norm<T: KernelScalar<Real = f64>>(a: &Mat<T>) -> f64 {
    let n = a.nrows();
    let mut sum_sq = 0.0_f64;

    for r in 0..n {
        for c in 0..n {
            let mut aha = T::ZERO;
            let mut aah = T::ZERO;
            for k in 0..n {
                aha = Arithmetic::mul_add(a[(k, r)].conj(), a[(k, c)], aha);
                aah = Arithmetic::mul_add(a[(r, k)], a[(c, k)].conj(), aah);
            }
            sum_sq += (aha - aah).abs_sq();
        }
    }

    sum_sq.sqrt()
}

fn assert_complex_spectra_match(
    computed: &[Complex64],
    expected: &[Complex64],
    tol: f64,
    context: &str,
) {
    assert_eq!(
        computed.len(),
        expected.len(),
        "{context}: eigenvalue count mismatch"
    );

    let mut used = vec![false; expected.len()];

    for (j, &lam) in computed.iter().enumerate() {
        let mut best_idx = None;
        let mut best_dist = f64::INFINITY;

        for (i, &ref_lam) in expected.iter().enumerate() {
            if !used[i] {
                let dist = (lam - ref_lam).abs();
                if dist < best_dist {
                    best_dist = dist;
                    best_idx = Some(i);
                }
            }
        }

        let idx = best_idx.expect("unmatched reference eigenvalue");
        used[idx] = true;

        assert!(
            best_dist < tol,
            "{context}: computed eig[{j}] = {lam:?} differed from nearest oracle {:?} by {best_dist:.3e} (tol {tol:.3e})",
            expected[idx]
        );
    }
}

fn check_lanczos_vs_hermitian_oracle<T: KernelScalar>(
    label: &str,
    a: &Mat<T>,
    nev: usize,
    ncv: usize,
    solver_tol: T::Real,
    check_tol: T::Real,
) {
    let n = a.nrows();
    let mut dense_buf = MemBuffer::new(HermitianEigen::<T>::compute_scratch_req(n, Executor::Seq));
    let oracle = HermitianEigen::compute(
        a.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut dense_buf),
    )
    .expect("dense HermitianEigen::compute oracle");

    let which_targets = [
        EigenWhich::LargestAlgebraic,
        EigenWhich::SmallestAlgebraic,
        EigenWhich::LargestMagnitude,
    ];

    for which in which_targets {
        let opts = SparseEigenOptions::<T::Real>::new(nev)
            .with_ncv(ncv)
            .with_which(which)
            .with_tol(solver_tol)
            .with_max_restarts(300);

        let res = thick_restart_lanczos(&a.view(), None, opts, Executor::Seq)
            .expect("thick_restart_lanczos");

        assert!(
            res.all_converged(),
            "{label} ({which:?}): did not converge all {nev} pairs, residuals = {:?}",
            res.residuals
        );

        let ref_ordered = sort_real_by_which(oracle.eigenvalues(), which);
        for (j, (&got, &want)) in res
            .eigenvalues
            .iter()
            .zip(ref_ordered.iter().take(nev))
            .enumerate()
        {
            let err = (got - want).abs();
            assert!(
                err < check_tol,
                "{label} ({which:?}): eig[{j}] got {got:?}, oracle {want:?}, err = {err:?}"
            );

            let res_direct = standard_hermitian_residual(a, res.eigenvectors.view(), j, got);
            assert!(
                res.residuals[j] < check_tol && res_direct < check_tol,
                "{label} ({which:?}): eig[{j}] residuals reported={:?}, direct={res_direct:?}",
                res.residuals[j]
            );
        }

        let ortho_err = orthonormality_frobenius_err(res.eigenvectors.view());
        assert!(
            ortho_err < check_tol,
            "{label} ({which:?}): ||V^H V - I||_F = {ortho_err:?} exceeded {check_tol:?}"
        );
    }
}

fn check_lanczos_suite_for_scalar<T: KernelScalar>(
    type_name: &str,
    seed: u64,
    solver_tol: T::Real,
    check_tol: T::Real,
) {
    let n = 28usize;
    let q_sep = random_unitary::<T>(n, seed);
    let q_clust = random_unitary::<T>(n, seed ^ 0x55aa_1234_9876_fedc);

    // Well-separated asymmetric spectrum with distinct magnitudes across both signs.
    let mut sep_spectrum = Vec::with_capacity(n);
    for k in 0..14 {
        sep_spectrum.push(T::Real::from_f64(-7.2 + 0.5 * (k as f64)));
    }
    for k in 0..14 {
        sep_spectrum.push(T::Real::from_f64(0.55 + 0.45 * (k as f64)));
    }

    // Tightly clustered spectrum containing near-degenerate 1e-3 doublets at both ends
    // ({-6.501, -6.500} and {5.500, 5.501}) so every `EigenWhich` resolves a doublet.
    let mut clust_spectrum = Vec::with_capacity(n);
    for val in [-6.501, -6.500, -4.700, -3.900] {
        clust_spectrum.push(T::Real::from_f64(val));
    }
    for k in 0..20 {
        clust_spectrum.push(T::Real::from_f64(-3.0 + 0.3 * (k as f64)));
    }
    for val in [3.600, 4.400, 5.500, 5.501] {
        clust_spectrum.push(T::Real::from_f64(val));
    }

    let a_sep = hermitian_from_spectrum(&q_sep, &sep_spectrum);
    let a_clust = hermitian_from_spectrum(&q_clust, &clust_spectrum);

    check_lanczos_vs_hermitian_oracle(
        &format!("{type_name} well-separated"),
        &a_sep,
        4,
        16,
        solver_tol,
        check_tol,
    );
    check_lanczos_vs_hermitian_oracle(
        &format!("{type_name} clustered-doublets"),
        &a_clust,
        4,
        18,
        solver_tol,
        check_tol,
    );
}

#[test]
fn oracle_lanczos_vs_hermitian_eigen_real_and_complex() {
    check_lanczos_suite_for_scalar::<f64>("f64", 0x1001_a2b3_c4d5_e6f7, 1e-12, 1e-10);
    check_lanczos_suite_for_scalar::<f32>("f32", 0x2002_b3c4_d5e6_f708, 3e-6, 1e-4);
    check_lanczos_suite_for_scalar::<Complex64>("Complex64", 0x3003_c4d5_e6f7_0819, 1e-12, 1e-10);
    check_lanczos_suite_for_scalar::<Complex32>("Complex32", 0x4004_d5e6_f708_192a, 3e-6, 1e-4);
}

fn check_generalized_lanczos_for_scalar<T: KernelScalar>(
    type_name: &str,
    seed: u64,
    std_tol: T::Real,
    si_tol: T::Real,
    check_tol: T::Real,
) {
    let n = 24usize;
    let mut rng = SplitMix64::new(seed);

    // Build a coupled banded + dense lower-triangular factor `L` so `M = L L^H` is non-trivial
    // SPD/HPD with moderate condition number (~3-4).
    let l = Mat::<T>::from_fn(n, n, |r, c| {
        if r == c {
            T::from_real(T::Real::from_f64(1.30 + 0.04 * ((r % 5) as f64)))
        } else if r == c + 1 {
            T::from_real_imag(T::Real::from_f64(0.14), T::Real::from_f64(0.09))
        } else if r == c + 2 {
            T::from_real_imag(T::Real::from_f64(-0.05), T::Real::from_f64(0.04))
        } else if r > c + 2 {
            let re = T::Real::from_f64(0.015 * rng.next_unit());
            let im = T::Real::from_f64(0.015 * rng.next_unit());
            T::from_real_imag(re, im)
        } else {
            T::ZERO
        }
    });

    // Spectrum with a tight clustered interior group {1.93, 1.97, 2.035} around sigma = 2.0.
    let spectrum_f64 = [
        -3.2, -2.7, -2.2, -1.7, -1.2, -0.7, -0.2, 0.3, 0.8, 1.93, 1.97, 2.035, 3.1, 3.3, 3.5, 3.7,
        3.9, 4.1, 4.3, 4.5, 4.7, 4.9, 5.15, 5.4,
    ];
    let spectrum: Vec<T::Real> = spectrum_f64.iter().map(|&v| T::Real::from_f64(v)).collect();

    let q = random_unitary::<T>(n, seed ^ 0x9e37_79b9_0123_4567);
    let m = hermitian_gram(&l);
    let c_mat = hermitian_from_spectrum(&q, &spectrum);
    let a = hermitian_congruence(&l, &c_mat);

    let mut dense_buf = MemBuffer::new(GeneralizedHermitianEigen::<T>::compute_scratch_req(
        n,
        Executor::Seq,
    ));
    let oracle = GeneralizedHermitianEigen::compute(
        a.view(),
        m.view(),
        Side::Lower,
        Executor::Seq,
        MemStack::new(&mut dense_buf),
    )
    .expect("dense GeneralizedHermitianEigen::compute oracle");

    // 1. Standard mode (`shift = None`): `M⁻¹` via `Cholesky` wrapped in `Inverse` / `LinOp`.
    let chol_m = Cholesky::new(m.view(), Side::Lower).expect("Cholesky factorization of M");
    let m_inv = FactorInverseOp::new(&chol_m);
    let nev = 3usize;
    let ncv = 14usize;

    for which in [EigenWhich::SmallestAlgebraic, EigenWhich::LargestAlgebraic] {
        let opts = SparseEigenOptions::<T::Real>::new(nev)
            .with_ncv(ncv)
            .with_which(which)
            .with_tol(std_tol)
            .with_max_restarts(250);

        let res = thick_restart_lanczos_generalized(
            &a.view(),
            &m.view(),
            &m_inv,
            None,
            None,
            opts,
            Executor::Seq,
        )
        .expect("standard generalized thick_restart_lanczos");

        assert!(
            res.all_converged(),
            "{type_name} standard ({which:?}): residuals = {:?}",
            res.residuals
        );

        let ref_ordered = sort_real_by_which(oracle.eigenvalues(), which);
        for (j, (&got, &want)) in res
            .eigenvalues
            .iter()
            .zip(ref_ordered.iter().take(nev))
            .enumerate()
        {
            let err = (got - want).abs();
            assert!(
                err < check_tol,
                "{type_name} standard ({which:?}): eig[{j}] got {got:?}, oracle {want:?}, err = {err:?}"
            );

            let res_direct =
                generalized_hermitian_residual(&a, &m, res.eigenvectors.view(), j, got);
            assert!(
                res.residuals[j] < check_tol && res_direct < check_tol,
                "{type_name} standard ({which:?}): eig[{j}] res reported={:?}, direct={res_direct:?}",
                res.residuals[j]
            );
        }

        let m_ortho = m_orthonormality_frobenius_err(res.eigenvectors.view(), &m);
        assert!(
            m_ortho < check_tol,
            "{type_name} standard ({which:?}): ||V^H M V - I||_F = {m_ortho:?}"
        );
    }

    // 2. Shift-invert interior mode (`shift = Some(2.0)`): `(A - sigma M)⁻¹` via dense `Lu`.
    let sigma = T::Real::from_f64(2.0);
    let shifted = mat_sub_scaled(&a, &m, T::from_real(sigma));
    let lu_shifted = Lu::new(shifted.view()).expect("LU factorization of A - sigma M");
    let shift_inv = FactorInverseOp::new(&lu_shifted);

    let opts_si = SparseEigenOptions::<T::Real>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(si_tol)
        .with_max_restarts(250);

    let res_si = thick_restart_lanczos_generalized(
        &a.view(),
        &m.view(),
        &shift_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .expect("shift-invert generalized thick_restart_lanczos");

    assert!(
        res_si.all_converged(),
        "{type_name} shift-invert: residuals = {:?}",
        res_si.residuals
    );

    let ref_by_dist = sort_real_by_distance(oracle.eigenvalues(), sigma);
    for (j, (&got, &want)) in res_si
        .eigenvalues
        .iter()
        .zip(ref_by_dist.iter().take(nev))
        .enumerate()
    {
        let err = (got - want).abs();
        assert!(
            err < check_tol,
            "{type_name} shift-invert: eig[{j}] got {got:?}, oracle {want:?}, err = {err:?}"
        );

        let res_direct = generalized_hermitian_residual(&a, &m, res_si.eigenvectors.view(), j, got);
        assert!(
            res_si.residuals[j] < check_tol && res_direct < check_tol,
            "{type_name} shift-invert: eig[{j}] res reported={:?}, direct={res_direct:?}",
            res_si.residuals[j]
        );
    }

    let m_ortho_si = m_orthonormality_frobenius_err(res_si.eigenvectors.view(), &m);
    assert!(
        m_ortho_si < check_tol,
        "{type_name} shift-invert: ||V^H M V - I||_F = {m_ortho_si:?}"
    );
}

#[test]
fn oracle_generalized_lanczos_vs_generalized_hermitian_eigen_standard_and_shift_invert() {
    check_generalized_lanczos_for_scalar::<f64>("f64", 0x5115_a0b1_c2d3_e4f5, 1e-12, 1e-12, 1e-10);
    check_generalized_lanczos_for_scalar::<f32>("f32", 0x6226_b1c2_d3e4_f506, 1e-5, 2e-5, 1e-4);
    check_generalized_lanczos_for_scalar::<Complex64>(
        "Complex64",
        0x7337_c2d3_e4f5_0617,
        1e-12,
        1e-12,
        1e-10,
    );
    check_generalized_lanczos_for_scalar::<Complex32>(
        "Complex32",
        0x8448_d3e4_f506_1728,
        1e-5,
        2e-5,
        1e-4,
    );
}

fn check_arnoldi_vs_schur_and_eigen<T: KernelScalar<Real = f64>>(
    label: &str,
    a: &Mat<T>,
    nev: usize,
    ncv: usize,
) {
    let n = a.nrows();
    assert!(
        commutator_frobenius_norm(a) > 1.0,
        "{label}: expected genuinely non-normal matrix"
    );

    let mut schur_buf = MemBuffer::new(Schur::<T>::compute_scratch_req(n, Executor::Seq));
    let schur = Schur::compute(a.view(), Executor::Seq, MemStack::new(&mut schur_buf))
        .expect("dense Schur::compute oracle");
    let schur_eigs = schur.eigenvalues();

    let mut eig_buf = MemBuffer::new(Eigen::<T>::compute_scratch_req(n, Executor::Seq));
    let eig = Eigen::compute(a.view(), Executor::Seq, MemStack::new(&mut eig_buf))
        .expect("dense Eigen::compute oracle");
    let eig_eigs = eig.eigenvalues();

    assert_complex_spectra_match(
        &schur_eigs,
        eig_eigs,
        1e-11,
        &format!("{label} Schur vs Eigen"),
    );

    let which_targets = [
        EigenWhich::LargestMagnitude,
        EigenWhich::LargestReal,
        EigenWhich::SmallestReal,
    ];

    for which in which_targets {
        let opts = SparseEigenOptions::<f64>::new(nev)
            .with_ncv(ncv)
            .with_which(which)
            .with_tol(1e-12)
            .with_max_restarts(250);

        let res = implicitly_restarted_arnoldi(&a.view(), None, opts, Executor::Seq)
            .expect("implicitly_restarted_arnoldi");

        assert!(
            res.all_converged(),
            "{label} ({which:?}): residuals = {:?}",
            res.residuals
        );

        let ref_ordered = sort_complex_by_which(eig_eigs, which);
        assert_complex_spectra_match(
            &res.eigenvalues,
            &ref_ordered[..nev],
            1e-9,
            &format!("{label} ({which:?})"),
        );

        for (j, &lam) in res.eigenvalues.iter().enumerate() {
            let res_direct = complex_standard_residual(a, res.eigenvectors.view(), j, lam);
            assert!(
                res.residuals[j] < 1e-9 && res_direct < 1e-9,
                "{label} ({which:?}): eig[{j}] residual reported={:.3e}, direct={res_direct:.3e}",
                res.residuals[j]
            );
        }
    }
}

#[test]
fn oracle_arnoldi_vs_schur_and_eigen_real_and_complex() {
    // 1. Real non-symmetric f64 matrix with real eigenvalues, complex conjugate pairs,
    //    and non-normal upper-triangular Jordan-like coupling.
    let n_real = 28usize;
    let mut u_real = Mat::<f64>::zeros(n_real, n_real);

    u_real[(0, 0)] = 11.4;
    u_real[(1, 1)] = 8.8;
    u_real[(1, 2)] = 3.2;
    u_real[(2, 1)] = -3.2;
    u_real[(2, 2)] = 8.8;
    u_real[(3, 3)] = 7.2;
    u_real[(4, 4)] = -10.4;
    u_real[(4, 5)] = 2.4;
    u_real[(5, 4)] = -2.4;
    u_real[(5, 5)] = -10.4;
    u_real[(6, 6)] = -9.8;
    u_real[(7, 7)] = -8.2;
    u_real[(8, 8)] = 1.5;
    u_real[(8, 9)] = 4.0;
    u_real[(9, 8)] = -4.0;
    u_real[(9, 9)] = 1.5;

    for k in 0..18 {
        u_real[(10 + k, 10 + k)] = -6.0 + 0.65 * (k as f64);
    }

    for i in 0..(n_real - 1) {
        if i != 1 && i != 4 && i != 8 {
            u_real[(i, i + 1)] = 0.35;
        }
        if i + 2 < n_real {
            u_real[(i, i + 2)] = 0.15;
        }
    }

    let q_real = random_unitary::<f64>(n_real, 0x9101_abcd_ef01_2345);
    let a_real = similarity_transform(&q_real, &u_real);

    check_arnoldi_vs_schur_and_eigen("f64 non-normal", &a_real, 4, 16);

    // 2. Complex non-Hermitian Complex64 matrix with non-conjugate complex spectrum
    //    and non-normal upper-triangular coupling.
    let n_cplx = 26usize;
    let mut u_cplx = Mat::<Complex64>::zeros(n_cplx, n_cplx);

    let extreme_cplx = [
        Complex64::new(10.5, 3.2),
        Complex64::new(8.6, -4.1),
        Complex64::new(7.4, 2.3),
        Complex64::new(-11.2, 2.8),
        Complex64::new(-9.8, -3.6),
        Complex64::new(-8.1, 1.9),
    ];
    for (i, &val) in extreme_cplx.iter().enumerate() {
        u_cplx[(i, i)] = val;
    }
    for k in 0..20 {
        let re = -5.7 + 0.55 * (k as f64);
        let im = 1.6 * (0.7 * (k as f64) + 0.3).sin();
        u_cplx[(6 + k, 6 + k)] = Complex64::new(re, im);
    }

    for i in 0..(n_cplx - 1) {
        u_cplx[(i, i + 1)] = Complex64::new(0.25, -0.20);
        if i + 2 < n_cplx {
            u_cplx[(i, i + 2)] = Complex64::new(-0.10, 0.12);
        }
    }

    let q_cplx = random_unitary::<Complex64>(n_cplx, 0xa202_bcde_f012_3456);
    let a_cplx = similarity_transform(&q_cplx, &u_cplx);

    check_arnoldi_vs_schur_and_eigen("Complex64 non-Hermitian", &a_cplx, 3, 14);
}

fn check_generalized_arnoldi_vs_qz_and_geig<T: KernelScalar<Real = f64>>(
    label: &str,
    a: &Mat<T>,
    b: &Mat<T>,
    sigma: T,
    nev: usize,
    ncv: usize,
) {
    let n = a.nrows();

    let mut qz_buf = MemBuffer::new(Qz::<T>::compute_scratch_req(n, Executor::Seq));
    let qz = Qz::compute(
        a.view(),
        b.view(),
        Executor::Seq,
        MemStack::new(&mut qz_buf),
    )
    .expect("dense Qz::compute oracle");
    let qz_eigs = qz.finite_eigenvalues(1e-12);

    let mut geig_buf = MemBuffer::new(GeneralizedEigen::<T>::compute_scratch_req(n, Executor::Seq));
    let geig = GeneralizedEigen::compute(
        a.view(),
        b.view(),
        Executor::Seq,
        MemStack::new(&mut geig_buf),
    )
    .expect("dense GeneralizedEigen::compute oracle");
    let geig_eigs = geig.finite_eigenvalues(1e-12);

    assert_eq!(
        qz_eigs.len(),
        n,
        "{label}: expected {n} finite QZ eigenvalues"
    );
    assert_eq!(
        geig_eigs.len(),
        n,
        "{label}: expected {n} finite GeneralizedEigen eigenvalues"
    );
    assert_complex_spectra_match(&qz_eigs, &geig_eigs, 1e-10, &format!("{label} QZ vs GEig"));

    // 1. Standard mode (`shift = None`, `B⁻¹ A`).
    let lu_b = Lu::new(b.view()).expect("LU factorization of B");
    let b_inv = FactorInverseOp::new(&lu_b);

    for which in [EigenWhich::LargestMagnitude, EigenWhich::LargestReal] {
        let opts = SparseEigenOptions::<f64>::new(nev)
            .with_ncv(ncv)
            .with_which(which)
            .with_tol(1e-12)
            .with_max_restarts(250);

        let res = implicitly_restarted_arnoldi_generalized(
            &a.view(),
            &b.view(),
            &b_inv,
            None,
            None,
            opts,
            Executor::Seq,
        )
        .expect("standard generalized Arnoldi");

        assert!(
            res.all_converged(),
            "{label} standard ({which:?}): residuals = {:?}",
            res.residuals
        );

        let ref_ordered = sort_complex_by_which(&geig_eigs, which);
        assert_complex_spectra_match(
            &res.eigenvalues,
            &ref_ordered[..nev],
            1e-9,
            &format!("{label} standard ({which:?})"),
        );

        for (j, &lam) in res.eigenvalues.iter().enumerate() {
            let res_direct = complex_generalized_residual(a, b, res.eigenvectors.view(), j, lam);
            assert!(
                res.residuals[j] < 1e-9 && res_direct < 1e-9,
                "{label} standard ({which:?}): eig[{j}] res reported={:.3e}, direct={res_direct:.3e}",
                res.residuals[j]
            );
        }
    }

    // 2. Shift-invert interior mode (`shift = Some(sigma)`, `(A - sigma B)⁻¹ B` via `Lu`).
    let shifted = mat_sub_scaled(a, b, sigma);
    let lu_shifted = Lu::new(shifted.view()).expect("LU factorization of A - sigma B");
    let shift_inv = FactorInverseOp::new(&lu_shifted);

    let opts_si = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-12)
        .with_max_restarts(250);

    let res_si = implicitly_restarted_arnoldi_generalized(
        &a.view(),
        &b.view(),
        &shift_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .expect("shift-invert generalized Arnoldi");

    assert!(
        res_si.all_converged(),
        "{label} shift-invert: residuals = {:?}",
        res_si.residuals
    );

    let sigma_c = Complex64::new(sigma.real(), sigma.imag());
    let ref_by_dist = sort_complex_by_distance(&qz_eigs, sigma_c);
    assert_complex_spectra_match(
        &res_si.eigenvalues,
        &ref_by_dist[..nev],
        1e-9,
        &format!("{label} shift-invert"),
    );

    for (j, &lam) in res_si.eigenvalues.iter().enumerate() {
        let res_direct = complex_generalized_residual(a, b, res_si.eigenvectors.view(), j, lam);
        assert!(
            res_si.residuals[j] < 1e-9 && res_direct < 1e-9,
            "{label} shift-invert: eig[{j}] res reported={:.3e}, direct={res_direct:.3e}",
            res_si.residuals[j]
        );
    }
}

#[test]
fn oracle_generalized_arnoldi_vs_qz_and_generalized_eigen_standard_and_shift_invert() {
    // 1. Real non-symmetric f64 pencil `(A, B)` with non-symmetric `B` and mixed real +
    //    complex conjugate eigenvalues in both extreme and interior spectral regions.
    let n_real = 26usize;
    let mut rng_real = SplitMix64::new(0xb303_cdef_0123_4567);

    let b_real = Mat::<f64>::from_fn(n_real, n_real, |r, c| {
        if r == c {
            2.6 + 0.1 * ((r % 4) as f64)
        } else if c == r + 1 {
            0.45
        } else if r == c + 1 {
            -0.30
        } else if c == r + 2 {
            -0.12
        } else {
            0.025 * rng_real.next_unit()
        }
    });

    let mut u_real = Mat::<f64>::zeros(n_real, n_real);
    u_real[(0, 0)] = 10.2;
    u_real[(1, 1)] = 8.4;
    u_real[(1, 2)] = 2.6;
    u_real[(2, 1)] = -2.6;
    u_real[(2, 2)] = 8.4;
    u_real[(3, 3)] = -9.6;
    u_real[(3, 4)] = 2.2;
    u_real[(4, 3)] = -2.2;
    u_real[(4, 4)] = -9.6;
    u_real[(5, 5)] = -8.9;
    // Interior group around sigma = 2.5: complex conjugate pair 2.4 +/- 0.45i plus real 2.65.
    u_real[(6, 6)] = 2.4;
    u_real[(6, 7)] = 0.45;
    u_real[(7, 6)] = -0.45;
    u_real[(7, 7)] = 2.4;
    u_real[(8, 8)] = 2.65;

    for k in 0..12 {
        u_real[(9 + k, 9 + k)] = -6.8 + 0.68 * (k as f64);
    }
    for (k, &val) in [4.5, 5.0, 5.5, 6.0, 6.5].iter().enumerate() {
        u_real[(21 + k, 21 + k)] = val;
    }

    for i in 0..(n_real - 1) {
        if i != 1 && i != 3 && i != 6 {
            u_real[(i, i + 1)] = 0.25;
        }
        if i + 2 < n_real {
            u_real[(i, i + 2)] = -0.10;
        }
    }

    let q_real = random_unitary::<f64>(n_real, 0xc404_def0_1234_5678);
    let d_real = similarity_transform(&q_real, &u_real);
    let a_real = &b_real * &d_real;

    check_generalized_arnoldi_vs_qz_and_geig("f64 pencil", &a_real, &b_real, 2.5_f64, 3, 14);

    // 2. Complex non-Hermitian Complex64 pencil `(A, B)` with non-Hermitian `B` and
    //    both real and general complex generalized eigenvalues.
    let n_cplx = 24usize;
    let mut rng_cplx = SplitMix64::new(0xd505_ef01_2345_6789);

    let b_cplx = Mat::<Complex64>::from_fn(n_cplx, n_cplx, |r, c| {
        if r == c {
            Complex64::new(2.8 + 0.1 * ((r % 4) as f64), 0.4 - 0.1 * ((r % 3) as f64))
        } else if c == r + 1 {
            Complex64::new(0.35, -0.25)
        } else if r == c + 1 {
            Complex64::new(-0.25, 0.30)
        } else {
            Complex64::new(0.02 * rng_cplx.next_unit(), 0.02 * rng_cplx.next_unit())
        }
    });

    let mut u_cplx = Mat::<Complex64>::zeros(n_cplx, n_cplx);
    let lead_eigs = [
        Complex64::new(9.8, 0.0),
        Complex64::new(8.2, 3.4),
        Complex64::new(-10.4, -2.6),
        Complex64::new(-9.1, 3.1),
        // Interior group near sigma = 2.0 + 1.5i.
        Complex64::new(2.12, 1.42),
        Complex64::new(1.82, 1.65),
        Complex64::new(2.28, 1.80),
    ];
    for (i, &val) in lead_eigs.iter().enumerate() {
        u_cplx[(i, i)] = val;
    }

    for k in 0..11 {
        let re = -6.2 + 0.6 * (k as f64);
        let im = -1.2 + 0.45 * ((k % 4) as f64 - 1.5);
        u_cplx[(7 + k, 7 + k)] = Complex64::new(re, im);
    }
    for k in 0..6 {
        let re = 4.4 + 0.5 * (k as f64);
        let im = -1.5 + 0.35 * ((k % 3) as f64);
        u_cplx[(18 + k, 18 + k)] = Complex64::new(re, im);
    }

    for i in 0..(n_cplx - 1) {
        u_cplx[(i, i + 1)] = Complex64::new(0.20, -0.15);
        if i + 2 < n_cplx {
            u_cplx[(i, i + 2)] = Complex64::new(-0.08, 0.10);
        }
    }

    let q_cplx = random_unitary::<Complex64>(n_cplx, 0xe606_f012_3456_789a);
    let d_cplx = similarity_transform(&q_cplx, &u_cplx);
    let a_cplx = &b_cplx * &d_cplx;

    check_generalized_arnoldi_vs_qz_and_geig(
        "Complex64 pencil",
        &a_cplx,
        &b_cplx,
        Complex64::new(2.0, 1.5),
        3,
        14,
    );
}
