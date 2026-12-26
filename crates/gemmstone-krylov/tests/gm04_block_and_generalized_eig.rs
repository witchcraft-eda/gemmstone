//! Integration tests for Sprint GM04 Item 4: generalized sparse eigensolvers
//! (`thick_restart_lanczos_generalized`, `implicitly_restarted_arnoldi_generalized`) and
//! deflated block Krylov solvers (`BlockCg`, `BlockGmres`).

use gemmstone_core::{
    Accum, Arithmetic, Complex32, Complex64, ConjTrans, Elementary, Executor, Float,
    IdentityPreconditioner, KernelScalar, LinOp, Magnitude, MatrixView, MatrixViewMut, MemBuffer,
    MemStack, NumericError, Preconditioner, SolveError, VectorView, VectorViewMut, Zero,
};
use gemmstone_krylov::{
    BlockCg, BlockGmres, EigenWhich, IterativeOptions, SparseEigenOptions, StoppingNorm,
    TerminationReason, implicitly_restarted_arnoldi_generalized, thick_restart_lanczos_generalized,
};
use gemmstone_matrix::Mat;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Small dense LU factorization with partial pivoting wrapped as a [`LinOp<T>`] applying `A⁻¹`.
struct DenseLuInv<T: KernelScalar> {
    n: usize,
    lu: Vec<T>,
    piv: Vec<usize>,
}

impl<T: KernelScalar> DenseLuInv<T> {
    fn from_mat(mat: &Mat<T>) -> Self {
        let n = mat.nrows();
        assert_eq!(n, mat.ncols());

        let mut lu = vec![T::ZERO; n * n];
        for r in 0..n {
            for c in 0..n {
                lu[r * n + c] = mat[(r, c)];
            }
        }

        let mut piv: Vec<usize> = (0..n).collect();

        for k in 0..n {
            let mut p_row = k;
            let mut p_max = T::Real::ZERO;

            for r in k..n {
                let mag = lu[r * n + k].abs();
                if mag > p_max {
                    p_max = mag;
                    p_row = r;
                }
            }

            assert!(p_max > T::Real::ZERO, "singular test matrix at pivot {k}");

            if p_row != k {
                for c in 0..n {
                    lu.swap(k * n + c, p_row * n + c);
                }
                piv.swap(k, p_row);
            }

            let diag = lu[k * n + k];

            for r in (k + 1)..n {
                let factor = KernelScalar::div_fast(lu[r * n + k], diag);
                lu[r * n + k] = factor;

                for c in (k + 1)..n {
                    let u_kc = lu[k * n + c];
                    lu[r * n + c] = Arithmetic::mul_add(-factor, u_kc, lu[r * n + c]);
                }
            }
        }

        Self { n, lu, piv }
    }
}

impl<T: KernelScalar> LinOp<T> for DenseLuInv<T> {
    fn nrows(&self) -> usize {
        self.n
    }

    fn ncols(&self) -> usize {
        self.n
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.n;

        let mut tmp = vec![T::ZERO; n];
        for (slot, &p) in tmp.iter_mut().zip(&self.piv) {
            *slot = x[p];
        }

        for i in 0..n {
            let mut sum = tmp[i];
            for k in 0..i {
                sum = Arithmetic::mul_add(-self.lu[i * n + k], tmp[k], sum);
            }
            tmp[i] = sum;
        }

        for i in (0..n).rev() {
            let mut sum = tmp[i];
            for k in (i + 1)..n {
                sum = Arithmetic::mul_add(-self.lu[i * n + k], tmp[k], sum);
            }
            tmp[i] = KernelScalar::div_fast(sum, self.lu[i * n + i]);
        }

        match accum {
            Accum::Replace => {
                for (yi, &ti) in y.iter_mut().zip(&tmp) {
                    *yi = KernelScalar::mul_fast(alpha, ti);
                }
            }
            Accum::Add => {
                for (yi, &ti) in y.iter_mut().zip(&tmp) {
                    *yi = Arithmetic::mul_add(alpha, ti, *yi);
                }
            }
        }

        Ok(())
    }
}

/// Diagonal (Jacobi) preconditioner with an atomic counter verifying `apply_block` dispatch.
struct CountingJacobi<T: KernelScalar> {
    inv_diag: Vec<T>,
    block_calls: AtomicUsize,
}

impl<T: KernelScalar> CountingJacobi<T> {
    fn from_mat(a: &Mat<T>) -> Self {
        let n = a.nrows();
        let inv_diag = (0..n)
            .map(|i| KernelScalar::div_fast(T::ONE, a[(i, i)]))
            .collect();
        Self {
            inv_diag,
            block_calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.block_calls.load(Ordering::Relaxed)
    }
}

impl<T: KernelScalar> Preconditioner<T> for CountingJacobi<T> {
    fn dim(&self) -> usize {
        self.inv_diag.len()
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        for ((zi, &inv), &ri) in z.iter_mut().zip(&self.inv_diag).zip(r.iter()) {
            *zi = KernelScalar::mul_fast(inv, ri);
        }
        Ok(())
    }

    fn apply_block(
        &self,
        _trans: ConjTrans,
        r: MatrixView<'_, T>,
        mut z: MatrixViewMut<'_, T>,
        exec: Executor<'_>,
        _scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        self.block_calls.fetch_add(1, Ordering::Relaxed);
        let n = self.inv_diag.len();

        for c in 0..r.ncols() {
            for row in 0..n {
                z[(row, c)] = KernelScalar::mul_fast(self.inv_diag[row], r[(row, c)]);
            }
        }

        Ok(())
    }
}

/// Wrapper around a dense `Mat<T>` counting `apply_block` calls.
struct CountingMatOp<'a, T: KernelScalar> {
    mat: &'a Mat<T>,
    block_calls: AtomicUsize,
}

impl<'a, T: KernelScalar> CountingMatOp<'a, T> {
    fn new(mat: &'a Mat<T>) -> Self {
        Self {
            mat,
            block_calls: AtomicUsize::new(0),
        }
    }

    fn calls(&self) -> usize {
        self.block_calls.load(Ordering::Relaxed)
    }
}

impl<T: KernelScalar> LinOp<T> for CountingMatOp<'_, T> {
    fn nrows(&self) -> usize {
        self.mat.nrows()
    }

    fn ncols(&self) -> usize {
        self.mat.ncols()
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.mat.view().apply(x, y, accum, alpha, exec, scratch)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.block_calls.fetch_add(1, Ordering::Relaxed);
        self.mat
            .view()
            .apply_block(trans, x, y, accum, alpha, exec, scratch)
    }
}

/// Build the 1D P1 FEM stiffness-mass pencil `(A, M)` of size `n` whose exact generalized
/// eigenvalues are `lambda_k = 6 * (1 - cos(theta_k)) / (2 + cos(theta_k))`,
/// `theta_k = k * pi / (n + 1)`, `k = 1..=n`.
fn fem_1d_pencil<R: Float + KernelScalar<Real = R>>(n: usize) -> (Mat<R>, Mat<R>, Vec<R>) {
    let two = R::from_f64(2.0);
    let neg_one = R::from_f64(-1.0);
    let m_diag = R::from_f64(4.0 / 6.0);
    let m_off = R::from_f64(1.0 / 6.0);

    let a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            two
        } else if i.abs_diff(j) == 1 {
            neg_one
        } else {
            R::ZERO
        }
    });

    let m = Mat::from_fn(n, n, |i, j| {
        if i == j {
            m_diag
        } else if i.abs_diff(j) == 1 {
            m_off
        } else {
            R::ZERO
        }
    });

    let mut exact: Vec<R> = (1..=n)
        .map(|k| {
            let theta = std::f64::consts::PI * (k as f64) / ((n + 1) as f64);
            let c = theta.cos();
            R::from_f64(6.0 * (1.0 - c) / (2.0 + c))
        })
        .collect();
    exact.sort_by(|a, b| a.partial_cmp(b).unwrap());

    (a, m, exact)
}

fn mat_sub_scaled<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>, sigma: T) -> Mat<T> {
    Mat::from_fn(a.nrows(), a.ncols(), |r, c| a[(r, c)] - sigma * b[(r, c)])
}

fn assert_m_orthonormal<T: KernelScalar>(v: &Mat<T>, m: &Mat<T>, tol: T::Real) {
    let n = v.nrows();
    let k = v.ncols();

    for i in 0..k {
        for j in 0..k {
            let mut sum = T::ZERO;
            for r in 0..n {
                let mut mv_rj = T::ZERO;
                for c in 0..n {
                    mv_rj = Arithmetic::mul_add(m[(r, c)], v[(c, j)], mv_rj);
                }
                sum = Arithmetic::mul_add(v[(r, i)].conj(), mv_rj, sum);
            }
            let expected = if i == j { T::ONE } else { T::ZERO };
            let err = (sum - expected).abs();
            assert!(
                err < tol,
                "V^H M V mismatch at ({i}, {j}): got {sum:?}, expected {expected:?}, err={err:?}"
            );
        }
    }
}

fn max_mat_err<T: KernelScalar>(a: &Mat<T>, b: &Mat<T>) -> T::Real {
    let mut best = T::Real::ZERO;
    for c in 0..a.ncols() {
        for r in 0..a.nrows() {
            best = best.max((a[(r, c)] - b[(r, c)]).abs());
        }
    }
    best
}

fn assert_block_relative_residuals<T: KernelScalar>(
    rhs: &Mat<T>,
    col_residuals: &[T::Real],
    rtol: T::Real,
    atol: T::Real,
) {
    assert_eq!(col_residuals.len(), rhs.ncols());

    for (c, &res) in col_residuals.iter().enumerate() {
        let mut b_sq = T::Real::ZERO;
        for r in 0..rhs.nrows() {
            b_sq += rhs[(r, c)].abs_sq();
        }
        let b_norm = b_sq.sqrt();
        let bound = atol.max(rtol * b_norm);
        assert!(
            res <= bound * T::Real::from_f64(1.0 + 1e-6),
            "column {c} residual {res:?} exceeded tol {bound:?} (||b||_2 = {b_norm:?})"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Generalized Symmetric/Hermitian Thick-Restart Lanczos Tests
// ---------------------------------------------------------------------------

#[test]
fn thick_restart_lanczos_generalized_real_f64_standard_and_shift_invert() {
    let n = if cfg!(miri) { 10usize } else { 28usize };
    let (a, m, exact) = fem_1d_pencil::<f64>(n);
    let m_inv = DenseLuInv::from_mat(&m);

    let nev = 3usize;
    let ncv = if cfg!(miri) { 8 } else { 14 };

    // (a) Standard mode: SmallestAlgebraic.
    let opts_sa = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::SmallestAlgebraic)
        .with_tol(1e-11)
        .with_max_restarts(200);

    let res_sa = thick_restart_lanczos_generalized(
        &a.view(),
        &m.view(),
        &m_inv,
        None,
        None,
        opts_sa,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_sa.all_converged(),
        "SA residuals: {:?}",
        res_sa.residuals
    );
    assert_m_orthonormal(&res_sa.eigenvectors, &m, 1e-11);
    for j in 0..nev {
        assert!(
            (res_sa.eigenvalues[j] - exact[j]).abs() < 1e-10,
            "SA mismatch at {j}: got {}, expected {}",
            res_sa.eigenvalues[j],
            exact[j]
        );
        assert!(res_sa.residuals[j] < 1e-10);
    }

    // (b) Standard mode: LargestMagnitude.
    let opts_lm = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-11)
        .with_max_restarts(200);

    let res_lm = thick_restart_lanczos_generalized(
        &a.view(),
        &m.view(),
        &m_inv,
        None,
        None,
        opts_lm,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_lm.all_converged(),
        "LM residuals: {:?}",
        res_lm.residuals
    );
    assert_m_orthonormal(&res_lm.eigenvectors, &m, 1e-11);
    for j in 0..nev {
        let want = exact[n - 1 - j];
        assert!(
            (res_lm.eigenvalues[j] - want).abs() < 1e-10,
            "LM mismatch at {j}: got {}, expected {want}",
            res_lm.eigenvalues[j]
        );
        assert!(res_lm.residuals[j] < 1e-10);
    }

    // (c) Shift-invert mode targeting interior eigenvalues closest to sigma = 3.25.
    let sigma = 3.25_f64;
    let shifted = mat_sub_scaled(&a, &m, sigma);
    let shift_inv = DenseLuInv::from_mat(&shifted);

    let mut by_dist = exact.clone();
    by_dist.sort_by(|x, y| (x - sigma).abs().total_cmp(&(y - sigma).abs()));

    let nev_si = 4usize;
    let opts_si = SparseEigenOptions::<f64>::new(nev_si)
        .with_ncv(if cfg!(miri) { 9 } else { 14 })
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-11)
        .with_max_restarts(200);

    let res_si = thick_restart_lanczos_generalized(
        &a.view(),
        &m.view(),
        &shift_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_si.all_converged(),
        "SI residuals: {:?}",
        res_si.residuals
    );
    assert_m_orthonormal(&res_si.eigenvectors, &m, 1e-11);
    for j in 0..nev_si {
        assert!(
            (res_si.eigenvalues[j] - by_dist[j]).abs() < 1e-10,
            "SI mismatch at {j}: got {}, expected {}",
            res_si.eigenvalues[j],
            by_dist[j]
        );
        assert!(res_si.residuals[j] < 1e-10);
    }
}

#[test]
fn thick_restart_lanczos_generalized_real_f32_standard_and_shift_invert() {
    let n = if cfg!(miri) { 8usize } else { 18usize };
    let (a, m, exact) = fem_1d_pencil::<f32>(n);
    let m_inv = DenseLuInv::from_mat(&m);

    let nev = 3usize;
    let opts = SparseEigenOptions::<f32>::new(nev)
        .with_ncv(if cfg!(miri) { 7 } else { 12 })
        .with_which(EigenWhich::SmallestAlgebraic)
        .with_tol(1e-5)
        .with_max_restarts(200);

    let res = thick_restart_lanczos_generalized(
        &a.view(),
        &m.view(),
        &m_inv,
        None,
        None,
        opts,
        Executor::Seq,
    )
    .unwrap();

    assert!(res.all_converged(), "f32 residuals: {:?}", res.residuals);
    assert_m_orthonormal(&res.eigenvectors, &m, 1e-4);
    for j in 0..nev {
        assert!((res.eigenvalues[j] - exact[j]).abs() < 1e-4);
        assert!(res.residuals[j] < 1e-4);
    }

    // Shift-invert in f32 around interior sigma = 3.25.
    let sigma = 3.25_f32;
    let shifted = mat_sub_scaled(&a, &m, sigma);
    let shift_inv = DenseLuInv::from_mat(&shifted);

    let mut by_dist = exact.clone();
    by_dist.sort_by(|x, y| (x - sigma).abs().total_cmp(&(y - sigma).abs()));

    let opts_si = SparseEigenOptions::<f32>::new(nev)
        .with_ncv(if cfg!(miri) { 7 } else { 12 })
        .with_tol(1e-5)
        .with_max_restarts(200);

    let res_si = thick_restart_lanczos_generalized(
        &a.view(),
        &m.view(),
        &shift_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_si.all_converged(),
        "f32 SI residuals: {:?}",
        res_si.residuals
    );
    assert_m_orthonormal(&res_si.eigenvectors, &m, 1e-4);
    for j in 0..nev {
        assert!((res_si.eigenvalues[j] - by_dist[j]).abs() < 1e-4);
        assert!(res_si.residuals[j] < 1e-4);
    }
}

#[test]
fn thick_restart_lanczos_generalized_complex_hermitian_c64_and_c32() {
    let n = if cfg!(miri) { 8usize } else { 20usize };

    let a64 = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(3.0 + 0.5 * (i as f64), 0.0)
        } else if j == i + 1 {
            Complex64::new(-0.6, 0.3)
        } else if i == j + 1 {
            Complex64::new(-0.6, -0.3)
        } else {
            Complex64::ZERO
        }
    });

    let m64 = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(2.5, 0.0)
        } else if j == i + 1 {
            Complex64::new(0.2, 0.15)
        } else if i == j + 1 {
            Complex64::new(0.2, -0.15)
        } else {
            Complex64::ZERO
        }
    });

    let m64_inv = DenseLuInv::from_mat(&m64);
    let nev = 3usize;
    let ncv = if cfg!(miri) { 7 } else { 12 };

    // Standard Complex64 Hermitian pencil.
    let opts = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::SmallestReal)
        .with_tol(1e-11)
        .with_max_restarts(200);

    let res = thick_restart_lanczos_generalized(
        &a64.view(),
        &m64.view(),
        &m64_inv,
        None,
        None,
        opts,
        Executor::Seq,
    )
    .unwrap();

    assert!(res.all_converged(), "C64 residuals: {:?}", res.residuals);
    assert_m_orthonormal(&res.eigenvectors, &m64, 1e-11);
    for &r in &res.residuals {
        assert!(r < 1e-10);
    }

    // Shift-invert Complex64 targeting interior eigenvalues near sigma = 2.6.
    let sigma = 2.6_f64;
    let shifted64 = mat_sub_scaled(&a64, &m64, Complex64::new(sigma, 0.0));
    let shift64_inv = DenseLuInv::from_mat(&shifted64);

    let opts_si = SparseEigenOptions::<f64>::new(nev)
        .with_ncv(ncv)
        .with_tol(1e-11)
        .with_max_restarts(200);

    let res_si = thick_restart_lanczos_generalized(
        &a64.view(),
        &m64.view(),
        &shift64_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_si.all_converged(),
        "C64 SI residuals: {:?}",
        res_si.residuals
    );
    assert_m_orthonormal(&res_si.eigenvectors, &m64, 1e-11);
    for j in 0..nev {
        assert!(res_si.residuals[j] < 1e-10);
        if j + 1 < nev {
            assert!(
                (res_si.eigenvalues[j] - sigma).abs()
                    <= (res_si.eigenvalues[j + 1] - sigma).abs() + 1e-9
            );
        }
    }

    // Standard Complex32 Hermitian pencil.
    let a32 = Mat::from_fn(n, n, |i, j| {
        let z = a64[(i, j)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let m32 = Mat::from_fn(n, n, |i, j| {
        let z = m64[(i, j)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let m32_inv = DenseLuInv::from_mat(&m32);

    let opts32 = SparseEigenOptions::<f32>::new(nev)
        .with_ncv(ncv)
        .with_which(EigenWhich::SmallestReal)
        .with_tol(1e-5)
        .with_max_restarts(200);

    let res32 = thick_restart_lanczos_generalized(
        &a32.view(),
        &m32.view(),
        &m32_inv,
        None,
        None,
        opts32,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res32.all_converged(),
        "C32 residuals: {:?}",
        res32.residuals
    );
    assert_m_orthonormal(&res32.eigenvectors, &m32, 1e-4);
    for &r in &res32.residuals {
        assert!(r < 1e-4);
    }
}

#[test]
fn thick_restart_lanczos_generalized_rejects_indefinite_mass_matrix() {
    let n = 8usize;
    let a = Mat::from_fn(n, n, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
    let m_indef = Mat::from_fn(n, n, |i, j| if i == j { -2.0 } else { 0.0 });
    let m_inv = DenseLuInv::from_mat(&m_indef);

    let opts = SparseEigenOptions::<f64>::new(2).with_ncv(5);
    let err = thick_restart_lanczos_generalized(
        &a.view(),
        &m_indef.view(),
        &m_inv,
        None,
        None,
        opts,
        Executor::Seq,
    )
    .unwrap_err();

    assert_eq!(
        err,
        SolveError::Numeric(NumericError::NotPositiveDefinite { pivot: 0 })
    );
}

// ---------------------------------------------------------------------------
// 2. Generalized Non-Symmetric Krylov-Schur Arnoldi Tests
// ---------------------------------------------------------------------------

#[test]
fn implicitly_restarted_arnoldi_generalized_real_nonsymmetric_standard_and_shift_invert() {
    let n = if cfg!(miri) { 10usize } else { 24usize };

    // Construct coupled non-symmetric pencil A = B * D with known complex conjugate pairs:
    // 10 +/- 4i (largest real) and 3 +/- 1.5i (interior), plus distinct real eigenvalues.
    let d = Mat::from_fn(n, n, |i, j| {
        if i == 0 && j == 0 {
            10.0_f64
        } else if i == 0 && j == 1 {
            4.0
        } else if i == 1 && j == 0 {
            -4.0
        } else if i == 1 && j == 1 {
            10.0
        } else if i == 2 && j == 2 {
            3.0
        } else if i == 2 && j == 3 {
            1.5
        } else if i == 3 && j == 2 {
            -1.5
        } else if i == 3 && j == 3 {
            3.0
        } else if i == j {
            -2.0 - 0.35 * (i as f64)
        } else if j == i + 1 && i >= 4 {
            0.25
        } else {
            0.0
        }
    });

    let b = Mat::from_fn(n, n, |i, j| {
        if i == j {
            3.0_f64
        } else if j == i + 1 {
            0.4
        } else if i == j + 1 {
            -0.3
        } else {
            0.0
        }
    });

    let a = &b * &d;
    let b_inv = DenseLuInv::from_mat(&b);

    // (a) Standard mode: LargestReal recovers 10 +/- 4i.
    let opts_lr = SparseEigenOptions::<f64>::new(2)
        .with_ncv(if cfg!(miri) { 8 } else { 12 })
        .with_which(EigenWhich::LargestReal)
        .with_tol(1e-12)
        .with_max_restarts(200);

    let res_lr = implicitly_restarted_arnoldi_generalized(
        &a.view(),
        &b.view(),
        &b_inv,
        None,
        None,
        opts_lr,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_lr.all_converged(),
        "LR residuals: {:?}",
        res_lr.residuals
    );
    assert!((res_lr.eigenvalues[0].re - 10.0).abs() < 1e-10);
    assert!((res_lr.eigenvalues[0].im.abs() - 4.0).abs() < 1e-10);
    assert!((res_lr.eigenvalues[1].re - 10.0).abs() < 1e-10);
    assert!((res_lr.eigenvalues[1].im + res_lr.eigenvalues[0].im).abs() < 1e-10);
    for &r in &res_lr.residuals {
        assert!(r < 1e-10);
    }

    // (b) Shift-invert mode around sigma = 3.1 recovers interior conjugate pair 3 +/- 1.5i.
    let sigma = 3.1_f64;
    let shifted = mat_sub_scaled(&a, &b, sigma);
    let shift_inv = DenseLuInv::from_mat(&shifted);

    let opts_si = SparseEigenOptions::<f64>::new(2)
        .with_ncv(if cfg!(miri) { 8 } else { 12 })
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-12)
        .with_max_restarts(200);

    let res_si = implicitly_restarted_arnoldi_generalized(
        &a.view(),
        &b.view(),
        &shift_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_si.all_converged(),
        "SI residuals: {:?}",
        res_si.residuals
    );
    assert!((res_si.eigenvalues[0].re - 3.0).abs() < 1e-10);
    assert!((res_si.eigenvalues[0].im.abs() - 1.5).abs() < 1e-10);
    assert!((res_si.eigenvalues[1].re - 3.0).abs() < 1e-10);
    assert!((res_si.eigenvalues[1].im + res_si.eigenvalues[0].im).abs() < 1e-10);
    for &r in &res_si.residuals {
        assert!(r < 1e-10);
    }

    // (c) Real f32 standard mode.
    let a32 = Mat::from_fn(n, n, |i, j| a[(i, j)] as f32);
    let b32 = Mat::from_fn(n, n, |i, j| b[(i, j)] as f32);
    let b32_inv = DenseLuInv::from_mat(&b32);

    let opts32 = SparseEigenOptions::<f32>::new(2)
        .with_ncv(if cfg!(miri) { 8 } else { 12 })
        .with_which(EigenWhich::LargestReal)
        .with_tol(1e-5)
        .with_max_restarts(200);

    let res32 = implicitly_restarted_arnoldi_generalized(
        &a32.view(),
        &b32.view(),
        &b32_inv,
        None,
        None,
        opts32,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res32.all_converged(),
        "f32 residuals: {:?}",
        res32.residuals
    );
    assert!((res32.eigenvalues[0].re - 10.0).abs() < 1e-4);
    assert!((res32.eigenvalues[0].im.abs() - 4.0).abs() < 1e-4);
    for &r in &res32.residuals {
        assert!(r < 1e-4);
    }
}

#[test]
fn implicitly_restarted_arnoldi_generalized_complex_nonsymmetric_c64_and_c32() {
    let n = if cfg!(miri) { 8usize } else { 20usize };

    let diag_eigs: Vec<Complex64> = (0..n)
        .map(|i| match i {
            0 => Complex64::new(4.1, 2.05),
            1 => Complex64::new(3.85, 1.9),
            _ => Complex64::new(-3.0 - 0.6 * (i as f64), 0.7 * ((i % 4) as f64 - 1.5)),
        })
        .collect();

    let d = Mat::from_fn(n, n, |i, j| {
        if i == j {
            diag_eigs[i]
        } else if j == i + 1 {
            Complex64::new(0.2, -0.15)
        } else {
            Complex64::ZERO
        }
    });

    let b = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(3.0, 0.5)
        } else if j == i + 1 {
            Complex64::new(0.25, -0.15)
        } else if i == j + 1 {
            Complex64::new(-0.2, 0.3)
        } else {
            Complex64::ZERO
        }
    });

    let a = &b * &d;
    let b_inv = DenseLuInv::from_mat(&b);

    // (a) Standard Complex64 non-Hermitian pencil (LargestMagnitude).
    // With ||A v||_2 ~ |λ| ||B v||_2 ~ 45, tol = 1e-12 guarantees absolute ||A v - λ B v||_2 < 1e-10.
    let opts_lm = SparseEigenOptions::<f64>::new(3)
        .with_ncv(if cfg!(miri) { 7 } else { 12 })
        .with_which(EigenWhich::LargestMagnitude)
        .with_tol(1e-12)
        .with_max_restarts(200);

    let res_lm = implicitly_restarted_arnoldi_generalized(
        &a.view(),
        &b.view(),
        &b_inv,
        None,
        None,
        opts_lm,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_lm.all_converged(),
        "C64 LM residuals: {:?}",
        res_lm.residuals
    );
    let mut expected_lm = diag_eigs.clone();
    expected_lm.sort_by(|x, y| y.abs().total_cmp(&x.abs()));
    for j in 0..3 {
        assert!(
            (res_lm.eigenvalues[j] - expected_lm[j]).abs() < 1e-10,
            "C64 LM eigenvalue mismatch at {j}: got {:?}, expected {:?}",
            res_lm.eigenvalues[j],
            expected_lm[j]
        );
        assert!(
            res_lm.residuals[j] < 1e-10,
            "C64 LM residual {j} = {}",
            res_lm.residuals[j]
        );
    }

    // (b) Shift-invert Complex64 with complex shift sigma = 4.0 + 2.0i targeting 4.1 + 2.05i and 3.85 + 1.9i.
    let sigma = Complex64::new(4.0, 2.0);
    let shifted = mat_sub_scaled(&a, &b, sigma);
    let shift_inv = DenseLuInv::from_mat(&shifted);

    let opts_si = SparseEigenOptions::<f64>::new(2)
        .with_ncv(if cfg!(miri) { 7 } else { 12 })
        .with_tol(1e-12)
        .with_max_restarts(200);

    let res_si = implicitly_restarted_arnoldi_generalized(
        &a.view(),
        &b.view(),
        &shift_inv,
        Some(sigma),
        None,
        opts_si,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res_si.all_converged(),
        "C64 SI residuals: {:?}",
        res_si.residuals
    );
    assert!((res_si.eigenvalues[0] - diag_eigs[0]).abs() < 1e-10);
    assert!((res_si.eigenvalues[1] - diag_eigs[1]).abs() < 1e-10);
    for &r in &res_si.residuals {
        assert!(r < 1e-10);
    }

    // (c) Complex32 shift-invert.
    let a32 = Mat::from_fn(n, n, |i, j| {
        let z = a[(i, j)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let b32 = Mat::from_fn(n, n, |i, j| {
        let z = b[(i, j)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let sigma32 = Complex32::new(4.0, 2.0);
    let shifted32 = mat_sub_scaled(&a32, &b32, sigma32);
    let shift32_inv = DenseLuInv::from_mat(&shifted32);

    let opts32 = SparseEigenOptions::<f32>::new(2)
        .with_ncv(if cfg!(miri) { 7 } else { 12 })
        .with_tol(1e-5)
        .with_max_restarts(200);

    let res32 = implicitly_restarted_arnoldi_generalized(
        &a32.view(),
        &b32.view(),
        &shift32_inv,
        Some(sigma32),
        None,
        opts32,
        Executor::Seq,
    )
    .unwrap();

    assert!(
        res32.all_converged(),
        "C32 SI residuals: {:?}",
        res32.residuals
    );
    for &r in &res32.residuals {
        assert!(r < 1e-4);
    }
}

// ---------------------------------------------------------------------------
// 3. Deflated Preconditioned Block CG Tests
// ---------------------------------------------------------------------------

#[test]
fn block_cg_solves_real_and_complex_spd_multi_rhs_with_preconditioning() {
    let n = if cfg!(miri) { 10usize } else { 32usize };
    let nrhs = 4usize;

    // Real f64 SPD tridiagonal system.
    let a_real = Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.5 + 0.15 * (i as f64)
        } else if i.abs_diff(j) == 1 {
            -1.0
        } else {
            0.0
        }
    });

    let x_true = Mat::from_fn(n, nrhs, |r, c| {
        ((r + 1) as f64 * (c + 1) as f64 * 0.17).sin() + 0.25 * (c as f64)
    });
    let rhs = &a_real * &x_true;

    let op = CountingMatOp::new(&a_real);
    let precond = CountingJacobi::from_mat(&a_real);

    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(200)
        .with_rtol(1e-13);

    let req = BlockCg::scratch_req(&op, &precond, nrhs, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    let mut x = Mat::zeros(n, nrhs);

    let outcome = BlockCg::solve_in_place(
        &op,
        &precond,
        rhs.view(),
        x.view_mut(),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!(outcome.is_converged(), "outcome: {outcome:?}");
    assert_block_relative_residuals(&rhs, outcome.column_residuals(), opts.rtol, opts.atol);
    assert!(outcome.max_residual() < 1e-11);
    assert!(op.calls() > 0, "BlockCg must invoke LinOp::apply_block");
    assert!(
        precond.calls() > 0,
        "BlockCg must invoke Preconditioner::apply_block"
    );
    assert!(max_mat_err(&x, &x_true) < 1e-10);

    // One-shot `BlockCg::solve` with LInf stopping norm.
    let opts_inf = opts.with_norm(StoppingNorm::LInf);
    let x_oneshot = BlockCg::solve(&a_real, &precond, rhs.view(), opts_inf).unwrap();
    assert!(max_mat_err(&x_oneshot, &x_true) < 1e-10);

    // Real f32 SPD system.
    let a32 = Mat::from_fn(n, n, |i, j| a_real[(i, j)] as f32);
    let x32_true = Mat::from_fn(n, nrhs, |r, c| x_true[(r, c)] as f32);
    let b32 = &a32 * &x32_true;
    let pre32 = CountingJacobi::from_mat(&a32);
    let opts32 = IterativeOptions::<f32>::default()
        .with_max_iterations(200)
        .with_rtol(1e-5);
    let x32 = BlockCg::solve(&a32, &pre32, b32.view(), opts32).unwrap();
    assert!(max_mat_err(&x32, &x32_true) < 1e-4);

    // Complex64 HPD system.
    let a_c64 = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(5.0 + 0.1 * (i as f64), 0.0)
        } else if j == i + 1 {
            Complex64::new(-0.7, 0.35)
        } else if i == j + 1 {
            Complex64::new(-0.7, -0.35)
        } else {
            Complex64::ZERO
        }
    });
    let x_c64_true = Mat::from_fn(n, nrhs, |r, c| {
        Complex64::new(
            ((r + 2 * c + 1) as f64 * 0.23).cos(),
            ((r * 3 + c + 1) as f64 * 0.19).sin(),
        )
    });
    let b_c64 = &a_c64 * &x_c64_true;
    let pre_c64 = CountingJacobi::from_mat(&a_c64);

    let (x_c64, out_c64) =
        BlockCg::solve_with_outcome(&a_c64, &pre_c64, b_c64.view(), opts, Executor::Seq).unwrap();
    assert!(out_c64.is_converged(), "C64 BlockCg outcome: {out_c64:?}");
    assert_block_relative_residuals(&b_c64, out_c64.column_residuals(), opts.rtol, opts.atol);
    assert!(out_c64.max_residual() < 1e-11);
    assert!(max_mat_err(&x_c64, &x_c64_true) < 1e-10);

    // Complex32 HPD system.
    let a_c32 = Mat::from_fn(n, n, |i, j| {
        let z = a_c64[(i, j)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let x_c32_true = Mat::from_fn(n, nrhs, |r, c| {
        let z = x_c64_true[(r, c)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let b_c32 = &a_c32 * &x_c32_true;
    let pre_c32 = CountingJacobi::from_mat(&a_c32);
    let x_c32 = BlockCg::solve(&a_c32, &pre_c32, b_c32.view(), opts32).unwrap();
    assert!(max_mat_err(&x_c32, &x_c32_true) < 1e-4);
}

#[test]
fn block_cg_deflates_duplicate_collinear_and_zero_rhs_columns() {
    let n = if cfg!(miri) { 10usize } else { 24usize };

    let a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            4.0 + 0.1 * (i as f64)
        } else if i.abs_diff(j) == 1 {
            -0.9
        } else {
            0.0
        }
    });

    // 5 RHS columns with rank 2: col0, col1 independent; col2 = 2.5*col0; col3 = 1.5*col0 - 0.75*col1; col4 = 0.
    let x_true = Mat::from_fn(n, 5, |r, c| {
        let x0 = ((r + 1) as f64 * 0.31).sin();
        let x1 = ((r + 1) as f64 * 0.47).cos();
        match c {
            0 => x0,
            1 => x1,
            2 => 2.5 * x0,
            3 => 1.5 * x0 - 0.75 * x1,
            4 => 0.0,
            _ => unreachable!(),
        }
    });
    let rhs = &a * &x_true;

    let precond = CountingJacobi::from_mat(&a);
    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(200)
        .with_rtol(1e-12);

    let (x, outcome) =
        BlockCg::solve_with_outcome(&a, &precond, rhs.view(), opts, Executor::Seq).unwrap();

    assert!(
        outcome.is_converged(),
        "deflated BlockCg outcome: {outcome:?}"
    );
    assert!(
        outcome.deflated_columns() >= 3,
        "expected >= 3 deflated columns, got {}",
        outcome.deflated_columns()
    );
    assert!(max_mat_err(&x, &x_true) < 1e-10);
    for r in 0..n {
        assert_eq!(x[(r, 4)], 0.0);
    }

    // Complex HPD with complex-collinear column and tiny-scale orthogonal column (1e-8 scale).
    let a_c = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(4.5, 0.0)
        } else if j == i + 1 {
            Complex64::new(-0.5, 0.25)
        } else if i == j + 1 {
            Complex64::new(-0.5, -0.25)
        } else {
            Complex64::ZERO
        }
    });
    let x_c_true = Mat::from_fn(n, 3, |r, c| {
        let z0 = Complex64::new((r + 1) as f64, -0.3 * (r as f64));
        let z2 = Complex64::new(1e-8 * ((r % 3) as f64 - 1.0), 1e-8 * ((r % 2) as f64));
        match c {
            0 => z0,
            1 => Complex64::new(1.0, -2.0) * z0,
            2 => z2,
            _ => unreachable!(),
        }
    });
    let b_c = &a_c * &x_c_true;
    let id_c = IdentityPreconditioner::new(n);

    let (x_c, out_c) =
        BlockCg::solve_with_outcome(&a_c, &id_c, b_c.view(), opts, Executor::Seq).unwrap();
    assert!(out_c.is_converged(), "C64 deflated BlockCg: {out_c:?}");
    assert!(out_c.deflated_columns() >= 1);
    assert!(max_mat_err(&x_c, &x_c_true) < 1e-9);

    // Indefinite operator must report NotPositiveDefinite.
    let a_indef = Mat::from_fn(n, n, |i, j| if i == j { -3.0_f64 } else { 0.0 });
    let (_, out_indef) = BlockCg::solve_with_outcome(
        &a_indef,
        &IdentityPreconditioner::new(n),
        rhs.view(),
        opts,
        Executor::Seq,
    )
    .unwrap();
    assert_eq!(
        out_indef.reason(),
        Some(TerminationReason::NotPositiveDefinite)
    );
}

// ---------------------------------------------------------------------------
// 4. Deflated Restarted Block GMRES Tests
// ---------------------------------------------------------------------------

#[test]
fn block_gmres_solves_real_and_complex_nonsymmetric_with_restarts() {
    let n = if cfg!(miri) { 10usize } else { 36usize };
    let nrhs = 4usize;

    // Non-symmetric convection-diffusion tridiagonal operator.
    let a_real = Mat::from_fn(n, n, |i, j| {
        if i == j {
            3.5 + 0.05 * (i as f64)
        } else if j == i + 1 {
            -0.6
        } else if i == j + 1 {
            -1.35
        } else {
            0.0
        }
    });

    let x_true = Mat::from_fn(n, nrhs, |r, c| {
        ((r + 1) as f64 * 0.29 + (c as f64) * 0.7).cos() + 0.1 * (r as f64)
    });
    let rhs = &a_real * &x_true;

    let op = CountingMatOp::new(&a_real);
    let precond = CountingJacobi::from_mat(&a_real);

    // Small restart forces multiple restart cycles.
    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(200)
        .with_restart(3)
        .with_rtol(1e-13);

    let req = BlockGmres::scratch_req(&op, &precond, nrhs, opts.restart, Executor::Seq);
    let mut buf = MemBuffer::new(req);
    let mut x = Mat::zeros(n, nrhs);

    let outcome = BlockGmres::solve_in_place(
        &op,
        &precond,
        rhs.view(),
        x.view_mut(),
        opts,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    assert!(outcome.is_converged(), "BlockGmres outcome: {outcome:?}");
    assert_block_relative_residuals(&rhs, outcome.column_residuals(), opts.rtol, opts.atol);
    assert!(outcome.max_residual() < 1e-11);
    assert!(op.calls() > 0, "BlockGmres must invoke LinOp::apply_block");
    assert!(
        precond.calls() > 0,
        "BlockGmres must invoke Preconditioner::apply_block"
    );
    assert!(max_mat_err(&x, &x_true) < 1e-10);

    // One-shot `BlockGmres::solve` with LInf stopping norm.
    let x_inf = BlockGmres::solve(
        &a_real,
        &precond,
        rhs.view(),
        opts.with_norm(StoppingNorm::LInf),
    )
    .unwrap();
    assert!(max_mat_err(&x_inf, &x_true) < 1e-10);

    // Real f32 non-symmetric system.
    let a32 = Mat::from_fn(n, n, |i, j| a_real[(i, j)] as f32);
    let x32_true = Mat::from_fn(n, nrhs, |r, c| x_true[(r, c)] as f32);
    let b32 = &a32 * &x32_true;
    let pre32 = CountingJacobi::from_mat(&a32);
    let opts32 = IterativeOptions::<f32>::default()
        .with_max_iterations(200)
        .with_restart(4)
        .with_rtol(1e-5);
    let x32 = BlockGmres::solve(&a32, &pre32, b32.view(), opts32).unwrap();
    assert!(max_mat_err(&x32, &x32_true) < 1e-4);

    // Complex64 non-Hermitian system with restarts.
    let a_c64 = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(3.8 + 0.05 * (i as f64), 0.4)
        } else if j == i + 1 {
            Complex64::new(-0.5, 0.35)
        } else if i == j + 1 {
            Complex64::new(-1.1, -0.25)
        } else {
            Complex64::ZERO
        }
    });
    let x_c64_true = Mat::from_fn(n, nrhs, |r, c| {
        Complex64::new(
            ((r + c + 1) as f64 * 0.21).sin(),
            ((r * 2 + c + 1) as f64 * 0.33).cos(),
        )
    });
    let b_c64 = &a_c64 * &x_c64_true;
    let pre_c64 = CountingJacobi::from_mat(&a_c64);

    let (x_c64, out_c64) =
        BlockGmres::solve_with_outcome(&a_c64, &pre_c64, b_c64.view(), opts, Executor::Seq)
            .unwrap();
    assert!(
        out_c64.is_converged(),
        "C64 BlockGmres outcome: {out_c64:?}"
    );
    assert_block_relative_residuals(&b_c64, out_c64.column_residuals(), opts.rtol, opts.atol);
    assert!(out_c64.max_residual() < 1e-11);
    assert!(max_mat_err(&x_c64, &x_c64_true) < 1e-10);

    // Complex32 non-Hermitian system.
    let a_c32 = Mat::from_fn(n, n, |i, j| {
        let z = a_c64[(i, j)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let x_c32_true = Mat::from_fn(n, nrhs, |r, c| {
        let z = x_c64_true[(r, c)];
        Complex32::new(z.re as f32, z.im as f32)
    });
    let b_c32 = &a_c32 * &x_c32_true;
    let pre_c32 = CountingJacobi::from_mat(&a_c32);
    let x_c32 = BlockGmres::solve(&a_c32, &pre_c32, b_c32.view(), opts32).unwrap();
    assert!(max_mat_err(&x_c32, &x_c32_true) < 1e-4);
}

#[test]
fn block_gmres_deflates_dependent_zero_and_wide_rhs() {
    let n = if cfg!(miri) { 10usize } else { 24usize };

    let a = Mat::from_fn(n, n, |i, j| {
        if i == j {
            3.2 + 0.08 * (i as f64)
        } else if j == i + 1 {
            -0.45
        } else if i == j + 1 {
            -1.05
        } else {
            0.0
        }
    });

    // 5 RHS columns: 2 independent, 1 scaled duplicate, 1 linear combination, 1 exact zero.
    let x_true = Mat::from_fn(n, 5, |r, c| {
        let x0 = ((r + 1) as f64 * 0.27).sin();
        let x1 = ((r + 1) as f64 * 0.41).cos();
        match c {
            0 => x0,
            1 => x1,
            2 => -3.0 * x0,
            3 => 0.8 * x0 + 1.4 * x1,
            4 => 0.0,
            _ => unreachable!(),
        }
    });
    let rhs = &a * &x_true;

    let precond = CountingJacobi::from_mat(&a);
    let opts = IterativeOptions::<f64>::default()
        .with_max_iterations(200)
        .with_restart(4)
        .with_rtol(1e-12);

    let (x, outcome) =
        BlockGmres::solve_with_outcome(&a, &precond, rhs.view(), opts, Executor::Seq).unwrap();

    assert!(
        outcome.is_converged(),
        "deflated BlockGmres outcome: {outcome:?}"
    );
    assert!(
        outcome.deflated_columns() >= 3,
        "expected >= 3 deflated columns, got {}",
        outcome.deflated_columns()
    );
    assert!(max_mat_err(&x, &x_true) < 1e-10);
    for r in 0..n {
        assert_eq!(x[(r, 4)], 0.0);
    }

    // Complex non-Hermitian with complex-collinear + zero RHS columns.
    let a_c = Mat::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(3.5, -0.3)
        } else if j == i + 1 {
            Complex64::new(-0.4, 0.25)
        } else if i == j + 1 {
            Complex64::new(-0.9, -0.2)
        } else {
            Complex64::ZERO
        }
    });
    let x_c_true = Mat::from_fn(n, 4, |r, c| {
        let z0 = Complex64::new(((r + 1) as f64 * 0.3).cos(), ((r + 1) as f64 * 0.2).sin());
        let z1 = Complex64::new(((r + 1) as f64 * 0.5).sin(), -0.4);
        match c {
            0 => z0,
            1 => z1,
            2 => Complex64::new(0.5, 1.5) * z0 - Complex64::new(1.0, -0.5) * z1,
            3 => Complex64::ZERO,
            _ => unreachable!(),
        }
    });
    let b_c = &a_c * &x_c_true;
    let pre_c = CountingJacobi::from_mat(&a_c);

    let (x_c, out_c) =
        BlockGmres::solve_with_outcome(&a_c, &pre_c, b_c.view(), opts, Executor::Seq).unwrap();
    assert!(out_c.is_converged(), "C64 deflated BlockGmres: {out_c:?}");
    assert!(out_c.deflated_columns() >= 2);
    assert!(max_mat_err(&x_c, &x_c_true) < 1e-10);
    for r in 0..n {
        assert_eq!(x_c[(r, 3)], Complex64::ZERO);
    }

    // Wide RHS (`nrhs = 6 > n = 4`): must deflate cleanly to rank 4 and solve all 6 columns.
    let n_small = 4usize;
    let a_small = Mat::from_fn(n_small, n_small, |i, j| {
        if i == j {
            3.0 + (i as f64)
        } else if j == i + 1 {
            -0.5
        } else if i == j + 1 {
            -1.0
        } else {
            0.0
        }
    });
    let x_wide_true = Mat::from_fn(n_small, 6, |r, c| ((r + 1) * (c + 2)) as f64 * 0.25);
    let b_wide = &a_small * &x_wide_true;
    let id_small = IdentityPreconditioner::new(n_small);

    let (x_wide, out_wide) =
        BlockGmres::solve_with_outcome(&a_small, &id_small, b_wide.view(), opts, Executor::Seq)
            .unwrap();
    assert!(out_wide.is_converged(), "wide RHS outcome: {out_wide:?}");
    assert!(out_wide.deflated_columns() >= 2);
    assert!(max_mat_err(&x_wide, &x_wide_true) < 1e-11);
}
