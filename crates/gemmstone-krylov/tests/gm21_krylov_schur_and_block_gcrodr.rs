//! Integration accuracy tests for Deliverable 6:
//! - Matrix-free transpose Krylov-Schur (IRAM) right & left eigenvectors (including oscillator PPV).
//! - Multi-RHS deflated restarted GMRES (`BlockGcroDr`) on `p = 8` RHS columns (real & complex).

use gemmstone_core::{
    Accum, Complex, ConjTrans, Executor, IdentityPreconditioner, KernelScalar, LinOp, Magnitude,
    MatrixView, MatrixViewMut, MemStack, SolveError, StackReq, VectorView, VectorViewMut,
};
use gemmstone_krylov::{
    BlockGcroDr, BlockGcroDrOptions, BlockGcroDrWorkspace, EigenWhich, KrylovSchur,
    KrylovSchurOptions,
};
use gemmstone_matrix::Mat;

/// Simple column-major dense `LinOp` supporting `apply`, `apply_trans`, and batched `apply_block`.
struct DenseOp<T: KernelScalar> {
    mat: Mat<T>,
}

impl<T: KernelScalar> DenseOp<T> {
    fn matvec_slice(&self, x: &[T], y: &mut [T]) -> Result<(), SolveError> {
        let n = self.mat.nrows();

        for i in 0..n {
            let mut sum = T::ZERO;
            for j in 0..n {
                sum += self.mat[(i, j)] * x[j];
            }
            y[i] = sum;
        }

        Ok(())
    }

    fn rmatvec_slice(&self, x: &[T], y: &mut [T]) -> Result<(), SolveError> {
        let n = self.mat.nrows();

        for i in 0..n {
            let mut sum = T::ZERO;
            for j in 0..n {
                sum += self.mat[(j, i)].conj() * x[j];
            }
            y[i] = sum;
        }

        Ok(())
    }
}

impl<T: KernelScalar> LinOp<T> for DenseOp<T> {
    fn nrows(&self) -> usize {
        self.mat.nrows()
    }

    fn ncols(&self) -> usize {
        self.mat.ncols()
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.mat.nrows();

        for i in 0..n {
            let mut sum = T::ZERO;
            for j in 0..n {
                sum += self.mat[(i, j)] * x[j];
            }
            let scaled = alpha * sum;
            y[i] = match accum {
                Accum::Replace => scaled,
                Accum::Add => y[i] + scaled,
            };
        }

        Ok(())
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.mat.nrows();

        for i in 0..n {
            let mut sum = T::ZERO;
            for j in 0..n {
                let a_ij = match trans {
                    ConjTrans::NoTrans => self.mat[(i, j)],
                    ConjTrans::Trans => self.mat[(j, i)],
                    ConjTrans::ConjTrans => self.mat[(j, i)].conj(),
                };
                sum += a_ij * x[j];
            }
            let scaled = alpha * sum;
            y[i] = match accum {
                Accum::Replace => scaled,
                Accum::Add => y[i] + scaled,
            };
        }

        Ok(())
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        mut y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        _exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let n = self.mat.nrows();
        let nrhs = x.ncols();

        for col in 0..nrhs {
            for i in 0..n {
                let mut sum = T::ZERO;
                for j in 0..n {
                    let a_ij = match trans {
                        ConjTrans::NoTrans => self.mat[(i, j)],
                        ConjTrans::Trans => self.mat[(j, i)],
                        ConjTrans::ConjTrans => self.mat[(j, i)].conj(),
                    };
                    sum += a_ij * x[(j, col)];
                }
                let scaled = alpha * sum;
                y[(i, col)] = match accum {
                    Accum::Replace => scaled,
                    Accum::Add => y[(i, col)] + scaled,
                };
            }
        }

        Ok(())
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }
}

/// Apply an orthogonal similarity transform `Q * T * Q^T` using deterministic Householder
/// reflections so the resulting matrix is dense, non-normal, and has exact known eigenvalues!
fn apply_householder_similarity_f64(mut mat: Mat<f64>, seed: u64) -> Mat<f64> {
    let n = mat.nrows();
    let mut state = seed;

    for _ in 0..4 {
        let mut v = vec![0.0_f64; n];
        let mut norm_sq = 0.0_f64;

        for slot in &mut v {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            *slot = u;
            norm_sq += u * u;
        }

        let beta = 2.0 / norm_sq;

        for col in 0..n {
            let mut dot = 0.0_f64;
            for r in 0..n {
                dot += v[r] * mat[(r, col)];
            }
            let s = beta * dot;
            for r in 0..n {
                mat[(r, col)] -= s * v[r];
            }
        }

        for r in 0..n {
            let mut dot = 0.0_f64;
            for col in 0..n {
                dot += mat[(r, col)] * v[col];
            }
            let s = beta * dot;
            for col in 0..n {
                mat[(r, col)] -= s * v[col];
            }
        }
    }

    mat
}

#[test]
fn krylov_schur_nonsymmetric_right_and_left_eigenvectors_real() {
    let n = 40usize;
    let mut upper = Mat::<f64>::zeros(n, n);
    upper[(0, 0)] = 12.0;
    upper[(1, 1)] = 9.5;
    upper[(1, 2)] = 3.0;
    upper[(2, 1)] = -3.0;
    upper[(2, 2)] = 9.5;
    upper[(3, 3)] = -8.5;

    for i in 4..n {
        upper[(i, i)] = 3.5 * ((i as f64) / (n as f64)) - 1.5;
    }

    for i in 0..(n - 1) {
        if i != 1 {
            upper[(i, i + 1)] = 2.2;
        }
        if i + 2 < n {
            upper[(i, i + 2)] = -1.1;
        }
    }

    let a_mat = apply_householder_similarity_f64(upper, 0x1234_5678_9abc_def0);
    let op = DenseOp { mat: a_mat };

    let opts = KrylovSchurOptions::<f64>::new(4)
        .with_ncv(22)
        .with_max_restarts(80)
        .with_tol(1e-12)
        .with_which(EigenWhich::LargestMagnitude);

    let res = KrylovSchur::solve_right_and_left(
        n,
        |x, y| op.matvec_slice(x, y),
        |x, y| op.rmatvec_slice(x, y),
        opts,
        Executor::Seq,
    )
    .expect("KrylovSchur real");

    assert!(res.all_converged(), "expected full convergence: {res:?}");
    assert_eq!(res.eigenvalues.len(), 4);
    let left_vecs = res.left_eigenvectors.as_ref().expect("left eigenvectors");

    let expected = [
        Complex::from_cartesian(12.0, 0.0),
        Complex::from_cartesian(9.5, 3.0),
        Complex::from_cartesian(9.5, -3.0),
        Complex::from_cartesian(-8.5, 0.0),
    ];

    for &exp_lam in &expected {
        let min_dist = res
            .eigenvalues
            .iter()
            .map(|&lam| (lam - exp_lam).abs())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_dist < 1e-11,
            "expected eigenvalue {exp_lam:?} not found (min dist {min_dist:.3e})"
        );
    }

    for (idx, &lam) in res.eigenvalues.iter().enumerate() {
        let mut r_res_sq = 0.0_f64;
        let mut l_res_sq = 0.0_f64;
        let mut u_dot_v = Complex::<f64>::ZERO;

        for i in 0..n {
            let mut av_i = Complex::<f64>::ZERO;
            let mut atu_i = Complex::<f64>::ZERO;

            for j in 0..n {
                av_i +=
                    Complex::from_cartesian(op.mat[(i, j)], 0.0) * res.right_eigenvectors[(j, idx)];
                atu_i += Complex::from_cartesian(op.mat[(j, i)], 0.0) * left_vecs[(j, idx)];
            }

            let vi = res.right_eigenvectors[(i, idx)];
            let ui = left_vecs[(i, idx)];
            r_res_sq += (av_i - lam * vi).abs_sq();
            l_res_sq += (atu_i - lam.conj() * ui).abs_sq();
            u_dot_v += ui.conj() * vi;
        }

        let r_res = r_res_sq.sqrt();
        let l_res = l_res_sq.sqrt();

        assert!(r_res < 1e-11, "right residual[{idx}] = {r_res:.3e}");
        assert!(l_res < 1e-11, "left residual[{idx}] = {l_res:.3e}");
        assert!(
            u_dot_v.abs() > 1e-3,
            "left and right eigenvectors for mode {idx} should not be orthogonal (|u^H v|={:.3e})",
            u_dot_v.abs()
        );
    }
}

#[test]
fn krylov_schur_oscillator_ppv_shift_and_shift_invert() {
    let n = 36usize;
    let mut upper = Mat::<f64>::zeros(n, n);
    upper[(0, 0)] = 1.0;

    for k in 0..17 {
        let idx = 1 + 2 * k;
        let r = 0.65 * (0.93_f64).powi(k as i32);
        let theta = 0.4 + 0.15 * (k as f64);
        upper[(idx, idx)] = r * theta.cos();
        upper[(idx, idx + 1)] = r * theta.sin();
        upper[(idx + 1, idx)] = -r * theta.sin();
        upper[(idx + 1, idx + 1)] = r * theta.cos();
    }

    upper[(n - 1, n - 1)] = 0.2;

    for j in 1..n {
        upper[(0, j)] = 1.5 / (j as f64);
    }

    let m_mat = apply_householder_similarity_f64(upper, 0xfedc_ba98_7654_3210);
    let op = DenseOp { mat: m_mat };

    let sigma = Complex::from_cartesian(1.0, 0.0);
    let opts = KrylovSchurOptions::<f64>::new(1)
        .with_ncv(18)
        .with_max_restarts(60)
        .with_tol(1e-12)
        .with_shift(sigma);

    let res = KrylovSchur::solve_right_and_left(
        n,
        |x, y| op.matvec_slice(x, y),
        |x, y| op.rmatvec_slice(x, y),
        opts,
        Executor::Seq,
    )
    .expect("PPV KrylovSchur");

    assert!(res.all_converged());
    assert!((res.eigenvalues[0] - sigma).abs() < 1e-11);
    assert!(res.right_residuals[0] < 1e-11);
    assert!(res.left_residuals[0] < 1e-11);

    let sigma_si = Complex::from_cartesian(1.02, 0.0);
    let mut shifted = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            shifted[(i, j)] = op.mat[(i, j)] - if i == j { sigma_si.re } else { 0.0 };
        }
    }

    let solve_dense =
        |a: &Mat<f64>, trans: bool, rhs: &[f64], out: &mut [f64]| -> Result<(), SolveError> {
            let m = a.nrows();
            let mut aug = vec![0.0_f64; m * (m + 1)];
            for i in 0..m {
                for j in 0..m {
                    aug[i * (m + 1) + j] = if trans { a[(j, i)] } else { a[(i, j)] };
                }
                aug[i * (m + 1) + m] = rhs[i];
            }

            for k in 0..m {
                let mut piv = k;
                let mut max_v = aug[k * (m + 1) + k].abs();
                for r in (k + 1)..m {
                    let v = aug[r * (m + 1) + k].abs();
                    if v > max_v {
                        max_v = v;
                        piv = r;
                    }
                }
                if piv != k {
                    for c in k..=m {
                        aug.swap(k * (m + 1) + c, piv * (m + 1) + c);
                    }
                }
                let d = aug[k * (m + 1) + k];
                for r in (k + 1)..m {
                    let f = aug[r * (m + 1) + k] / d;
                    for c in k..=m {
                        aug[r * (m + 1) + c] -= f * aug[k * (m + 1) + c];
                    }
                }
            }

            for i in (0..m).rev() {
                let mut s = aug[i * (m + 1) + m];
                for j in (i + 1)..m {
                    s -= aug[i * (m + 1) + j] * out[j];
                }
                out[i] = s / aug[i * (m + 1) + i];
            }

            Ok(())
        };

    let si_res = KrylovSchur::solve_shift_invert(
        n,
        |x, y| op.matvec_slice(x, y),
        |x, y| op.rmatvec_slice(x, y),
        |x, y| solve_dense(&shifted, false, x, y),
        |x, y| solve_dense(&shifted, true, x, y),
        sigma_si,
        KrylovSchurOptions::<f64>::new(1)
            .with_ncv(14)
            .with_max_restarts(40)
            .with_tol(1e-12),
        Executor::Seq,
    )
    .expect("shift-invert KrylovSchur");

    assert!(si_res.all_converged());
    assert!((si_res.eigenvalues[0] - Complex::from_cartesian(1.0, 0.0)).abs() < 1e-11);
    assert!(si_res.right_residuals[0] < 1e-11);
    assert!(si_res.left_residuals[0] < 1e-11);
}

#[test]
fn krylov_schur_complex64_right_and_left_and_solve_op() {
    let n = 32usize;
    let mut a_c = Mat::<Complex<f64>>::zeros(n, n);

    for i in 0..n {
        let diag = match i {
            0 => Complex::from_cartesian(10.0, 4.0),
            1 => Complex::from_cartesian(-7.5, 5.5),
            2 => Complex::from_cartesian(6.0, -6.0),
            _ => Complex::from_cartesian(
                2.0 * ((i as f64) / (n as f64)) - 1.0,
                1.2 * ((i as f64) * 0.3).sin(),
            ),
        };
        a_c[(i, i)] = diag;

        if i + 1 < n {
            a_c[(i, i + 1)] = Complex::from_cartesian(1.4, -0.7);
        }
    }

    let mut u = vec![0.0_f64; n];
    let mut u_sq = 0.0_f64;
    for (i, slot) in u.iter_mut().enumerate() {
        let val = ((i as f64) * 0.7 + 0.3).sin();
        *slot = val;
        u_sq += val * val;
    }

    let mut q = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            q[(i, j)] = (if i == j { 1.0 } else { 0.0 }) - 2.0 * u[i] * u[j] / u_sq;
        }
    }

    let mut tmp = Mat::<Complex<f64>>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut s = Complex::ZERO;
            for k in 0..n {
                s += Complex::from_cartesian(q[(i, k)], 0.0) * a_c[(k, j)];
            }
            tmp[(i, j)] = s;
        }
    }
    let mut mat = Mat::<Complex<f64>>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut s = Complex::ZERO;
            for k in 0..n {
                s += tmp[(i, k)] * Complex::from_cartesian(q[(j, k)], 0.0);
            }
            mat[(i, j)] = s;
        }
    }

    let op = DenseOp { mat };
    let opts = KrylovSchurOptions::<f64>::new(3)
        .with_ncv(18)
        .with_max_restarts(60)
        .with_tol(1e-12)
        .with_which(EigenWhich::LargestMagnitude);

    let res = KrylovSchur::solve_op(&op, true, opts, Executor::Seq).expect("Complex solve_op");
    assert!(res.all_converged());
    assert!(res.left_eigenvectors.is_some());

    for idx in 0..3 {
        assert!(res.right_residuals[idx] < 1e-11);
        assert!(res.left_residuals[idx] < 1e-11);
    }
}

#[test]
fn block_gcrodr_8_rhs_real_and_complex_with_recycling() {
    let n = 80usize;
    let nrhs = 8usize;
    let mut a_mat = Mat::<f64>::zeros(n, n);

    for i in 0..n {
        a_mat[(i, i)] = 6.0 + 0.08 * (i as f64);
        if i + 1 < n {
            a_mat[(i, i + 1)] = -1.6;
            a_mat[(i + 1, i)] = -0.8;
        }
        if i + 8 < n {
            a_mat[(i, i + 8)] = -0.7;
            a_mat[(i + 8, i)] = -0.5;
        }
    }

    let op = DenseOp { mat: a_mat };
    let pre = IdentityPreconditioner::new(n);

    let b1 = Mat::try_from_fn(n, nrhs, |i, c| {
        if c == 7 {
            0.6 * ((i + 1) as f64).sin() - 0.4 * ((i + 1) as f64 * 0.5).cos()
        } else if c == 0 {
            ((i + 1) as f64).sin()
        } else if c == 1 {
            ((i + 1) as f64 * 0.5).cos()
        } else {
            (((i + 1) * (c + 2)) as f64 * 0.13).sin()
        }
    })
    .expect("rhs1");

    let opts = BlockGcroDrOptions::<f64>::default()
        .with_rtol(1e-13)
        .with_atol(1e-14)
        .with_block_restart(8)
        .with_recycle_dim(12)
        .with_max_iterations(80);

    let mut solver = BlockGcroDr::<f64>::new(opts);
    let mut work = BlockGcroDrWorkspace::for_problem(&op, &pre, nrhs, opts, Executor::Seq);
    let mut x1 = Mat::<f64>::zeros(n, nrhs);

    let out1 = solver
        .solve_in_place(
            &op,
            &pre,
            b1.view(),
            x1.view_mut(),
            &mut work,
            Executor::Seq,
        )
        .expect("BlockGcroDr solve 1");
    assert!(out1.is_converged(), "solve 1 failed: {out1:?}");
    assert!(
        solver.recycled_dim() > 0,
        "should populate recycled subspace"
    );

    let mut ax1 = Mat::<f64>::zeros(n, nrhs);
    let mut empty = [];
    op.apply_block(
        ConjTrans::NoTrans,
        x1.view(),
        ax1.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut empty),
    )
    .expect("apply_block");

    let mut frob_err_sq = 0.0_f64;
    let mut frob_b_sq = 0.0_f64;

    for col in 0..nrhs {
        let mut c_err_sq = 0.0_f64;
        let mut c_b_sq = 0.0_f64;
        for i in 0..n {
            let d = ax1[(i, col)] - b1[(i, col)];
            c_err_sq += d * d;
            c_b_sq += b1[(i, col)] * b1[(i, col)];
        }
        let rel = c_err_sq.sqrt() / c_b_sq.sqrt();
        assert!(rel < 1e-12, "real col {col} residual {rel:.3e}");
        frob_err_sq += c_err_sq;
        frob_b_sq += c_b_sq;
    }

    assert!(frob_err_sq.sqrt() / frob_b_sq.sqrt() < 1e-12);

    let b2 =
        Mat::try_from_fn(n, nrhs, |i, c| (((i + 3) * (c + 5)) as f64 * 0.17).cos()).expect("b2");
    let mut x2 = Mat::<f64>::zeros(n, nrhs);
    let out2 = solver
        .solve_same_operator_in_place(
            &op,
            &pre,
            b2.view(),
            x2.view_mut(),
            &mut work,
            Executor::Seq,
        )
        .expect("BlockGcroDr solve 2");
    assert!(out2.is_converged(), "solve 2 failed: {out2:?}");

    let mut ax2 = Mat::<f64>::zeros(n, nrhs);
    op.apply_block(
        ConjTrans::NoTrans,
        x2.view(),
        ax2.view_mut(),
        Accum::Replace,
        1.0,
        Executor::Seq,
        MemStack::new(&mut empty),
    )
    .expect("apply_block 2");

    for col in 0..nrhs {
        let mut c_err_sq = 0.0_f64;
        let mut c_b_sq = 0.0_f64;
        for i in 0..n {
            let d = ax2[(i, col)] - b2[(i, col)];
            c_err_sq += d * d;
            c_b_sq += b2[(i, col)] * b2[(i, col)];
        }
        assert!(c_err_sq.sqrt() / c_b_sq.sqrt() < 1e-12);
    }

    let nc = 48usize;
    let mut ac_mat = Mat::<Complex<f64>>::zeros(nc, nc);
    for i in 0..nc {
        ac_mat[(i, i)] = Complex::from_cartesian(5.5 + 0.05 * i as f64, 1.5);
        if i + 1 < nc {
            ac_mat[(i, i + 1)] = Complex::from_cartesian(-1.1, 0.3);
            ac_mat[(i + 1, i)] = Complex::from_cartesian(-0.7, -0.2);
        }
    }

    let opc = DenseOp { mat: ac_mat };
    let prec = IdentityPreconditioner::new(nc);
    let bc = Mat::try_from_fn(nc, nrhs, |i, c| {
        Complex::from_cartesian(
            ((i + c + 1) as f64 * 0.2).sin(),
            ((i * 2 + c) as f64 * 0.15).cos(),
        )
    })
    .expect("bc");

    let mut solver_c = BlockGcroDr::<Complex<f64>>::new(opts);
    let mut work_c = BlockGcroDrWorkspace::for_problem(&opc, &prec, nrhs, opts, Executor::Seq);
    let mut xc = Mat::<Complex<f64>>::zeros(nc, nrhs);

    let outc = solver_c
        .solve_in_place(
            &opc,
            &prec,
            bc.view(),
            xc.view_mut(),
            &mut work_c,
            Executor::Seq,
        )
        .expect("complex BlockGcroDr");
    assert!(outc.is_converged(), "complex BlockGcroDr failed: {outc:?}");

    let mut axc = Mat::<Complex<f64>>::zeros(nc, nrhs);
    opc.apply_block(
        ConjTrans::NoTrans,
        xc.view(),
        axc.view_mut(),
        Accum::Replace,
        Complex::ONE,
        Executor::Seq,
        MemStack::new(&mut empty),
    )
    .expect("apply_block complex");

    for col in 0..nrhs {
        let mut c_err_sq = 0.0_f64;
        let mut c_b_sq = 0.0_f64;
        for i in 0..nc {
            c_err_sq += (axc[(i, col)] - bc[(i, col)]).abs_sq();
            c_b_sq += bc[(i, col)].abs_sq();
        }
        let rel = c_err_sq.sqrt() / c_b_sq.sqrt();
        assert!(rel < 1e-12, "complex col {col} residual {rel:.3e}");
    }
}
