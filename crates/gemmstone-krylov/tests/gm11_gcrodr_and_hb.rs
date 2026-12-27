//! Integration tests for Sprint GM11 Track A:
//! - Parks et al. (2006) recycled Krylov solver [`GcroDr`] on sequential shifted/perturbed real
//!   (`f64`, `f32`) and complex RF frequency-sweep (`Complex64`, `Complex32`) linear systems,
//!   exact subspace invariants `A M⁻¹ U_k = C_k` and `C_kᴴ C_k = I_k`, `clear_subspace`, and edge
//!   sizes (`n = 0, 1, 3`).
//! - Frequency-domain [`BlockDiagonalPreconditioner`], [`CirculantBlockPreconditioner`], and
//!   [`RealCirculantBlockPreconditioner`] with real multi-threaded parallel fission parity,
//!   `NoTrans` / `Trans` / `ConjTrans` adjoint accuracy, and nonlinear Harmonic-Balance (`HB`)
//!   Jacobian preconditioning.
#![forbid(unsafe_code)]

use gemmstone_core::{
    Accum, Arithmetic, Complex, Complex32, Complex64, ConjTrans, Elementary, Executor, Float,
    IdentityPreconditioner, KernelReal, KernelScalar, LANE_ALIGN, LinOp, Magnitude, MemBuffer,
    MemStack, One, ParallelBackend, Preconditioner, SolveError, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_krylov::{
    Gmres, IterativeOptions, StoppingNorm, TerminationReason,
    gcrodr::{GcroDr, GcroDrOptions},
    hb_precond::{
        BlockDiagonalPreconditioner, CirculantBlockPreconditioner, RealCirculantBlockPreconditioner,
    },
};
use gemmstone_matrix::Mat;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Multi-threaded scoped ParallelBackend for parallel vs sequential parity tests
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ScopedPool {
    lanes: usize,
    lower: Vec<Arc<ScopedPool>>,
    join_calls: Arc<AtomicUsize>,
}

impl ScopedPool {
    fn new(lanes: usize) -> Self {
        let lanes = lanes.max(1);
        let join_calls = Arc::new(AtomicUsize::new(0));
        let mut nodes: Vec<Arc<ScopedPool>> = Vec::with_capacity(lanes);

        for count in 1..=lanes {
            let lower = nodes.clone();
            nodes.push(Arc::new(Self {
                lanes: count,
                lower,
                join_calls: Arc::clone(&join_calls),
            }));
        }

        let top = nodes.pop().expect("lanes >= 1");
        Arc::try_unwrap(top).unwrap_or_else(|arc| (*arc).clone())
    }

    fn executor(&self) -> Executor<'_> {
        Executor::from_backend(self)
    }

    fn join_count(&self) -> usize {
        self.join_calls.load(Ordering::Relaxed)
    }

    fn boundary(index: usize, lanes: usize, parts: usize) -> usize {
        ((index as u128 * lanes as u128) / parts as u128) as usize
    }

    fn sub_lanes(&self, count: usize) -> Option<&dyn ParallelBackend> {
        if count == 0 || count > self.lanes {
            None
        } else if count == self.lanes {
            Some(self)
        } else {
            Some(&*self.lower[count - 1])
        }
    }

    fn slice_lane_storage(stack: &mut MemStack, lanes: usize) -> (&mut [MaybeUninit<u8>], usize) {
        let pad = stack.as_ptr().align_offset(LANE_ALIGN);
        let usable = stack.len_bytes().saturating_sub(pad);
        let stride = (usable / lanes) & !(LANE_ALIGN - 1);

        if stride == 0 {
            return (&mut [], 0);
        }

        let (buf, _) = stack.make_aligned_uninit::<u8>(lanes * stride, LANE_ALIGN);
        (buf, stride)
    }
}

impl ParallelBackend for ScopedPool {
    fn lanes(&self) -> usize {
        self.lanes
    }

    fn fission_part(&self, part_index: usize, total_parts: usize) -> Option<&dyn ParallelBackend> {
        if total_parts == 0 || part_index >= total_parts {
            return None;
        }

        let lo = Self::boundary(part_index, self.lanes, total_parts);
        let hi = Self::boundary(part_index + 1, self.lanes, total_parts);
        let share = hi.saturating_sub(lo).max(1);

        self.sub_lanes(share)
    }

    fn fission_for_each(
        &self,
        n: usize,
        stack: &mut MemStack,
        f: &(dyn Fn(usize, Executor<'_>, &mut MemStack) + Sync),
    ) {
        if n == 0 {
            return;
        }

        if n == 1 || self.lanes <= 1 {
            let sub = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            for i in 0..n {
                f(i, sub, stack);
            }
            return;
        }

        let (buf, stride) = Self::slice_lane_storage(stack, self.lanes);
        let (lane0, _) = buf.split_at_mut(stride);
        let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);

        for i in 0..n {
            f(i, exec, MemStack::new(lane0));
        }
    }

    fn join_raw(
        &self,
        stack: &mut MemStack,
        left: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
        right: &mut (dyn FnMut(Executor<'_>, &mut MemStack) + Send),
    ) {
        if self.lanes <= 1 {
            let sub = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);
            left(sub, stack);
            right(sub, stack);
            return;
        }

        self.join_calls.fetch_add(1, Ordering::Relaxed);

        let left_lanes = self.lanes / 2;
        let right_lanes = self.lanes - left_lanes;
        let left_exec = self
            .sub_lanes(left_lanes)
            .map_or(Executor::Seq, Executor::Backend);
        let right_exec = self
            .sub_lanes(right_lanes)
            .map_or(Executor::Seq, Executor::Backend);

        let (buf, stride) = Self::slice_lane_storage(stack, self.lanes);
        let (left_buf, right_buf) = buf.split_at_mut(left_lanes * stride);

        std::thread::scope(|s| {
            let handle = s.spawn(move || right(right_exec, MemStack::new(right_buf)));
            left(left_exec, MemStack::new(left_buf));
            handle.join().expect("worker thread panicked");
        });
    }
}

// ---------------------------------------------------------------------------
// Dense LU preconditioner supporting NoTrans, Trans, and ConjTrans + MemStack scratch
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DenseLuPrecond<T: KernelScalar> {
    n: usize,
    lu: Vec<T>,
    piv: Vec<usize>,
}

impl<T: KernelScalar> DenseLuPrecond<T> {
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

impl<T: KernelScalar> Preconditioner<T> for DenseLuPrecond<T> {
    fn dim(&self) -> usize {
        self.n
    }

    fn apply_scratch_req(&self, _exec: Executor<'_>) -> StackReq {
        StackReq::new_aligned::<T>(self.n, LANE_ALIGN)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.n;

        if r.len() != n || z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }

        let (mut tmp, _) = scratch.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        match trans {
            ConjTrans::NoTrans => {
                // P A = L U  =>  A⁻¹ r = U⁻¹ L⁻¹ P r.
                for (i, &p) in self.piv.iter().enumerate() {
                    tmp[i] = r[p];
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

                for i in 0..n {
                    z[i] = tmp[i];
                }
            }
            ConjTrans::Trans | ConjTrans::ConjTrans => {
                // P A = L U  =>  Aᵀ = Uᵀ Lᵀ P  =>  A⁻ᵀ r = Pᵀ L⁻ᵀ U⁻ᵀ r (and conj for ConjTrans).
                let conj = matches!(trans, ConjTrans::ConjTrans);
                let elem = |val: T| if conj { val.conj() } else { val };

                for i in 0..n {
                    tmp[i] = r[i];
                }

                // Forward solve with Uᵀ / Uᴴ (lower triangular).
                for i in 0..n {
                    let mut sum = tmp[i];
                    for k in 0..i {
                        sum = Arithmetic::mul_add(-elem(self.lu[k * n + i]), tmp[k], sum);
                    }
                    tmp[i] = KernelScalar::div_fast(sum, elem(self.lu[i * n + i]));
                }

                // Backward solve with Lᵀ / Lᴴ (unit upper triangular).
                for i in (0..n).rev() {
                    let mut sum = tmp[i];
                    for k in (i + 1)..n {
                        sum = Arithmetic::mul_add(-elem(self.lu[k * n + i]), tmp[k], sum);
                    }
                    tmp[i] = sum;
                }

                // Apply Pᵀ: z[piv[i]] = tmp[i].
                for (i, &p) in self.piv.iter().enumerate() {
                    z[p] = tmp[i];
                }
            }
        }

        Ok(())
    }
}

/// Wrapper around any [`LinOp<T>`] counting exact `apply` calls (matvecs).
struct CountingOp<'a, T: KernelScalar, A: LinOp<T> + ?Sized> {
    inner: &'a A,
    matvecs: AtomicUsize,
    _marker: std::marker::PhantomData<fn(T) -> T>,
}

impl<'a, T: KernelScalar, A: LinOp<T> + ?Sized> CountingOp<'a, T, A> {
    fn new(inner: &'a A) -> Self {
        Self {
            inner,
            matvecs: AtomicUsize::new(0),
            _marker: std::marker::PhantomData,
        }
    }

    fn matvecs(&self) -> usize {
        self.matvecs.load(Ordering::Relaxed)
    }
}

impl<T: KernelScalar, A: LinOp<T> + ?Sized> LinOp<T> for CountingOp<'_, T, A> {
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.inner.apply_scratch_req(exec)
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
        self.matvecs.fetch_add(1, Ordering::Relaxed);
        self.inner.apply(x, y, accum, alpha, exec, scratch)
    }
}

/// Simple diagonal Jacobi preconditioner.
struct JacobiPrecond<T: KernelScalar> {
    inv_diag: Vec<T>,
}

impl<T: KernelScalar> JacobiPrecond<T> {
    fn from_mat(a: &Mat<T>) -> Self {
        let inv_diag = (0..a.nrows())
            .map(|i| KernelScalar::div_fast(T::ONE, a[(i, i)]))
            .collect();
        Self { inv_diag }
    }
}

impl<T: KernelScalar> Preconditioner<T> for JacobiPrecond<T> {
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
}

fn rel_residual<T: KernelScalar, A: LinOp<T>>(a: &A, x: &[T], b: &[T]) -> T::Real {
    let mut r = b.to_vec();
    let mut buf = MemBuffer::new(a.apply_scratch_req(Executor::Seq));

    a.apply(
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut r),
        Accum::Add,
        -T::ONE,
        Executor::Seq,
        MemStack::new(&mut buf),
    )
    .unwrap();

    let r_norm = gemmstone_krylov::norm2(&r);
    let b_norm = gemmstone_krylov::norm2(b);
    KernelScalar::div_fast(r_norm, b_norm.max(T::Real::ONE))
}

fn verify_gcrodr_invariants<T: KernelScalar, A: LinOp<T>, P: Preconditioner<T>>(
    solver: &GcroDr<T>,
    op: &A,
    precond: &P,
    tol: T::Real,
) {
    let k = solver.recycled_dim();
    assert!(k > 0, "expected non-empty recycled subspace");
    let n = op.nrows();

    // 1. Orthonormality: C_k^H C_k = I_k.
    for i in 0..k {
        let ci = solver.c_column(i).unwrap();

        for j in 0..k {
            let cj = solver.c_column(j).unwrap();
            let mut dot = T::ZERO;

            for r in 0..n {
                dot = Arithmetic::mul_add(ci[r].conj(), cj[r], dot);
            }

            let expected = if i == j { T::ONE } else { T::ZERO };
            let err = (dot - expected).abs();
            assert!(
                err < tol,
                "C_k^H C_k mismatch at ({i}, {j}): err = {err:?} (tol = {tol:?})"
            );
        }
    }

    // 2. Exact subspace relation: A M⁻¹ U_k = C_k.
    let mut z = vec![T::ZERO; n];
    let mut w = vec![T::ZERO; n];
    let mut buf = MemBuffer::new(
        op.apply_scratch_req(Executor::Seq)
            .or(precond.apply_scratch_req(Executor::Seq)),
    );

    for j in 0..k {
        let uj = solver.u_column(j).unwrap();
        let cj = solver.c_column(j).unwrap();

        precond
            .apply(
                VectorView::from_slice(uj),
                VectorViewMut::from_slice(&mut z),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
        op.apply(
            VectorView::from_slice(&z),
            VectorViewMut::from_slice(&mut w),
            Accum::Replace,
            T::ONE,
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .unwrap();

        let mut err_sq = T::Real::ZERO;
        for r in 0..n {
            err_sq += (w[r] - cj[r]).abs_sq();
        }
        let err = err_sq.sqrt();
        assert!(
            err < tol,
            "A M⁻¹ u_{j} != c_{j}: ||A M⁻¹ u_j - c_j||_2 = {err:?} (tol = {tol:?})"
        );
    }
}

/// Deterministic pseudo-random generator for reproducible test matrices and right-hand sides.
struct TestRng(u64);

impl TestRng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let bits = z >> 11;
        2.0 * ((bits as f64) * (1.0 / ((1u64 << 53) as f64))) - 1.0
    }
}

/// Build an `n × n` real nonsymmetric matrix with `n_small` clustered small eigenvalues
/// (including real and complex conjugate pairs near 0.005..0.06) and remaining eigenvalues in
/// `[4.0, 12.0]` with nontrivial upper-triangular and banded coupling.
fn build_clustered_small_real_matrix(n: usize) -> (Mat<f64>, Mat<f64>) {
    let mut a0 = Mat::zeros(n, n);

    // 10 clustered small eigenvalues: 2 conjugate pairs + 6 real small modes.
    // Pair 1: 0.008 +/- 0.005i
    a0[(0, 0)] = 0.008;
    a0[(0, 1)] = 0.005;
    a0[(1, 0)] = -0.005;
    a0[(1, 1)] = 0.008;

    // Pair 2: 0.022 +/- 0.009i
    a0[(2, 2)] = 0.022;
    a0[(2, 3)] = 0.009;
    a0[(3, 2)] = -0.009;
    a0[(3, 3)] = 0.022;

    // 6 small real modes
    let small_reals = [0.004, 0.012, 0.018, 0.031, 0.045, 0.062];
    for (idx, &lam) in small_reals.iter().enumerate() {
        a0[(4 + idx, 4 + idx)] = lam;
    }

    // Remaining modes smoothly distributed in [4.0, 11.5] with non-symmetric bidiagonal coupling.
    for i in 10..n {
        let frac = ((i - 10) as f64) / ((n - 10).max(1) as f64);
        a0[(i, i)] = 4.0 + 7.5 * frac;
    }

    for i in 0..(n - 1) {
        if i >= 10 {
            a0[(i, i + 1)] = 0.35;
            a0[(i + 1, i)] = -0.22;
        }
    }

    // Add strong non-normal upper coupling from bulk modes into small modes so the problem is
    // genuinely non-symmetric and non-normal while preserving the exact small-eigenvalue spectrum.
    let mut rng = TestRng::new(0x1357_2468_abcd_ef01);
    for i in 0..10 {
        for j in 10..n {
            if (i + j) % 7 == 0 {
                a0[(i, j)] = 0.15 * rng.next_f64();
            }
        }
    }

    // Apply a smooth orthogonal Householder-like mixing on pairs of indices so the small
    // invariant subspace is not axis-aligned.
    let mut q_mix = a0;
    for step in 0..n {
        let j = (step * 37 + 13) % n;
        if step == j {
            continue;
        }
        let theta = 0.35 + 0.1 * ((step % 5) as f64);
        let (s, c) = theta.sin_cos();

        // Left multiply rows (step, j) by Givens(c, s).
        for col in 0..n {
            let a = q_mix[(step, col)];
            let b = q_mix[(j, col)];
            q_mix[(step, col)] = c * a + s * b;
            q_mix[(j, col)] = -s * a + c * b;
        }

        // Right multiply cols (step, j) by Givens(c, s)^T.
        for row in 0..n {
            let a = q_mix[(row, step)];
            let b = q_mix[(row, j)];
            q_mix[(row, step)] = c * a + s * b;
            q_mix[(row, j)] = -s * a + c * b;
        }
    }

    // Build a nonsymmetric sparse-like perturbation matrix `E`.
    let mut e = Mat::zeros(n, n);
    for i in 0..n {
        e[(i, i)] = 0.4 + 0.3 * ((i % 7) as f64 / 7.0);
        if i + 1 < n {
            e[(i, i + 1)] = 0.12;
            e[(i + 1, i)] = -0.09;
        }
    }

    (q_mix, e)
}

// ---------------------------------------------------------------------------
// 1. Sequential Shifted / Perturbed Real f64 Systems: GcroDr vs Gmres
// ---------------------------------------------------------------------------

#[test]
fn gcrodr_sequential_shifted_real_f64_achieves_2x_matvec_reduction() {
    let n = 200usize;
    let (a0, e_pert) = build_clustered_small_real_matrix(n);
    let precond = IdentityPreconditioner::new(n);

    let shifts = [0.0_f64, 0.0008, 0.0016, 0.0024, 0.0032, 0.0040];
    let mut rng = TestRng::new(0xfeed_face_cafe_babe);
    let rhs_list: Vec<Vec<f64>> = (0..shifts.len())
        .map(|_| (0..n).map(|_| rng.next_f64()).collect())
        .collect();

    let gmres_opts = IterativeOptions::<f64>::default()
        .with_restart(25)
        .with_max_iterations(1500)
        .with_rtol(1e-10);

    let mut gcrodr = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(25)
            .with_recycle_dim(10)
            .with_max_iterations(1500)
            .with_rtol(1e-10),
    );

    let mut gmres_matvecs_2_to_6 = 0usize;
    let mut gcrodr_matvecs_2_to_6 = 0usize;
    let mut gmres_iters_2_to_6 = 0usize;
    let mut gcrodr_iters_2_to_6 = 0usize;

    for (sys_idx, (&delta, rhs)) in shifts.iter().zip(&rhs_list).enumerate() {
        let a_s = Mat::from_fn(n, n, |r, c| a0[(r, c)] + delta * e_pert[(r, c)]);

        let gmres_op = CountingOp::new(&a_s);
        let mut x_gmres = vec![0.0_f64; n];
        let mut buf_gmres =
            MemBuffer::new(Gmres::scratch_req(&gmres_op, &precond, 25, Executor::Seq));

        let gmres_out = Gmres::solve_in_place(
            &gmres_op,
            &precond,
            VectorView::from_slice(rhs),
            VectorViewMut::from_slice(&mut x_gmres),
            gmres_opts,
            Executor::Seq,
            &mut buf_gmres,
        )
        .unwrap();

        assert!(
            gmres_out.is_converged(),
            "GMRES failed on real system {sys_idx}: {gmres_out:?}"
        );
        let gmres_rel = rel_residual(&a_s, &x_gmres, rhs);
        assert!(
            gmres_rel < 1e-10,
            "GMRES system {sys_idx} rel residual = {gmres_rel:.3e}"
        );

        let gcro_op = CountingOp::new(&a_s);
        let mut x_gcro = vec![0.0_f64; n];
        let mut buf_gcro = MemBuffer::new(GcroDr::<f64>::scratch_req(
            &gcro_op,
            &precond,
            Executor::Seq,
        ));

        let gcro_out = gcrodr
            .solve_in_place(
                &gcro_op,
                &precond,
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(&mut x_gcro),
                Executor::Seq,
                &mut buf_gcro,
            )
            .unwrap();

        assert!(
            gcro_out.is_converged(),
            "GCRO-DR failed on real system {sys_idx}: {gcro_out:?}"
        );
        let gcro_rel = rel_residual(&a_s, &x_gcro, rhs);
        assert!(
            gcro_rel < 1e-10,
            "GCRO-DR system {sys_idx} rel residual = {gcro_rel:.3e}"
        );

        verify_gcrodr_invariants(&gcrodr, &a_s, &precond, 1e-11);

        if sys_idx >= 1 {
            gmres_matvecs_2_to_6 += gmres_op.matvecs();
            gcrodr_matvecs_2_to_6 += gcro_op.matvecs();
            gmres_iters_2_to_6 += gmres_out.iterations();
            gcrodr_iters_2_to_6 += gcro_out.iterations();
        }
    }

    let matvec_ratio = (gmres_matvecs_2_to_6 as f64) / (gcrodr_matvecs_2_to_6 as f64);
    let iter_ratio = (gmres_iters_2_to_6 as f64) / (gcrodr_iters_2_to_6 as f64);

    eprintln!(
        "[real f64 6-sys] systems 2..6: GMRES matvecs={gmres_matvecs_2_to_6} iters={gmres_iters_2_to_6} | GCRO-DR matvecs={gcrodr_matvecs_2_to_6} iters={gcrodr_iters_2_to_6} | matvec={matvec_ratio:.2}x iter={iter_ratio:.2}x"
    );

    assert!(
        matvec_ratio >= 2.0,
        "expected >= 2x matvec reduction on real f64 sequence: GMRES={gmres_matvecs_2_to_6}, GCRO-DR={gcrodr_matvecs_2_to_6}, ratio={matvec_ratio:.2}x"
    );
    assert!(
        iter_ratio >= 2.0,
        "expected >= 2x iteration reduction on real f64 sequence: GMRES={gmres_iters_2_to_6}, GCRO-DR={gcrodr_iters_2_to_6}, ratio={iter_ratio:.2}x"
    );
}

// ---------------------------------------------------------------------------
// 2. Sequential Complex RF Frequency-Sweep (Complex64): GcroDr vs Gmres
// ---------------------------------------------------------------------------

#[test]
fn gcrodr_sequential_complex_rf_frequency_sweep_achieves_2x_reduction() {
    let n = 180usize;

    // Build RF network (G + j * omega_s * C + Delta_s) with 10 near-resonant small-magnitude
    // modes and well-conditioned high-conductance bulk modes, then apply a unitary mixing so the
    // resonant subspace is dense and non-aligned.
    let mut g_mat = Mat::<Complex64>::zeros(n, n);
    let mut c_mat = Mat::<Complex64>::zeros(n, n);

    let resonant_g = [
        Complex64::new(0.006, 0.004),
        Complex64::new(0.009, -0.006),
        Complex64::new(0.014, 0.008),
        Complex64::new(0.019, -0.011),
        Complex64::new(0.025, 0.015),
        Complex64::new(0.031, -0.012),
        Complex64::new(0.038, 0.019),
        Complex64::new(0.044, -0.021),
        Complex64::new(0.052, 0.016),
        Complex64::new(0.060, -0.024),
    ];

    for (i, &val) in resonant_g.iter().enumerate() {
        g_mat[(i, i)] = val;
        c_mat[(i, i)] = Complex64::new(0.004 + 0.001 * (i as f64), 0.0);
    }

    for i in 10..n {
        let frac = ((i - 10) as f64) / ((n - 10) as f64);
        g_mat[(i, i)] = Complex64::new(4.5 + 6.5 * frac, 0.4 * (frac - 0.5));
        c_mat[(i, i)] = Complex64::new(0.35 + 0.25 * frac, 0.0);
    }

    for i in 10..(n - 1) {
        g_mat[(i, i + 1)] = Complex64::new(0.28, -0.14);
        g_mat[(i + 1, i)] = Complex64::new(-0.19, 0.11);
        c_mat[(i, i + 1)] = Complex64::new(0.04, 0.0);
        c_mat[(i + 1, i)] = Complex64::new(0.04, 0.0);
    }

    let mut rng = TestRng::new(0x0102_0304_0506_0708);
    for i in 0..10 {
        for j in 10..n {
            if (i + j) % 6 == 0 {
                g_mat[(i, j)] = Complex64::new(0.12 * rng.next_f64(), 0.08 * rng.next_f64());
            }
        }
    }

    // Apply identical orthogonal Givens similarity to both G and C.
    for step in 0..n {
        let j = (step * 41 + 17) % n;
        if step == j {
            continue;
        }
        let theta = 0.28 + 0.09 * ((step % 6) as f64);
        let (s, c) = theta.sin_cos();
        let cs = Complex64::new(c, 0.0);
        let ss = Complex64::new(s, 0.0);

        for mat in [&mut g_mat, &mut c_mat] {
            for col in 0..n {
                let a = mat[(step, col)];
                let b = mat[(j, col)];
                mat[(step, col)] = cs * a + ss * b;
                mat[(j, col)] = -ss * a + cs * b;
            }
            for row in 0..n {
                let a = mat[(row, step)];
                let b = mat[(row, j)];
                mat[(row, step)] = cs * a + ss * b;
                mat[(row, j)] = -ss * a + cs * b;
            }
        }
    }

    let omegas = [1.00_f64, 1.03, 1.06, 1.09, 1.12, 1.15];
    let rhs_list: Vec<Vec<Complex64>> = (0..omegas.len())
        .map(|_| {
            (0..n)
                .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
                .collect()
        })
        .collect();

    let precond = IdentityPreconditioner::new(n);
    let gmres_opts = IterativeOptions::<f64>::default()
        .with_restart(25)
        .with_max_iterations(1500)
        .with_rtol(1e-10);

    let mut gcrodr = GcroDr::<Complex64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(25)
            .with_recycle_dim(10)
            .with_max_iterations(1500)
            .with_rtol(1e-10),
    );

    let mut gmres_matvecs_2_to_6 = 0usize;
    let mut gcrodr_matvecs_2_to_6 = 0usize;
    let mut gmres_iters_2_to_6 = 0usize;
    let mut gcrodr_iters_2_to_6 = 0usize;

    for (sys_idx, (&omega, rhs)) in omegas.iter().zip(&rhs_list).enumerate() {
        let jw = Complex64::new(0.0, omega);
        let delta_scale = 0.001 * (sys_idx as f64);
        let a_s = Mat::from_fn(n, n, |r, c| {
            let pert = if r == c {
                Complex64::new(delta_scale, -0.5 * delta_scale)
            } else {
                Complex64::ZERO
            };
            g_mat[(r, c)] + jw * c_mat[(r, c)] + pert
        });

        let gmres_op = CountingOp::new(&a_s);
        let mut x_gmres = vec![Complex64::ZERO; n];
        let mut buf_gmres =
            MemBuffer::new(Gmres::scratch_req(&gmres_op, &precond, 25, Executor::Seq));

        let gmres_out = Gmres::solve_in_place(
            &gmres_op,
            &precond,
            VectorView::from_slice(rhs),
            VectorViewMut::from_slice(&mut x_gmres),
            gmres_opts,
            Executor::Seq,
            &mut buf_gmres,
        )
        .unwrap();

        assert!(
            gmres_out.is_converged(),
            "Complex GMRES failed at freq {sys_idx}: {gmres_out:?}"
        );
        let gmres_rel = rel_residual(&a_s, &x_gmres, rhs);
        assert!(
            gmres_rel < 1e-10,
            "Complex GMRES freq {sys_idx} rel residual = {gmres_rel:.3e}"
        );

        let gcro_op = CountingOp::new(&a_s);
        let mut x_gcro = vec![Complex64::ZERO; n];
        let mut buf_gcro = MemBuffer::new(GcroDr::<Complex64>::scratch_req(
            &gcro_op,
            &precond,
            Executor::Seq,
        ));

        let gcro_out = gcrodr
            .solve_in_place(
                &gcro_op,
                &precond,
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(&mut x_gcro),
                Executor::Seq,
                &mut buf_gcro,
            )
            .unwrap();

        assert!(
            gcro_out.is_converged(),
            "Complex GCRO-DR failed at freq {sys_idx}: {gcro_out:?}"
        );
        let gcro_rel = rel_residual(&a_s, &x_gcro, rhs);
        assert!(
            gcro_rel < 1e-10,
            "Complex GCRO-DR freq {sys_idx} rel residual = {gcro_rel:.3e}"
        );

        verify_gcrodr_invariants(&gcrodr, &a_s, &precond, 1e-11);

        if sys_idx >= 1 {
            gmres_matvecs_2_to_6 += gmres_op.matvecs();
            gcrodr_matvecs_2_to_6 += gcro_op.matvecs();
            gmres_iters_2_to_6 += gmres_out.iterations();
            gcrodr_iters_2_to_6 += gcro_out.iterations();
        }
    }

    let matvec_ratio = (gmres_matvecs_2_to_6 as f64) / (gcrodr_matvecs_2_to_6 as f64);
    let iter_ratio = (gmres_iters_2_to_6 as f64) / (gcrodr_iters_2_to_6 as f64);

    eprintln!(
        "[complex64 RF 6-freq] systems 2..6: GMRES matvecs={gmres_matvecs_2_to_6} iters={gmres_iters_2_to_6} | GCRO-DR matvecs={gcrodr_matvecs_2_to_6} iters={gcrodr_iters_2_to_6} | matvec={matvec_ratio:.2}x iter={iter_ratio:.2}x"
    );

    assert!(
        matvec_ratio >= 2.0,
        "expected >= 2x matvec reduction on Complex64 RF sweep: GMRES={gmres_matvecs_2_to_6}, GCRO-DR={gcrodr_matvecs_2_to_6}, ratio={matvec_ratio:.2}x"
    );
    assert!(
        iter_ratio >= 2.0,
        "expected >= 2x iteration reduction on Complex64 RF sweep: GMRES={gmres_iters_2_to_6}, GCRO-DR={gcrodr_iters_2_to_6}, ratio={iter_ratio:.2}x"
    );
}

// ---------------------------------------------------------------------------
// 3. f32 & Complex32 Parity, Non-Identity Preconditioner Invariants, clear_subspace & Edge Sizes
// ---------------------------------------------------------------------------

#[test]
fn gcrodr_f32_and_complex32_parity_preconditioned_invariants_and_clear_subspace() {
    let n = 40usize;
    let mut rng = TestRng::new(0x3232_6464_9898_abab);

    // Real f32 sequential solve with nontrivial Jacobi right preconditioner.
    let a1_f32 = Mat::from_fn(n, n, |r, c| {
        if r == c {
            if r < 4 {
                0.25_f32 + 0.08 * (r as f32)
            } else {
                3.5_f32 + 0.15 * (r as f32)
            }
        } else if c == r + 1 {
            0.35_f32
        } else if r == c + 1 {
            -0.28_f32
        } else {
            0.0_f32
        }
    });
    let a2_f32 = Mat::from_fn(n, n, |r, c| {
        a1_f32[(r, c)] + if r == c { 0.04_f32 } else { 0.0 }
    });
    let p1_f32 = JacobiPrecond::from_mat(&a1_f32);
    let p2_f32 = JacobiPrecond::from_mat(&a2_f32);

    let b1_f32: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();
    let b2_f32: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();

    let mut solver_f32 = GcroDr::<f32>::new(
        GcroDrOptions::default()
            .with_subspace_dim(12)
            .with_recycle_dim(5)
            .with_rtol(1e-5),
    );

    let x1 = solver_f32
        .solve(&a1_f32, &p1_f32, VectorView::from_slice(&b1_f32))
        .unwrap();
    assert!(rel_residual(&a1_f32, x1.as_slice(), &b1_f32) < 1e-4);
    verify_gcrodr_invariants(&solver_f32, &a1_f32, &p1_f32, 1e-4);

    // Solve second system with changed A AND changed M; invariants must update for (A2, M2).
    let x2 = solver_f32
        .solve(&a2_f32, &p2_f32, VectorView::from_slice(&b2_f32))
        .unwrap();
    assert!(rel_residual(&a2_f32, x2.as_slice(), &b2_f32) < 1e-4);
    verify_gcrodr_invariants(&solver_f32, &a2_f32, &p2_f32, 1e-4);

    // clear_subspace resets recycled dimension to 0.
    solver_f32.clear_subspace();
    assert_eq!(solver_f32.recycled_dim(), 0);
    assert_eq!(solver_f32.subspace_problem_dim(), 0);

    let x2_fresh = solver_f32
        .solve(&a2_f32, &p2_f32, VectorView::from_slice(&b2_f32))
        .unwrap();
    assert!(rel_residual(&a2_f32, x2_fresh.as_slice(), &b2_f32) < 1e-4);
    assert!(solver_f32.recycled_dim() > 0);

    // Complex32 sequential solve with nontrivial complex Jacobi right preconditioner.
    let a1_c32 = Mat::from_fn(n, n, |r, c| {
        if r == c {
            if r < 4 {
                Complex32::new(0.3 + 0.07 * (r as f32), 0.15 * ((r as f32) - 1.5))
            } else {
                Complex32::new(4.0 + 0.12 * (r as f32), 0.5)
            }
        } else if c == r + 1 {
            Complex32::new(0.25, -0.15)
        } else if r == c + 1 {
            Complex32::new(-0.2, 0.12)
        } else {
            Complex32::ZERO
        }
    });
    let a2_c32 = Mat::from_fn(n, n, |r, c| {
        a1_c32[(r, c)]
            + if r == c {
                Complex32::new(0.02, 0.05)
            } else {
                Complex32::ZERO
            }
    });
    let p1_c32 = JacobiPrecond::from_mat(&a1_c32);
    let p2_c32 = JacobiPrecond::from_mat(&a2_c32);

    let b1_c32: Vec<Complex32> = (0..n)
        .map(|_| Complex32::new(rng.next_f64() as f32, rng.next_f64() as f32))
        .collect();
    let b2_c32: Vec<Complex32> = (0..n)
        .map(|_| Complex32::new(rng.next_f64() as f32, rng.next_f64() as f32))
        .collect();

    let mut solver_c32 = GcroDr::<Complex32>::new(
        GcroDrOptions::default()
            .with_subspace_dim(12)
            .with_recycle_dim(5)
            .with_rtol(1e-5),
    );

    let xc1 = solver_c32
        .solve(&a1_c32, &p1_c32, VectorView::from_slice(&b1_c32))
        .unwrap();
    assert!(rel_residual(&a1_c32, xc1.as_slice(), &b1_c32) < 1e-4);
    verify_gcrodr_invariants(&solver_c32, &a1_c32, &p1_c32, 1e-4);

    let xc2 = solver_c32
        .solve(&a2_c32, &p2_c32, VectorView::from_slice(&b2_c32))
        .unwrap();
    assert!(rel_residual(&a2_c32, xc2.as_slice(), &b2_c32) < 1e-4);
    verify_gcrodr_invariants(&solver_c32, &a2_c32, &p2_c32, 1e-4);
}

#[test]
fn gcrodr_edge_sizes_n0_n1_n3_linf_and_dimension_change() {
    let mut solver = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(30)
            .with_recycle_dim(10)
            .with_rtol(1e-12),
    );

    // n = 0
    let a0 = Mat::<f64>::zeros(0, 0);
    let p0 = IdentityPreconditioner::new(0);
    let (x0, out0) = solver
        .solve_with_outcome(&a0, &p0, VectorView::from_slice(&[]), Executor::Seq)
        .unwrap();
    assert!(out0.is_converged());
    assert_eq!(out0.iterations(), 0);
    assert_eq!(x0.len(), 0);
    assert_eq!(solver.recycled_dim(), 0);

    // n = 1
    let a1 = Mat::from_row_major_vec(1, 1, vec![3.5_f64]).unwrap();
    let p1 = IdentityPreconditioner::new(1);
    let (x1, out1) = solver
        .solve_with_outcome(&a1, &p1, VectorView::from_slice(&[7.0]), Executor::Seq)
        .unwrap();
    assert!(out1.is_converged());
    assert!((x1[0] - 2.0).abs() < 1e-13);
    assert_eq!(solver.recycled_dim(), 0);

    // n = 3 (with two consecutive solves reusing the clamped k = 2 subspace)
    let a3 = Mat::from_row_major_vec(
        3,
        3,
        vec![4.0_f64, 1.0, -0.5, -0.3, 5.0, 0.7, 0.2, -0.4, 3.0],
    )
    .unwrap();
    let p3 = JacobiPrecond::from_mat(&a3);
    let b3_1 = [1.0_f64, -2.0, 3.0];
    let b3_2 = [-0.5_f64, 4.0, -1.5];

    let (x3_1, out3_1) = solver
        .solve_with_outcome(&a3, &p3, VectorView::from_slice(&b3_1), Executor::Seq)
        .unwrap();
    assert!(out3_1.is_converged());
    assert!(rel_residual(&a3, x3_1.as_slice(), &b3_1) < 1e-12);
    assert!(solver.recycled_dim() > 0 && solver.recycled_dim() <= 2);
    verify_gcrodr_invariants(&solver, &a3, &p3, 1e-12);

    // Second solve on n = 3 with StoppingNorm::LInf.
    solver.set_options(solver.options().with_norm(StoppingNorm::LInf));
    let (x3_2, out3_2) = solver
        .solve_with_outcome(&a3, &p3, VectorView::from_slice(&b3_2), Executor::Seq)
        .unwrap();
    assert!(out3_2.is_converged());
    assert!(rel_residual(&a3, x3_2.as_slice(), &b3_2) < 1e-12);
    verify_gcrodr_invariants(&solver, &a3, &p3, 1e-12);

    // Non-finite input produces TerminationReason::NonFinite cleanly.
    let bad_rhs = [1.0_f64, f64::NAN, 0.0];
    let (_, bad_out) = solver
        .solve_with_outcome(&a3, &p3, VectorView::from_slice(&bad_rhs), Executor::Seq)
        .unwrap();
    assert!(matches!(
        bad_out,
        gemmstone_krylov::IterativeOutcome::NotConverged {
            reason: TerminationReason::NonFinite,
            ..
        }
    ));

    // max_iterations = 0 checks only the initial guess without modifying x.
    let mut zero_budget = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_max_iterations(0)
            .with_rtol(1e-12),
    );
    let mut x_zero = [0.0_f64; 3];
    let mut ctx_buf = MemBuffer::new(GcroDr::<f64>::scratch_req(&a3, &p3, Executor::Seq));
    let out_zero = zero_budget
        .solve_with_context(
            &a3,
            &p3,
            VectorView::from_slice(&b3_1),
            VectorViewMut::from_slice(&mut x_zero),
            &mut ctx_buf,
        )
        .unwrap();
    assert!(matches!(
        out_zero,
        gemmstone_krylov::IterativeOutcome::NotConverged {
            reason: TerminationReason::MaxIterations,
            iterations: 0,
            ..
        }
    ));
    assert_eq!(x_zero, [0.0, 0.0, 0.0]);
}

// ---------------------------------------------------------------------------
// 4. BlockDiagonalPreconditioner: Parallel vs Sequential Parity & Solver Pairing
// ---------------------------------------------------------------------------

#[test]
fn block_diagonal_parallel_vs_sequential_parity_and_solver_integration() {
    let block_dims = [3usize, 5, 2, 7, 4, 6];
    let total_dim: usize = block_dims.iter().sum();
    let mut rng = TestRng::new(0xdead_beef_1234_5678);

    // Build non-symmetric complex blocks so NoTrans, Trans, and ConjTrans are all distinct.
    let mut raw_blocks: Vec<Mat<Complex64>> = Vec::new();
    let mut lu_blocks: Vec<DenseLuPrecond<Complex64>> = Vec::new();

    for &d in &block_dims {
        let m = Mat::from_fn(d, d, |r, c| {
            if r == c {
                Complex64::new(5.0 + 0.5 * (r as f64), 1.2 + 0.3 * (r as f64))
            } else {
                Complex64::new(0.4 * rng.next_f64(), 0.3 * rng.next_f64())
            }
        });
        lu_blocks.push(DenseLuPrecond::from_mat(&m));
        raw_blocks.push(m);
    }

    let precond = BlockDiagonalPreconditioner::<Complex64, _>::try_new(lu_blocks).unwrap();
    assert_eq!(precond.dim(), total_dim);
    assert_eq!(precond.num_blocks(), block_dims.len());

    // Assemble full block-diagonal matrix A for exact verification.
    let mut full_a = Mat::<Complex64>::zeros(total_dim, total_dim);
    let mut offset = 0usize;
    for m in &raw_blocks {
        let d = m.nrows();
        for r in 0..d {
            for c in 0..d {
                full_a[(offset + r, offset + c)] = m[(r, c)];
            }
        }
        offset += d;
    }

    let rhs: Vec<Complex64> = (0..total_dim)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();

    let pool = ScopedPool::new(4);
    let par_exec = pool.executor();

    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut z_seq = vec![Complex64::ZERO; total_dim];
        let mut z_par = vec![Complex64::ZERO; total_dim];

        let mut seq_buf = MemBuffer::new(precond.apply_scratch_req(Executor::Seq));
        let mut par_buf = MemBuffer::new(precond.apply_scratch_req(par_exec));

        precond
            .apply_trans(
                trans,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_seq),
                Executor::Seq,
                MemStack::new(&mut seq_buf),
            )
            .unwrap();

        precond
            .apply_trans(
                trans,
                VectorView::from_slice(&rhs),
                VectorViewMut::from_slice(&mut z_par),
                par_exec,
                MemStack::new(&mut par_buf),
            )
            .unwrap();

        // Verify exact parallel vs sequential parity and exact inverse `op(A) * z == rhs`.
        for i in 0..total_dim {
            assert!(
                (z_seq[i] - z_par[i]).abs() < 1e-14,
                "BlockDiagonal par vs seq mismatch for {trans:?} at {i}"
            );
        }

        let mut check = vec![Complex64::ZERO; total_dim];
        let mut op_buf = MemBuffer::new(full_a.apply_scratch_req(Executor::Seq));
        full_a
            .view()
            .apply_trans(
                trans,
                VectorView::from_slice(&z_par),
                VectorViewMut::from_slice(&mut check),
                Accum::Replace,
                Complex64::ONE,
                Executor::Seq,
                MemStack::new(&mut op_buf),
            )
            .unwrap();

        for i in 0..total_dim {
            assert!(
                (check[i] - rhs[i]).abs() < 1e-12,
                "BlockDiagonal inverse mismatch for {trans:?} at {i}"
            );
        }
    }

    assert!(
        pool.join_count() > 0,
        "expected parallel ScopedPool::join_raw to run"
    );

    // Undersized fixed scratch returns InsufficientScratch cleanly.
    let mut tiny_buf = MemBuffer::new(StackReq::new::<u8>(8));
    let mut z_tmp = vec![Complex64::ZERO; total_dim];
    let err = precond
        .apply(
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut z_tmp),
            par_exec,
            MemStack::new(&mut tiny_buf),
        )
        .unwrap_err();
    assert!(matches!(err, SolveError::InsufficientScratch { .. }));

    // Pair BlockDiagonalPreconditioner with Gmres and GcroDr on a weakly coupled system.
    let coupled_a = Mat::from_fn(total_dim, total_dim, |r, c| {
        let coupling = if r != c && (r + c) % 9 == 0 {
            Complex64::new(0.08, -0.05)
        } else {
            Complex64::ZERO
        };
        full_a[(r, c)] + coupling
    });

    let mut x_gmres = vec![Complex64::ZERO; total_dim];
    let mut gmres_buf = MemBuffer::new(Gmres::scratch_req(&coupled_a, &precond, 15, par_exec));
    let gmres_out = Gmres::solve_in_place(
        &coupled_a,
        &precond,
        VectorView::from_slice(&rhs),
        VectorViewMut::from_slice(&mut x_gmres),
        IterativeOptions::default()
            .with_restart(15)
            .with_rtol(1e-12),
        par_exec,
        &mut gmres_buf,
    )
    .unwrap();
    assert!(gmres_out.is_converged());
    assert!(gmres_out.iterations() <= 10);
    assert!(rel_residual(&coupled_a, &x_gmres, &rhs) < 1e-11);

    let mut gcrodr = GcroDr::<Complex64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(15)
            .with_recycle_dim(5)
            .with_rtol(1e-12),
    );
    let mut x_gcro = vec![Complex64::ZERO; total_dim];
    let mut gcro_buf = MemBuffer::new(GcroDr::<Complex64>::scratch_req(
        &coupled_a, &precond, par_exec,
    ));
    let gcro_out = gcrodr
        .solve_in_place(
            &coupled_a,
            &precond,
            VectorView::from_slice(&rhs),
            VectorViewMut::from_slice(&mut x_gcro),
            par_exec,
            &mut gcro_buf,
        )
        .unwrap();
    assert!(gcro_out.is_converged());
    assert!(gcro_out.iterations() <= 10);
    assert!(rel_residual(&coupled_a, &x_gcro, &rhs) < 1e-11);
}

// ---------------------------------------------------------------------------
// 5. Harmonic-Balance Block-Circulant & Modulated Nonlinear HB Jacobian Tests
// ---------------------------------------------------------------------------

/// Build signed harmonic frequency indices `k_h` for `H` samples:
/// - Odd `H`:  `0, 1, ..., (H-1)/2, -(H-1)/2, ..., -1`
/// - Even `H`: `0, 1, ..., H/2 - 1, 0 (Nyquist), -(H/2 - 1), ..., -1`
///
/// Guarantees `k_{(-h) mod H} = -k_h` so `(F_Hᴴ ⊗ I) blkdiag(G_0 + j k_h ω_0 C_0) (F_H ⊗ I)`
/// is strictly real.
fn signed_harmonic_indices(h: usize) -> Vec<i64> {
    (0..h)
        .map(|idx| {
            if idx == 0 || (h.is_multiple_of(2) && idx == h / 2) {
                0
            } else if idx <= h / 2 {
                idx as i64
            } else {
                (idx as i64) - (h as i64)
            }
        })
        .collect()
}

/// Assemble the exact dense `(H * nb) × (H * nb)` block-circulant matrix
/// `C = (F_Hᴴ ⊗ I_{nb}) blkdiag(Λ_0, ..., Λ_{H-1}) (F_H ⊗ I_{nb})`.
fn assemble_block_circulant_complex<R: KernelReal>(lambdas: &[Mat<Complex<R>>]) -> Mat<Complex<R>> {
    let h = lambdas.len();
    let nb = lambdas[0].nrows();
    let n = h * nb;
    let inv_h = KernelScalar::div_fast(R::ONE, R::from_f64(h as f64));

    // Block `(t, s)` of `C` is `C_{t - s} = (1 / H) sum_{k=0}^{H-1} exp(+j 2π k (t - s) / H) Λ_k`.
    let mut first_col_blocks: Vec<Mat<Complex<R>>> = Vec::with_capacity(h);

    for d in 0..h {
        let mut blk = Mat::<Complex<R>>::zeros(nb, nb);

        for (k, lam_k) in lambdas.iter().enumerate() {
            let angle = R::from_f64(core::f64::consts::TAU * ((k * d) as f64) / (h as f64));
            let (s, c) = Elementary::sin_cos(angle);
            let w = Complex::new(c, s).scale(inv_h);

            for r in 0..nb {
                for col in 0..nb {
                    blk[(r, col)] = Arithmetic::mul_add(w, lam_k[(r, col)], blk[(r, col)]);
                }
            }
        }

        first_col_blocks.push(blk);
    }

    let mut full = Mat::<Complex<R>>::zeros(n, n);

    for t in 0..h {
        for s in 0..h {
            let d = (t + h - s) % h;
            let blk = &first_col_blocks[d];

            for r in 0..nb {
                for c in 0..nb {
                    full[(t * nb + r, s * nb + c)] = blk[(r, c)];
                }
            }
        }
    }

    full
}

/// Build realistic non-symmetric LTI circuit matrices `(G_0, C_0)` of size `nb × nb`
/// (grounded conductances + ladder resistors + asymmetric transconductances + coupling caps).
fn build_lti_circuit_matrices(nb: usize) -> (Mat<f64>, Mat<f64>) {
    let mut g0 = Mat::zeros(nb, nb);
    let mut c0 = Mat::zeros(nb, nb);

    for i in 0..nb {
        // Grounded conductance + capacitance (with spread across nodes for nontrivial condition number).
        g0[(i, i)] = 0.05 + 0.15 * ((i % 4) as f64);
        c0[(i, i)] = 1.2 + 0.35 * ((i % 3) as f64);

        if i + 1 < nb {
            let g_link = 0.4;
            g0[(i, i)] += g_link;
            g0[(i + 1, i + 1)] += g_link;
            g0[(i, i + 1)] -= g_link;
            g0[(i + 1, i)] -= g_link;

            // Asymmetric transistor transconductance stage g_m (makes G_0 genuinely non-symmetric).
            let gm = 0.25 + 0.05 * ((i % 3) as f64);
            g0[(i + 1, i)] += gm;

            // Coupling capacitance.
            let c_link = 0.25;
            c0[(i, i)] += c_link;
            c0[(i + 1, i + 1)] += c_link;
            c0[(i, i + 1)] -= c_link;
            c0[(i + 1, i)] -= c_link;
        }
    }

    // Add feedback branch across circuit.
    if nb >= 4 {
        g0[(0, nb - 1)] += 0.18;
        g0[(nb - 1, 1)] -= 0.14;
    }

    (g0, c0)
}

#[test]
fn hb_real_and_complex_circulant_preconditioners_invert_lti_and_accelerate_nonlinear_hb() {
    let h = 8usize;
    let nb = 16usize;
    let n = h * nb; // 128 unknowns
    let omega0 = 2.5_f64;

    let (g0, c0) = build_lti_circuit_matrices(nb);
    let k_indices = signed_harmonic_indices(h);

    // Frequency-domain blocks Λ_h = G_0 + j k_h ω_0 C_0 and their exact dense LU factorizations.
    let mut lambdas = Vec::with_capacity(h);
    let mut solvers = Vec::with_capacity(h);

    for &kh in &k_indices {
        let lam = Mat::from_fn(nb, nb, |r, c| {
            Complex64::new(g0[(r, c)], (kh as f64) * omega0 * c0[(r, c)])
        });
        solvers.push(DenseLuPrecond::from_mat(&lam));
        lambdas.push(lam);
    }

    let c_circ_complex = assemble_block_circulant_complex(&lambdas);

    // Verify block-circulant matrix is strictly real (imaginary part ~ machine zero).
    let mut max_im = 0.0_f64;
    for r in 0..n {
        for c in 0..n {
            max_im = max_im.max(c_circ_complex[(r, c)].im.abs());
        }
    }
    assert!(
        max_im < 1e-13,
        "expected real LTI block-circulant operator, max |im| = {max_im:.3e}"
    );

    let c_circ_real = Mat::from_fn(n, n, |r, c| c_circ_complex[(r, c)].re);

    let complex_precond = CirculantBlockPreconditioner::<f64, _>::try_new(solvers.clone()).unwrap();
    let real_precond = RealCirculantBlockPreconditioner::<f64, _>::try_new(solvers).unwrap();

    assert_eq!(complex_precond.dim(), n);
    assert_eq!(complex_precond.num_harmonics(), h);
    assert_eq!(complex_precond.block_dim(), nb);
    assert_eq!(real_precond.dim(), n);

    let mut rng = TestRng::new(0x4842_5150_5353_0008);
    let rhs_real: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let rhs_complex: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();

    let pool = ScopedPool::new(4);
    let par_exec = pool.executor();

    // (A) Exact LTI block-circulant part is inverted in 1 iteration (< 1e-13) by both
    // RealCirculantBlockPreconditioner and CirculantBlockPreconditioner!
    {
        let mut x_r = vec![0.0_f64; n];
        let mut buf_r = MemBuffer::new(Gmres::scratch_req(
            &c_circ_real,
            &real_precond,
            10,
            par_exec,
        ));
        let out_r = Gmres::solve_in_place(
            &c_circ_real,
            &real_precond,
            VectorView::from_slice(&rhs_real),
            VectorViewMut::from_slice(&mut x_r),
            IterativeOptions::default()
                .with_restart(10)
                .with_rtol(1e-13),
            par_exec,
            &mut buf_r,
        )
        .unwrap();
        assert!(out_r.is_converged());
        assert_eq!(
            out_r.iterations(),
            1,
            "expected 1 iteration on exact real LTI block-circulant, got {}",
            out_r.iterations()
        );
        assert!(rel_residual(&c_circ_real, &x_r, &rhs_real) < 1e-13);

        let mut x_c = vec![Complex64::ZERO; n];
        let mut buf_c = MemBuffer::new(Gmres::scratch_req(
            &c_circ_complex,
            &complex_precond,
            10,
            par_exec,
        ));
        let out_c = Gmres::solve_in_place(
            &c_circ_complex,
            &complex_precond,
            VectorView::from_slice(&rhs_complex),
            VectorViewMut::from_slice(&mut x_c),
            IterativeOptions::default()
                .with_restart(10)
                .with_rtol(1e-13),
            par_exec,
            &mut buf_c,
        )
        .unwrap();
        assert!(out_c.is_converged());
        assert_eq!(
            out_c.iterations(),
            1,
            "expected 1 iteration on exact complex LTI block-circulant, got {}",
            out_c.iterations()
        );
        assert!(rel_residual(&c_circ_complex, &x_c, &rhs_complex) < 1e-13);
    }

    // (B) Construct realistic modulated nonlinear HB Jacobian J = C_circ + eps * J_mod
    // where J_mod is a periodic time-varying nonlinear transconductance modulation g_m(t).
    let eps_mod = 0.12_f64;
    let mut j_hb_real = c_circ_real.clone();

    for t in 0..h {
        let phi = std::f64::consts::TAU * (t as f64) / (h as f64);
        let m1 = phi.cos();
        let m2 = (2.0 * phi).sin();
        let base = t * nb;

        for i in 0..nb {
            j_hb_real[(base + i, base + i)] += eps_mod * (0.6 * m1 + 0.25 * m2);
            if i + 1 < nb {
                j_hb_real[(base + i + 1, base + i)] += eps_mod * (0.45 * m1 - 0.2 * m2);
            }
            if i + 2 < nb {
                j_hb_real[(base + i, base + i + 2)] += eps_mod * 0.2 * m2;
            }
        }
    }

    let j_hb_complex = Mat::from_fn(n, n, |r, c| Complex64::new(j_hb_real[(r, c)], 0.0));

    // Unpreconditioned GMRES needs > 50 iterations on J_HB.
    let id_real = IdentityPreconditioner::new(n);
    let mut x_unprec = vec![0.0_f64; n];
    let mut buf_unprec =
        MemBuffer::new(Gmres::scratch_req(&j_hb_real, &id_real, 30, Executor::Seq));
    let out_unprec = Gmres::solve_in_place(
        &j_hb_real,
        &id_real,
        VectorView::from_slice(&rhs_real),
        VectorViewMut::from_slice(&mut x_unprec),
        IterativeOptions::default()
            .with_restart(30)
            .with_max_iterations(600)
            .with_rtol(1e-11),
        Executor::Seq,
        &mut buf_unprec,
    )
    .unwrap();
    assert!(
        out_unprec.iterations() > 50,
        "expected unpreconditioned GMRES on HB Jacobian to take > 50 iters, got {}",
        out_unprec.iterations()
    );

    // Preconditioned GMRES with RealCirculantBlockPreconditioner converges in < 10 iterations!
    let mut x_prec_gmres = vec![0.0_f64; n];
    let mut buf_prec = MemBuffer::new(Gmres::scratch_req(&j_hb_real, &real_precond, 20, par_exec));
    let out_prec_gmres = Gmres::solve_in_place(
        &j_hb_real,
        &real_precond,
        VectorView::from_slice(&rhs_real),
        VectorViewMut::from_slice(&mut x_prec_gmres),
        IterativeOptions::default()
            .with_restart(20)
            .with_rtol(1e-11),
        par_exec,
        &mut buf_prec,
    )
    .unwrap();
    assert!(out_prec_gmres.is_converged());
    assert!(
        out_prec_gmres.iterations() < 10,
        "expected real HB-preconditioned GMRES < 10 iters, got {}",
        out_prec_gmres.iterations()
    );
    assert!(rel_residual(&j_hb_real, &x_prec_gmres, &rhs_real) < 1e-11);

    // Preconditioned GCRO-DR with RealCirculantBlockPreconditioner converges in < 10 iterations!
    let mut gcro_real = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(20)
            .with_recycle_dim(6)
            .with_rtol(1e-11),
    );
    let mut x_prec_gcro = vec![0.0_f64; n];
    let mut buf_gcro = MemBuffer::new(GcroDr::<f64>::scratch_req(
        &j_hb_real,
        &real_precond,
        par_exec,
    ));
    let out_prec_gcro = gcro_real
        .solve_in_place(
            &j_hb_real,
            &real_precond,
            VectorView::from_slice(&rhs_real),
            VectorViewMut::from_slice(&mut x_prec_gcro),
            par_exec,
            &mut buf_gcro,
        )
        .unwrap();
    assert!(out_prec_gcro.is_converged());
    assert!(
        out_prec_gcro.iterations() < 10,
        "expected real HB-preconditioned GCRO-DR < 10 iters, got {}",
        out_prec_gcro.iterations()
    );
    assert!(rel_residual(&j_hb_real, &x_prec_gcro, &rhs_real) < 1e-11);

    // Complex CirculantBlockPreconditioner with GMRES & GCRO-DR converges in < 10 iterations!
    let mut x_c_gmres = vec![Complex64::ZERO; n];
    let mut buf_c_gmres = MemBuffer::new(Gmres::scratch_req(
        &j_hb_complex,
        &complex_precond,
        20,
        par_exec,
    ));
    let out_c_gmres = Gmres::solve_in_place(
        &j_hb_complex,
        &complex_precond,
        VectorView::from_slice(&rhs_complex),
        VectorViewMut::from_slice(&mut x_c_gmres),
        IterativeOptions::default()
            .with_restart(20)
            .with_rtol(1e-11),
        par_exec,
        &mut buf_c_gmres,
    )
    .unwrap();
    assert!(out_c_gmres.is_converged());
    assert!(
        out_c_gmres.iterations() < 10,
        "expected complex HB-preconditioned GMRES < 10 iters, got {}",
        out_c_gmres.iterations()
    );
    assert!(rel_residual(&j_hb_complex, &x_c_gmres, &rhs_complex) < 1e-11);

    eprintln!(
        "[HB H=8 nb=16 N=128] unprecond GMRES={} iters | RealCirc GMRES={} iters, GCRO-DR={} iters | ComplexCirc GMRES={} iters",
        out_unprec.iterations(),
        out_prec_gmres.iterations(),
        out_prec_gcro.iterations(),
        out_c_gmres.iterations(),
    );

    // Verify InsufficientScratch handling on both circulant preconditioners.
    let mut tiny_buf = MemBuffer::new(StackReq::new::<u8>(16));
    let mut z_real_tmp = vec![0.0_f64; n];
    assert!(matches!(
        real_precond.apply(
            VectorView::from_slice(&rhs_real),
            VectorViewMut::from_slice(&mut z_real_tmp),
            par_exec,
            MemStack::new(&mut tiny_buf),
        ),
        Err(SolveError::InsufficientScratch { .. })
    ));

    let mut z_cplx_tmp = vec![Complex64::ZERO; n];
    assert!(matches!(
        complex_precond.apply(
            VectorView::from_slice(&rhs_complex),
            VectorViewMut::from_slice(&mut z_cplx_tmp),
            par_exec,
            MemStack::new(&mut tiny_buf),
        ),
        Err(SolveError::InsufficientScratch { .. })
    ));

    // (C) Parallel vs Sequential parity + exact Trans / ConjTrans checks on RealCirculantBlockPreconditioner!
    for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let mut z_seq = vec![0.0_f64; n];
        let mut z_par = vec![0.0_f64; n];
        let mut s_buf = MemBuffer::new(real_precond.apply_scratch_req(Executor::Seq));
        let mut p_buf = MemBuffer::new(real_precond.apply_scratch_req(par_exec));

        real_precond
            .apply_trans(
                trans,
                VectorView::from_slice(&rhs_real),
                VectorViewMut::from_slice(&mut z_seq),
                Executor::Seq,
                MemStack::new(&mut s_buf),
            )
            .unwrap();

        real_precond
            .apply_trans(
                trans,
                VectorView::from_slice(&rhs_real),
                VectorViewMut::from_slice(&mut z_par),
                par_exec,
                MemStack::new(&mut p_buf),
            )
            .unwrap();

        for i in 0..n {
            assert!(
                (z_seq[i] - z_par[i]).abs() < 1e-13,
                "RealCirculant par vs seq mismatch for {trans:?} at {i}"
            );
        }

        let mut check = vec![0.0_f64; n];
        let mut op_buf = MemBuffer::new(c_circ_real.apply_scratch_req(Executor::Seq));
        c_circ_real
            .view()
            .apply_trans(
                trans,
                VectorView::from_slice(&z_par),
                VectorViewMut::from_slice(&mut check),
                Accum::Replace,
                1.0,
                Executor::Seq,
                MemStack::new(&mut op_buf),
            )
            .unwrap();

        for i in 0..n {
            assert!(
                (check[i] - rhs_real[i]).abs() < 1e-12,
                "RealCirculant op(C) * op(M⁻¹) != I for {trans:?} at {i}"
            );
        }
    }
}

#[test]
fn circulant_complex_non_hermitian_trans_vs_conj_trans_odd_and_fft_sizes() {
    // Test both odd H = 7 (direct DFT path) and power-of-2 H = 16 (radix-2 FFT path) on
    // general complex non-Hermitian, non-symmetric block-circulant matrices where Cᵀ ≠ Cᴴ!
    let pool = ScopedPool::new(4);
    let par_exec = pool.executor();
    let mut rng = TestRng::new(0x1122_3344_5566_7788);

    for (h, nb) in [(7usize, 4usize), (16usize, 3usize)] {
        let n = h * nb;
        let mut lambdas = Vec::with_capacity(h);
        let mut solvers = Vec::with_capacity(h);

        for k in 0..h {
            // Distinct non-symmetric, non-Hermitian complex blocks Λ_k (no conjugate symmetry).
            let lam = Mat::from_fn(nb, nb, |r, c| {
                if r == c {
                    Complex64::new(
                        4.0 + 0.3 * (k as f64) + 0.4 * (r as f64),
                        1.5 - 0.25 * (k as f64),
                    )
                } else {
                    Complex64::new(0.35 * rng.next_f64(), 0.3 * rng.next_f64())
                }
            });
            solvers.push(DenseLuPrecond::from_mat(&lam));
            lambdas.push(lam);
        }

        let c_full = assemble_block_circulant_complex(&lambdas);
        let precond = CirculantBlockPreconditioner::<f64, _>::try_new(solvers).unwrap();

        let rhs: Vec<Complex64> = (0..n)
            .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
            .collect();

        let mut z_trans = vec![Complex64::ZERO; n];
        let mut z_conj = vec![Complex64::ZERO; n];

        for trans in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let mut z_seq = vec![Complex64::ZERO; n];
            let mut z_par = vec![Complex64::ZERO; n];
            let mut s_buf = MemBuffer::new(precond.apply_scratch_req(Executor::Seq));
            let mut p_buf = MemBuffer::new(precond.apply_scratch_req(par_exec));

            precond
                .apply_trans(
                    trans,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut z_seq),
                    Executor::Seq,
                    MemStack::new(&mut s_buf),
                )
                .unwrap();

            precond
                .apply_trans(
                    trans,
                    VectorView::from_slice(&rhs),
                    VectorViewMut::from_slice(&mut z_par),
                    par_exec,
                    MemStack::new(&mut p_buf),
                )
                .unwrap();

            for i in 0..n {
                assert!(
                    (z_seq[i] - z_par[i]).abs() < 1e-13,
                    "Complex circulant par vs seq mismatch (H={h}, {trans:?}) at {i}"
                );
            }

            let mut check = vec![Complex64::ZERO; n];
            let mut op_buf = MemBuffer::new(c_full.apply_scratch_req(Executor::Seq));
            c_full
                .view()
                .apply_trans(
                    trans,
                    VectorView::from_slice(&z_par),
                    VectorViewMut::from_slice(&mut check),
                    Accum::Replace,
                    Complex64::ONE,
                    Executor::Seq,
                    MemStack::new(&mut op_buf),
                )
                .unwrap();

            for i in 0..n {
                assert!(
                    (check[i] - rhs[i]).abs() < 1e-12,
                    "Complex circulant op(C) * op(M⁻¹) != I (H={h}, {trans:?}) at {i}"
                );
            }

            if matches!(trans, ConjTrans::Trans) {
                z_trans = z_par;
            } else if matches!(trans, ConjTrans::ConjTrans) {
                z_conj = z_par;
            }
        }

        // Confirm Trans and ConjTrans genuinely differ for this complex non-Hermitian operator.
        let diff_sq: f64 = z_trans
            .iter()
            .zip(&z_conj)
            .map(|(&a, &b)| (a - b).abs_sq())
            .sum();
        assert!(
            diff_sq.sqrt() > 1e-2,
            "expected Trans and ConjTrans outputs to be distinct on complex non-Hermitian C (H={h})"
        );
    }

    // Also verify f32 / Complex32 parity for RealCirculantBlockPreconditioner & CirculantBlockPreconditioner.
    let h = 5usize;
    let nb = 4usize;
    let n = h * nb;
    let k_indices = signed_harmonic_indices(h);
    let (g0_64, c0_64) = build_lti_circuit_matrices(nb);

    let mut lambdas_32 = Vec::with_capacity(h);
    let mut solvers_32 = Vec::with_capacity(h);
    for &kh in &k_indices {
        let lam = Mat::from_fn(nb, nb, |r, c| {
            Complex32::new(
                g0_64[(r, c)] as f32,
                (kh as f32) * 1.8_f32 * (c0_64[(r, c)] as f32),
            )
        });
        solvers_32.push(DenseLuPrecond::from_mat(&lam));
        lambdas_32.push(lam);
    }

    let c32_complex = assemble_block_circulant_complex(&lambdas_32);
    let c32_real = Mat::from_fn(n, n, |r, c| c32_complex[(r, c)].re);
    let precond_r32 = RealCirculantBlockPreconditioner::<f32, _>::try_new(solvers_32).unwrap();

    let rhs_r32: Vec<f32> = (0..n).map(|_| rng.next_f64() as f32).collect();
    let mut z_r32 = vec![0.0_f32; n];
    let mut buf_r32 = MemBuffer::new(precond_r32.apply_scratch_req(par_exec));

    precond_r32
        .apply(
            VectorView::from_slice(&rhs_r32),
            VectorViewMut::from_slice(&mut z_r32),
            par_exec,
            MemStack::new(&mut buf_r32),
        )
        .unwrap();

    let mut check_r32 = vec![0.0_f32; n];
    let mut op_buf32 = MemBuffer::new(c32_real.apply_scratch_req(Executor::Seq));
    c32_real
        .apply(
            VectorView::from_slice(&z_r32),
            VectorViewMut::from_slice(&mut check_r32),
            Accum::Replace,
            1.0_f32,
            Executor::Seq,
            MemStack::new(&mut op_buf32),
        )
        .unwrap();

    for i in 0..n {
        assert!(
            (check_r32[i] - rhs_r32[i]).abs() < 1e-4,
            "RealCirculant f32 mismatch at {i}: got {}, expected {}",
            check_r32[i],
            rhs_r32[i]
        );
    }
}

// ---------------------------------------------------------------------------
// 6. Odd recycle_dim 2x2 Conjugate-Block Retention & solve_same_operator_in_place
// ---------------------------------------------------------------------------

#[test]
fn gcrodr_odd_recycle_dim_retains_dominant_2x2_conjugate_blocks() {
    let n = 48usize;
    let mut a = Mat::<f64>::zeros(n, n);

    // Purely complex-conjugate dominant small eigenvalues (no small real eigenvalues!):
    // Pair 1: 0.010 +/- 0.018i, Pair 2: 0.025 +/- 0.030i.
    a[(0, 0)] = 0.010;
    a[(0, 1)] = 0.018;
    a[(1, 0)] = -0.018;
    a[(1, 1)] = 0.010;

    a[(2, 2)] = 0.025;
    a[(2, 3)] = 0.030;
    a[(3, 2)] = -0.030;
    a[(3, 3)] = 0.025;

    // Remaining eigenvalues are all complex conjugate pairs in [5.0, 12.0] so EVERY Schur block
    // is 2x2 (previously odd k_want = 1 would have dropped ALL blocks -> recycled_dim() == 0!).
    for pair in 2..(n / 2) {
        let i = 2 * pair;
        let re = 5.0 + 7.0 * ((pair - 2) as f64) / ((n / 2 - 2).max(1) as f64);
        let im = 0.8 + 0.1 * ((pair % 5) as f64);
        a[(i, i)] = re;
        a[(i, i + 1)] = im;
        a[(i + 1, i)] = -im;
        a[(i + 1, i + 1)] = re;
    }

    // Apply orthogonal mixing so the invariant subspace is non-axis-aligned.
    for step in 0..n {
        let j = (step * 19 + 7) % n;
        if step == j {
            continue;
        }
        let (s, c) = (0.31 + 0.07 * ((step % 5) as f64)).sin_cos();

        for col in 0..n {
            let v0 = a[(step, col)];
            let v1 = a[(j, col)];
            a[(step, col)] = c * v0 + s * v1;
            a[(j, col)] = -s * v0 + c * v1;
        }
        for row in 0..n {
            let v0 = a[(row, step)];
            let v1 = a[(row, j)];
            a[(row, step)] = c * v0 + s * v1;
            a[(row, j)] = -s * v0 + c * v1;
        }
    }

    let precond = IdentityPreconditioner::new(n);
    let mut rng = TestRng::new(0x0dd2_2222_cafe_1234);
    let b1: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let b2: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();

    // Case 1: recycle_dim = 1 (odd) with subspace_dim = 16 -> expands to k_eff = 2 retaining the
    // dominant 2x2 conjugate pair instead of dropping it!
    let mut solver1 = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(16)
            .with_recycle_dim(1)
            .with_max_iterations(400)
            .with_rtol(1e-11),
    );
    let x1 = solver1
        .solve(&a, &precond, VectorView::from_slice(&b1))
        .unwrap();
    assert!(rel_residual(&a, x1.as_slice(), &b1) < 1e-10);
    assert_eq!(
        solver1.recycled_dim(),
        2,
        "odd recycle_dim = 1 must expand to 2 to retain dominant 2x2 conjugate block"
    );
    verify_gcrodr_invariants(&solver1, &a, &precond, 1e-11);

    // Second solve preserves the 2-column recycled block without truncating it back to 1.
    let x1_b2 = solver1
        .solve(&a, &precond, VectorView::from_slice(&b2))
        .unwrap();
    assert!(rel_residual(&a, x1_b2.as_slice(), &b2) < 1e-10);
    assert_eq!(solver1.recycled_dim(), 2);
    verify_gcrodr_invariants(&solver1, &a, &precond, 1e-11);

    // Case 2: recycle_dim = 3 (odd) with subspace_dim = 16 -> expands to k_eff = 4 retaining BOTH
    // dominant 2x2 conjugate pairs!
    let mut solver3 = GcroDr::<f64>::new(
        GcroDrOptions::default()
            .with_subspace_dim(16)
            .with_recycle_dim(3)
            .with_max_iterations(400)
            .with_rtol(1e-11),
    );
    let x3 = solver3
        .solve(&a, &precond, VectorView::from_slice(&b1))
        .unwrap();
    assert!(rel_residual(&a, x3.as_slice(), &b1) < 1e-10);
    assert_eq!(
        solver3.recycled_dim(),
        4,
        "odd recycle_dim = 3 must expand to 4 to retain both dominant 2x2 conjugate blocks"
    );
    verify_gcrodr_invariants(&solver3, &a, &precond, 1e-11);
}

#[test]
fn gcrodr_solve_same_operator_in_place_parity_and_matvec_savings() {
    struct CountingPrecond<'a, T: KernelScalar, P: Preconditioner<T>> {
        inner: &'a P,
        applies: AtomicUsize,
        _marker: std::marker::PhantomData<fn(T) -> T>,
    }

    impl<'a, T: KernelScalar, P: Preconditioner<T>> CountingPrecond<'a, T, P> {
        fn new(inner: &'a P) -> Self {
            Self {
                inner,
                applies: AtomicUsize::new(0),
                _marker: std::marker::PhantomData,
            }
        }

        fn applies(&self) -> usize {
            self.applies.load(Ordering::Relaxed)
        }
    }

    impl<T: KernelScalar, P: Preconditioner<T>> Preconditioner<T> for CountingPrecond<'_, T, P> {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
            self.inner.apply_scratch_req(exec)
        }

        fn apply(
            &self,
            r: VectorView<'_, T>,
            z: VectorViewMut<'_, T>,
            exec: Executor<'_>,
            scratch: &mut MemStack,
        ) -> Result<(), SolveError> {
            self.applies.fetch_add(1, Ordering::Relaxed);
            self.inner.apply(r, z, exec, scratch)
        }
    }

    // 1. Real f64 multi-RHS with exact same (A, M).
    let n = 120usize;
    let (a, _) = build_clustered_small_real_matrix(n);
    let jacobi = JacobiPrecond::from_mat(&a);
    let mut rng = TestRng::new(0x5a3e_0b01_1234_5678);
    let rhs_list: Vec<Vec<f64>> = (0..4)
        .map(|_| (0..n).map(|_| rng.next_f64()).collect())
        .collect();

    let opts = GcroDrOptions::default()
        .with_subspace_dim(22)
        .with_recycle_dim(8)
        .with_max_iterations(800)
        .with_rtol(1e-11);

    let mut solver_ref = GcroDr::<f64>::new(opts);
    let mut solver_fast = GcroDr::<f64>::new(opts);

    // Warm up both solvers identically on rhs_list[0].
    let _ = solver_ref
        .solve(&a, &jacobi, VectorView::from_slice(&rhs_list[0]))
        .unwrap();
    let _ = solver_fast
        .solve(&a, &jacobi, VectorView::from_slice(&rhs_list[0]))
        .unwrap();

    let k_recycled = solver_fast.recycled_dim();
    assert!(k_recycled >= 8);
    assert_eq!(solver_ref.recycled_dim(), k_recycled);

    let mut fast_buf =
        MemBuffer::new(solver_fast.solve_same_operator_scratch_req(&a, &jacobi, Executor::Seq));

    // Verify undersized fixed stack returns InsufficientScratch cleanly.
    let mut tiny_buf = MemBuffer::new(StackReq::new::<u8>(16));
    let mut x_tiny = vec![0.0_f64; n];
    let err = solver_fast
        .solve_same_operator_in_place(
            &a,
            &jacobi,
            VectorView::from_slice(&rhs_list[1]),
            VectorViewMut::from_slice(&mut x_tiny),
            Executor::Seq,
            MemStack::new(&mut tiny_buf),
        )
        .unwrap_err();
    assert!(matches!(err, SolveError::InsufficientScratch { .. }));

    // Compare solve_in_place vs solve_same_operator_in_place on rhs_list[1..4].
    for (idx, rhs) in rhs_list.iter().enumerate().skip(1) {
        let k_before = solver_fast.recycled_dim();

        let ref_op = CountingOp::new(&a);
        let ref_p = CountingPrecond::new(&jacobi);
        let mut x_ref = vec![0.0_f64; n];
        let mut ref_buf =
            MemBuffer::new(GcroDr::<f64>::scratch_req(&ref_op, &ref_p, Executor::Seq));
        let out_ref = solver_ref
            .solve_in_place(
                &ref_op,
                &ref_p,
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(&mut x_ref),
                Executor::Seq,
                &mut ref_buf,
            )
            .unwrap();

        let fast_op = CountingOp::new(&a);
        let fast_p = CountingPrecond::new(&jacobi);
        let mut x_fast = vec![0.0_f64; n];
        let out_fast = solver_fast
            .solve_same_operator_in_place(
                &fast_op,
                &fast_p,
                VectorView::from_slice(rhs),
                VectorViewMut::from_slice(&mut x_fast),
                Executor::Seq,
                MemStack::new(&mut fast_buf),
            )
            .unwrap();

        assert!(out_ref.is_converged() && out_fast.is_converged());
        assert!(rel_residual(&a, &x_fast, rhs) < 1e-10);
        verify_gcrodr_invariants(&solver_fast, &a, &jacobi, 1e-10);

        // Solution parity between standard and same-operator fast path.
        let mut diff_sq = 0.0_f64;
        let mut norm_sq = 0.0_f64;
        for i in 0..n {
            diff_sq += (x_ref[i] - x_fast[i]).powi(2);
            norm_sq += x_ref[i].powi(2);
        }
        let sol_diff = (diff_sq / norm_sq.max(1.0)).sqrt();
        assert!(
            sol_diff < 1e-9,
            "RHS {idx}: solution parity diff = {sol_diff:.3e}"
        );

        // Same-operator fast path skips `k_before` SpMVs and `k_before` preconditioner applies!
        if idx == 1 {
            assert_eq!(
                out_fast.iterations(),
                out_ref.iterations(),
                "RHS 1 expected identical iteration counts"
            );
            assert_eq!(
                fast_op.matvecs() + k_before,
                ref_op.matvecs(),
                "expected exactly k={k_before} fewer LinOp::apply calls: fast={}, ref={}",
                fast_op.matvecs(),
                ref_op.matvecs()
            );
            assert_eq!(
                fast_p.applies() + k_before,
                ref_p.applies(),
                "expected exactly k={k_before} fewer Preconditioner::apply calls: fast={}, ref={}",
                fast_p.applies(),
                ref_p.applies()
            );
        } else {
            assert!(
                fast_op.matvecs() + k_before <= ref_op.matvecs() + 2,
                "RHS {idx}: expected ~k={k_before} fewer matvecs: fast={}, ref={}",
                fast_op.matvecs(),
                ref_op.matvecs()
            );
        }
    }

    // 2. Complex64 multi-RHS with exact same (A, M).
    let nc = 60usize;
    let ac = Mat::from_fn(nc, nc, |r, c| {
        if r == c {
            if r < 6 {
                Complex64::new(0.05 + 0.02 * (r as f64), 0.03 * ((r as f64) - 2.5))
            } else {
                Complex64::new(4.0 + 0.1 * (r as f64), 0.4)
            }
        } else if c == r + 1 {
            Complex64::new(0.3, -0.15)
        } else if r == c + 1 {
            Complex64::new(-0.25, 0.12)
        } else {
            Complex64::ZERO
        }
    });
    let pc = JacobiPrecond::from_mat(&ac);
    let bc1: Vec<Complex64> = (0..nc)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();
    let bc2: Vec<Complex64> = (0..nc)
        .map(|_| Complex64::new(rng.next_f64(), rng.next_f64()))
        .collect();

    let c_opts = GcroDrOptions::default()
        .with_subspace_dim(18)
        .with_recycle_dim(6)
        .with_rtol(1e-11);
    let mut c_ref = GcroDr::<Complex64>::new(c_opts);
    let mut c_fast = GcroDr::<Complex64>::new(c_opts);
    let _ = c_ref.solve(&ac, &pc, VectorView::from_slice(&bc1)).unwrap();
    let _ = c_fast
        .solve(&ac, &pc, VectorView::from_slice(&bc1))
        .unwrap();

    let kc = c_fast.recycled_dim();
    assert_eq!(kc, 6);

    let c_ref_op = CountingOp::new(&ac);
    let mut xc_ref = vec![Complex64::ZERO; nc];
    let mut c_ref_buf = MemBuffer::new(GcroDr::<Complex64>::scratch_req(
        &c_ref_op,
        &pc,
        Executor::Seq,
    ));
    let out_c_ref = c_ref
        .solve_in_place(
            &c_ref_op,
            &pc,
            VectorView::from_slice(&bc2),
            VectorViewMut::from_slice(&mut xc_ref),
            Executor::Seq,
            &mut c_ref_buf,
        )
        .unwrap();

    let c_fast_op = CountingOp::new(&ac);
    let mut xc_fast = vec![Complex64::ZERO; nc];
    let mut c_fast_buf =
        MemBuffer::new(c_fast.solve_same_operator_scratch_req(&c_fast_op, &pc, Executor::Seq));
    let out_c_fast = c_fast
        .solve_same_operator_in_place(
            &c_fast_op,
            &pc,
            VectorView::from_slice(&bc2),
            VectorViewMut::from_slice(&mut xc_fast),
            Executor::Seq,
            MemStack::new(&mut c_fast_buf),
        )
        .unwrap();

    assert!(out_c_ref.is_converged() && out_c_fast.is_converged());
    assert_eq!(out_c_fast.iterations(), out_c_ref.iterations());
    assert_eq!(c_fast_op.matvecs() + kc, c_ref_op.matvecs());
    assert!(rel_residual(&ac, &xc_fast, &bc2) < 1e-10);
    verify_gcrodr_invariants(&c_fast, &ac, &pc, 1e-10);
}
