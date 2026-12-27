//! Track C (Sprint GM18) integration and performance tests for Frangella–Tropp–Udell
//! Randomized Nyström Preconditioned Conjugate Gradient (`NystromPcg`).
#![forbid(unsafe_code)]

use gemmstone_core::{
    Accum, Arithmetic, Complex, Complex32, Complex64, ConjTrans, Executor, Float, KernelScalar,
    LANE_ALIGN, LinOp, MemBuffer, MemStack, ParallelBackend, Preconditioner, Side, SolveError,
};
use gemmstone_dense::Cholesky;
use gemmstone_lowrank::DeterministicRng;
use gemmstone_lowrank::nystrom_pcg::{
    KernelLinOp, NystromPcg, NystromPcgOptions, nystrom_pcg_solve, nystrom_pcg_solve_op,
};
use gemmstone_matrix::{Col, Mat};
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

// ---------------------------------------------------------------------------
// Multi-threaded scoped ParallelBackend for parallel parity and N=10,000 tests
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

        self.join_calls.fetch_add(1, Ordering::Relaxed);

        let workers = self.lanes.min(n);
        let (buf, stride) = Self::slice_lane_storage(stack, workers);
        let exec = self.sub_lanes(1).map_or(Executor::Seq, Executor::Backend);

        std::thread::scope(|s| {
            let mut rem = buf;
            let mut handles = Vec::with_capacity(workers.saturating_sub(1));

            for w in 0..workers {
                let start = (w * n) / workers;
                let end = ((w + 1) * n) / workers;
                let lane_buf = if stride == 0 {
                    &mut [][..]
                } else {
                    let (head, tail) = rem.split_at_mut(stride);
                    rem = tail;
                    head
                };

                if w + 1 == workers {
                    for idx in start..end {
                        f(idx, exec, MemStack::new(lane_buf));
                    }
                } else {
                    handles.push(s.spawn(move || {
                        for idx in start..end {
                            f(idx, exec, MemStack::new(lane_buf));
                        }
                    }));
                }
            }

            for h in handles {
                h.join().expect("worker thread panicked");
            }
        });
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
// Kernel and numerical helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum KernelKind {
    Rbf,
    Matern32,
    Matern52,
}

fn eval_real_kernel(kind: KernelKind, p: [f64; 3], q: [f64; 3], lengthscale: f64) -> f64 {
    let dx = p[0] - q[0];
    let dy = p[1] - q[1];
    let dz = p[2] - q[2];
    let r = (dx * dx + dy * dy + dz * dz).sqrt() / lengthscale;

    match kind {
        KernelKind::Rbf => (-0.5 * r * r).exp(),
        KernelKind::Matern32 => {
            let s = 3.0_f64.sqrt() * r;
            (1.0 + s) * (-s).exp()
        }
        KernelKind::Matern52 => {
            let s = 5.0_f64.sqrt() * r;
            (1.0 + s + (s * s) / 3.0) * (-s).exp()
        }
    }
}

fn sample_point_cloud_3d(n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut rng = DeterministicRng::new(seed);
    let mut pts = Vec::with_capacity(n);

    for _ in 0..n {
        pts.push([
            rng.next_uniform_open01(),
            rng.next_uniform_open01(),
            rng.next_uniform_open01(),
        ]);
    }

    pts
}

fn build_real_kernel_matrix<T: KernelScalar>(
    pts: &[[f64; 3]],
    kind: KernelKind,
    lengthscale: f64,
) -> Mat<T> {
    let n = pts.len();

    Mat::from_fn(n, n, |i, j| {
        let val = eval_real_kernel(kind, pts[i], pts[j], lengthscale);
        T::from_real(T::Real::from_f64(val))
    })
}

/// Phase-modulated Hermitian PSD kernel `K_{ij} = k(||x_i - x_j||) * exp(i * w · (x_i - x_j))`.
///
/// Positive semidefiniteness follows immediately from `K = D * K_real * Dᴴ` with unitary diagonal
/// `D_{ii} = exp(i * w · x_i)`.
fn build_complex_hermitian_kernel<R: Float>(
    pts: &[[f64; 3]],
    kind: KernelKind,
    lengthscale: f64,
    wave_vec: [f64; 3],
) -> Mat<Complex<R>>
where
    Complex<R>: KernelScalar<Real = R>,
{
    let n = pts.len();

    Mat::from_fn(n, n, |i, j| {
        let mag = eval_real_kernel(kind, pts[i], pts[j], lengthscale);
        let phase = wave_vec[0] * (pts[i][0] - pts[j][0])
            + wave_vec[1] * (pts[i][1] - pts[j][1])
            + wave_vec[2] * (pts[i][2] - pts[j][2]);
        let (s, c) = phase.sin_cos();

        Complex::from_cartesian(R::from_f64(mag * c), R::from_f64(mag * s))
    })
}

fn sample_rhs<T: KernelScalar>(n: usize, seed: u64) -> Col<T> {
    let mut rng = DeterministicRng::new(seed);

    Col::from_fn(n, |_| rng.next_gaussian::<T>())
}

fn rel_error_vec<T: KernelScalar>(approx: &Col<T>, exact: &Col<T>) -> f64 {
    assert_eq!(approx.len(), exact.len());

    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for i in 0..approx.len() {
        let d = (approx[i] - exact[i]).abs().to_f64();
        let r = exact[i].abs().to_f64();
        diff_sq += d * d;
        ref_sq += r * r;
    }

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

fn true_rel_residual_dense<T: KernelScalar>(
    k: &Mat<T>,
    mu: T::Real,
    x: &Col<T>,
    rhs: &Col<T>,
) -> f64 {
    let n = k.nrows();
    let kx = k * x;
    let mut res_sq = 0.0_f64;
    let mut rhs_sq = 0.0_f64;

    for i in 0..n {
        let ax_i = kx[i] + x[i].scale(mu);
        let diff = (rhs[i] - ax_i).abs().to_f64();
        let b = rhs[i].abs().to_f64();
        res_sq += diff * diff;
        rhs_sq += b * b;
    }

    if rhs_sq == 0.0 {
        res_sq.sqrt()
    } else {
        (res_sq / rhs_sq).sqrt()
    }
}

fn cholesky_reference<T: KernelScalar>(k: &Mat<T>, mu: T::Real, rhs: &Col<T>) -> Col<T> {
    let n = k.nrows();
    let mut k_reg = k.clone();

    for i in 0..n {
        k_reg[(i, i)] += T::from_real(mu);
    }

    let chol = Cholesky::new(k_reg.view(), Side::Lower).expect("regularized kernel is SPD/HPD");

    chol.solve_vec(rhs.view()).expect("Cholesky solve")
}

// ---------------------------------------------------------------------------
// Accuracy, Cholesky parity, adaptive rank doubling, matrix-free, and parallel tests
// ---------------------------------------------------------------------------

#[test]
fn f64_gp_kernels_match_cholesky_in_under_25_iters() {
    let pts = sample_point_cloud_3d(256, 0x1001);
    let x_true = sample_rhs::<f64>(pts.len(), 0x2002);

    let cases = [
        (KernelKind::Rbf, 0.7, 1e-4_f64, 1e-13_f64, 1e-9_f64),
        (KernelKind::Rbf, 0.7, 1e-6_f64, 1e-14_f64, 2e-8_f64),
        (KernelKind::Matern52, 0.9, 1e-4_f64, 1e-13_f64, 1e-9_f64),
        (KernelKind::Matern52, 0.9, 1e-6_f64, 1e-14_f64, 2e-8_f64),
        (KernelKind::Matern32, 1.2, 1e-4_f64, 1e-14_f64, 1e-9_f64),
        (KernelKind::Matern32, 1.2, 1e-6_f64, 1e-14_f64, 2e-8_f64),
    ];

    for (kind, lengthscale, mu, rtol, sol_tol) in cases {
        let k = build_real_kernel_matrix::<f64>(&pts, kind, lengthscale);
        let rhs = &(&k * &x_true) + &(&x_true * mu);
        let x_ref = cholesky_reference(&k, mu, &rhs);
        let opts = NystromPcgOptions::new(64)
            .with_rtol(rtol)
            .with_max_iterations(100)
            .with_max_sketch_rank(256)
            .with_max_tail_ratio(2.0);

        let solver = NystromPcg::fit(k.view(), mu, opts, Executor::Seq).expect("fit f64");
        let (x, report) = solver
            .solve_dense_alloc(k.view(), rhs.view(), Executor::Seq)
            .expect("solve f64");

        let rel_err = rel_error_vec(&x, &x_ref);
        let true_res = true_rel_residual_dense(&k, mu, &x, &rhs);

        assert!(report.converged, "mu={mu}: report={report:?}");
        assert!(
            report.iterations < 25,
            "expected < 25 CG iterations, got {} (mu={mu}, report={report:?})",
            report.iterations
        );
        assert!(
            report.relative_residual < 1e-10,
            "relative residual too large: {}",
            report.relative_residual
        );
        assert!(true_res < 1e-10, "true residual too large: {true_res}");
        assert!(
            rel_err < sol_tol,
            "Cholesky parity error too large: {rel_err} >= {sol_tol} (mu={mu})"
        );
    }
}

#[test]
fn f32_gp_kernels_match_cholesky_in_under_25_iters() {
    let pts = sample_point_cloud_3d(256, 0x3003);
    let x_true = sample_rhs::<f32>(pts.len(), 0x4004);

    for (kind, lengthscale, mu) in [
        (KernelKind::Rbf, 0.7, 1e-2_f32),
        (KernelKind::Matern52, 0.9, 1e-2_f32),
        (KernelKind::Matern32, 1.2, 1e-2_f32),
    ] {
        let k = build_real_kernel_matrix::<f32>(&pts, kind, lengthscale);
        let rhs = &(&k * &x_true) + &(&x_true * mu);
        let x_ref = cholesky_reference(&k, mu, &rhs);
        let opts = NystromPcgOptions::new(64)
            .with_rtol(2e-6)
            .with_max_tail_ratio(2.0)
            .with_max_iterations(100);

        let (x, report) =
            nystrom_pcg_solve(k.view(), mu, rhs.view(), opts, Executor::Seq).expect("f32 solve");

        let rel_err = rel_error_vec(&x, &x_ref);

        assert!(report.converged, "f32 report={report:?}");
        assert!(report.iterations < 25, "f32 iters={}", report.iterations);
        assert!(
            report.relative_residual < 1e-5,
            "f32 rel_res={}",
            report.relative_residual
        );
        assert!(rel_err < 5e-4, "f32 Cholesky parity error={rel_err}");
    }
}

#[test]
fn complex64_and_complex32_hermitian_kernels_match_cholesky() {
    let pts = sample_point_cloud_3d(256, 0x5005);
    let wave = [2.3, -1.7, 1.1];

    // Complex64
    let k64 = build_complex_hermitian_kernel::<f64>(&pts, KernelKind::Matern52, 0.9, wave);
    let x_true64 = sample_rhs::<Complex64>(pts.len(), 0x6006);
    let mu64 = 1e-4_f64;
    let rhs64 = &(&k64 * &x_true64) + &(&x_true64 * mu64);
    let x_ref64 = cholesky_reference(&k64, mu64, &rhs64);

    let opts64 = NystromPcgOptions::new(64)
        .with_rtol(1e-13)
        .with_max_tail_ratio(2.0)
        .with_max_sketch_rank(224);
    let solver64 = NystromPcg::fit(k64.view(), mu64, opts64, Executor::Seq).expect("fit c64");
    let (x64, report64) = solver64
        .solve_dense_alloc(k64.view(), rhs64.view(), Executor::Seq)
        .expect("solve c64");

    assert!(report64.converged, "c64 report={report64:?}");
    assert!(
        report64.iterations < 25,
        "c64 iters={}",
        report64.iterations
    );
    assert!(report64.relative_residual < 1e-10);
    assert!(rel_error_vec(&x64, &x_ref64) < 1e-9);

    // Complex32
    let k32 = build_complex_hermitian_kernel::<f32>(&pts, KernelKind::Rbf, 0.7, wave);
    let x_true32 = sample_rhs::<Complex32>(pts.len(), 0x7007);
    let mu32 = 1e-2_f32;
    let rhs32 = &(&k32 * &x_true32) + &(&x_true32 * mu32);
    let x_ref32 = cholesky_reference(&k32, mu32, &rhs32);

    let opts32 = NystromPcgOptions::new(64)
        .with_rtol(1e-6)
        .with_max_tail_ratio(2.0);
    let (x32, report32) =
        nystrom_pcg_solve(k32.view(), mu32, rhs32.view(), opts32, Executor::Seq).expect("c32");

    assert!(report32.converged, "c32 report={report32:?}");
    assert!(
        report32.iterations < 25,
        "c32 iters={}",
        report32.iterations
    );
    assert!(report32.relative_residual < 1e-5);
    assert!(
        rel_error_vec(&x32, &x_ref32) < 1e-3,
        "c32 Cholesky parity error={}",
        rel_error_vec(&x32, &x_ref32)
    );
}

#[test]
fn adaptive_rank_doubling_automatically_expands_undersized_sketch() {
    let pts = sample_point_cloud_3d(320, 0x8008);
    let k = build_real_kernel_matrix::<f64>(&pts, KernelKind::Matern52, 0.85);
    let x_true = sample_rhs::<f64>(pts.len(), 0x9009);
    let mu = 1e-4_f64;
    let rhs = &(&k * &x_true) + &(&x_true * mu);

    // Deliberately start far below the effective dimension (~40-80).
    let adaptive_opts = NystromPcgOptions::new(4)
        .with_adaptive_rank_doubling(true)
        .with_max_sketch_rank(256)
        .with_max_tail_ratio(2.0)
        .with_rtol(1e-14)
        .with_max_iterations(100);

    let solver = NystromPcg::fit(k.view(), mu, adaptive_opts, Executor::Seq).expect("adaptive fit");
    let (x, report) = solver
        .solve_dense_alloc(k.view(), rhs.view(), Executor::Seq)
        .expect("adaptive solve");

    let x_ref = cholesky_reference(&k, mu, &rhs);

    assert!(
        solver.sketch_rank() > 4,
        "expected adaptive rank doubling from 4, stayed at {}",
        solver.sketch_rank()
    );
    assert_eq!(report.sketch_rank, solver.sketch_rank());
    assert!(report.converged, "report={report:?}");
    assert!(
        report.iterations < 25,
        "expected < 25 iters after doubling to rank {}, got {}",
        solver.sketch_rank(),
        report.iterations
    );
    assert!(report.relative_residual < 1e-10);
    assert!(rel_error_vec(&x, &x_ref) < 1e-9);

    // Compare against fixed undersized rank 4 (no doubling).
    let fixed_opts = adaptive_opts.with_adaptive_rank_doubling(false);
    let fixed_solver =
        NystromPcg::fit(k.view(), mu, fixed_opts, Executor::Seq).expect("fixed rank-4 fit");
    let (_, fixed_report) = fixed_solver
        .solve_dense_alloc(k.view(), rhs.view(), Executor::Seq)
        .expect("fixed rank-4 solve");

    assert_eq!(fixed_solver.sketch_rank(), 4);
    assert!(fixed_report.iterations > report.iterations);
}

#[test]
fn matrix_free_kernel_linop_and_zero_alloc_scratch_reuse() {
    let pts = sample_point_cloud_3d(256, 0xA00A);
    let n = pts.len();
    let lengthscale = 0.85_f64;
    let mu = 1e-4_f64;

    let op = KernelLinOp::new(n, |i, j| {
        eval_real_kernel(KernelKind::Matern52, pts[i], pts[j], lengthscale)
    })
    .with_tile_size(32);

    let k_dense = build_real_kernel_matrix::<f64>(&pts, KernelKind::Matern52, lengthscale);
    let opts = NystromPcgOptions::new(64)
        .with_rtol(1e-14)
        .with_max_tail_ratio(2.0)
        .with_max_sketch_rank(224);
    let solver = NystromPcg::fit_op(&op, mu, opts, Executor::Seq).expect("fit_op");

    // Pre-allocate ONE scratch buffer and reuse it across multiple distinct right-hand sides.
    let scratch_req = solver.solve_scratch_req(&op, Executor::Seq);
    let mut scratch_buf = MemBuffer::new(scratch_req);
    let mut x = Col::zeros(n);

    for rhs_idx in 0..4_u64 {
        let x_true = sample_rhs::<f64>(n, 0xB000 + rhs_idx);
        let rhs = &(&k_dense * &x_true) + &(&x_true * mu);
        let x_ref = cholesky_reference(&k_dense, mu, &rhs);

        x.view_mut().fill(0.0);
        let report = solver
            .solve_op_with_scratch(
                &op,
                rhs.view(),
                x.view_mut(),
                Executor::Seq,
                MemStack::new(&mut scratch_buf),
            )
            .expect("solve_op_with_scratch");

        assert!(report.converged, "rhs_idx={rhs_idx}: report={report:?}");
        assert!(report.iterations < 25, "rhs_idx={rhs_idx}: {report:?}");
        assert!(report.relative_residual < 1e-10);
        assert!(
            rel_error_vec(&x, &x_ref) < 1e-9,
            "rhs_idx={rhs_idx}: rel_err={}",
            rel_error_vec(&x, &x_ref)
        );
    }

    // Also exercise one-shot `nystrom_pcg_solve_op`.
    let x_true_one_shot = sample_rhs::<f64>(n, 0xC00C);
    let rhs_one_shot = &(&k_dense * &x_true_one_shot) + &(&x_true_one_shot * mu);
    let x_ref_one_shot = cholesky_reference(&k_dense, mu, &rhs_one_shot);
    let (x_one_shot, report_one_shot) =
        nystrom_pcg_solve_op(&op, mu, rhs_one_shot.view(), opts, Executor::Seq)
            .expect("nystrom_pcg_solve_op");

    assert!(report_one_shot.converged);
    assert!(report_one_shot.relative_residual < 1e-10);
    assert!(rel_error_vec(&x_one_shot, &x_ref_one_shot) < 1e-9);
}

#[test]
fn parallel_executor_matches_sequential_for_dense_and_kernel_op() {
    let pts = sample_point_cloud_3d(384, 0xF00F);
    let n = pts.len();
    let lengthscale = 0.9_f64;
    let mu = 1e-4_f64;

    let k = build_real_kernel_matrix::<f64>(&pts, KernelKind::Rbf, lengthscale);
    let op = KernelLinOp::new(n, |i, j| {
        eval_real_kernel(KernelKind::Rbf, pts[i], pts[j], lengthscale)
    })
    .with_tile_size(32);

    let x_true = sample_rhs::<f64>(n, 0xF11F);
    let rhs = &(&k * &x_true) + &(&x_true * mu);
    let opts = NystromPcgOptions::new(64)
        .with_rtol(1e-14)
        .with_max_tail_ratio(2.0);

    let pool = ScopedPool::new(4);
    let par_exec = pool.executor();

    let (x_seq, rep_seq) =
        nystrom_pcg_solve(k.view(), mu, rhs.view(), opts, Executor::Seq).expect("seq dense");
    let (x_par, rep_par) =
        nystrom_pcg_solve(k.view(), mu, rhs.view(), opts, par_exec).expect("par dense");
    let (x_op_par, rep_op_par) =
        nystrom_pcg_solve_op(&op, mu, rhs.view(), opts, par_exec).expect("par op");

    let diff_par = rel_error_vec(&x_par, &x_seq);
    let diff_op_par = rel_error_vec(&x_op_par, &x_seq);

    assert!(pool.join_count() > 0, "expected parallel executor splits");
    assert!(rep_seq.converged && rep_par.converged && rep_op_par.converged);
    assert!(diff_par < 1e-9, "diff_par={diff_par:.3e}");
    assert!(diff_op_par < 1e-9, "diff_op_par={diff_op_par:.3e}");
}

#[test]
fn preconditioner_matches_exact_ftu_formula_and_transpose_modes() {
    let pts = sample_point_cloud_3d(48, 0xD00D);
    let k = build_complex_hermitian_kernel::<f64>(&pts, KernelKind::Rbf, 0.8, [1.5, -0.9, 0.4]);
    let mu = 1e-3_f64;
    let opts = NystromPcgOptions::new(16).with_adaptive_rank_doubling(false);

    let solver = NystromPcg::fit(k.view(), mu, opts, Executor::Seq).expect("fit");
    let u = solver.eigenvectors();
    let eigs = solver.eigenvalues();
    let tail = solver.tail_eigenvalue();
    let n = solver.dim();
    let r = solver.retained_rank();

    // Assemble explicit P^{-1} = (lambda_l + mu) U (Lambda + mu I)^{-1} U^H + (I - U U^H).
    let mut p_inv = Mat::<Complex64>::identity(n);

    for col in 0..r {
        let factor = (eigs[col] - tail) / (eigs[col] + mu);

        for i in 0..n {
            for j in 0..n {
                p_inv[(i, j)] -= (u[(i, col)] * u[(j, col)].conj()).scale(factor);
            }
        }
    }

    let v = sample_rhs::<Complex64>(n, 0xE00E);
    let mut z_no = Col::zeros(n);
    let mut z_conj = Col::zeros(n);
    let mut z_trans = Col::zeros(n);
    let mut buf = MemBuffer::new(solver.apply_scratch_req(Executor::Seq));

    solver
        .apply(
            v.view(),
            z_no.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("apply NoTrans");
    solver
        .apply_trans(
            ConjTrans::ConjTrans,
            v.view(),
            z_conj.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("apply ConjTrans");
    solver
        .apply_trans(
            ConjTrans::Trans,
            v.view(),
            z_trans.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("apply Trans");

    let expected_no = &p_inv * &v;
    let mut p_inv_t = Mat::<Complex64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            p_inv_t[(i, j)] = p_inv[(j, i)];
        }
    }

    let expected_trans = &p_inv_t * &v;

    assert!(rel_error_vec(&z_no, &expected_no) < 1e-13);
    assert!(rel_error_vec(&z_conj, &expected_no) < 1e-13);
    assert!(rel_error_vec(&z_trans, &expected_trans) < 1e-13);

    // Also verify `NystromFactor::reconstruct` matches its `LinOp::apply` action.
    let recon = solver.approx().reconstruct();
    let expected_approx_v = &recon * &v;
    let mut approx_v = Col::zeros(n);
    let mut approx_buf = MemBuffer::new(solver.approx().apply_scratch_req(Executor::Seq));

    solver
        .approx()
        .apply(
            v.view(),
            approx_v.view_mut(),
            Accum::Replace,
            Complex64::from_real(1.0),
            Executor::Seq,
            MemStack::new(&mut approx_buf),
        )
        .expect("approx LinOp apply");

    assert!(rel_error_vec(&approx_v, &expected_approx_v) < 1e-13);
}

#[test]
fn edge_cases_and_validation_errors() {
    // 1. N = 0
    let k0 = Mat::<f64>::zeros(0, 0);
    let rhs0 = Col::<f64>::zeros(0);
    let solver0 = NystromPcg::fit(k0.view(), 1e-2, NystromPcgOptions::default(), Executor::Seq)
        .expect("fit N=0");
    let (x0, rep0) = solver0
        .solve_dense_alloc(k0.view(), rhs0.view(), Executor::Seq)
        .expect("solve N=0");

    assert_eq!(solver0.dim(), 0);
    assert_eq!(x0.len(), 0);
    assert!(rep0.converged);
    assert_eq!(rep0.iterations, 0);
    assert_eq!(rep0.relative_residual, 0.0);
    assert_eq!(solver0.estimated_condition_bound(), 1.0);

    // 2. N = 1
    let mut k1 = Mat::<f64>::zeros(1, 1);
    k1[(0, 0)] = 3.0;
    let mut rhs1 = Col::<f64>::zeros(1);
    rhs1[0] = 7.0;
    let (x1, rep1) = nystrom_pcg_solve(
        k1.view(),
        0.5,
        rhs1.view(),
        NystromPcgOptions::new(4),
        Executor::Seq,
    )
    .expect("solve N=1");

    assert!(rep1.converged);
    assert!((x1[0] - 2.0).abs() < 1e-12);

    // 3. Exact low-rank PSD matrix (rank 5 in R^64) -> zero tail eigenvalue, <= 2 CG steps.
    let mut rng = DeterministicRng::new(0x1111);
    let factor = rng.gaussian_matrix::<f64>(64, 5).expect("lowrank factor");
    let mut k_low = Mat::<f64>::zeros(64, 64);

    for i in 0..64 {
        for j in 0..64 {
            let mut s = 0.0;

            for c in 0..5 {
                s += factor[(i, c)] * factor[(j, c)];
            }

            k_low[(i, j)] = s;
        }
    }

    let rhs_low = sample_rhs::<f64>(64, 0x2222);
    let (x_low, rep_low) = nystrom_pcg_solve(
        k_low.view(),
        1e-4,
        rhs_low.view(),
        NystromPcgOptions::new(12),
        Executor::Seq,
    )
    .expect("lowrank solve");

    assert!(rep_low.converged);
    assert!(
        rep_low.iterations <= 2,
        "lowrank iters={}",
        rep_low.iterations
    );
    assert!(rel_error_vec(&x_low, &cholesky_reference(&k_low, 1e-4, &rhs_low)) < 1e-10);

    // 4. Zero right-hand side converges immediately at 0 iterations.
    let rhs_zero = Col::<f64>::zeros(64);
    let (x_zero, rep_zero) = nystrom_pcg_solve(
        k_low.view(),
        1e-2,
        rhs_zero.view(),
        NystromPcgOptions::new(8),
        Executor::Seq,
    )
    .expect("zero rhs");

    assert!(rep_zero.converged);
    assert_eq!(rep_zero.iterations, 0);
    assert_eq!(rep_zero.relative_residual, 0.0);
    assert!(x_zero.as_slice().iter().all(|&v| v == 0.0));

    // 5. sketch_rank = 0 works as unpreconditioned CG.
    let (x_unprec, rep_unprec) = nystrom_pcg_solve(
        k_low.view(),
        1.0,
        rhs_low.view(),
        NystromPcgOptions::new(0),
        Executor::Seq,
    )
    .expect("rank-0 solve");

    assert!(rep_unprec.converged);
    assert_eq!(rep_unprec.sketch_rank, 0);
    assert!(rel_error_vec(&x_unprec, &cholesky_reference(&k_low, 1.0, &rhs_low)) < 1e-9);

    // 6. Invalid mu (<= 0, NaN, Inf) -> InvalidOption.
    for bad_mu in [0.0_f64, -1e-4, f64::NAN, f64::INFINITY] {
        let err = NystromPcg::fit(
            k1.view(),
            bad_mu,
            NystromPcgOptions::default(),
            Executor::Seq,
        )
        .unwrap_err();
        assert!(matches!(err, SolveError::InvalidOption { name: "mu", .. }));
    }

    // 7. NonSquare dense and matrix-free operator.
    let rect = Mat::<f64>::zeros(4, 3);
    assert!(matches!(
        NystromPcg::fit(
            rect.view(),
            1e-2,
            NystromPcgOptions::default(),
            Executor::Seq
        ),
        Err(SolveError::NonSquare)
    ));
    assert!(matches!(
        NystromPcg::fit_op(&rect, 1e-2, NystromPcgOptions::default(), Executor::Seq),
        Err(SolveError::NonSquare)
    ));

    // 8. InvalidOption checks.
    assert!(matches!(
        NystromPcgOptions::default().with_rtol(-1e-6).validate(),
        Err(SolveError::InvalidOption { name: "rtol", .. })
    ));
    assert!(matches!(
        NystromPcgOptions::default().with_atol(f64::NAN).validate(),
        Err(SolveError::InvalidOption { name: "atol", .. })
    ));
    assert!(matches!(
        NystromPcgOptions::default()
            .with_shift(Some(-1.0))
            .validate(),
        Err(SolveError::InvalidOption { name: "shift", .. })
    ));
    assert!(matches!(
        NystromPcgOptions::default()
            .with_max_tail_ratio(f64::INFINITY)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "max_tail_ratio",
            ..
        })
    ));
    assert!(matches!(
        NystromPcgOptions::new(32)
            .with_adaptive_rank_doubling(true)
            .with_max_sketch_rank(16)
            .validate(),
        Err(SolveError::InvalidOption {
            name: "max_sketch_rank",
            ..
        })
    ));

    // 9. DimensionMismatch on solve.
    let solver_low = NystromPcg::fit(k_low.view(), 1e-2, NystromPcgOptions::new(8), Executor::Seq)
        .expect("fit solver_low");
    let bad_rhs = Col::<f64>::zeros(10);
    assert!(matches!(
        solver_low.solve_dense_alloc(k_low.view(), bad_rhs.view(), Executor::Seq),
        Err(SolveError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        solver_low.solve_dense_alloc(k1.view(), rhs_low.view(), Executor::Seq),
        Err(SolveError::DimensionMismatch { .. })
    ));

    // 10. NonFinite in matrix, rhs, and initial guess.
    let mut k_nan = k1.clone();
    k_nan[(0, 0)] = f64::NAN;
    assert!(matches!(
        NystromPcg::fit(
            k_nan.view(),
            1e-2,
            NystromPcgOptions::default(),
            Executor::Seq
        ),
        Err(SolveError::NonFinite)
    ));

    let solver1 = NystromPcg::fit(k1.view(), 1e-2, NystromPcgOptions::new(1), Executor::Seq)
        .expect("fit solver1");
    let mut rhs_nan = Col::<f64>::zeros(1);
    rhs_nan[0] = f64::INFINITY;
    let mut x_valid = Col::<f64>::zeros(1);
    assert!(matches!(
        solver1.solve_dense(k1.view(), rhs_nan.view(), x_valid.view_mut(), Executor::Seq),
        Err(SolveError::NonFinite)
    ));

    let mut x_nan = Col::<f64>::zeros(1);
    x_nan[0] = f64::NAN;
    assert!(matches!(
        solver1.solve_dense(k1.view(), rhs1.view(), x_nan.view_mut(), Executor::Seq),
        Err(SolveError::NonFinite)
    ));

    // 11. KernelLinOp empty edge case.
    let op_empty = KernelLinOp::new(0, |_, _| 0.0_f64);
    let mut y0 = Col::<f64>::zeros(0);
    op_empty
        .apply(
            rhs0.view(),
            y0.view_mut(),
            Accum::Replace,
            1.0,
            Executor::Seq,
            MemStack::new(&mut []),
        )
        .expect("empty KernelLinOp");
}

#[test]
fn apply_trans_fused_and_kahan_parlett_paths_preserve_precision_at_extreme_condition() {
    let n = 64usize;
    let pts = sample_point_cloud_3d(n, 0x7711);
    let k = build_complex_hermitian_kernel::<f64>(&pts, KernelKind::Rbf, 0.85, [1.3, -0.7, 0.6]);
    let mu = 1e-11_f64;
    let opts = NystromPcgOptions::new(16)
        .with_oversampling(6)
        .with_adaptive_rank_doubling(false);

    let solver = NystromPcg::fit(k.view(), mu, opts, Executor::Seq).expect("fit extreme mu");
    let u = solver.eigenvectors();
    let eigs = solver.eigenvalues();
    let tail = solver.tail_eigenvalue();
    let r = solver.retained_rank();
    assert!(r >= 8);

    // Verify `P * (P⁻¹ v) == v` where `P = (λ̂_ℓ + μ)⁻¹ U (Λ̂ + μ I) Uᴴ + (I - U Uᴴ)` (well-
    // conditioned forward multiply) AND `P⁻¹ u_0 == ((λ̂_ℓ + μ) / (λ̂_0 + μ)) u_0` without
    // cancellation at extreme λ_1 / μ!
    let mut p_fwd = Mat::<Complex64>::identity(n);

    for col in 0..r {
        let factor = (eigs[col] - tail) / (tail + mu);

        for i in 0..n {
            for j in 0..n {
                p_fwd[(i, j)] += (u[(i, col)] * u[(j, col)].conj()).scale(factor);
            }
        }
    }

    let mut p_fwd_t = Mat::<Complex64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            p_fwd_t[(i, j)] = p_fwd[(j, i)];
        }
    }

    // 1. Common non-reorthogonalized path (||Uᴴ r||² <= 0.75 ||r||²).
    let v_common = sample_rhs::<Complex64>(n, 0x8811);

    // 2. Near-collinear with leading eigenvector u_0 (||Uᴴ r||² > 0.75 ||r||² -> Kahan–Parlett).
    let mut v_collinear = Col::<Complex64>::zeros(n);

    for i in 0..n {
        v_collinear[i] = u[(i, 0)] + v_common[i].scale(1e-7);
    }

    // 3. Near-collinear with conj(u_0) to trigger Kahan–Parlett specifically for `ConjTrans::Trans`.
    let mut v_collinear_conj = Col::<Complex64>::zeros(n);

    for i in 0..n {
        v_collinear_conj[i] = u[(i, 0)].conj() + v_common[i].scale(1e-7);
    }

    let mut buf = MemBuffer::new(solver.apply_scratch_req(Executor::Seq));

    // Exact FTU inverse check on the common non-reorthogonalized vector (fused 2-GEMV path).
    let mut p_inv = Mat::<Complex64>::identity(n);

    for col in 0..r {
        let factor = (eigs[col] - tail) / (eigs[col] + mu);

        for i in 0..n {
            for j in 0..n {
                p_inv[(i, j)] -= (u[(i, col)] * u[(j, col)].conj()).scale(factor);
            }
        }
    }

    let mut p_inv_t = Mat::<Complex64>::zeros(n, n);

    for i in 0..n {
        for j in 0..n {
            p_inv_t[(i, j)] = p_inv[(j, i)];
        }
    }

    for (mode, expected) in [
        (ConjTrans::NoTrans, &p_inv * &v_common),
        (ConjTrans::ConjTrans, &p_inv * &v_common),
        (ConjTrans::Trans, &p_inv_t * &v_common),
    ] {
        let mut z = Col::zeros(n);
        solver
            .apply_trans(
                mode,
                v_common.view(),
                z.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .expect("apply_trans common");

        let err = rel_error_vec(&z, &expected);
        assert!(
            err < 1e-13,
            "mode={mode:?}: common fused apply_trans rel_err={err:.3e}"
        );
    }

    // Exact eigenvalue action on pure u_0 / conj(u_0) (Kahan–Parlett path at extreme condition).
    let scale0 = (tail + mu) / (eigs[0] + mu);
    let u0 = Col::from_fn(n, |i| u[(i, 0)]);
    let u0_conj = Col::from_fn(n, |i| u[(i, 0)].conj());
    let expected_u0 = Col::from_fn(n, |i| u0[i].scale(scale0));
    let expected_u0_conj = Col::from_fn(n, |i| u0_conj[i].scale(scale0));

    for (mode, vec_in, expected) in [
        (ConjTrans::NoTrans, &u0, &expected_u0),
        (ConjTrans::ConjTrans, &u0, &expected_u0),
        (ConjTrans::Trans, &u0_conj, &expected_u0_conj),
    ] {
        let mut z = Col::zeros(n);
        solver
            .apply_trans(
                mode,
                vec_in.view(),
                z.view_mut(),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .expect("apply_trans eigenvector");

        let err = rel_error_vec(&z, expected);
        assert!(
            err < 1e-11,
            "mode={mode:?}: Kahan-Parlett eigenvector rel_err={err:.3e}"
        );
    }

    // Forward-inverse consistency `op(P) * (op(P⁻¹) v) == v` across all vectors and modes.
    for v in [&v_common, &v_collinear, &v_collinear_conj] {
        for (mode, p_mat) in [
            (ConjTrans::NoTrans, &p_fwd),
            (ConjTrans::ConjTrans, &p_fwd),
            (ConjTrans::Trans, &p_fwd_t),
        ] {
            let mut z = Col::zeros(n);
            solver
                .apply_trans(
                    mode,
                    v.view(),
                    z.view_mut(),
                    Executor::Seq,
                    MemStack::new(&mut buf),
                )
                .expect("apply_trans");

            let recon = p_mat * &z;
            let err = rel_error_vec(&recon, v);
            assert!(
                err < 1e-12,
                "mode={mode:?}: forward-inverse consistency rel_err={err:.3e}"
            );
        }
    }

    // Verify Hermitian positive definiteness on the near-collinear eigenvector: Re(vᴴ P⁻¹ v) > 0.
    let mut z_col = Col::zeros(n);
    solver
        .apply(
            v_collinear.view(),
            z_col.view_mut(),
            Executor::Seq,
            MemStack::new(&mut buf),
        )
        .expect("apply collinear");

    let mut quad = Complex64::new(0.0, 0.0);

    for i in 0..n {
        quad += v_collinear[i].conj() * z_col[i];
    }

    assert!(
        quad.re > 0.0 && quad.im.abs() < 1e-14 * quad.re.max(1.0),
        "HPD violated on collinear vector: quad={quad:?}"
    );
}

#[test]
fn outer_cg_adaptive_retry_preserves_sketch_without_recomputing_columns() {
    use gemmstone_core::{MatrixView, MatrixViewMut, StackReq, VectorView, VectorViewMut};

    struct CountingSketchOp<'a> {
        k: MatrixView<'a, f64>,
        sketch_cols_applied: AtomicUsize,
        single_applies: AtomicUsize,
    }

    impl LinOp<f64> for CountingSketchOp<'_> {
        fn nrows(&self) -> usize {
            self.k.nrows()
        }

        fn ncols(&self) -> usize {
            self.k.ncols()
        }

        fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
            self.k.apply_scratch_req(exec)
        }

        fn apply_block_scratch_req(
            &self,
            trans: ConjTrans,
            nrhs: usize,
            exec: Executor<'_>,
        ) -> StackReq {
            self.k.apply_block_scratch_req(trans, nrhs, exec)
        }

        fn apply(
            &self,
            x: VectorView<'_, f64>,
            y: VectorViewMut<'_, f64>,
            accum: Accum,
            alpha: f64,
            exec: Executor<'_>,
            scratch: &mut MemStack,
        ) -> Result<(), SolveError> {
            self.single_applies.fetch_add(1, Ordering::Relaxed);
            self.k.apply(x, y, accum, alpha, exec, scratch)
        }

        fn apply_block(
            &self,
            trans: ConjTrans,
            x: MatrixView<'_, f64>,
            y: MatrixViewMut<'_, f64>,
            accum: Accum,
            alpha: f64,
            exec: Executor<'_>,
            scratch: &mut MemStack,
        ) -> Result<(), SolveError> {
            self.sketch_cols_applied
                .fetch_add(x.ncols(), Ordering::Relaxed);
            self.k.apply_block(trans, x, y, accum, alpha, exec, scratch)
        }
    }

    let n = 160usize;
    let pts = sample_point_cloud_3d(n, 0x9911);
    let k = build_real_kernel_matrix::<f64>(&pts, KernelKind::Rbf, 0.75);
    let x_true = sample_rhs::<f64>(n, 0x9922);
    let mu = 1e-5_f64;
    let rhs = &(&k * &x_true) + &(&x_true * mu);
    let x_ref = cholesky_reference(&k, mu, &rhs);

    let counting = CountingSketchOp {
        k: k.view(),
        sketch_cols_applied: AtomicUsize::new(0),
        single_applies: AtomicUsize::new(0),
    };

    // High max_tail_ratio forces initial fit to stop at rank 8, while tight max_iterations = 4
    // forces outer CG retries (8 -> 16 -> 32 -> 64) so incremental sketch reuse is exercised!
    let opts = NystromPcgOptions::new(8)
        .with_oversampling(4)
        .with_max_tail_ratio(1e9)
        .with_adaptive_rank_doubling(true)
        .with_max_sketch_rank(64)
        .with_max_iterations(4)
        .with_rtol(1e-11);

    let (x, report) =
        nystrom_pcg_solve_op(&counting, mu, rhs.view(), opts, Executor::Seq).expect("retry solve");

    assert!(
        report.sketch_rank > 8,
        "expected outer CG retries to increase sketch_rank above 8, got {}",
        report.sketch_rank
    );

    let expected_total_sketch_cols = (report.sketch_rank + opts.oversampling).min(n);
    let actual_sketch_cols = counting.sketch_cols_applied.load(Ordering::Relaxed);

    assert_eq!(
        actual_sketch_cols, expected_total_sketch_cols,
        "outer CG retries must reuse prior (Omega, Y) columns without re-sketching: \
         applied {actual_sketch_cols} cols, expected exactly {expected_total_sketch_cols}"
    );

    // Also verify dense `nystrom_pcg_solve` with the same retry path converges accurately.
    let opts_conv = opts.with_rtol(1e-14).with_max_iterations(12);
    let (x_dense, rep_dense) =
        nystrom_pcg_solve(k.view(), mu, rhs.view(), opts_conv, Executor::Seq)
            .expect("dense retry solve");

    assert!(rep_dense.converged, "dense retry report={rep_dense:?}");
    assert!(
        rep_dense.sketch_rank > 8,
        "expected dense outer retry to double sketch_rank, got {}",
        rep_dense.sketch_rank
    );
    let dense_err = rel_error_vec(&x_dense, &x_ref);
    assert!(
        dense_err < 1e-8,
        "dense retry rel_error={dense_err:.3e}, report={rep_dense:?}"
    );
    assert!(x.as_slice().iter().all(|v| v.is_finite()));
}

#[cfg(not(debug_assertions))]
#[test]
fn release_n10000_gp_kernel_speedup_beats_dense_cholesky_by_10x() {
    use std::time::Instant;

    const N: usize = 10_000;
    const MU: f64 = 1e-4;
    const LENGTHSCALE: f64 = 1.1;

    let threads = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4)
        .min(8);
    let pool = ScopedPool::new(threads);
    let exec = pool.executor();

    let pts = sample_point_cloud_3d(N, 0x2026_0018);
    let x_true = sample_rhs::<f64>(N, 0x2026_0019);

    // Build genuine 3D RBF GP kernel matrix K (10,000 × 10,000, ~800 MB).
    let t_build = Instant::now();
    let mut k_data = vec![0.0_f64; N * N];

    for j in 0..N {
        let pj = pts[j];
        let col_off = j * N;

        for i in 0..N {
            k_data[col_off + i] = eval_real_kernel(KernelKind::Rbf, pts[i], pj, LENGTHSCALE);
        }
    }

    let mut k = Mat::from_col_major_vec(N, N, k_data).expect("col-major kernel matrix");
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;
    let rhs = &(&k * &x_true) + &(&x_true * MU);

    // 1. Time Frangella–Tropp–Udell Randomized Nyström PCG (fit + solve) on `exec`.
    let opts = NystromPcgOptions::new(56)
        .with_oversampling(6)
        .with_rtol(2e-13)
        .with_max_iterations(100)
        .with_adaptive_rank_doubling(true)
        .with_max_sketch_rank(256);

    let t_fit = Instant::now();
    let solver = NystromPcg::fit(k.view(), MU, opts, exec).expect("N=10000 fit");
    let fit_ms = t_fit.elapsed().as_secs_f64() * 1e3;

    let t_solve = Instant::now();
    let (x_pcg, report) = solver
        .solve_dense_alloc(k.view(), rhs.view(), exec)
        .expect("N=10000 solve");
    let solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;
    let nystrom_total_ms = fit_ms + solve_ms;

    // 2. Time in-place dense Cholesky on (K + mu I) using the exact same `exec`.
    for i in 0..N {
        k[(i, i)] += MU;
    }

    let chol_req = Cholesky::<f64>::factor_scratch_req(N, exec)
        .or(Cholesky::<f64>::solve_scratch_req_for(N, 1, exec));
    let mut chol_buf = MemBuffer::new(chol_req);
    let mut x_chol = rhs.clone();

    let t_chol = Instant::now();
    Cholesky::factor_in_place(k.view_mut(), Side::Lower, exec, &mut chol_buf)
        .expect("N=10000 Cholesky factor");
    gemmstone_dense::solve_with_cholesky_in_place(
        k.view(),
        Side::Lower,
        x_chol.view_mut().into_matrix(),
        exec,
        MemStack::new(&mut chol_buf),
    )
    .expect("N=10000 Cholesky solve");
    let chol_ms = t_chol.elapsed().as_secs_f64() * 1e3;

    let speedup = chol_ms / nystrom_total_ms;
    let sol_diff = rel_error_vec(&x_pcg, &x_chol);

    eprintln!(
        "GM18 NystromPcg N={N} (3D RBF, mu={MU:e}, threads={threads}):\n\
         - matrix build:   {build_ms:.1} ms\n\
         - Nystrom fit:    {fit_ms:.1} ms (sketch_rank={}, retained={}, cond_bound={:.2})\n\
         - PCG solve:      {solve_ms:.1} ms ({} iters, rel_res={:.3e})\n\
         - Nystrom total:  {nystrom_total_ms:.1} ms\n\
         - Dense Cholesky: {chol_ms:.1} ms\n\
         - Speedup:        {speedup:.2}x\n\
         - Sol diff vs Ch: {sol_diff:.3e}",
        report.sketch_rank,
        report.retained_rank,
        report.estimated_condition_bound,
        report.iterations,
        report.relative_residual,
    );

    assert!(report.converged, "N=10000 NystromPcg did not converge");
    assert!(
        report.relative_residual < 1e-10,
        "N=10000 rel_res={} >= 1e-10",
        report.relative_residual
    );
    assert!(
        sol_diff < 1e-7,
        "N=10000 solution diff vs Cholesky too large: {sol_diff:.3e}"
    );
    assert!(
        speedup >= 10.0,
        "N=10000 speedup {speedup:.2}x < 10.0x (Nystrom={nystrom_total_ms:.1}ms, Cholesky={chol_ms:.1}ms)"
    );
}
