//! Sprint GM17 integration tests and `--release` stress certification for out-of-core
//! NVMe-streamed sparse direct solvers (`gemmstone_sparse::ooc`):
//! - Strict `cauldrun_core::MemoryBudget` enforcement (`peak_resident_bytes <= budget_bytes`),
//!   LRU eviction, block-aligned disk writes, reloads, and overlapped async prefetch hits.
//! - `OocCholesky` (supernodal & simplicial) and `OocLu` (BTF + panel-streamed Gilbert–Peierls)
//!   accuracy and in-core parity across `NoTrans`, `Trans`, `ConjTrans`, single & multi-RHS.
//! - Scalar parity (`f32`, `f64`, `Complex32`, `Complex64`) and `SparseIndex` parity
//!   (`u32`, `usize`, `u64`, `i64`).
//! - Shared cooperative `Arc<cauldrun_core::MemoryBudget>` across multiple live solvers.
//! - Guaranteed RAII scratch file deletion on `Drop` and clean `InsufficientScratch` error
//!   handling without leaked scratch files.
//! - `--release` 3D `36×36×36` (`46,656`-unknown, `> 60 MB` factor) stress test under an `8 MB`
//!   RAM ceiling and `10M+`-unknown `i64` index-capacity planning verification.

use cauldrun_core::MemoryBudget as CauldrunMemoryBudget;
use gemmstone_sparse::ooc::{OocCholesky, OocLu, OocOptions};
use gemmstone_sparse::{
    CholeskyOptions, Complex, CompressedMat, CompressedView, ConjTrans, Coo, Executor, Float,
    KernelScalar, LuOptions, Major, Mat, MemBuffer, MemStack, Ordering, SolveError, SparseCholesky,
    SparseIndex, SparseLu, SymbolicCholesky, SymbolicLu, SymbolicLuOptions, compressed_norm_1,
};

type Complex32 = Complex<f32>;
type Complex64 = Complex<f64>;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
#[cfg(not(debug_assertions))]
use std::time::Instant;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Build an SPD 3D `nx × ny × nz` 7-point Laplacian CSC matrix (`diag = 7.0`, off-diag = `-1.0`).
fn build_3d_spd_csc<T: KernelScalar, I: SparseIndex>(
    nx: usize,
    ny: usize,
    nz: usize,
) -> CompressedMat<T, I> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 7);
    let mut values = Vec::with_capacity(n * 7);
    ptrs.push(I::zero());

    let diag_v = T::from_real(T::Real::from_f64(7.0));
    let off_v = T::from_real(T::Real::from_f64(-1.0));

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                let mut entries: [(usize, T); 7] = [(0, T::ZERO); 7];
                let mut len = 0usize;

                if z > 0 {
                    entries[len] = (u - stride_z, off_v);
                    len += 1;
                }

                if y > 0 {
                    entries[len] = (u - nx, off_v);
                    len += 1;
                }

                if x > 0 {
                    entries[len] = (u - 1, off_v);
                    len += 1;
                }

                entries[len] = (u, diag_v);
                len += 1;

                if x + 1 < nx {
                    entries[len] = (u + 1, off_v);
                    len += 1;
                }

                if y + 1 < ny {
                    entries[len] = (u + nx, off_v);
                    len += 1;
                }

                if z + 1 < nz {
                    entries[len] = (u + stride_z, off_v);
                    len += 1;
                }

                for &(r, v) in &entries[..len] {
                    indices.push(I::try_from_usize(r).expect("index fits in I"));
                    values.push(v);
                }

                ptrs.push(I::try_from_usize(indices.len()).expect("nnz fits in I"));
            }
        }
    }

    CompressedMat::new(Major::Col, n, n, ptrs, indices, values).expect("valid 3D SPD CSC")
}

/// Build a complex Hermitian positive-definite 3D `nx × ny × nz` matrix with nontrivial imaginary
/// off-diagonal couplings (`A[u, v] = conj(A[v, u])`, strictly diagonally dominant).
fn build_3d_hpd_complex_csc<T: KernelScalar, I: SparseIndex>(
    nx: usize,
    ny: usize,
    nz: usize,
) -> CompressedMat<T, I> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 7);
    let mut values = Vec::with_capacity(n * 7);
    ptrs.push(I::zero());

    let diag_v = T::from_real(T::Real::from_f64(9.0));
    let neg_x = T::from_real_imag(T::Real::from_f64(-1.0), T::Real::from_f64(0.35));
    let pos_x = T::from_real_imag(T::Real::from_f64(-1.0), T::Real::from_f64(-0.35));
    let neg_y = T::from_real_imag(T::Real::from_f64(-0.9), T::Real::from_f64(-0.25));
    let pos_y = T::from_real_imag(T::Real::from_f64(-0.9), T::Real::from_f64(0.25));
    let neg_z = T::from_real_imag(T::Real::from_f64(-0.8), T::Real::from_f64(0.15));
    let pos_z = T::from_real_imag(T::Real::from_f64(-0.8), T::Real::from_f64(-0.15));

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                let mut entries: [(usize, T); 7] = [(0, T::ZERO); 7];
                let mut len = 0usize;

                // Column u: row r < u receives `neg_*`, row r > u receives `pos_* = conj(neg_*)`.
                if z > 0 {
                    entries[len] = (u - stride_z, neg_z);
                    len += 1;
                }

                if y > 0 {
                    entries[len] = (u - nx, neg_y);
                    len += 1;
                }

                if x > 0 {
                    entries[len] = (u - 1, neg_x);
                    len += 1;
                }

                entries[len] = (u, diag_v);
                len += 1;

                if x + 1 < nx {
                    entries[len] = (u + 1, pos_x);
                    len += 1;
                }

                if y + 1 < ny {
                    entries[len] = (u + nx, pos_y);
                    len += 1;
                }

                if z + 1 < nz {
                    entries[len] = (u + stride_z, pos_z);
                    len += 1;
                }

                for &(r, v) in &entries[..len] {
                    indices.push(I::try_from_usize(r).expect("index fits in I"));
                    values.push(v);
                }

                ptrs.push(I::try_from_usize(indices.len()).expect("nnz fits in I"));
            }
        }
    }

    CompressedMat::new(Major::Col, n, n, ptrs, indices, values).expect("valid 3D HPD CSC")
}

/// Build an unsymmetric 3D `nx × ny × nz` convection-diffusion CSC matrix (`A != A^T`).
fn build_3d_convection_diffusion_csc<T: KernelScalar, I: SparseIndex>(
    nx: usize,
    ny: usize,
    nz: usize,
) -> CompressedMat<T, I> {
    let n = nx * ny * nz;
    let stride_z = nx * ny;
    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(n * 7);
    let mut values = Vec::with_capacity(n * 7);
    ptrs.push(I::zero());

    let diag_v = T::from_real_imag(T::Real::from_f64(10.5), T::Real::from_f64(0.4));
    let xm = T::from_real_imag(T::Real::from_f64(-1.6), T::Real::from_f64(0.2));
    let xp = T::from_real_imag(T::Real::from_f64(-0.5), T::Real::from_f64(-0.15));
    let ym = T::from_real_imag(T::Real::from_f64(-1.4), T::Real::from_f64(-0.25));
    let yp = T::from_real_imag(T::Real::from_f64(-0.6), T::Real::from_f64(0.1));
    let zm = T::from_real_imag(T::Real::from_f64(-1.3), T::Real::from_f64(0.3));
    let zp = T::from_real_imag(T::Real::from_f64(-0.7), T::Real::from_f64(-0.2));

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = z * stride_z + y * nx + x;
                let mut entries: [(usize, T); 7] = [(0, T::ZERO); 7];
                let mut len = 0usize;

                if z > 0 {
                    entries[len] = (u - stride_z, zm);
                    len += 1;
                }

                if y > 0 {
                    entries[len] = (u - nx, ym);
                    len += 1;
                }

                if x > 0 {
                    entries[len] = (u - 1, xm);
                    len += 1;
                }

                entries[len] = (u, diag_v);
                len += 1;

                if x + 1 < nx {
                    entries[len] = (u + 1, xp);
                    len += 1;
                }

                if y + 1 < ny {
                    entries[len] = (u + nx, yp);
                    len += 1;
                }

                if z + 1 < nz {
                    entries[len] = (u + stride_z, zp);
                    len += 1;
                }

                for &(r, v) in &entries[..len] {
                    indices.push(I::try_from_usize(r).expect("index fits in I"));
                    values.push(v);
                }

                ptrs.push(I::try_from_usize(indices.len()).expect("nnz fits in I"));
            }
        }
    }

    CompressedMat::new(Major::Col, n, n, ptrs, indices, values).expect("valid 3D unsymmetric CSC")
}

/// Deterministic RHS vector with nontrivial real and imaginary components.
fn deterministic_rhs<T: KernelScalar>(n: usize, seed: usize) -> Vec<T> {
    (0..n)
        .map(|i| {
            let phase = (i.wrapping_mul(17).wrapping_add(seed.wrapping_mul(31)) % 997) as f64;
            let re = ((phase * 0.0137).sin()) + 0.25 * ((i as f64) * 0.007).cos();
            let im = ((phase * 0.0193).cos()) - 0.15 * ((i as f64) * 0.011).sin();
            T::from_real_imag(T::Real::from_f64(re), T::Real::from_f64(im))
        })
        .collect()
}

/// Compute `op(A) * x` for `mode ∈ {NoTrans, Trans, ConjTrans}` on a CSC matrix view.
fn apply_op_csc<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    mode: ConjTrans,
    x: &[T],
) -> Vec<T> {
    let n = mat.nrows();
    let mut y = vec![T::ZERO; n];

    match mode {
        ConjTrans::NoTrans => {
            for (col, &x_c) in x.iter().enumerate().take(n) {
                let (idxs, vals) = mat.lane(col);

                for (&r, &v) in idxs.iter().zip(vals.iter()) {
                    y[r.to_usize()] += v * x_c;
                }
            }
        }
        ConjTrans::Trans => {
            for (col, y_slot) in y.iter_mut().enumerate().take(n) {
                let (idxs, vals) = mat.lane(col);
                let mut sum = T::ZERO;

                for (&r, &v) in idxs.iter().zip(vals.iter()) {
                    sum += v * x[r.to_usize()];
                }

                *y_slot = sum;
            }
        }
        ConjTrans::ConjTrans => {
            for (col, y_slot) in y.iter_mut().enumerate().take(n) {
                let (idxs, vals) = mat.lane(col);
                let mut sum = T::ZERO;

                for (&r, &v) in idxs.iter().zip(vals.iter()) {
                    sum += v.conj() * x[r.to_usize()];
                }

                *y_slot = sum;
            }
        }
    }

    y
}

/// Scaled residual `||op(A) x - b||_2 / (||A||_1 ||x||_2 + ||b||_2)`.
fn scaled_residual<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    mode: ConjTrans,
    x: &[T],
    b: &[T],
) -> f64 {
    let ax = apply_op_csc(mat, mode, x);
    let mut err_sq = 0.0_f64;
    let mut x_sq = 0.0_f64;
    let mut b_sq = 0.0_f64;

    for i in 0..x.len() {
        let diff = ax[i] - b[i];
        err_sq += diff.abs_sq().to_f64();
        x_sq += x[i].abs_sq().to_f64();
        b_sq += b[i].abs_sq().to_f64();
    }

    let a_norm_1 = compressed_norm_1(mat).expect("norm_1").to_f64();
    let denom = a_norm_1 * x_sq.sqrt() + b_sq.sqrt();

    if denom == 0.0 {
        err_sq.sqrt()
    } else {
        err_sq.sqrt() / denom
    }
}

fn max_rel_diff<T: KernelScalar>(a: &[T], b: &[T]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        diff_sq += (x - y).abs_sq().to_f64();
        ref_sq += y.abs_sq().to_f64();
    }

    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / ref_sq.sqrt()
    }
}

#[test]
fn ooc_cholesky_3d_20x20x20_strict_1mb_budget_eviction_reload_and_parity() {
    let mat = build_3d_spd_csc::<f64, u32>(20, 20, 20);
    let n = mat.nrows();
    let budget_bytes = 1024 * 1024_u64;
    let options = OocOptions::default()
        .with_ram_budget_bytes(budget_bytes)
        .with_ordering(Ordering::MultilevelNd)
        .with_prefetch_depth(2);

    let solver =
        OocCholesky::factor(mat.as_view(), options.clone(), Executor::Seq).expect("OocCholesky");
    let scratch_path = solver.scratch_path().to_path_buf();
    assert!(scratch_path.exists(), "scratch file must exist while live");
    assert_eq!(solver.dim(), n);
    assert!(solver.nnz_l() > 100_000);

    // Reference in-core SparseCholesky with identical ordering.
    let sym = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::MultilevelNd,
        },
        Executor::Seq,
        MemStack::new(&mut []),
    )
    .expect("in-core symbolic");
    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let in_core = SparseCholesky::factor(mat.as_view(), &sym, Executor::Seq, &mut fbuf)
        .expect("in-core Cholesky");

    // Verify single-RHS across NoTrans, Trans, ConjTrans.
    let rhs_vec = deterministic_rhs::<f64>(n, 1);
    let rhs_mat_single = Mat::from_fn(n, 1, |r, _| rhs_vec[r]);
    let in_core_single = in_core.solve(rhs_mat_single.view()).expect("in-core solve");
    let in_core_x: Vec<f64> = (0..n).map(|i| in_core_single[(i, 0)]).collect();

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x = solver
            .solve_vec_trans(&rhs_vec, mode, Executor::Seq)
            .expect("OocCholesky solve_vec_trans");
        let res = scaled_residual(mat.as_view(), mode, &x, &rhs_vec);
        let diff = max_rel_diff(&x, &in_core_x);
        assert!(res < 1e-12, "mode {mode:?} scaled residual {res:e}");
        assert!(diff < 1e-12, "mode {mode:?} in-core parity diff {diff:e}");
    }

    // Verify multi-RHS solve (nrhs = 4).
    let nrhs = 4usize;
    let rhs_cols: Vec<Vec<f64>> = (0..nrhs)
        .map(|c| deterministic_rhs::<f64>(n, 10 + c))
        .collect();
    let rhs_mat = Mat::from_fn(n, nrhs, |r, c| rhs_cols[c][r]);
    let sol_mat = solver
        .solve(rhs_mat.view(), Executor::Seq)
        .expect("OocCholesky multi-RHS");
    let ref_mat = in_core
        .solve(rhs_mat.view())
        .expect("in-core multi-RHS solve");

    for c in 0..nrhs {
        let x: Vec<f64> = (0..n).map(|r| sol_mat[(r, c)]).collect();
        let x_ref: Vec<f64> = (0..n).map(|r| ref_mat[(r, c)]).collect();
        let res = scaled_residual(mat.as_view(), ConjTrans::NoTrans, &x, &rhs_cols[c]);
        let diff = max_rel_diff(&x, &x_ref);
        assert!(res < 1e-12, "multi-RHS col {c} residual {res:e}");
        assert!(diff < 1e-12, "multi-RHS col {c} in-core diff {diff:e}");
    }

    // Flush pending writes and certify out-of-core telemetry and alignment.
    solver.flush().expect("flush succeeds");
    let tel = solver.telemetry();
    eprintln!("[GM17 OocCholesky 20^3 @ 1 MiB] {tel:?}");

    assert_eq!(tel.budget_bytes, budget_bytes);
    assert!(
        tel.peak_resident_bytes <= tel.budget_bytes,
        "peak_resident_bytes ({}) exceeded budget ({})",
        tel.peak_resident_bytes,
        tel.budget_bytes
    );
    assert!(
        tel.total_factor_bytes > budget_bytes * 2,
        "factor ({}) must exceed 2x budget ({})",
        tel.total_factor_bytes,
        budget_bytes
    );
    assert!(tel.evictions > 0, "expected evictions > 0");
    assert!(tel.reloads > 0, "expected reloads > 0");
    assert!(
        tel.bytes_written_disk > 0,
        "expected bytes_written_disk > 0"
    );
    assert!(tel.bytes_read_disk > 0, "expected bytes_read_disk > 0");
    assert!(tel.prefetches_issued > 0, "expected prefetches_issued > 0");
    assert!(tel.prefetch_hits > 0, "expected prefetch_hits > 0");
    assert_eq!(
        tel.disk_file_bytes % (options.block_align_bytes as u64),
        0,
        "disk file bytes must be block-aligned"
    );
    let file_len = std::fs::metadata(&scratch_path).expect("metadata").len();
    assert_eq!(file_len, tel.disk_file_bytes);

    // Certify guaranteed RAII scratch file cleanup on Drop.
    drop(solver);
    assert!(
        !scratch_path.exists(),
        "scratch file must be deleted on Drop"
    );
}

#[test]
fn ooc_lu_3d_20x20x20_strict_1mb_budget_eviction_reload_and_parity() {
    let mat = build_3d_convection_diffusion_csc::<f64, u32>(20, 20, 20);
    let n = mat.nrows();
    let budget_bytes = 1024 * 1024_u64;
    let options = OocOptions::default()
        .with_ram_budget_bytes(budget_bytes)
        .with_ordering(Ordering::MultilevelNd)
        .with_prefetch_depth(2);

    let solver = OocLu::factor(mat.as_view(), options.clone(), Executor::Seq).expect("OocLu");
    let scratch_path = solver.scratch_path().to_path_buf();
    assert!(scratch_path.exists(), "scratch file must exist while live");
    assert_eq!(solver.dim(), n);
    assert!(solver.nnz_l() > 100_000);
    assert!(solver.nnz_u() > 100_000);

    // Reference in-core SparseLu.
    let sym = SymbolicLu::with_options(
        mat.pattern(),
        SymbolicLuOptions {
            ordering: Ordering::MultilevelNd,
            use_btf: true,
        },
    )
    .expect("in-core symbolic LU");
    let mut fbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(Executor::Seq));
    let in_core = SparseLu::factor(
        mat.as_view(),
        &sym,
        LuOptions::default().numeric,
        Executor::Seq,
        &mut fbuf,
    )
    .expect("in-core LU");

    // Verify single-RHS across NoTrans, Trans, ConjTrans.
    let rhs_vec = deterministic_rhs::<f64>(n, 2);
    let rhs_mat_single = Mat::from_fn(n, 1, |r, _| rhs_vec[r]);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x = solver
            .solve_vec_trans(&rhs_vec, mode, Executor::Seq)
            .expect("OocLu solve_vec_trans");
        let ref_m = in_core
            .solve_trans(mode, rhs_mat_single.view())
            .expect("in-core LU solve_trans");
        let x_ref: Vec<f64> = (0..n).map(|r| ref_m[(r, 0)]).collect();
        let res = scaled_residual(mat.as_view(), mode, &x, &rhs_vec);
        let diff = max_rel_diff(&x, &x_ref);
        assert!(res < 1e-12, "OocLu mode {mode:?} scaled residual {res:e}");
        assert!(
            diff < 1e-12,
            "OocLu mode {mode:?} in-core parity diff {diff:e}"
        );
    }

    // Verify multi-RHS across NoTrans and Trans.
    let nrhs = 3usize;
    let rhs_cols: Vec<Vec<f64>> = (0..nrhs)
        .map(|c| deterministic_rhs::<f64>(n, 20 + c))
        .collect();
    let rhs_mat = Mat::from_fn(n, nrhs, |r, c| rhs_cols[c][r]);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans] {
        let sol_mat = solver
            .solve_trans(rhs_mat.view(), mode, Executor::Seq)
            .expect("OocLu multi-RHS");
        let ref_mat = in_core
            .solve_trans(mode, rhs_mat.view())
            .expect("in-core LU multi-RHS");

        for c in 0..nrhs {
            let x: Vec<f64> = (0..n).map(|r| sol_mat[(r, c)]).collect();
            let x_ref: Vec<f64> = (0..n).map(|r| ref_mat[(r, c)]).collect();
            let res = scaled_residual(mat.as_view(), mode, &x, &rhs_cols[c]);
            let diff = max_rel_diff(&x, &x_ref);
            assert!(res < 1e-12, "OocLu {mode:?} col {c} residual {res:e}");
            assert!(diff < 1e-12, "OocLu {mode:?} col {c} diff {diff:e}");
        }
    }

    solver.flush().expect("flush succeeds");
    let tel = solver.telemetry();
    eprintln!("[GM17 OocLu 20^3 @ 1 MiB] {tel:?}");

    assert_eq!(tel.budget_bytes, budget_bytes);
    assert!(
        tel.peak_resident_bytes <= tel.budget_bytes,
        "peak_resident_bytes ({}) exceeded budget ({})",
        tel.peak_resident_bytes,
        tel.budget_bytes
    );
    assert!(tel.evictions > 0, "expected evictions > 0");
    assert!(tel.reloads > 0, "expected reloads > 0");
    assert!(
        tel.bytes_written_disk > 0,
        "expected bytes_written_disk > 0"
    );
    assert!(tel.bytes_read_disk > 0, "expected bytes_read_disk > 0");
    assert!(tel.prefetches_issued > 0, "expected prefetches_issued > 0");
    assert!(tel.prefetch_hits > 0, "expected prefetch_hits > 0");
    assert_eq!(tel.disk_file_bytes % (options.block_align_bytes as u64), 0);

    drop(solver);
    assert!(
        !scratch_path.exists(),
        "scratch file must be deleted on Drop"
    );
}

#[test]
fn ooc_scalar_types_f32_f64_complex32_complex64_simplicial_and_btf_parity() {
    // 1. f32, f64, Complex32, Complex64 supernodal OocCholesky & OocLu on 8x8x8 3D grids
    //    under tight RAM budgets forcing eviction + reload.
    fn check_chol_scalar<T: KernelScalar>(tol: f64, budget: u64) {
        let mat = build_3d_hpd_complex_csc::<T, usize>(8, 8, 8);
        let n = mat.nrows();
        let opts = OocOptions::default()
            .with_ram_budget_bytes(budget)
            .with_ordering(Ordering::MultilevelNd);
        let solver = OocCholesky::factor(mat.as_view(), opts, Executor::Seq).expect("OocCholesky");
        let rhs = deterministic_rhs::<T>(n, 3);

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let x = solver
                .solve_vec_trans(&rhs, mode, Executor::Seq)
                .expect("solve");
            let res = scaled_residual(mat.as_view(), mode, &x, &rhs);
            assert!(
                res < tol,
                "OocCholesky {mode:?} residual {res:e} >= {tol:e}"
            );
        }

        // For complex HPD with nonzero imaginary off-diagonals, A^T != A so Trans != NoTrans.
        if !T::IS_REAL {
            let x_no = solver.solve_vec(&rhs, Executor::Seq).unwrap();
            let x_tr = solver
                .solve_vec_trans(&rhs, ConjTrans::Trans, Executor::Seq)
                .unwrap();
            assert!(
                max_rel_diff(&x_no, &x_tr) > 1e-3,
                "complex HPD Trans must differ from NoTrans"
            );
        }

        let tel = solver.telemetry();
        assert!(tel.peak_resident_bytes <= tel.budget_bytes);
        assert!(tel.evictions > 0 && tel.reloads > 0);
    }

    fn check_lu_scalar<T: KernelScalar>(tol: f64, budget: u64) {
        let mat = build_3d_convection_diffusion_csc::<T, usize>(8, 8, 8);
        let n = mat.nrows();
        let opts = OocOptions::default()
            .with_ram_budget_bytes(budget)
            .with_ordering(Ordering::MultilevelNd);
        let solver = OocLu::factor(mat.as_view(), opts, Executor::Seq).expect("OocLu");
        let rhs = deterministic_rhs::<T>(n, 4);

        for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
            let x = solver
                .solve_vec_trans(&rhs, mode, Executor::Seq)
                .expect("solve");
            let res = scaled_residual(mat.as_view(), mode, &x, &rhs);
            assert!(res < tol, "OocLu {mode:?} residual {res:e} >= {tol:e}");
        }

        let tel = solver.telemetry();
        assert!(tel.peak_resident_bytes <= tel.budget_bytes);
        assert!(tel.evictions > 0 && tel.reloads > 0);
    }

    check_chol_scalar::<f32>(1e-5, 32 * 1024);
    check_chol_scalar::<f64>(1e-12, 64 * 1024);
    check_chol_scalar::<Complex32>(1e-5, 64 * 1024);
    check_chol_scalar::<Complex64>(1e-12, 128 * 1024);

    check_lu_scalar::<f32>(1e-5, 32 * 1024);
    check_lu_scalar::<f64>(1e-12, 64 * 1024);
    check_lu_scalar::<Complex32>(1e-5, 64 * 1024);
    check_lu_scalar::<Complex64>(1e-12, 128 * 1024);

    // 2. Simplicial OocCholesky fallback (1D tridiagonal chain where supernodal is inactive).
    let n_chain = 256usize;
    let mut coo = Coo::<Complex64>::new(n_chain, n_chain);

    for i in 0..n_chain {
        coo.push(i, i, Complex::new(5.0, 0.0));

        if i + 1 < n_chain {
            coo.push(i, i + 1, Complex::new(-1.0, 0.4));
            coo.push(i + 1, i, Complex::new(-1.0, -0.4));
        }
    }

    let chain_mat = coo.compile_csc().expect("chain CSC").0;
    let chain_opts = OocOptions::default()
        .with_ram_budget_bytes(4096)
        .with_ordering(Ordering::Natural);
    let chain_solver =
        OocCholesky::factor(chain_mat.as_view(), chain_opts, Executor::Seq).expect("simplicial");
    assert!(
        !chain_solver.symbolic().uses_supernodal(),
        "1D chain must exercise simplicial out-of-core path"
    );

    let chain_rhs = deterministic_rhs::<Complex64>(n_chain, 7);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x = chain_solver
            .solve_vec_trans(&chain_rhs, mode, Executor::Seq)
            .expect("simplicial solve");
        let res = scaled_residual(chain_mat.as_view(), mode, &x, &chain_rhs);
        assert!(res < 1e-12, "simplicial {mode:?} residual {res:e}");
    }

    let chain_tel = chain_solver.telemetry();
    assert!(chain_tel.peak_resident_bytes <= chain_tel.budget_bytes);
    assert!(chain_tel.evictions > 0 && chain_tel.reloads > 0);

    // 3. Reducible multi-block BTF matrix (singletons + coupled blocks + upper-BTF off-diagonals).
    let n_btf = 48usize;
    let mut btf_coo = Coo::<Complex64>::new(n_btf, n_btf);

    // Block 0: singleton at 0
    btf_coo.push(0, 0, Complex::new(4.0, -1.0));
    // Block 1: 20x20 nonsymmetric dense-ish banded block at 1..21
    for i in 1..21 {
        btf_coo.push(i, i, Complex::new(6.0, 0.5));
        if i + 1 < 21 {
            btf_coo.push(i, i + 1, Complex::new(-1.2, 0.3));
            btf_coo.push(i + 1, i, Complex::new(-0.7, -0.2));
        }
    }
    btf_coo.push(20, 1, Complex::new(0.4, -0.1)); // make strongly connected
    // Block 2: singleton at 21
    btf_coo.push(21, 21, Complex::new(-3.5, 0.8));
    // Block 3: 26x26 nonsymmetric strongly connected block at 22..48
    for i in 22..48 {
        btf_coo.push(i, i, Complex::new(7.0, -0.3));
        if i + 1 < 48 {
            btf_coo.push(i, i + 1, Complex::new(-1.5, 0.25));
            btf_coo.push(i + 1, i, Complex::new(-0.9, 0.15));
        }
    }
    btf_coo.push(47, 22, Complex::new(0.5, 0.2));
    // Upper-BTF off-diagonal couplings between blocks
    btf_coo.push(0, 5, Complex::new(0.8, -0.4));
    btf_coo.push(3, 21, Complex::new(-0.6, 0.5));
    btf_coo.push(12, 30, Complex::new(1.1, 0.3));
    btf_coo.push(21, 40, Complex::new(-0.9, -0.7));

    let btf_mat = btf_coo.compile_csc().expect("BTF CSC").0;
    let btf_solver = OocLu::factor(
        btf_mat.as_view(),
        OocOptions::default().with_ram_budget_bytes(8192),
        Executor::Seq,
    )
    .expect("BTF OocLu");
    assert!(
        btf_solver.symbolic().num_blocks() >= 4,
        "expected multi-block BTF decomposition"
    );

    let btf_rhs = deterministic_rhs::<Complex64>(n_btf, 9);

    for mode in [ConjTrans::NoTrans, ConjTrans::Trans, ConjTrans::ConjTrans] {
        let x = btf_solver
            .solve_vec_trans(&btf_rhs, mode, Executor::Seq)
            .expect("BTF solve");
        let res = scaled_residual(btf_mat.as_view(), mode, &x, &btf_rhs);
        assert!(res < 1e-12, "BTF {mode:?} residual {res:e}");
    }
}

#[test]
fn ooc_index_types_u32_usize_u64_i64_parity() {
    fn run_index_parity<I: SparseIndex>() -> (Vec<f64>, Vec<f64>) {
        let spd = build_3d_spd_csc::<f64, I>(8, 8, 8);
        let unsym = build_3d_convection_diffusion_csc::<f64, I>(8, 8, 8);
        let n = spd.nrows();
        let rhs = deterministic_rhs::<f64>(n, 5);
        let opts = OocOptions::default()
            .with_ram_budget_bytes(64 * 1024)
            .with_ordering(Ordering::MultilevelNd);

        let chol = OocCholesky::factor(spd.as_view(), opts.clone(), Executor::Seq).expect("chol");
        let x_chol = chol.solve_vec(&rhs, Executor::Seq).expect("chol solve");
        assert!(scaled_residual(spd.as_view(), ConjTrans::NoTrans, &x_chol, &rhs) < 1e-12);
        let tel_c = chol.telemetry();
        assert!(tel_c.peak_resident_bytes <= tel_c.budget_bytes);
        assert!(tel_c.evictions > 0 && tel_c.reloads > 0);

        let lu = OocLu::factor(unsym.as_view(), opts, Executor::Seq).expect("lu");
        let x_lu = lu
            .solve_vec_trans(&rhs, ConjTrans::Trans, Executor::Seq)
            .expect("lu solve");
        assert!(scaled_residual(unsym.as_view(), ConjTrans::Trans, &x_lu, &rhs) < 1e-12);
        let tel_l = lu.telemetry();
        assert!(tel_l.peak_resident_bytes <= tel_l.budget_bytes);
        assert!(tel_l.evictions > 0 && tel_l.reloads > 0);

        (x_chol, x_lu)
    }

    let (c_u32, l_u32) = run_index_parity::<u32>();
    let (c_usize, l_usize) = run_index_parity::<usize>();
    let (c_u64, l_u64) = run_index_parity::<u64>();
    let (c_i64, l_i64) = run_index_parity::<i64>();

    assert!(max_rel_diff(&c_u32, &c_usize) < 1e-13);
    assert!(max_rel_diff(&c_u32, &c_u64) < 1e-13);
    assert!(max_rel_diff(&c_u32, &c_i64) < 1e-13);
    assert!(max_rel_diff(&l_u32, &l_usize) < 1e-13);
    assert!(max_rel_diff(&l_u32, &l_u64) < 1e-13);
    assert!(max_rel_diff(&l_u32, &l_i64) < 1e-13);
}

#[test]
fn ooc_shared_memory_budget_cooperation() {
    let shared_limit = 1024 * 1024_u64;
    let shared = Arc::new(CauldrunMemoryBudget::new(shared_limit));

    let spd = build_3d_spd_csc::<f64, u32>(12, 12, 12);
    let unsym = build_3d_convection_diffusion_csc::<f64, u32>(12, 12, 12);
    let n = spd.nrows();

    let opts = OocOptions::default()
        .with_shared_budget(Arc::clone(&shared))
        .with_ordering(Ordering::MultilevelNd);

    let chol = OocCholesky::factor(spd.as_view(), opts.clone(), Executor::Seq)
        .expect("solver A under shared budget");
    let path_a = chol.scratch_path().to_path_buf();

    // Evict solver A's idle cache so solver B starts with full headroom inside `shared`.
    chol.evict_cache().expect("evict A cache");
    assert_eq!(shared.used_bytes(), 0);

    let lu =
        OocLu::factor(unsym.as_view(), opts, Executor::Seq).expect("solver B under shared budget");
    let path_b = lu.scratch_path().to_path_buf();

    // Interleave solves on BOTH live solvers sharing the same cooperative MemoryBudget!
    let rhs = deterministic_rhs::<f64>(n, 11);
    let x_chol = chol.solve_vec(&rhs, Executor::Seq).expect("solve A");
    let x_lu = lu
        .solve_vec_trans(&rhs, ConjTrans::Trans, Executor::Seq)
        .expect("solve B");

    assert!(scaled_residual(spd.as_view(), ConjTrans::NoTrans, &x_chol, &rhs) < 1e-12);
    assert!(scaled_residual(unsym.as_view(), ConjTrans::Trans, &x_lu, &rhs) < 1e-12);

    let tel_a = chol.telemetry();
    let tel_b = lu.telemetry();
    assert_eq!(tel_a.budget_bytes, shared_limit);
    assert_eq!(tel_b.budget_bytes, shared_limit);
    assert!(shared.peak_bytes() <= shared_limit);
    assert!(tel_a.peak_resident_bytes <= shared_limit);
    assert!(tel_b.peak_resident_bytes <= shared_limit);
    assert!(tel_a.evictions > 0 && tel_b.evictions > 0);
    assert!(shared.used_bytes() > 0 && shared.used_bytes() <= shared_limit);
    assert!(path_a.exists() && path_b.exists());

    drop(chol);
    assert!(!path_a.exists());
    drop(lu);
    assert!(!path_b.exists());
    assert_eq!(
        shared.used_bytes(),
        0,
        "all shared MemoryBudget reservations must be released on Drop"
    );
}

#[test]
fn ooc_budget_too_small_returns_insufficient_scratch_without_leaking_files() {
    let dir_id = TEST_DIR_COUNTER.fetch_add(1, AtomicOrdering::Relaxed);
    let scratch_dir = std::env::temp_dir().join(format!(
        "gemmstone_gm17_err_{}_{}",
        std::process::id(),
        dir_id
    ));
    std::fs::create_dir_all(&scratch_dir).expect("create isolated scratch dir");

    let spd = build_3d_spd_csc::<f64, u32>(10, 10, 10);
    let unsym = build_3d_convection_diffusion_csc::<f64, u32>(10, 10, 10);

    let tiny_opts = OocOptions::default()
        .with_ram_budget_bytes(256)
        .with_scratch_dir(&scratch_dir);

    let chol_err = OocCholesky::factor(spd.as_view(), tiny_opts.clone(), Executor::Seq)
        .expect_err("256-byte budget must fail for OocCholesky");
    assert!(
        matches!(
            chol_err,
            SolveError::InsufficientScratch {
                required_bytes,
                available_bytes: 256,
            } if required_bytes > 256
        ),
        "unexpected OocCholesky error: {chol_err:?}"
    );

    let lu_err = OocLu::factor(unsym.as_view(), tiny_opts, Executor::Seq)
        .expect_err("256-byte budget must fail for OocLu");
    assert!(
        matches!(
            lu_err,
            SolveError::InsufficientScratch {
                required_bytes,
                available_bytes: 256,
            } if required_bytes > 256
        ),
        "unexpected OocLu error: {lu_err:?}"
    );

    // Invalid alignment and zero budget must also be rejected cleanly.
    let bad_align = OocOptions::default()
        .with_block_align_bytes(300)
        .with_scratch_dir(&scratch_dir);
    assert!(matches!(
        bad_align.validate(),
        Err(SolveError::InvalidOption {
            name: "block_align_bytes",
            ..
        })
    ));

    let zero_budget = OocOptions::default()
        .with_ram_budget_bytes(0)
        .with_scratch_dir(&scratch_dir);
    assert!(matches!(
        zero_budget.validate(),
        Err(SolveError::InvalidOption {
            name: "ram_budget_bytes",
            ..
        })
    ));

    // Verify ZERO leaked scratch files in the isolated scratch directory.
    let remaining: Vec<_> = std::fs::read_dir(&scratch_dir)
        .expect("read scratch dir")
        .collect();
    assert!(
        remaining.is_empty(),
        "expected zero leaked scratch files after errors, found {remaining:?}"
    );

    let _ = std::fs::remove_dir_all(&scratch_dir);
}

#[test]
fn ooc_i64_large_grid_10m_unknown_index_capacity_planning() {
    // 216 x 216 x 216 = 10,077,696 unknowns (10M+ 3D finite-element grid).
    let nx: i64 = 216;
    let ny: i64 = 216;
    let nz: i64 = 216;
    let n_i64 = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .expect("10M+ fits in i64");
    assert_eq!(n_i64, 10_077_696);

    let n_usize = i64::try_to_usize(n_i64).expect("10M+ converts to usize");
    assert_eq!(i64::try_from_usize(n_usize), Some(n_i64));

    // Exact 7-point 3D stencil nnz: 7*N - 2*(nx*ny + ny*nz + nz*nx).
    let face = nx * ny;
    let nnz_i64 = 7 * n_i64 - 6 * face;
    assert_eq!(nnz_i64, 70_263_936);

    // 3D nested-dissection Cholesky fill scales as ~O(N^(4/3)): top separator is 216 x 216 = 46,656.
    // A supernode panel of width 64 on the top separator has 46,656 * 64 = 2,985,984 f64 entries
    // (~23.89 MB), while total L factor (~3.5e9 nnz) is ~28 GB (> 4 GiB u32 byte offset!).
    let top_sep_rows: u64 = (nx * ny) as u64;
    let panel_width: u64 = 64;
    let max_panel_bytes: u64 = top_sep_rows
        .checked_mul(panel_width)
        .and_then(|e| e.checked_mul(8))
        .expect("panel bytes fit in u64");
    assert_eq!(max_panel_bytes, 23_887_872);

    // Verify u64 / i64 total factor byte planning exceeds u32::MAX cleanly without wraparound.
    let est_factor_nnz: i64 = 3_500_000_000;
    let est_factor_bytes: u64 = (est_factor_nnz as u64)
        .checked_mul(8)
        .expect("28 GB fits in u64");
    assert!(est_factor_bytes > u32::MAX as u64);

    // Verify 64-bit MemoryBudget and OocOptions handle multi-GiB streaming budgets cleanly.
    let ooc_ram_budget = 512 * 1024 * 1024_u64;
    let budget = CauldrunMemoryBudget::new(ooc_ram_budget);
    assert!(max_panel_bytes * 4 < budget.limit_bytes());
    let opts = OocOptions::default()
        .with_ram_budget_bytes(ooc_ram_budget)
        .with_block_align_bytes(4096)
        .with_ordering(Ordering::MultilevelNd);
    opts.validate().expect("valid 10M+ planning options");

    // Verify i64 SparseIndex bounds and round-trips beyond 2^32 (no 32-bit truncation).
    let beyond_u32: i64 = (u32::MAX as i64) + 123_456;
    assert_eq!(
        i64::try_from_usize(beyond_u32 as usize),
        Some(beyond_u32),
        "64-bit i64 SparseIndex must round-trip indices > u32::MAX"
    );
    assert_eq!(i64::try_to_usize(-1_i64), None);
}

#[cfg(not(debug_assertions))]
#[test]
fn ooc_cholesky_3d_36x36x36_strict_8mb_budget_release_stress() {
    let mat = build_3d_spd_csc::<f64, i64>(36, 36, 36);
    let n = mat.nrows();
    assert_eq!(n, 46_656);

    let budget_bytes = 8 * 1024 * 1024_u64;
    let options = OocOptions::default()
        .with_ram_budget_bytes(budget_bytes)
        .with_ordering(Ordering::MultilevelNd)
        .with_prefetch_depth(2);

    let t_factor = Instant::now();
    let solver = OocCholesky::factor(mat.as_view(), options.clone(), Executor::Seq)
        .expect("36x36x36 OocCholesky under 8 MiB budget");
    let factor_secs = t_factor.elapsed().as_secs_f64();

    let scratch_path = solver.scratch_path().to_path_buf();
    assert!(scratch_path.exists());

    let rhs = deterministic_rhs::<f64>(n, 42);
    let t_solve = Instant::now();
    let x = solver
        .solve_vec(&rhs, Executor::Seq)
        .expect("36x36x36 OocCholesky solve");
    let solve_secs = t_solve.elapsed().as_secs_f64();

    let res = scaled_residual(mat.as_view(), ConjTrans::NoTrans, &x, &rhs);
    solver.flush().expect("flush");
    let tel = solver.telemetry();

    let factor_mb = tel.total_factor_bytes as f64 / (1024.0 * 1024.0);
    let peak_mb = tel.peak_resident_bytes as f64 / (1024.0 * 1024.0);
    let written_mb = tel.bytes_written_disk as f64 / (1024.0 * 1024.0);
    let read_mb = tel.bytes_read_disk as f64 / (1024.0 * 1024.0);
    eprintln!(
        "[GM17 RELEASE 36^3 (n={n}, nnz_l={}) @ 8 MiB] factor={factor_mb:.2} MiB, \
         peak={peak_mb:.2} MiB <= 8.00 MiB, written={written_mb:.2} MiB, read={read_mb:.2} MiB, \
         evictions={}, reloads={}, prefetches={}, hits={}, \
         factor_time={factor_secs:.3}s, solve_time={solve_secs:.3}s, res={res:e}",
        solver.nnz_l(),
        tel.evictions,
        tel.reloads,
        tel.prefetches_issued,
        tel.prefetch_hits,
    );

    assert!(res < 1e-12, "36^3 scaled residual {res:e}");
    assert_eq!(tel.budget_bytes, budget_bytes);
    assert!(
        tel.peak_resident_bytes <= tel.budget_bytes,
        "peak_resident_bytes ({}) exceeded 8 MiB ({})",
        tel.peak_resident_bytes,
        tel.budget_bytes
    );
    assert!(
        tel.total_factor_bytes >= 32 * 1024 * 1024,
        "expected factor >= 32 MiB, got {}",
        tel.total_factor_bytes
    );
    assert!(tel.evictions > 0);
    assert!(tel.reloads > 0);
    assert!(tel.bytes_written_disk > 0);
    assert!(tel.bytes_read_disk > 0);
    assert!(tel.prefetches_issued > 0);
    assert!(tel.prefetch_hits > 0);
    assert_eq!(tel.disk_file_bytes % (options.block_align_bytes as u64), 0);

    drop(solver);
    assert!(!scratch_path.exists());
}
