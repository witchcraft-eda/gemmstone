//! SuiteSparse open-source matrix validation runner for `gemmstone` sparse solvers.

mod krylov;
mod loader;
mod lu;
mod qr;
mod symmetric;

use std::path::Path;

use gemmstone::sparse::{CompressedMat, ConjTrans, Coo, compressed_norm_1, spmv};
use gemmstone::{Accum, Complex, Executor, KernelScalar, VectorView, VectorViewMut};

use loader::{
    LoadedMatrix, check_hermitian_complex, check_symmetric_real, load_suitesparse_matrices,
};

#[derive(Default)]
pub(crate) struct Stats {
    pub(crate) lu_amd_pass: usize,
    pub(crate) lu_amd_sing: usize,
    pub(crate) lu_amd_fail: usize,
    pub(crate) lu_mc64_pass: usize,
    pub(crate) lu_mc64_sing: usize,
    pub(crate) lu_mc64_fail: usize,
    pub(crate) lu_colamd_pass: usize,
    pub(crate) lu_colamd_fail: usize,
    pub(crate) lu_refactor_pass: usize,
    pub(crate) lu_refactor_fail: usize,
    pub(crate) chol_pass: usize,
    pub(crate) chol_supernodal: usize,
    pub(crate) chol_refactor_pass: usize,
    pub(crate) chol_nonspd: usize,
    pub(crate) chol_fail: usize,
    pub(crate) ldlt_pass: usize,
    pub(crate) ldlt_indef_pass: usize,
    pub(crate) ldlt_sing: usize,
    pub(crate) ldlt_fail: usize,
    pub(crate) qr_pass: usize,
    pub(crate) qr_rank_def: usize,
    pub(crate) qr_multi_rhs_pass: usize,
    pub(crate) qr_refactor_pass: usize,
    pub(crate) qr_fail: usize,
    pub(crate) cg_pass: usize,
    pub(crate) cg_nonconv: usize,
    pub(crate) cg_fail: usize,
    pub(crate) mixed_pcg_ic0_pass: usize,
    pub(crate) mixed_pcg_amg_pass: usize,
    pub(crate) mixed_pcg_jacobi_pass: usize,
    pub(crate) minres_pass: usize,
    pub(crate) minres_nonconv: usize,
    pub(crate) minres_fail: usize,
    pub(crate) gmres_ilu0_pass: usize,
    pub(crate) gmres_ilut_pass: usize,
    pub(crate) bicgstab_ilut_pass: usize,
    pub(crate) fgmres_ilut_pass: usize,
    pub(crate) failures: Vec<String>,
}

#[derive(Default)]
struct RunCounts {
    square_tested: usize,
    rect_tested: usize,
    rect_skipped: usize,
}

pub(crate) fn rel_residual<T: KernelScalar<Real = f64>>(
    mat: &CompressedMat<T, u32>,
    x: &[T],
    b: &[T],
    trans: ConjTrans,
) -> f64 {
    let n = mat.nrows();
    if n == 0 {
        return 0.0;
    }

    let mut r = vec![T::ZERO; n];
    spmv(
        mat.as_view(),
        trans,
        VectorView::from_slice(x),
        VectorViewMut::from_slice(&mut r),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let mut r_inf = 0.0f64;
    let mut x_inf = 0.0f64;
    let mut b_inf = 0.0f64;

    for i in 0..n {
        r_inf = r_inf.max((r[i] - b[i]).abs());
        x_inf = x_inf.max(x[i].abs());
        b_inf = b_inf.max(b[i].abs());
    }

    let a_norm = compressed_norm_1(mat.as_view()).unwrap_or(1.0);
    let denom = (a_norm * x_inf + b_inf).max(f64::MIN_POSITIVE);

    r_inf / denom
}

pub(crate) fn make_truth<T: KernelScalar<Real = f64>>(n: usize) -> Vec<T> {
    (0..n)
        .map(|i| {
            let re = 1.0 + ((i % 13) as f64 - 6.0) * 0.17;
            T::from_real(re)
        })
        .collect()
}

pub(crate) fn make_truth_complex(n: usize) -> Vec<Complex<f64>> {
    (0..n)
        .map(|i| {
            let re = 1.0 + ((i % 13) as f64 - 6.0) * 0.17;
            let im = ((i % 7) as f64 - 3.0) * 0.13;
            Complex::new(re, im)
        })
        .collect()
}

fn run_loaded_matrix(
    matrix: LoadedMatrix,
    exec: Executor<'_>,
    counts: &mut RunCounts,
    stats: &mut Stats,
) {
    match matrix {
        LoadedMatrix::Real {
            name,
            nrows,
            ncols,
            triplets,
            symmetric_hint,
        } => {
            if nrows != ncols {
                if nrows.max(ncols) > 2_000 {
                    println!("  skip large rectangular {name} ({nrows}x{ncols})");
                    counts.rect_skipped += 1;
                    return;
                }

                // Transpose wide matrices so every rectangular matrix exercises tall SparseQr.
                let (qr_rows, qr_cols, transposed) = if nrows >= ncols {
                    (nrows, ncols, false)
                } else {
                    (ncols, nrows, true)
                };
                let mut coo_csc = Coo::<f64, u32>::with_capacity(qr_rows, qr_cols, triplets.len());

                for &(r, c, v) in &triplets {
                    let (rr, cc) = if transposed { (c, r) } else { (r, c) };
                    if coo_csc.try_push(rr, cc, v).is_err() {
                        eprintln!(
                            "skip invalid triplet in {name}: ({rr}, {cc}) for {qr_rows}x{qr_cols}"
                        );
                        counts.rect_skipped += 1;
                        return;
                    }
                }

                let (csc, _) = coo_csc.compile_csc().expect("compile_csc rect");
                let label = if transposed {
                    format!("{name}^T")
                } else {
                    name
                };

                counts.rect_tested += 1;
                qr::test_sparse_qr(&label, &csc, false, stats);
                return;
            }

            // Skip huge >10k SPQR Groebner/arrow augmented matrices that are rectangular/singular anyway
            if nrows > 10_000 {
                println!("  skip huge {name} ({nrows}x{ncols})");
                return;
            }

            counts.square_tested += 1;

            let mut coo_csc = Coo::<f64, u32>::with_capacity(nrows, ncols, triplets.len());
            let mut coo_csr = Coo::<f64, u32>::with_capacity(nrows, ncols, triplets.len());

            for &(r, c, v) in &triplets {
                if coo_csc.try_push(r, c, v).is_err() || coo_csr.try_push(r, c, v).is_err() {
                    eprintln!("skip invalid triplet in {name}: ({r}, {c}) for {nrows}x{ncols}");
                    return;
                }
            }

            let (csc, _) = coo_csc.compile_csc().expect("compile_csc");
            let (csr, _) = coo_csr.compile_csr().expect("compile_csr");
            let x_true = make_truth::<f64>(nrows);

            lu::test_sparse_lu(&name, &csc, &x_true, exec, stats);

            let is_sym = symmetric_hint || check_symmetric_real(&csc);
            if is_sym {
                if let Some((b, is_spd)) =
                    symmetric::test_symmetric_direct(&name, &csc, &x_true, exec, stats)
                {
                    krylov::test_symmetric_krylov(&name, &csr, &b, is_spd, exec, stats);
                }

                krylov::test_mixed_pcg_real(&name, &csr, &x_true, exec, stats);
            }

            krylov::test_unsymmetric_krylov(&name, &csr, &x_true, exec, stats);
        }
        LoadedMatrix::Complex {
            name,
            nrows,
            ncols,
            triplets,
            hermitian_hint,
        } => {
            if nrows != ncols {
                if nrows.max(ncols) > 2_000 {
                    println!("  skip large rectangular {name} ({nrows}x{ncols})");
                    counts.rect_skipped += 1;
                    return;
                }

                let (qr_rows, qr_cols, transposed) = if nrows >= ncols {
                    (nrows, ncols, false)
                } else {
                    (ncols, nrows, true)
                };
                let mut coo_csc =
                    Coo::<Complex<f64>, u32>::with_capacity(qr_rows, qr_cols, triplets.len());

                for &(r, c, v) in &triplets {
                    let (rr, cc, val) = if transposed {
                        (c, r, v.conj())
                    } else {
                        (r, c, v)
                    };
                    coo_csc.push(rr, cc, val);
                }

                let (csc, _) = coo_csc.compile_csc().expect("compile_csc rect complex");
                let label = if transposed {
                    format!("{name}^H")
                } else {
                    name
                };

                counts.rect_tested += 1;
                qr::test_sparse_qr(&label, &csc, true, stats);
                return;
            }

            counts.square_tested += 1;

            let mut coo_csc = Coo::<Complex<f64>, u32>::with_capacity(nrows, ncols, triplets.len());
            let mut coo_csr = Coo::<Complex<f64>, u32>::with_capacity(nrows, ncols, triplets.len());

            for &(r, c, v) in &triplets {
                coo_csc.push(r, c, v);
                coo_csr.push(r, c, v);
            }

            let (csc, _) = coo_csc.compile_csc().expect("compile_csc");
            let (csr, _) = coo_csr.compile_csr().expect("compile_csr");
            let x_true = make_truth_complex(nrows);

            lu::test_sparse_lu(&name, &csc, &x_true, exec, stats);

            let is_herm = hermitian_hint || check_hermitian_complex(&csc);
            if is_herm
                && let Some((b, is_spd)) =
                    symmetric::test_symmetric_direct(&name, &csc, &x_true, exec, stats)
            {
                krylov::test_symmetric_krylov(&name, &csr, &b, is_spd, exec, stats);
            }

            krylov::test_unsymmetric_krylov(&name, &csr, &x_true, exec, stats);
        }
    }
}

fn print_summary(counts: &RunCounts, stats: &Stats) {
    println!("\n=== SUITESPARSE OPEN-SOURCE MATRIX SUITE SUMMARY ===");
    println!(
        "Matrices tested: square={}, rectangular={} (large rect skipped: {})",
        counts.square_tested, counts.rect_tested, counts.rect_skipped
    );
    println!(
        "SparseLu (AMD+BTF):    pass={}, singular={}, fail={}",
        stats.lu_amd_pass, stats.lu_amd_sing, stats.lu_amd_fail
    );
    println!(
        "SparseLu (MC64+AMD):   pass={}, singular={}, fail={}",
        stats.lu_mc64_pass, stats.lu_mc64_sing, stats.lu_mc64_fail
    );
    println!(
        "SparseLu (COLAMD+BTF): pass={}, fail={}",
        stats.lu_colamd_pass, stats.lu_colamd_fail
    );
    println!(
        "SparseLu (refactor):   pass={}, fail={}",
        stats.lu_refactor_pass, stats.lu_refactor_fail
    );
    println!(
        "SparseCholesky (AMD):  pass={}, supernodal={}, refactor={}, non-SPD={}, fail={}",
        stats.chol_pass,
        stats.chol_supernodal,
        stats.chol_refactor_pass,
        stats.chol_nonspd,
        stats.chol_fail
    );
    println!(
        "SparseLdlt (AMD):      pass={}, indef_kkt_helm={}, singular={}, fail={}",
        stats.ldlt_pass, stats.ldlt_indef_pass, stats.ldlt_sing, stats.ldlt_fail
    );
    println!(
        "SparseQr (COLAMD+WY):  pass={}, rank_def={}, multi_rhs={}, refactor={}, fail={}",
        stats.qr_pass,
        stats.qr_rank_def,
        stats.qr_multi_rhs_pass,
        stats.qr_refactor_pass,
        stats.qr_fail
    );
    println!(
        "CG (Jacobi, SPD):      pass={}, non-conv={}, fail={}",
        stats.cg_pass, stats.cg_nonconv, stats.cg_fail
    );
    println!(
        "MixedPcg (SPD):        IC0_pass={}, AMG_pass={}, Jacobi_pass={}",
        stats.mixed_pcg_ic0_pass, stats.mixed_pcg_amg_pass, stats.mixed_pcg_jacobi_pass
    );
    println!(
        "MINRES (Sym/Herm):     pass={}, non-conv={}, fail={}",
        stats.minres_pass, stats.minres_nonconv, stats.minres_fail
    );
    println!("GMRES+ILU0:            pass={}", stats.gmres_ilu0_pass);
    println!("GMRES+ILUT:            pass={}", stats.gmres_ilut_pass);
    println!("BiCgStab+ILUT:         pass={}", stats.bicgstab_ilut_pass);
    println!("FGMRES+ILUT:           pass={}", stats.fgmres_ilut_pass);
}

fn main() {
    let suitesparse_dir = std::env::args()
        .nth(1)
        .or_else(|| std::env::var("SUITESPARSE_DIR").ok())
        .unwrap_or_else(|| "../.cache/SuiteSparse".to_string());
    let base = Path::new(&suitesparse_dir);

    if !base.is_dir() {
        eprintln!("SuiteSparse directory not found: {}", base.display());
        std::process::exit(2);
    }

    let matrices = load_suitesparse_matrices(base);

    let threads: usize = std::env::var("GEMMSTONE_TEST_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let pool = (threads > 1).then(|| cauldrun_scheduler::ThreadPool::new(threads));
    let exec = match &pool {
        Some(p) => Executor::from_backend(p),
        None => Executor::Seq,
    };

    println!(
        "Loaded {} SuiteSparse open-source test matrices (lanes={})",
        matrices.len(),
        exec.lanes()
    );

    let mut stats = Stats::default();
    let mut counts = RunCounts::default();

    for matrix in matrices {
        run_loaded_matrix(matrix, exec, &mut counts, &mut stats);
    }

    // Synthetic 3D PDE supernodal SPD + indefinite KKT & complex Helmholtz LDL^H checks.
    symmetric::test_3d_laplacian_supernodal_cholesky(exec, &mut stats);
    symmetric::test_indefinite_kkt_and_helmholtz_ldlt(exec, &mut stats);

    print_summary(&counts, &stats);

    if counts.square_tested == 0 {
        eprintln!(
            "ERROR: no SuiteSparse square matrices loaded from {}",
            base.display()
        );
        std::process::exit(2);
    }

    if stats.failures.is_empty() {
        println!("ALL FAILURES: 0");
    } else {
        println!("\nFAILURES ({}):", stats.failures.len());
        for f in &stats.failures {
            println!("  {f}");
        }
        std::process::exit(1);
    }
}
