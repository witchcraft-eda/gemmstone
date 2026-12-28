//! Suite 3: Sparse direct factorizations (`SparseLu`, `SparseCholesky`, `SparseQr`).

use std::fs;
use std::hint::black_box;
use std::io::Cursor;
use std::path::Path;
use std::time::Instant;

use gemmstone::kernels::Accum;
use gemmstone::sparse::{
    CholeskyOptions, CompressedMat, Coo, LuOptions as SparseLuOptions, Ordering,
    SparseCholeskyWorkspace, SparseLu, SparseLuWorkspace, SparseQrWorkspace, SymbolicCholesky,
    SymbolicLu, SymbolicSparseQr, read_matrix_market_csc, sparse_componentwise_backward_error,
    spmv,
};
use gemmstone::{ConjTrans, Executor, MemBuffer, MemStack, VectorView, VectorViewMut};

use crate::measure_median_ms;
use crate::report::{SparseCholeskyRow, SparseLuRow, SparseQrRow};

fn build_2d_circuit_stencil(nx: usize, ny: usize) -> Result<CompressedMat<f64, u32>, String> {
    let dim = nx * ny;
    let mut coo = Coo::<f64, u32>::with_capacity(dim, dim, dim * 9);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;
            let mut diag = if x == 0 || y == 0 { 0.5 } else { 0.04 };

            for dy in -1_isize..=1 {
                for dx in -1_isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }

                    let nx_i = x as isize + dx;
                    let ny_i = y as isize + dy;

                    if nx_i >= 0 && nx_i < nx as isize && ny_i >= 0 && ny_i < ny as isize {
                        let v = (ny_i as usize) * nx + (nx_i as usize);
                        let g = if dx == 0 || dy == 0 { 1.0 } else { 0.25 };
                        let asym = if dx > 0 { 0.08 } else { 0.0 };

                        coo.push(u, v, -(g + asym));
                        diag += g + 0.5 * asym;
                    }
                }
            }

            coo.push(u, u, diag);
        }
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile 2D circuit stencil CSC: {e}"))?;

    Ok(mat)
}

fn build_3d_laplacian_spd(
    nx: usize,
    ny: usize,
    nz: usize,
) -> Result<CompressedMat<f64, u32>, String> {
    let dim = nx * ny * nz;
    let mut coo = Coo::<f64, u32>::with_capacity(dim, dim, dim * 7);

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let u = (z * ny + y) * nx + x;
                let mut diag = 0.05_f64;

                if x == 0 || x + 1 == nx || y == 0 || y + 1 == ny || z == 0 || z + 1 == nz {
                    diag += 1.0;
                }

                if x > 0 {
                    coo.push(u, u - 1, -1.0);
                    diag += 1.0;
                }
                if x + 1 < nx {
                    coo.push(u, u + 1, -1.0);
                    diag += 1.0;
                }
                if y > 0 {
                    coo.push(u, u - nx, -1.0);
                    diag += 1.0;
                }
                if y + 1 < ny {
                    coo.push(u, u + nx, -1.0);
                    diag += 1.0;
                }
                if z > 0 {
                    coo.push(u, u - nx * ny, -1.0);
                    diag += 1.0;
                }
                if z + 1 < nz {
                    coo.push(u, u + nx * ny, -1.0);
                    diag += 1.0;
                }

                coo.push(u, u, diag);
            }
        }
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile 3D Laplacian CSC: {e}"))?;

    Ok(mat)
}

fn load_bcsstk16(path_hint: &Path) -> Result<CompressedMat<f64, u32>, String> {
    let candidates = if path_hint.is_file() {
        vec![path_hint.to_path_buf()]
    } else {
        vec![
            path_hint.join("CXSparse/Matrix/bcsstk16"),
            path_hint.join("bcsstk16"),
            path_hint.join("bcsstk16.mtx"),
            path_hint.join("CXSparse/Matrix/bcsstk16.mtx"),
        ]
    };

    let found = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            format!(
                "could not find bcsstk16 under `{}` (checked CXSparse/Matrix/bcsstk16 and bcsstk16.mtx)",
                path_hint.display()
            )
        })?;

    let text = fs::read_to_string(&found)
        .map_err(|e| format!("failed reading `{}`: {e}", found.display()))?;
    let first_line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .ok_or_else(|| format!("empty matrix file `{}`", found.display()))?
        .trim();

    if first_line.starts_with("%%MatrixMarket") {
        let (mat, _header) = read_matrix_market_csc::<f64, u32, _>(Cursor::new(text.as_bytes()))
            .map_err(|e| format!("failed parsing MatrixMarket `{}`: {e}", found.display()))?;
        return Ok(mat);
    }

    // CXSparse 0-based triplet format (`row col val`), typically lower-triangle-only for SPD.
    let mut triplets = Vec::new();
    let mut nrows = 0usize;
    let mut ncols = 0usize;
    let mut has_lower = false;
    let mut has_upper = false;

    for (line_idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }

        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() < 3 {
            return Err(format!(
                "malformed triplet on line {} of `{}`",
                line_idx + 1,
                found.display()
            ));
        }

        let r = parts[0]
            .parse::<usize>()
            .map_err(|e| format!("bad row on line {}: {e}", line_idx + 1))?;
        let c = parts[1]
            .parse::<usize>()
            .map_err(|e| format!("bad col on line {}: {e}", line_idx + 1))?;
        let v = parts[2]
            .parse::<f64>()
            .map_err(|e| format!("bad val on line {}: {e}", line_idx + 1))?;

        nrows = nrows.max(r + 1);
        ncols = ncols.max(c + 1);

        if r > c {
            has_lower = true;
        } else if r < c {
            has_upper = true;
        }

        triplets.push((r, c, v));
    }

    if nrows != ncols || nrows == 0 {
        return Err(format!(
            "expected non-empty square bcsstk16 matrix, got {nrows}x{ncols}"
        ));
    }

    if has_lower && !has_upper {
        let orig_len = triplets.len();
        triplets.reserve(orig_len);

        for idx in 0..orig_len {
            let (r, c, v) = triplets[idx];
            if r > c {
                triplets.push((c, r, v));
            }
        }
    }

    let mut coo = Coo::<f64, u32>::with_capacity(nrows, ncols, triplets.len());

    for (r, c, v) in triplets {
        coo.try_push(r, c, v)
            .map_err(|e| format!("invalid bcsstk16 triplet ({r}, {c}): {e}"))?;
    }

    let (mat, _) = coo
        .compile_csc()
        .map_err(|e| format!("compile bcsstk16 CSC: {e}"))?;

    Ok(mat)
}

fn build_overdetermined_2d_mesh_qr(
    nx: usize,
    ny: usize,
) -> Result<CompressedMat<f64, u32>, String> {
    let ncols = nx * ny;
    let nrows = ncols * 4;
    let mut coo = Coo::<f64, u32>::with_capacity(nrows, ncols, ncols * 10);

    for y in 0..ny {
        for x in 0..nx {
            let u = y * nx + x;

            // Block 0 (rows 0..ncols): nodal anchor + local smoothing (guarantees full column rank).
            let r0 = u;
            coo.push(r0, u, 2.5 + ((u * 7) % 11) as f64 * 0.05);
            if x + 1 < nx {
                coo.push(r0, u + 1, -0.35);
            }
            if y + 1 < ny {
                coo.push(r0, u + nx, -0.30);
            }

            // Block 1 (rows ncols..2*ncols): x-direction finite difference.
            let r1 = ncols + u;
            if x + 1 < nx {
                coo.push(r1, u, -1.0);
                coo.push(r1, u + 1, 1.0);
            } else {
                coo.push(r1, u, 1.2);
                if x > 0 {
                    coo.push(r1, u - 1, -0.4);
                }
            }

            // Block 2 (rows 2*ncols..3*ncols): y-direction finite difference.
            let r2 = 2 * ncols + u;
            if y + 1 < ny {
                coo.push(r2, u, -1.0);
                coo.push(r2, u + nx, 1.0);
            } else {
                coo.push(r2, u, 1.2);
                if y > 0 {
                    coo.push(r2, u - nx, -0.4);
                }
            }

            // Block 3 (rows 3*ncols..4*ncols): coupled 2D cell observation.
            let r3 = 3 * ncols + u;
            coo.push(r3, u, 0.75);
            if x + 1 < nx {
                coo.push(r3, u + 1, 0.35);
            }
            if y + 1 < ny {
                coo.push(r3, u + nx, -0.25);
            }
            if x + 1 < nx && y + 1 < ny {
                coo.push(r3, u + nx + 1, 0.20);
            }
        }
    }

    let (mat, _) = coo
        .compile_csr()
        .map_err(|e| format!("compile overdetermined 2D mesh CSR: {e}"))?;

    Ok(mat)
}

pub(crate) fn bench_sparse_lu_cases(
    quick: bool,
    exec: Executor<'_>,
) -> Result<Vec<SparseLuRow>, String> {
    let grids: &[(usize, usize)] = if quick {
        &[(40, 40)]
    } else {
        &[(40, 40), (60, 60)]
    };
    let reps = if quick { 3 } else { 5 };
    let solve_reps = if quick { 7 } else { 15 };
    let mut rows = Vec::new();

    for &(nx, ny) in grids {
        let mat = build_2d_circuit_stencil(nx, ny)?;
        let dim = mat.nrows();
        let x_true: Vec<f64> = (0..dim)
            .map(|i| 1.0 + (((i * 13 + 5) % 19) as f64 - 9.0) * 0.07)
            .collect();
        let mut b = vec![0.0_f64; dim];

        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(&x_true),
            VectorViewMut::from_slice(&mut b),
            Accum::Replace,
            1.0,
        )
        .map_err(|e| format!("SparseLu rhs spmv: {e}"))?;

        let opts = SparseLuOptions::new(Ordering::Amd, true);
        let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(dim, exec));
        let t_sym = Instant::now();
        let sym = SymbolicLu::analyze(mat.pattern(), opts.symbolic, exec, MemStack::new(&mut abuf))
            .map_err(|e| format!("SymbolicLu::analyze {nx}x{ny}: {e}"))?;
        let analyze_ms = t_sym.elapsed().as_secs_f64() * 1e3;

        let req = sym
            .factor_scratch_req::<f64>(exec)
            .or(sym.refactor_scratch_req::<f64>(exec))
            .or(sym.solve_scratch_req::<f64>(1, exec));
        let mut buf = MemBuffer::new(req);

        let mut nnz_lu = 0usize;
        let factor_ms = measure_median_ms(1, reps, || {
            let lu = SparseLu::factor(
                mat.as_view(),
                &sym,
                opts.numeric,
                exec,
                MemStack::new(&mut buf),
            )
            .map_err(|e| format!("SparseLu::factor {nx}x{ny}: {e}"))?;
            nnz_lu = lu.l_nnz() + lu.u_nnz();
            black_box(nnz_lu);
            Ok(())
        })?;

        // Build a 0.5% perturbed numeric copy sharing the exact same CSC pattern for refactor.
        let mut mat_pert = mat.clone();
        for (idx, val) in mat_pert.values_mut().iter_mut().enumerate() {
            let factor = 1.0 + 0.005 * (((idx % 7) as f64 - 3.0) / 3.0);
            *val *= factor;
        }

        let mut ws = SparseLuWorkspace::<f64, u32>::from_symbolic(sym.clone(), opts.numeric)
            .map_err(|e| format!("SparseLuWorkspace::from_symbolic: {e}"))?;
        ws.factor(mat.as_view(), (exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("SparseLuWorkspace initial factor: {e}"))?;

        let mut toggle = false;
        let refactor_ms = measure_median_ms(1, reps, || {
            toggle = !toggle;
            let view = if toggle {
                mat_pert.as_view()
            } else {
                mat.as_view()
            };
            let lu = ws
                .factor(view, (exec, MemStack::new(&mut buf)))
                .map_err(|e| format!("SparseLuWorkspace refactor {nx}x{ny}: {e}"))?;
            black_box(lu.l_nnz());
            Ok(())
        })?;

        // Restore unperturbed factor for solve timing and backward-error verification.
        ws.factor(mat.as_view(), (exec, MemStack::new(&mut buf)))
            .map_err(|e| format!("SparseLuWorkspace restore: {e}"))?;
        let lu = ws
            .current()
            .ok_or_else(|| "missing SparseLu factor".to_string())?;
        let mut x = vec![0.0_f64; dim];

        let solve_ms = measure_median_ms(2, solve_reps, || {
            x.copy_from_slice(&b);
            lu.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                ConjTrans::NoTrans,
                exec,
                MemStack::new(&mut buf),
            )
            .map_err(|e| format!("SparseLu solve {nx}x{ny}: {e}"))?;
            black_box(x[0]);
            Ok(())
        })?;

        let backward_error = sparse_componentwise_backward_error(
            mat.as_view(),
            VectorView::from_slice(&b),
            VectorView::from_slice(&x),
        )
        .map_err(|e| format!("SparseLu berr {nx}x{ny}: {e}"))?;

        if !backward_error.is_finite() || backward_error > 1e-12 {
            return Err(format!(
                "SparseLu {nx}x{ny} backward error too high: {backward_error:.3e}"
            ));
        }

        rows.push(SparseLuRow {
            case_name: format!("2D {nx}x{ny} circuit stencil"),
            nrows: dim,
            nnz_a: mat.nnz(),
            nnz_lu,
            analyze_ms,
            factor_ms,
            refactor_ms,
            solve_ms,
            backward_error,
        });
    }

    Ok(rows)
}

fn bench_sparse_cholesky_case(
    case_name: String,
    mat: &CompressedMat<f64, u32>,
    quick: bool,
    exec: Executor<'_>,
) -> Result<SparseCholeskyRow, String> {
    let dim = mat.nrows();
    let reps = if quick { 3 } else { 5 };
    let solve_reps = if quick { 5 } else { 11 };

    let x_true: Vec<f64> = (0..dim)
        .map(|i| 1.0 + (((i * 11 + 7) % 17) as f64 - 8.0) * 0.06)
        .collect();
    let mut b = vec![0.0_f64; dim];

    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .map_err(|e| format!("SparseCholesky rhs spmv ({case_name}): {e}"))?;

    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(dim, exec));
    let sym_auto = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    )
    .map_err(|e| format!("SymbolicCholesky::analyze ({case_name}): {e}"))?;

    // Derive supernodal and forced-simplicial plans from the exact same AMD+etree analysis.
    let sym_super = sym_auto.with_supernodal(true);
    let sym_simp = sym_auto.with_supernodal(false);

    if !sym_super.uses_supernodal() || sym_simp.uses_supernodal() {
        return Err(format!(
            "SparseCholesky supernodal toggle mismatch for {case_name}"
        ));
    }

    let num_supernodes = sym_super.num_supernodes();
    let avg_supernode_width = sym_super.avg_supernode_width();
    let max_supernode_width = sym_super.max_supernode_width();
    let nnz_l = sym_super.l_nnz();

    // 1. Forced-simplicial benchmark
    let mut ws_simp = SparseCholeskyWorkspace::<f64, u32>::from_symbolic(sym_simp.clone());
    let mut buf_simp = MemBuffer::new(
        sym_simp
            .factor_scratch_req::<f64>(exec)
            .or(sym_simp.solve_scratch_req::<f64>(1, exec)),
    );

    let simplicial_factor_ms = measure_median_ms(1, reps, || {
        let chol = ws_simp
            .factor(mat.as_view(), (exec, MemStack::new(&mut buf_simp)))
            .map_err(|e| format!("SparseCholesky simplicial factor ({case_name}): {e}"))?;
        black_box(chol.nnz_l());
        Ok(())
    })?;

    let chol_simp = ws_simp
        .current()
        .ok_or_else(|| "missing simplicial SparseCholesky factor".to_string())?;
    let mut x_simp = vec![0.0_f64; dim];

    let simplicial_solve_ms = measure_median_ms(2, solve_reps, || {
        x_simp.copy_from_slice(&b);
        chol_simp
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_simp),
                exec,
                MemStack::new(&mut buf_simp),
            )
            .map_err(|e| format!("SparseCholesky simplicial solve ({case_name}): {e}"))?;
        black_box(x_simp[0]);
        Ok(())
    })?;

    let simplicial_backward_error = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x_simp),
    )
    .map_err(|e| format!("SparseCholesky simplicial berr ({case_name}): {e}"))?;

    if !simplicial_backward_error.is_finite() || simplicial_backward_error >= 1e-12 {
        return Err(format!(
            "SparseCholesky simplicial ({case_name}) backward error {simplicial_backward_error:.3e} >= 1e-12"
        ));
    }

    // 2. Supernodal BLAS-3 benchmark
    let mut ws_super = SparseCholeskyWorkspace::<f64, u32>::from_symbolic(sym_super.clone());
    let mut buf_super = MemBuffer::new(
        sym_super
            .factor_scratch_req::<f64>(exec)
            .or(sym_super.solve_scratch_req::<f64>(1, exec)),
    );

    let supernodal_factor_ms = measure_median_ms(1, reps, || {
        let chol = ws_super
            .factor(mat.as_view(), (exec, MemStack::new(&mut buf_super)))
            .map_err(|e| format!("SparseCholesky supernodal factor ({case_name}): {e}"))?;
        black_box(chol.nnz_l());
        Ok(())
    })?;

    let chol_super = ws_super
        .current()
        .ok_or_else(|| "missing supernodal SparseCholesky factor".to_string())?;
    let mut x_super = vec![0.0_f64; dim];

    let supernodal_solve_ms = measure_median_ms(2, solve_reps, || {
        x_super.copy_from_slice(&b);
        chol_super
            .solve_vec_in_place(
                VectorViewMut::from_slice(&mut x_super),
                exec,
                MemStack::new(&mut buf_super),
            )
            .map_err(|e| format!("SparseCholesky supernodal solve ({case_name}): {e}"))?;
        black_box(x_super[0]);
        Ok(())
    })?;

    let supernodal_backward_error = sparse_componentwise_backward_error(
        mat.as_view(),
        VectorView::from_slice(&b),
        VectorView::from_slice(&x_super),
    )
    .map_err(|e| format!("SparseCholesky supernodal berr ({case_name}): {e}"))?;

    if !supernodal_backward_error.is_finite() || supernodal_backward_error >= 1e-12 {
        return Err(format!(
            "SparseCholesky supernodal ({case_name}) backward error {supernodal_backward_error:.3e} >= 1e-12"
        ));
    }

    let factor_speedup = simplicial_factor_ms / supernodal_factor_ms.max(1e-9);

    Ok(SparseCholeskyRow {
        case_name,
        nrows: dim,
        nnz_a: mat.nnz(),
        nnz_l,
        num_supernodes,
        avg_supernode_width,
        max_supernode_width,
        simplicial_factor_ms,
        supernodal_factor_ms,
        factor_speedup,
        simplicial_solve_ms,
        supernodal_solve_ms,
        simplicial_backward_error,
        supernodal_backward_error,
    })
}

pub(crate) fn bench_sparse_cholesky_cases(
    quick: bool,
    exec: Executor<'_>,
    suitesparse_dir: Option<&Path>,
) -> Result<Vec<SparseCholeskyRow>, String> {
    let mut rows = Vec::new();

    let mesh12 = build_3d_laplacian_spd(12, 12, 12)?;
    rows.push(bench_sparse_cholesky_case(
        "3D 12x12x12 Laplacian".to_string(),
        &mesh12,
        quick,
        exec,
    )?);

    if !quick {
        let mesh16 = build_3d_laplacian_spd(16, 16, 16)?;
        rows.push(bench_sparse_cholesky_case(
            "3D 16x16x16 Laplacian".to_string(),
            &mesh16,
            quick,
            exec,
        )?);
    }

    if let Some(dir) = suitesparse_dir {
        let bcsstk16 = load_bcsstk16(dir)?;
        rows.push(bench_sparse_cholesky_case(
            "SuiteSparse bcsstk16".to_string(),
            &bcsstk16,
            quick,
            exec,
        )?);
    }

    Ok(rows)
}

pub(crate) fn bench_sparse_qr_cases(quick: bool) -> Result<Vec<SparseQrRow>, String> {
    let (nx, ny) = (20usize, 20usize);
    let mat = build_overdetermined_2d_mesh_qr(nx, ny)?;
    let (nrows, ncols) = (mat.nrows(), mat.ncols());
    let reps = if quick { 3 } else { 5 };
    let solve_reps = if quick { 5 } else { 11 };

    let x_true: Vec<f64> = (0..ncols)
        .map(|i| 0.8 + (((i * 7 + 3) % 13) as f64 - 6.0) * 0.09)
        .collect();
    let mut rhs = vec![0.0_f64; nrows];

    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut rhs),
        Accum::Replace,
        1.0,
    )
    .map_err(|e| format!("SparseQr rhs spmv: {e}"))?;

    let rhs_norm = rhs
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);
    let x_true_norm = x_true
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);

    let t_sym = Instant::now();
    let sym = SymbolicSparseQr::analyze(mat.pattern())
        .map_err(|e| format!("SymbolicSparseQr::analyze: {e}"))?;
    let analyze_ms = t_sym.elapsed().as_secs_f64() * 1e3;

    let mut ws = SparseQrWorkspace::<f64>::new();

    let factor_ms = measure_median_ms(1, reps, || {
        let qr = ws
            .factor_with_symbolic(mat.as_view(), &sym)
            .map_err(|e| format!("SparseQrWorkspace::factor_with_symbolic: {e}"))?;
        black_box(qr.r_nnz());
        Ok(())
    })?;

    let qr = ws
        .current()
        .ok_or_else(|| "missing SparseQr factor".to_string())?;
    if !qr.is_full_rank() {
        return Err(format!(
            "SparseQr expected full rank {ncols}, got {}",
            qr.rank()
        ));
    }

    let mut x = vec![0.0_f64; ncols];
    let mut last_res_norm = 0.0_f64;

    let solve_ms = measure_median_ms(2, solve_reps, || {
        last_res_norm = qr
            .solve_into(&rhs, &mut x)
            .map_err(|e| format!("SparseQr::solve_into: {e}"))?;
        black_box(x[0]);
        Ok(())
    })?;

    let rel_residual = last_res_norm / rhs_norm;
    let sol_diff_norm = x
        .iter()
        .zip(&x_true)
        .map(|(&xi, &ti)| (xi - ti) * (xi - ti))
        .sum::<f64>()
        .sqrt();
    let rel_sol_error = sol_diff_norm / x_true_norm;

    if !rel_residual.is_finite()
        || rel_residual > 1e-12
        || !rel_sol_error.is_finite()
        || rel_sol_error > 1e-12
    {
        return Err(format!(
            "SparseQr verification failed: rel_res={rel_residual:.3e}, rel_sol_err={rel_sol_error:.3e}"
        ));
    }

    Ok(vec![SparseQrRow {
        case_name: format!("2D mesh overdetermined {nrows}x{ncols}"),
        nrows,
        ncols,
        nnz_a: mat.nnz(),
        nnz_r: qr.r_nnz(),
        num_fronts: sym.num_fronts(),
        num_reflectors: qr.num_reflectors(),
        analyze_ms,
        factor_ms,
        solve_ms,
        rel_residual,
        rel_sol_error,
    }])
}
