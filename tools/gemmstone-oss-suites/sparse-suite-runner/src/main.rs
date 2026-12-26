use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gemmstone::iterative::{BiCgStab, Cg, Gmres, IterativeOptions, Minres};
use gemmstone::sparse::{
    CholeskyOptions, CompressedMat, ConjTrans, Coo, Ilu0Preconditioner, IlutOptions,
    IlutPreconditioner, JacobiPreconditioner, LuOptions, MixedPcg, MixedPcgPreconditioner,
    Ordering, SolveError, SparseCholesky, SparseLdlt, SparseLu, SparseQr, SparseQrOptions,
    SparseQrWorkspace, SymbolicCholesky, SymbolicLu, SymbolicSparseQr, compressed_norm_1,
    sparse_componentwise_backward_error, sparse_componentwise_backward_error_trans, spmv,
};
use gemmstone::{
    Accum, Complex, Executor, KernelScalar, Magnitude, Mat, MemBuffer, MemStack, VectorView,
    VectorViewMut,
};

#[derive(Clone, Debug)]
enum LoadedMatrix {
    Real {
        name: String,
        nrows: usize,
        ncols: usize,
        triplets: Vec<(usize, usize, f64)>,
        symmetric_hint: bool,
    },
    Complex {
        name: String,
        nrows: usize,
        ncols: usize,
        triplets: Vec<(usize, usize, Complex<f64>)>,
        hermitian_hint: bool,
    },
}

fn parse_mtx(path: &Path) -> Result<LoadedMatrix, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next().ok_or("empty mtx")?.trim();
    if !header.starts_with("%%MatrixMarket") {
        return Err(format!("not MatrixMarket: {header}"));
    }
    let tokens: Vec<String> = header
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if tokens.len() < 5 || tokens[1] != "matrix" || tokens[2] != "coordinate" {
        return Err(format!("unsupported mtx format: {header}"));
    }
    let field = tokens[3].as_str();
    let symmetry = tokens[4].as_str();

    let mut data_lines = lines.filter(|l| !l.trim_start().starts_with('%'));
    let dim_line = data_lines.next().ok_or("missing dimensions")?;
    let dims: Vec<usize> = dim_line
        .split_whitespace()
        .map(|s| s.parse::<usize>().map_err(|e| format!("bad dim {s}: {e}")))
        .collect::<Result<_, _>>()?;
    if dims.len() < 3 {
        return Err(format!("bad dim line: {dim_line}"));
    }
    let (nrows, ncols, _nnz_decl) = (dims[0], dims[1], dims[2]);
    let name = path.file_name().unwrap().to_string_lossy().to_string();

    if field == "complex" {
        let mut triplets = Vec::new();
        for line in data_lines {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 4 {
                continue;
            }
            let r = parts[0]
                .parse::<usize>()
                .map_err(|e| e.to_string())?
                .checked_sub(1)
                .ok_or("0-based row in mtx")?;
            let c = parts[1]
                .parse::<usize>()
                .map_err(|e| e.to_string())?
                .checked_sub(1)
                .ok_or("0-based col in mtx")?;
            let re = parts[2].parse::<f64>().map_err(|e| e.to_string())?;
            let im = parts[3].parse::<f64>().map_err(|e| e.to_string())?;
            let v = Complex::new(re, im);
            triplets.push((r, c, v));
            if r != c {
                match symmetry {
                    "symmetric" => triplets.push((c, r, v)),
                    "hermitian" => triplets.push((c, r, v.conj())),
                    "skew-symmetric" => triplets.push((c, r, -v)),
                    _ => {}
                }
            }
        }
        Ok(LoadedMatrix::Complex {
            name,
            nrows,
            ncols,
            triplets,
            hermitian_hint: symmetry == "hermitian",
        })
    } else {
        let mut triplets = Vec::new();
        for line in data_lines {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 2 {
                continue;
            }
            let r = parts[0]
                .parse::<usize>()
                .map_err(|e| e.to_string())?
                .checked_sub(1)
                .ok_or("0-based row in mtx")?;
            let c = parts[1]
                .parse::<usize>()
                .map_err(|e| e.to_string())?
                .checked_sub(1)
                .ok_or("0-based col in mtx")?;
            let v = if field == "pattern" {
                1.0
            } else {
                parts[2].parse::<f64>().map_err(|e| e.to_string())?
            };
            triplets.push((r, c, v));
            if r != c {
                match symmetry {
                    "symmetric" => triplets.push((c, r, v)),
                    "skew-symmetric" => triplets.push((c, r, -v)),
                    _ => {}
                }
            }
        }
        Ok(LoadedMatrix::Real {
            name,
            nrows,
            ncols,
            triplets,
            symmetric_hint: symmetry == "symmetric",
        })
    }
}

fn parse_cxsparse(path: &Path) -> Result<LoadedMatrix, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?;
    let fname = path.file_name().unwrap().to_string_lossy().to_string();
    let name = format!("cx/{fname}");
    let first = text.lines().find(|l| !l.trim().is_empty()).ok_or("empty")?;
    let is_complex = first.split_whitespace().count() >= 4;
    let mut nrows = 0usize;
    let mut ncols = 0usize;
    if is_complex {
        let mut triplets = Vec::new();
        let mut has_upper = false;
        let mut has_lower = false;
        for line in text.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() < 4 {
                continue;
            }
            let r: usize = p[0]
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let c: usize = p[1]
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let re: f64 = p[2]
                .parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())?;
            let im: f64 = p[3]
                .parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())?;
            nrows = nrows.max(r + 1);
            ncols = ncols.max(c + 1);
            if r > c {
                has_lower = true;
            } else if r < c {
                has_upper = true;
            }
            triplets.push((r, c, Complex::new(re, im)));
        }
        // CXSparse stores Hermitian matrices (c4, mhd1280b) as lower-triangle-only triplets.
        let mut hermitian_hint = false;
        if nrows == ncols && has_lower && !has_upper {
            let orig_len = triplets.len();
            for idx in 0..orig_len {
                let (r, c, v) = triplets[idx];
                if r > c {
                    triplets.push((c, r, v.conj()));
                }
            }
            hermitian_hint = true;
        }
        Ok(LoadedMatrix::Complex {
            name,
            nrows,
            ncols,
            triplets,
            hermitian_hint,
        })
    } else {
        let mut triplets = Vec::new();
        let mut has_upper = false;
        let mut has_lower = false;
        for line in text.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() < 3 {
                continue;
            }
            let r: usize = p[0]
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let c: usize = p[1]
                .parse()
                .map_err(|e: std::num::ParseIntError| e.to_string())?;
            let v: f64 = p[2]
                .parse()
                .map_err(|e: std::num::ParseFloatError| e.to_string())?;
            nrows = nrows.max(r + 1);
            ncols = ncols.max(c + 1);
            if r > c {
                has_lower = true;
            } else if r < c {
                has_upper = true;
            }
            triplets.push((r, c, v));
        }
        // CXSparse stores symmetric SPD matrices (bcsstk01, bcsstk16) as lower-triangle-only triplets.
        let mut symmetric_hint = false;
        if nrows == ncols && has_lower && !has_upper {
            let orig_len = triplets.len();
            for idx in 0..orig_len {
                let (r, c, v) = triplets[idx];
                if r > c {
                    triplets.push((c, r, v));
                }
            }
            symmetric_hint = true;
        }
        Ok(LoadedMatrix::Real {
            name,
            nrows,
            ncols,
            triplets,
            symmetric_hint,
        })
    }
}

fn parse_ldl_csc(path: &Path) -> Result<LoadedMatrix, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut lines = text.lines();
    let header = lines.next().ok_or("empty ldl")?;
    if header.contains("invalid") {
        return Err(format!("intentionally invalid LDL test matrix: {header}"));
    }
    let fname = path.file_name().unwrap().to_string_lossy();
    let desc = header
        .trim()
        .strip_prefix("name: ")
        .unwrap_or(header.trim());
    let name = format!("ldl/{fname} ({desc})");
    let line2 = lines.next().ok_or("missing n")?;
    let n: usize = line2
        .split_whitespace()
        .next()
        .ok_or("bad n")?
        .parse()
        .map_err(|e: std::num::ParseIntError| e.to_string())?;

    let mut ap = Vec::with_capacity(n + 1);
    for _ in 0..=n {
        let v: usize = lines
            .next()
            .ok_or("eof ap")?
            .trim()
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        ap.push(v);
    }
    let nnz = ap[n];
    let mut ai = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        let v: usize = lines
            .next()
            .ok_or("eof ai")?
            .trim()
            .parse()
            .map_err(|e: std::num::ParseIntError| e.to_string())?;
        ai.push(v);
    }
    let mut ax = Vec::with_capacity(nnz);
    for _ in 0..nnz {
        let v: f64 = lines
            .next()
            .ok_or("eof ax")?
            .trim()
            .parse()
            .map_err(|e: std::num::ParseFloatError| e.to_string())?;
        ax.push(v);
    }
    let mut triplets = Vec::with_capacity(nnz);
    for col in 0..n {
        for idx in ap[col]..ap[col + 1] {
            triplets.push((ai[idx], col, ax[idx]));
        }
    }
    Ok(LoadedMatrix::Real {
        name,
        nrows: n,
        ncols: n,
        triplets,
        symmetric_hint: true,
    })
}

fn check_symmetric_real(mat: &CompressedMat<f64, u32>) -> bool {
    let n = mat.nrows();
    if n != mat.ncols() {
        return false;
    }
    let pat = mat.pattern();
    let vals = mat.values();
    for c in 0..n {
        let range = pat.lane_range(c);
        let idxs = pat.lane_indices(c);
        for (k, &r_u32) in idxs.iter().enumerate() {
            let r = r_u32 as usize;
            let val = vals[range.start + k];
            if r == c {
                continue;
            }
            match pat.find_offset(r, c) {
                Some(off) => {
                    let sym = vals[off];
                    if (val - sym).abs() > 1e-10 * (val.abs() + sym.abs() + 1.0) {
                        return false;
                    }
                }
                None => {
                    if val.abs() > 1e-14 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn check_hermitian_complex(mat: &CompressedMat<Complex<f64>, u32>) -> bool {
    let n = mat.nrows();
    if n != mat.ncols() {
        return false;
    }
    let pat = mat.pattern();
    let vals = mat.values();
    for c in 0..n {
        let range = pat.lane_range(c);
        let idxs = pat.lane_indices(c);
        for (k, &r_u32) in idxs.iter().enumerate() {
            let r = r_u32 as usize;
            let val = vals[range.start + k];
            if r == c {
                if val.im.abs() > 1e-10 * (val.abs() + 1.0) {
                    return false;
                }
                continue;
            }
            match pat.find_offset(r, c) {
                Some(off) => {
                    let sym = vals[off].conj();
                    if (val - sym).abs() > 1e-10 * (val.abs() + sym.abs() + 1.0) {
                        return false;
                    }
                }
                None => {
                    if val.abs() > 1e-14 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

fn rel_residual<T: KernelScalar<Real = f64>>(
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

fn make_truth<T: KernelScalar<Real = f64>>(n: usize, _is_complex: bool) -> Vec<T> {
    (0..n)
        .map(|i| {
            let re = 1.0 + ((i % 13) as f64 - 6.0) * 0.17;
            T::from_real(re)
        })
        .collect()
}

fn make_truth_complex(n: usize) -> Vec<Complex<f64>> {
    (0..n)
        .map(|i| {
            let re = 1.0 + ((i % 13) as f64 - 6.0) * 0.17;
            let im = ((i % 7) as f64 - 3.0) * 0.13;
            Complex::new(re, im)
        })
        .collect()
}

#[derive(Default)]
struct Stats {
    lu_amd_pass: usize,
    lu_amd_sing: usize,
    lu_amd_fail: usize,
    lu_mc64_pass: usize,
    lu_mc64_sing: usize,
    lu_mc64_fail: usize,
    lu_colamd_pass: usize,
    lu_colamd_fail: usize,
    lu_refactor_pass: usize,
    lu_refactor_fail: usize,
    chol_pass: usize,
    chol_supernodal: usize,
    chol_refactor_pass: usize,
    chol_nonspd: usize,
    chol_fail: usize,
    ldlt_pass: usize,
    ldlt_indef_pass: usize,
    ldlt_sing: usize,
    ldlt_fail: usize,
    qr_pass: usize,
    qr_rank_def: usize,
    qr_multi_rhs_pass: usize,
    qr_refactor_pass: usize,
    qr_fail: usize,
    cg_pass: usize,
    cg_nonconv: usize,
    cg_fail: usize,
    mixed_pcg_ic0_pass: usize,
    mixed_pcg_amg_pass: usize,
    mixed_pcg_jacobi_pass: usize,
    minres_pass: usize,
    minres_nonconv: usize,
    minres_fail: usize,
    gmres_ilu0_pass: usize,
    gmres_ilut_pass: usize,
    bicgstab_ilut_pass: usize,
    fgmres_ilut_pass: usize,
    failures: Vec<String>,
}

fn test_sparse_lu<T: KernelScalar<Real = f64>>(
    name: &str,
    mat: &CompressedMat<T, u32>,
    x_true: &[T],
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = mat.nrows();
    let mut b = vec![T::ZERO; n];
    if n > 0 {
        spmv(
            mat.as_view(),
            ConjTrans::NoTrans,
            VectorView::from_slice(x_true),
            VectorViewMut::from_slice(&mut b),
            Accum::Replace,
            T::ONE,
        )
        .unwrap();
    }

    // 1. Standard KLU path: SymbolicLu::analyze (BTF + AMD)
    let opts_amd = LuOptions::new(Ordering::Amd, true);
    let mut abuf = MemBuffer::new(SymbolicLu::<u32>::analyze_scratch_req(n, exec));
    match SymbolicLu::analyze(
        mat.pattern(),
        opts_amd.symbolic,
        exec,
        MemStack::new(&mut abuf),
    ) {
        Ok(sym) => {
            let req = sym
                .factor_scratch_req::<T>(exec)
                .or(sym.solve_scratch_req::<T>(1, exec))
                .or(sym.refactor_scratch_req::<T>(exec));
            let mut sbuf = MemBuffer::new(req);
            match SparseLu::factor(
                mat.as_view(),
                &sym,
                opts_amd.numeric,
                exec,
                MemStack::new(&mut sbuf),
            ) {
                Ok(lu) => {
                    let mut x = b.clone();
                    if let Err(e) = lu.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut x),
                        ConjTrans::NoTrans,
                        exec,
                        MemStack::new(&mut sbuf),
                    ) {
                        stats.lu_amd_fail += 1;
                        stats
                            .failures
                            .push(format!("[LU-AMD] {name}: solve error {e:?}"));
                    } else {
                        let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                        let berr = if n > 0 {
                            sparse_componentwise_backward_error(
                                mat.as_view(),
                                VectorView::from_slice(&b),
                                VectorView::from_slice(&x),
                            )
                            .unwrap_or(f64::NAN)
                        } else {
                            0.0
                        };
                        // Also test transpose/conj-transpose solve
                        let mut bt = vec![T::ZERO; n];
                        if n > 0 {
                            spmv(
                                mat.as_view(),
                                ConjTrans::ConjTrans,
                                VectorView::from_slice(x_true),
                                VectorViewMut::from_slice(&mut bt),
                                Accum::Replace,
                                T::ONE,
                            )
                            .unwrap();
                        }
                        let mut xt = bt.clone();
                        let t_ok = lu
                            .solve_vec_in_place(
                                VectorViewMut::from_slice(&mut xt),
                                ConjTrans::ConjTrans,
                                exec,
                                MemStack::new(&mut sbuf),
                            )
                            .is_ok();
                        let rrt = if t_ok {
                            rel_residual(mat, &xt, &bt, ConjTrans::ConjTrans)
                        } else {
                            f64::INFINITY
                        };
                        let berr_t = if n > 0 && t_ok {
                            sparse_componentwise_backward_error_trans(
                                mat.as_view(),
                                ConjTrans::ConjTrans,
                                VectorView::from_slice(&bt),
                                VectorView::from_slice(&xt),
                            )
                            .unwrap_or(f64::NAN)
                        } else {
                            0.0
                        };

                        if rr.is_finite() && rr < 1e-10 && rrt.is_finite() && rrt < 1e-10 {
                            stats.lu_amd_pass += 1;
                        } else {
                            stats.lu_amd_fail += 1;
                            stats.failures.push(format!(
                                "[LU-AMD] {name} (n={n}, nnz={}): rr={rr:.2e} berr={berr:.2e} rrt={rrt:.2e} berr_t={berr_t:.2e}",
                                mat.nnz()
                            ));
                        }

                        // Test SparseLu::refactor on 1% perturbed values
                        if n > 0 {
                            let mut mat2 = mat.clone();
                            for (idx, val) in mat2.values_mut().iter_mut().enumerate() {
                                let factor = 1.0 + 0.01 * (((idx % 7) as f64) - 3.0) / 3.0;
                                *val = val.scale(factor);
                            }
                            let mut b2 = vec![T::ZERO; n];
                            spmv(
                                mat2.as_view(),
                                ConjTrans::NoTrans,
                                VectorView::from_slice(x_true),
                                VectorViewMut::from_slice(&mut b2),
                                Accum::Replace,
                                T::ONE,
                            )
                            .unwrap();
                            match lu.refactor(mat2.as_view(), exec, MemStack::new(&mut sbuf)) {
                                Ok(lu) => {
                                    let mut x2 = b2.clone();
                                    if lu
                                        .solve_vec_in_place(
                                            VectorViewMut::from_slice(&mut x2),
                                            ConjTrans::NoTrans,
                                            exec,
                                            MemStack::new(&mut sbuf),
                                        )
                                        .is_ok()
                                    {
                                        let rr2 = rel_residual(&mat2, &x2, &b2, ConjTrans::NoTrans);
                                        if rr2.is_finite() && rr2 < 1e-10 {
                                            stats.lu_refactor_pass += 1;
                                        } else {
                                            stats.lu_refactor_fail += 1;
                                            stats.failures.push(format!(
                                                "[LU-REFACTOR] {name}: rr2={rr2:.2e}"
                                            ));
                                        }
                                    } else {
                                        stats.lu_refactor_fail += 1;
                                        stats
                                            .failures
                                            .push(format!("[LU-REFACTOR] {name}: solve failed"));
                                    }
                                }
                                Err(SolveError::Numeric(gemmstone::NumericError::Singular {
                                    ..
                                })) => {}
                                Err(e) => {
                                    stats.lu_refactor_fail += 1;
                                    stats.failures.push(format!("[LU-REFACTOR] {name}: {e:?}"));
                                }
                            }
                        }
                    }
                }
                Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
                    stats.lu_amd_sing += 1;
                }
                Err(e) => {
                    stats.lu_amd_fail += 1;
                    stats
                        .failures
                        .push(format!("[LU-AMD] {name}: unexpected err {e:?}"));
                }
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            stats.lu_amd_sing += 1;
        }
        Err(e) => {
            stats.lu_amd_fail += 1;
            stats
                .failures
                .push(format!("[LU-AMD analyze] {name}: {e:?}"));
        }
    }

    // 2. Value-aware MC64 path: SymbolicLu::analyze_matrix
    match SymbolicLu::analyze_matrix(mat.as_view(), opts_amd.symbolic, exec, &mut abuf) {
        Ok(sym) => {
            let req = sym
                .factor_scratch_req::<T>(exec)
                .or(sym.solve_scratch_req::<T>(1, exec));
            let mut sbuf = MemBuffer::new(req);
            match SparseLu::factor(
                mat.as_view(),
                &sym,
                opts_amd.numeric,
                exec,
                MemStack::new(&mut sbuf),
            ) {
                Ok(lu) => {
                    let mut x = b.clone();
                    match lu.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut x),
                        ConjTrans::NoTrans,
                        exec,
                        MemStack::new(&mut sbuf),
                    ) {
                        Ok(()) => {
                            let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                            if rr.is_finite() && rr < 1e-10 {
                                stats.lu_mc64_pass += 1;
                            } else {
                                stats.lu_mc64_fail += 1;
                                stats
                                    .failures
                                    .push(format!("[LU-MC64] {name}: rr={rr:.2e}"));
                            }
                        }
                        Err(e) => {
                            stats.lu_mc64_fail += 1;
                            stats
                                .failures
                                .push(format!("[LU-MC64] {name}: solve {e:?}"));
                        }
                    }
                }
                Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
                    stats.lu_mc64_sing += 1;
                }
                Err(e) => {
                    stats.lu_mc64_fail += 1;
                    stats
                        .failures
                        .push(format!("[LU-MC64] {name}: factor {e:?}"));
                }
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {
            stats.lu_mc64_sing += 1;
        }
        Err(e) => {
            stats.lu_mc64_fail += 1;
            stats
                .failures
                .push(format!("[LU-MC64 analyze_matrix] {name}: {e:?}"));
        }
    }

    // 3. COLAMD ordering (skip huge matrices to keep test fast)
    if n <= 2000 {
        let opts_col = LuOptions::new(Ordering::Colamd, true);
        match SymbolicLu::analyze(
            mat.pattern(),
            opts_col.symbolic,
            exec,
            MemStack::new(&mut abuf),
        ) {
            Ok(sym) => {
                let req = sym
                    .factor_scratch_req::<T>(exec)
                    .or(sym.solve_scratch_req::<T>(1, exec));
                let mut sbuf = MemBuffer::new(req);
                match SparseLu::factor(
                    mat.as_view(),
                    &sym,
                    opts_col.numeric,
                    exec,
                    MemStack::new(&mut sbuf),
                ) {
                    Ok(lu) => {
                        let mut x = b.clone();
                        match lu.solve_vec_in_place(
                            VectorViewMut::from_slice(&mut x),
                            ConjTrans::NoTrans,
                            exec,
                            MemStack::new(&mut sbuf),
                        ) {
                            Ok(()) => {
                                let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                                if rr.is_finite() && rr < 1e-10 {
                                    stats.lu_colamd_pass += 1;
                                } else {
                                    stats.lu_colamd_fail += 1;
                                    stats
                                        .failures
                                        .push(format!("[LU-COLAMD] {name}: rr={rr:.2e}"));
                                }
                            }
                            Err(e) => {
                                stats.lu_colamd_fail += 1;
                                stats
                                    .failures
                                    .push(format!("[LU-COLAMD] {name}: solve error {e:?}"));
                            }
                        }
                    }
                    Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {}
                    Err(e) => {
                        stats.lu_colamd_fail += 1;
                        stats
                            .failures
                            .push(format!("[LU-COLAMD] {name}: factor error {e:?}"));
                    }
                }
            }
            Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {}
            Err(e) => {
                stats.lu_colamd_fail += 1;
                stats
                    .failures
                    .push(format!("[LU-COLAMD] {name}: analyze error {e:?}"));
            }
        }
    }
}

fn test_symmetric_solvers<T: KernelScalar<Real = f64>>(
    name: &str,
    mat: &CompressedMat<T, u32>,
    csr: &CompressedMat<T, u32>,
    x_true: &[T],
    is_real: bool,
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = mat.nrows();
    if n == 0 {
        return;
    }
    let mut b = vec![T::ZERO; n];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    // 1. SparseCholesky (AMD)
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let sym = match SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    ) {
        Ok(s) => s,
        Err(e) => {
            stats.chol_fail += 1;
            stats.failures.push(format!("[CHOL-SYM] {name}: {e:?}"));
            return;
        }
    };

    let req = sym
        .factor_scratch_req::<T>(exec)
        .or(sym.solve_scratch_req::<T>(1, exec))
        .or(sym.refactor_scratch_req::<T>(exec));
    let mut sbuf = MemBuffer::new(req);

    let mut is_spd = false;
    let chol_t0 = Instant::now();
    match SparseCholesky::factor(mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)) {
        Ok(chol) => {
            let chol_ms = chol_t0.elapsed().as_secs_f64() * 1e3;
            is_spd = true;

            if chol.uses_supernodal() {
                stats.chol_supernodal += 1;
                println!(
                    "  [CHOL-SUPERNODAL] {name} (n={n}, nnz_l={}, snodes={}, avg_w={:.2}, max_w={}): {:.2} ms",
                    chol.nnz_l(),
                    sym.num_supernodes(),
                    sym.avg_supernode_width(),
                    sym.max_supernode_width(),
                    chol_ms
                );
            }

            let mut x = b.clone();
            match chol.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf),
            ) {
                Ok(()) => {
                    let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                    if rr.is_finite() && rr < 1e-10 {
                        stats.chol_pass += 1;
                    } else {
                        stats.chol_fail += 1;
                        stats.failures.push(format!("[CHOL] {name}: rr={rr:.2e}"));
                    }
                }
                Err(e) => {
                    stats.chol_fail += 1;
                    stats.failures.push(format!("[CHOL solve] {name}: {e:?}"));
                }
            }

            // Verify SparseCholesky::refactor on uniformly scaled SPD values (1.05 * A).
            let mut mat2 = mat.clone();
            for val in mat2.values_mut() {
                *val = val.scale(1.05);
            }
            let mut b2 = vec![T::ZERO; n];
            spmv(
                mat2.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(x_true),
                VectorViewMut::from_slice(&mut b2),
                Accum::Replace,
                T::ONE,
            )
            .unwrap();
            match chol.refactor(mat2.as_view(), exec, MemStack::new(&mut sbuf)) {
                Ok(chol2) => {
                    let mut x2 = b2.clone();
                    match chol2.solve_vec_in_place(
                        VectorViewMut::from_slice(&mut x2),
                        exec,
                        MemStack::new(&mut sbuf),
                    ) {
                        Ok(()) => {
                            let rr2 = rel_residual(&mat2, &x2, &b2, ConjTrans::NoTrans);
                            if rr2.is_finite() && rr2 < 1e-10 {
                                stats.chol_refactor_pass += 1;
                            } else {
                                stats.chol_fail += 1;
                                stats
                                    .failures
                                    .push(format!("[CHOL refactor] {name}: rr2={rr2:.2e}"));
                            }
                        }
                        Err(e) => {
                            stats.chol_fail += 1;
                            stats
                                .failures
                                .push(format!("[CHOL refactor solve] {name}: {e:?}"));
                        }
                    }
                }
                Err(e) => {
                    stats.chol_fail += 1;
                    stats
                        .failures
                        .push(format!("[CHOL refactor] {name}: {e:?}"));
                }
            }
        }
        Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })) => {
            stats.chol_nonspd += 1;
        }
        Err(e) => {
            stats.chol_fail += 1;
            stats.failures.push(format!("[CHOL factor] {name}: {e:?}"));
        }
    }

    // 2. SparseLdlt
    match SparseLdlt::factor(mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)) {
        Ok(ldlt) => {
            let mut x = b.clone();
            match ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf),
            ) {
                Ok(()) => {
                    let rr = rel_residual(mat, &x, &b, ConjTrans::NoTrans);
                    let (pos, neg, zero) = ldlt.inertia();
                    let inertia_ok =
                        pos + neg + zero == n && (!is_spd || (pos == n && neg == 0 && zero == 0));
                    if rr.is_finite() && rr < 1e-9 && inertia_ok {
                        stats.ldlt_pass += 1;
                    } else {
                        stats.ldlt_fail += 1;
                        stats.failures.push(format!(
                            "[LDLT] {name}: rr={rr:.2e}, inertia=({pos},{neg},{zero}), is_spd={is_spd}"
                        ));
                    }
                }
                Err(e) => {
                    stats.ldlt_fail += 1;
                    stats.failures.push(format!("[LDLT solve] {name}: {e:?}"));
                }
            }
        }
        Err(
            SolveError::Numeric(gemmstone::NumericError::Singular { .. })
            | SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. }),
        ) => {
            stats.ldlt_sing += 1;
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats.failures.push(format!("[LDLT factor] {name}: {e:?}"));
        }
    }

    // 3. Krylov CG on SPD matrices (and Minres on all symmetric/Hermitian matrices)
    if is_spd
        && n <= 5000
        && let Ok(jac) = JacobiPreconditioner::from_compressed(csr.as_view())
    {
        let mut x = vec![T::ZERO; n];
        let opts = IterativeOptions {
            max_iterations: (n * 4).clamp(200, 4000),
            rtol: 1e-10,
            atol: 0.0,
            restart: 30,
            ..IterativeOptions::default()
        };
        let mut kbuf = MemBuffer::new(Cg::scratch_req(&csr.as_view(), &jac, exec));
        match Cg::solve_in_place(
            &csr.as_view(),
            &jac,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut kbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.cg_pass += 1;
                } else {
                    stats.cg_fail += 1;
                    stats
                        .failures
                        .push(format!("[CG] {name}: converged but rr={rr:.2e}"));
                }
            }
            Ok(_) => stats.cg_nonconv += 1,
            Err(e) => {
                stats.cg_fail += 1;
                stats.failures.push(format!("[CG] {name}: {e:?}"));
            }
        }
    }

    // Minres on symmetric/Hermitian (both SPD and indefinite!)
    if n <= 1500 {
        let mut x = vec![T::ZERO; n];
        let opts = IterativeOptions {
            max_iterations: (n * 4).clamp(200, 3000),
            rtol: 1e-9,
            atol: 0.0,
            restart: 30,
            ..IterativeOptions::default()
        };
        let id = gemmstone::sparse::IdentityPreconditioner::new(n);
        let mut kbuf = MemBuffer::new(Minres::scratch_req(&csr.as_view(), &id, exec));
        match Minres::solve_in_place(
            &csr.as_view(),
            &id,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut kbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-7 {
                    stats.minres_pass += 1;
                } else {
                    stats.minres_fail += 1;
                    stats
                        .failures
                        .push(format!("[MINRES] {name}: converged but rr={rr:.2e}"));
                }
            }
            Ok(_) => stats.minres_nonconv += 1,
            Err(SolveError::Numeric(gemmstone::NumericError::Singular { .. })) => {}
            Err(e) => {
                stats.minres_fail += 1;
                stats.failures.push(format!("[MINRES] {name}: {e:?}"));
            }
        }
    }
    let _ = is_real;
}

fn test_mixed_pcg_real(
    name: &str,
    csr: &CompressedMat<f64, u32>,
    x_true: &[f64],
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = csr.nrows();
    if !(2..=5000).contains(&n) {
        return;
    }
    // Check SPD quickly with SparseCholesky
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let Ok(sym) = SymbolicCholesky::analyze(
        csr.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    ) else {
        return;
    };
    let mut sbuf = MemBuffer::new(sym.factor_scratch_req::<f64>(exec));
    if SparseCholesky::factor(csr.as_view(), &sym, exec, MemStack::new(&mut sbuf)).is_err() {
        return;
    }

    let mut b = vec![0.0; n];
    spmv(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let opts = IterativeOptions {
        max_iterations: (n * 2).clamp(200, 1500),
        rtol: 1e-10,
        atol: 0.0,
        restart: 30,
        ..IterativeOptions::default()
    };

    for (tag, prec) in [
        ("IC0", MixedPcgPreconditioner::Ic0),
        ("AMG", MixedPcgPreconditioner::Amg),
        ("Jacobi", MixedPcgPreconditioner::Jacobi),
    ] {
        let mut x = vec![0.0; n];
        let mut prep = match MixedPcg::prepare(csr.as_view(), prec) {
            Ok(p) => p,
            Err(SolveError::Numeric(gemmstone::NumericError::NotPositiveDefinite { .. })) => {
                continue;
            }
            Err(e) => {
                stats
                    .failures
                    .push(format!("[MixedPcg-{tag}] {name}: prepare err {e:?}"));
                continue;
            }
        };
        match prep.solve_with_executor(
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    match tag {
                        "IC0" => stats.mixed_pcg_ic0_pass += 1,
                        "AMG" => stats.mixed_pcg_amg_pass += 1,
                        "Jacobi" => stats.mixed_pcg_jacobi_pass += 1,
                        _ => {}
                    }
                    println!(
                        "  [MixedPcg-{tag}] {name} (n={n}): converged in {} iters, rr={rr:.2e}",
                        out.iterations()
                    );
                } else {
                    stats.failures.push(format!(
                        "[MixedPcg-{tag}] {name}: converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(out) => {
                println!("  [MixedPcg-{tag}] {name} (n={n}): non-converged ({out:?})");
            }
            Err(e) => {
                stats
                    .failures
                    .push(format!("[MixedPcg-{tag}] {name}: solve err {e:?}"));
            }
        }
    }
}

fn test_unsymmetric_krylov<T: KernelScalar<Real = f64>>(
    name: &str,
    csr: &CompressedMat<T, u32>,
    x_true: &[T],
    exec: Executor<'_>,
    stats: &mut Stats,
) {
    let n = csr.nrows();
    if !(2..=1500).contains(&n) {
        return;
    }
    let mut b = vec![T::ZERO; n];
    spmv(
        csr.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let opts = IterativeOptions {
        max_iterations: 400,
        rtol: 1e-10,
        atol: 0.0,
        restart: 40.min(n),
        ..IterativeOptions::default()
    };

    if let Ok(ilu0) = Ilu0Preconditioner::factor(csr.as_view()) {
        let mut x = vec![T::ZERO; n];
        let mut buf = MemBuffer::new(Gmres::scratch_req(
            &csr.as_view(),
            &ilu0,
            opts.restart,
            exec,
        ));
        match Gmres::solve_in_place(
            &csr.as_view(),
            &ilu0,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut buf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.gmres_ilu0_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[GMRES+ILU0] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[GMRES+ILU0] {name}: unexpected error {e:?}"));
            }
        }
    }

    let ilut_opts = IlutOptions {
        drop_tol: 1e-3,
        max_fill_per_row: 30,
        ..IlutOptions::default()
    };
    if let Ok(ilut) = IlutPreconditioner::factor(csr.as_view(), ilut_opts) {
        let mut x = vec![T::ZERO; n];
        let mut buf = MemBuffer::new(Gmres::scratch_req(
            &csr.as_view(),
            &ilut,
            opts.restart,
            exec,
        ));
        match Gmres::solve_in_place(
            &csr.as_view(),
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut buf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.gmres_ilut_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[GMRES+ILUT] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[GMRES+ILUT] {name}: unexpected error {e:?}"));
            }
        }

        // BiCgStab + ILUT
        x.fill(T::ZERO);
        let mut bbuf = MemBuffer::new(BiCgStab::scratch_req(&csr.as_view(), &ilut, exec));
        match BiCgStab::solve_in_place(
            &csr.as_view(),
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut bbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.bicgstab_ilut_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[BiCgStab+ILUT] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[BiCgStab+ILUT] {name}: unexpected error {e:?}"));
            }
        }

        // FGMRES + ILUT
        x.fill(T::ZERO);
        let a_view = csr.as_view();
        let mut fbuf = MemBuffer::new(gemmstone::iterative::Fgmres::scratch_req(
            &a_view,
            &ilut,
            opts.restart,
            exec,
        ));
        match gemmstone::iterative::Fgmres::solve_in_place(
            &a_view,
            &ilut,
            VectorView::from_slice(&b),
            VectorViewMut::from_slice(&mut x),
            opts,
            exec,
            MemStack::new(&mut fbuf),
        ) {
            Ok(out) if out.is_converged() => {
                let rr = rel_residual(csr, &x, &b, ConjTrans::NoTrans);
                if rr < 1e-8 {
                    stats.fgmres_ilut_pass += 1;
                } else {
                    stats.failures.push(format!(
                        "[FGMRES+ILUT] {name}: claimed converged but rr={rr:.2e}"
                    ));
                }
            }
            Ok(_) => {}
            Err(e) => {
                stats
                    .failures
                    .push(format!("[FGMRES+ILUT] {name}: unexpected error {e:?}"));
            }
        }
    }
}

fn vec_norm_2<T: KernelScalar<Real = f64>>(v: &[T]) -> f64 {
    let mut acc = 0.0_f64;
    for &x in v {
        acc = acc.hypot(x.abs());
    }
    acc
}

trait TestScalar: KernelScalar<Real = f64> {
    fn from_re_im(re: f64, im: f64) -> Self;
}

impl TestScalar for f64 {
    fn from_re_im(re: f64, _im: f64) -> Self {
        re
    }
}

impl TestScalar for Complex<f64> {
    fn from_re_im(re: f64, im: f64) -> Self {
        Complex::new(re, im)
    }
}

fn test_sparse_qr<T: TestScalar>(
    name: &str,
    mat: &CompressedMat<T, u32>,
    is_complex: bool,
    stats: &mut Stats,
) {
    let m = mat.nrows();
    let n = mat.ncols();

    if m == 0 || n == 0 {
        // Degenerate zero-dimension SuiteSparse matrices (a01, a04, a10): ensure analyze/factor
        // handles or cleanly rejects without panicking.
        match SymbolicSparseQr::analyze(mat.pattern()) {
            Ok(sym) => {
                let mut ws = SparseQrWorkspace::<T>::new();
                match ws.factor_with_symbolic_options(
                    mat.as_view(),
                    &sym,
                    SparseQrOptions::rank_revealing(),
                ) {
                    Ok(qr) => {
                        if qr.rank() <= n {
                            stats.qr_pass += 1;
                        } else {
                            stats.qr_fail += 1;
                            stats
                                .failures
                                .push(format!("[QR] {name}: invalid rank {}", qr.rank()));
                        }
                    }
                    Err(SolveError::DimensionMismatch { .. }) => stats.qr_pass += 1,
                    Err(e) => {
                        stats.qr_fail += 1;
                        stats
                            .failures
                            .push(format!("[QR empty] {name} ({m}x{n}): {e:?}"));
                    }
                }
            }
            Err(SolveError::DimensionMismatch { .. }) => stats.qr_pass += 1,
            Err(e) => {
                stats.qr_fail += 1;
                stats
                    .failures
                    .push(format!("[QR analyze empty] {name} ({m}x{n}): {e:?}"));
            }
        }
        return;
    }

    let sym = match SymbolicSparseQr::analyze(mat.pattern()) {
        Ok(s) => s,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR analyze] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let mut ws = SparseQrWorkspace::<T>::new();
    let qr = match ws.factor_with_symbolic_options(
        mat.as_view(),
        &sym,
        SparseQrOptions::rank_revealing(),
    ) {
        Ok(q) => q,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR factor] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let r_mat = qr.r_factor();
    if r_mat.nrows() != n || r_mat.ncols() != n || qr.rank() > n {
        stats.qr_fail += 1;
        stats.failures.push(format!(
            "[QR metadata] {name} ({m}x{n}): rank={}, r={}x{}",
            qr.rank(),
            r_mat.nrows(),
            r_mat.ncols()
        ));
        return;
    }

    if !qr.is_full_rank() {
        // Verify default strict factorization reports RankDeficient.
        match SparseQr::factor(mat.as_view()) {
            Err(SolveError::Numeric(gemmstone::NumericError::RankDeficient { .. })) => {
                stats.qr_rank_def += 1;
            }
            other => {
                stats.qr_fail += 1;
                stats.failures.push(format!(
                    "[QR rank-def] {name} ({m}x{n}, rank={}): strict factor returned {:?}",
                    qr.rank(),
                    other.map(|q| q.rank())
                ));
            }
        }
        return;
    }

    let a_norm = compressed_norm_1(mat.as_view()).unwrap_or(1.0).max(1e-30);
    let x_true: Vec<T> = (0..n)
        .map(|i| {
            let re = 1.0 + ((i % 11) as f64 - 5.0) * 0.13;
            let im = if is_complex {
                ((i % 7) as f64 - 3.0) * 0.09
            } else {
                0.0
            };
            T::from_re_im(re, im)
        })
        .collect();

    // 1. Consistent RHS: b = A * x_true.
    let mut b = vec![T::ZERO; m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    let mut x = vec![T::ZERO; n];
    let res_norm = match qr.solve_into(&b, &mut x) {
        Ok(rn) => rn,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR solve] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let mut ax = vec![T::ZERO; m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x),
        VectorViewMut::from_slice(&mut ax),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();
    let r_vec: Vec<T> = (0..m).map(|i| ax[i] - b[i]).collect();
    let r_norm_direct = vec_norm_2(&r_vec);
    let x_norm = vec_norm_2(&x);
    let b_norm = vec_norm_2(&b);
    let rel_exact = r_norm_direct / (a_norm * x_norm + b_norm).max(f64::MIN_POSITIVE);

    if !rel_exact.is_finite() || rel_exact > 1e-8 || !res_norm.is_finite() {
        stats.qr_fail += 1;
        stats.failures.push(format!(
            "[QR consistent] {name} ({m}x{n}): rel_exact={rel_exact:.2e}, res_norm={res_norm:.2e}"
        ));
        return;
    }

    // 2. Overdetermined least-squares RHS: b_ls = A * x_true + noise; check A^H (A x - b) = 0.
    let b_ls: Vec<T> = (0..m)
        .map(|i| {
            let re = (((i * 17 + 3) % 23) as f64 - 11.0) * 0.05;
            let im = if is_complex {
                (((i * 13 + 5) % 19) as f64 - 9.0) * 0.04
            } else {
                0.0
            };
            b[i] + T::from_re_im(re, im)
        })
        .collect();

    let mut x_ls = vec![T::ZERO; n];
    let ls_res_norm = match qr.solve_into(&b_ls, &mut x_ls) {
        Ok(rn) => rn,
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR LS solve] {name} ({m}x{n}): {e:?}"));
            return;
        }
    };

    let mut ax_ls = vec![T::ZERO; m];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_ls),
        VectorViewMut::from_slice(&mut ax_ls),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();
    let r_ls: Vec<T> = (0..m).map(|i| ax_ls[i] - b_ls[i]).collect();
    let r_ls_norm = vec_norm_2(&r_ls);

    let mut ahr = vec![T::ZERO; n];
    spmv(
        mat.as_view(),
        ConjTrans::ConjTrans,
        VectorView::from_slice(&r_ls),
        VectorViewMut::from_slice(&mut ahr),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();
    let ahr_norm = vec_norm_2(&ahr);
    let ls_scale = (a_norm * (r_ls_norm + a_norm * vec_norm_2(&x_ls) + vec_norm_2(&b_ls)))
        .max(f64::MIN_POSITIVE);
    let normal_rel = ahr_norm / ls_scale;
    let res_norm_err = (ls_res_norm - r_ls_norm).abs() / (r_ls_norm + vec_norm_2(&b_ls) + 1.0);

    if !normal_rel.is_finite() || normal_rel > 1e-8 || res_norm_err > 1e-7 {
        stats.qr_fail += 1;
        stats.failures.push(format!(
            "[QR LS normal] {name} ({m}x{n}): normal_rel={normal_rel:.2e}, res_norm_err={res_norm_err:.2e}"
        ));
        return;
    }

    stats.qr_pass += 1;

    // 3. Multi-RHS Compact-WY solve (`nrhs = 4`).
    let nrhs = 4usize;
    let mut rhs_mat = Mat::<T>::zeros(m, nrhs);
    for col in 0..nrhs {
        for row in 0..m {
            let scale = 1.0 + 0.25 * (col as f64);
            rhs_mat[(row, col)] = if col % 2 == 0 {
                b[row].scale(scale)
            } else {
                b_ls[row].scale(scale)
            };
        }
    }

    match qr.solve_multi_rhs(rhs_mat.view()) {
        Ok(x_multi) => {
            let mut max_diff = 0.0_f64;
            for col in 0..nrhs {
                let scale = 1.0 + 0.25 * (col as f64);
                let expected = if col % 2 == 0 { &x } else { &x_ls };
                let mut diff = 0.0_f64;
                let mut ref_n = 0.0_f64;
                for row in 0..n {
                    let exp = expected[row].scale(scale);
                    diff = diff.hypot((x_multi[(row, col)] - exp).abs());
                    ref_n = ref_n.hypot(exp.abs());
                }
                max_diff = max_diff.max(diff / ref_n.max(1.0));
            }
            if max_diff < 1e-9 {
                stats.qr_multi_rhs_pass += 1;
            } else {
                stats.qr_fail += 1;
                stats.failures.push(format!(
                    "[QR multi-RHS] {name} ({m}x{n}): max_diff={max_diff:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR multi-RHS] {name} ({m}x{n}): {e:?}"));
        }
    }

    // 4. Warm workspace refactor on scaled matrix `1.07 * A`.
    let mut mat2 = mat.clone();
    for val in mat2.values_mut() {
        *val = val.scale(1.07);
    }
    let mut b2 = vec![T::ZERO; m];
    spmv(
        mat2.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b2),
        Accum::Replace,
        T::ONE,
    )
    .unwrap();

    match ws.factor_with_symbolic_options(mat2.as_view(), &sym, SparseQrOptions::rank_revealing()) {
        Ok(qr2) => {
            let mut x2 = vec![T::ZERO; n];
            match qr2.solve_into(&b2, &mut x2) {
                Ok(_) => {
                    let mut ax2 = vec![T::ZERO; m];
                    spmv(
                        mat2.as_view(),
                        ConjTrans::NoTrans,
                        VectorView::from_slice(&x2),
                        VectorViewMut::from_slice(&mut ax2),
                        Accum::Replace,
                        T::ONE,
                    )
                    .unwrap();
                    let r2: Vec<T> = (0..m).map(|i| ax2[i] - b2[i]).collect();
                    let rel2 = vec_norm_2(&r2)
                        / (1.07 * a_norm * vec_norm_2(&x2) + vec_norm_2(&b2))
                            .max(f64::MIN_POSITIVE);
                    if rel2.is_finite() && rel2 < 1e-8 {
                        stats.qr_refactor_pass += 1;
                    } else {
                        stats.qr_fail += 1;
                        stats
                            .failures
                            .push(format!("[QR refactor] {name} ({m}x{n}): rel2={rel2:.2e}"));
                    }
                }
                Err(e) => {
                    stats.qr_fail += 1;
                    stats
                        .failures
                        .push(format!("[QR refactor solve] {name} ({m}x{n}): {e:?}"));
                }
            }
        }
        Err(e) => {
            stats.qr_fail += 1;
            stats
                .failures
                .push(format!("[QR refactor] {name} ({m}x{n}): {e:?}"));
        }
    }
}

fn test_3d_laplacian_supernodal_cholesky(exec: Executor<'_>, stats: &mut Stats) {
    let nx = 12usize;
    let ny = 12usize;
    let nz = 12usize;
    let n = nx * ny * nz;
    let mut coo = Coo::<f64, u32>::with_capacity(n, n, n * 7);

    let idx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let r = idx(x, y, z);
                coo.push(r, r, 6.01);
                if x > 0 {
                    coo.push(r, idx(x - 1, y, z), -1.0);
                }
                if x + 1 < nx {
                    coo.push(r, idx(x + 1, y, z), -1.0);
                }
                if y > 0 {
                    coo.push(r, idx(x, y - 1, z), -1.0);
                }
                if y + 1 < ny {
                    coo.push(r, idx(x, y + 1, z), -1.0);
                }
                if z > 0 {
                    coo.push(r, idx(x, y, z - 1), -1.0);
                }
                if z + 1 < nz {
                    coo.push(r, idx(x, y, z + 1), -1.0);
                }
            }
        }
    }

    let (mat, _) = coo.compile_csc().expect("compile 3D Laplacian");
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n, exec));
    let sym = SymbolicCholesky::analyze(
        mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    )
    .expect("symbolic 3D Laplacian");

    if !sym.uses_supernodal() || sym.avg_supernode_width() < 3.0 {
        stats.chol_fail += 1;
        stats.failures.push(format!(
            "[CHOL-3D-PDE] expected supernodal dispatch (avg_w={:.2})",
            sym.avg_supernode_width()
        ));
        return;
    }

    let req = sym
        .factor_scratch_req::<f64>(exec)
        .or(sym.solve_scratch_req::<f64>(4, exec))
        .or(sym.refactor_scratch_req::<f64>(exec));
    let mut sbuf = MemBuffer::new(req);

    let t0 = Instant::now();
    let chol = match SparseCholesky::factor(mat.as_view(), &sym, exec, MemStack::new(&mut sbuf)) {
        Ok(c) => c,
        Err(e) => {
            stats.chol_fail += 1;
            stats
                .failures
                .push(format!("[CHOL-3D-PDE] factor failed: {e:?}"));
            return;
        }
    };
    let factor_ms = t0.elapsed().as_secs_f64() * 1e3;

    let x_true = make_truth::<f64>(n, false);
    let mut b = vec![0.0_f64; n];
    spmv(
        mat.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b),
        Accum::Replace,
        1.0,
    )
    .unwrap();

    let mut x = b.clone();
    chol.solve_vec_in_place(
        VectorViewMut::from_slice(&mut x),
        exec,
        MemStack::new(&mut sbuf),
    )
    .expect("solve 3D Laplacian");
    let rr = rel_residual(&mat, &x, &b, ConjTrans::NoTrans);

    // Multi-RHS solve (`nrhs = 4`).
    let mut rhs_multi = Mat::<f64>::zeros(n, 4);
    for col in 0..4 {
        let s = 1.0 + 0.5 * (col as f64);
        for row in 0..n {
            rhs_multi[(row, col)] = b[row] * s;
        }
    }
    chol.solve_in_place(rhs_multi.view_mut(), exec, MemStack::new(&mut sbuf))
        .expect("multi-RHS solve 3D Laplacian");
    let mut multi_err = 0.0_f64;
    for col in 0..4 {
        let s = 1.0 + 0.5 * (col as f64);
        for row in 0..n {
            multi_err = multi_err.max((rhs_multi[(row, col)] - x[row] * s).abs());
        }
    }

    // Refactor on shifted SPD matrix (`+0.25 I`).
    let mut mat2 = mat.clone();
    let pat = mat2.pattern().clone();
    for c in 0..n {
        if let Some(off) = pat.find_offset(c, c) {
            mat2.values_mut()[off] += 0.25;
        }
    }
    let mut b2 = vec![0.0_f64; n];
    spmv(
        mat2.as_view(),
        ConjTrans::NoTrans,
        VectorView::from_slice(&x_true),
        VectorViewMut::from_slice(&mut b2),
        Accum::Replace,
        1.0,
    )
    .unwrap();
    let chol2 = chol
        .refactor(mat2.as_view(), exec, MemStack::new(&mut sbuf))
        .expect("refactor 3D Laplacian");
    let mut x2 = b2.clone();
    chol2
        .solve_vec_in_place(
            VectorViewMut::from_slice(&mut x2),
            exec,
            MemStack::new(&mut sbuf),
        )
        .expect("refactor solve 3D Laplacian");
    let rr2 = rel_residual(&mat2, &x2, &b2, ConjTrans::NoTrans);

    println!(
        "  [CHOL-3D-PDE] 12x12x12 Laplacian (n={n}, nnz_l={}, snodes={}, avg_w={:.2}, max_w={}): {:.2} ms, rr={rr:.2e}, rr_ref={rr2:.2e}",
        chol2.nnz_l(),
        sym.num_supernodes(),
        sym.avg_supernode_width(),
        sym.max_supernode_width(),
        factor_ms
    );

    if rr < 1e-12 && rr2 < 1e-12 && multi_err < 1e-11 {
        stats.chol_pass += 1;
        stats.chol_supernodal += 1;
        stats.chol_refactor_pass += 1;
    } else {
        stats.chol_fail += 1;
        stats.failures.push(format!(
            "[CHOL-3D-PDE] rr={rr:.2e}, rr2={rr2:.2e}, multi_err={multi_err:.2e}"
        ));
    }
}

fn test_indefinite_kkt_and_helmholtz_ldlt(exec: Executor<'_>, stats: &mut Stats) {
    // 1. Real KKT / saddle-point system [[H, J^T], [J, 0]] with exact zero (2,2) block.
    let n_primal = 200usize;
    let n_dual = 100usize;
    let n_kkt = n_primal + n_dual;
    let mut coo_kkt = Coo::<f64, u32>::with_capacity(n_kkt, n_kkt, n_primal * 4 + n_dual * 6);

    for i in 0..n_primal {
        coo_kkt.push(i, i, 4.0 + 0.01 * (i as f64));
        if i + 1 < n_primal {
            coo_kkt.push(i, i + 1, -0.5);
            coo_kkt.push(i + 1, i, -0.5);
        }
    }
    for c in 0..n_dual {
        let row = n_primal + c;
        let p0 = (2 * c) % n_primal;
        let p1 = (2 * c + 1) % n_primal;
        let p2 = (2 * c + 7) % n_primal;
        for (p, w) in [(p0, 1.0), (p1, -0.7), (p2, 0.35)] {
            coo_kkt.push(row, p, w);
            coo_kkt.push(p, row, w);
        }
    }

    let (kkt_mat, _) = coo_kkt.compile_csc().expect("compile KKT");
    let mut abuf = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n_kkt, exec));
    let sym_kkt = SymbolicCholesky::analyze(
        kkt_mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf),
    )
    .expect("symbolic KKT");
    let req_kkt = sym_kkt
        .factor_scratch_req::<f64>(exec)
        .or(sym_kkt.solve_scratch_req::<f64>(1, exec))
        .or(sym_kkt.refactor_scratch_req::<f64>(exec));
    let mut sbuf_kkt = MemBuffer::new(req_kkt);

    match SparseLdlt::factor(
        kkt_mat.as_view(),
        &sym_kkt,
        exec,
        MemStack::new(&mut sbuf_kkt),
    ) {
        Ok(ldlt) => {
            let x_true = make_truth::<f64>(n_kkt, false);
            let mut b = vec![0.0_f64; n_kkt];
            spmv(
                kkt_mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            let mut x = b.clone();
            ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf_kkt),
            )
            .expect("solve KKT");
            let rr = rel_residual(&kkt_mat, &x, &b, ConjTrans::NoTrans);
            let (pos, neg, zero) = ldlt.inertia();
            let n2x2 = ldlt.num_2x2_pivots();

            // Refactor with scaled H block.
            let mut kkt2 = kkt_mat.clone();
            for val in kkt2.values_mut() {
                *val *= 1.1;
            }
            let mut b2 = vec![0.0_f64; n_kkt];
            spmv(
                kkt2.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b2),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            let ldlt2 = ldlt
                .refactor(kkt2.as_view(), exec, MemStack::new(&mut sbuf_kkt))
                .expect("refactor KKT");
            let mut x2 = b2.clone();
            ldlt2
                .solve_vec_in_place(
                    VectorViewMut::from_slice(&mut x2),
                    exec,
                    MemStack::new(&mut sbuf_kkt),
                )
                .expect("refactor solve KKT");
            let rr2 = rel_residual(&kkt2, &x2, &b2, ConjTrans::NoTrans);

            println!(
                "  [LDLT-KKT] real saddle-point (n={n_kkt}, inertia=({pos},{neg},{zero}), 2x2_pivots={n2x2}): rr={rr:.2e}, rr_ref={rr2:.2e}"
            );
            if pos == n_primal && neg == n_dual && zero == 0 && rr < 1e-11 && rr2 < 1e-11 {
                stats.ldlt_pass += 1;
                stats.ldlt_indef_pass += 1;
            } else {
                stats.ldlt_fail += 1;
                stats.failures.push(format!(
                    "[LDLT-KKT] inertia=({pos},{neg},{zero}) 2x2={n2x2} rr={rr:.2e} rr2={rr2:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats
                .failures
                .push(format!("[LDLT-KKT] factor failed: {e:?}"));
        }
    }

    // 1b. Pure zero-diagonal indefinite coupled system (forces Bunch-Kaufman 2x2 pivots!).
    let n_bk = 64usize;
    let mut coo_bk = Coo::<f64, u32>::with_capacity(n_bk, n_bk, n_bk * 4);
    for pair in 0..(n_bk / 2) {
        let a = 2 * pair;
        let b_idx = 2 * pair + 1;
        let w = 2.0 + 0.05 * (pair as f64);
        coo_bk.push(a, b_idx, w);
        coo_bk.push(b_idx, a, w);
        if pair + 1 < n_bk / 2 {
            let c = 2 * (pair + 1);
            coo_bk.push(b_idx, c, 0.3);
            coo_bk.push(c, b_idx, 0.3);
        }
    }
    let (bk_mat, _) = coo_bk.compile_csc().expect("compile zero-diag BK");
    let mut abuf_bk = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n_bk, exec));
    let sym_bk = SymbolicCholesky::analyze(
        bk_mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Natural,
        },
        exec,
        MemStack::new(&mut abuf_bk),
    )
    .expect("symbolic zero-diag BK");
    let req_bk = sym_bk
        .factor_scratch_req::<f64>(exec)
        .or(sym_bk.solve_scratch_req::<f64>(1, exec));
    let mut sbuf_bk = MemBuffer::new(req_bk);
    match SparseLdlt::factor(bk_mat.as_view(), &sym_bk, exec, MemStack::new(&mut sbuf_bk)) {
        Ok(ldlt) => {
            let x_true = make_truth::<f64>(n_bk, false);
            let mut b = vec![0.0_f64; n_bk];
            spmv(
                bk_mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b),
                Accum::Replace,
                1.0,
            )
            .unwrap();
            let mut x = b.clone();
            ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf_bk),
            )
            .expect("solve zero-diag BK");
            let rr = rel_residual(&bk_mat, &x, &b, ConjTrans::NoTrans);
            let (pos, neg, zero) = ldlt.inertia();
            let n2x2 = ldlt.num_2x2_pivots();
            println!(
                "  [LDLT-BK2X2] zero-diag indefinite (n={n_bk}, inertia=({pos},{neg},{zero}), 2x2_pivots={n2x2}): rr={rr:.2e}"
            );
            if pos == n_bk / 2 && neg == n_bk / 2 && zero == 0 && n2x2 > 0 && rr < 1e-11 {
                stats.ldlt_pass += 1;
                stats.ldlt_indef_pass += 1;
            } else {
                stats.ldlt_fail += 1;
                stats.failures.push(format!(
                    "[LDLT-BK2X2] inertia=({pos},{neg},{zero}) 2x2={n2x2} rr={rr:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats
                .failures
                .push(format!("[LDLT-BK2X2] factor failed: {e:?}"));
        }
    }

    // 2. Complex indefinite Hermitian shifted 2D Helmholtz matrix (`16x16`, `n = 256`).
    let nx = 16usize;
    let ny = 16usize;
    let n_helm = nx * ny;
    let k2 = 2.35_f64; // Indefinite wave-number shift well inside [0, 8].
    let mut coo_helm = Coo::<Complex<f64>, u32>::with_capacity(n_helm, n_helm, n_helm * 5);
    let phase = Complex::new(0.96, 0.28); // unit-modulus magnetic/Bloch Hermitian twist

    for y in 0..ny {
        for x in 0..nx {
            let r = y * nx + x;
            coo_helm.push(r, r, Complex::new(4.0 - k2, 0.0));
            if x + 1 < nx {
                let c = y * nx + (x + 1);
                coo_helm.push(r, c, -phase);
                coo_helm.push(c, r, -phase.conj());
            }
            if y + 1 < ny {
                let c = (y + 1) * nx + x;
                coo_helm.push(r, c, Complex::new(-1.0, 0.0));
                coo_helm.push(c, r, Complex::new(-1.0, 0.0));
            }
        }
    }

    let (helm_mat, _) = coo_helm.compile_csc().expect("compile Helmholtz");
    let mut abuf_h = MemBuffer::new(SymbolicCholesky::<u32>::analyze_scratch_req(n_helm, exec));
    let sym_h = SymbolicCholesky::analyze(
        helm_mat.pattern(),
        CholeskyOptions {
            ordering: Ordering::Amd,
        },
        exec,
        MemStack::new(&mut abuf_h),
    )
    .expect("symbolic Helmholtz");
    let req_h = sym_h
        .factor_scratch_req::<Complex<f64>>(exec)
        .or(sym_h.solve_scratch_req::<Complex<f64>>(1, exec));
    let mut sbuf_h = MemBuffer::new(req_h);

    match SparseLdlt::factor(helm_mat.as_view(), &sym_h, exec, MemStack::new(&mut sbuf_h)) {
        Ok(ldlt) => {
            let x_true = make_truth_complex(n_helm);
            let mut b = vec![Complex::new(0.0, 0.0); n_helm];
            spmv(
                helm_mat.as_view(),
                ConjTrans::NoTrans,
                VectorView::from_slice(&x_true),
                VectorViewMut::from_slice(&mut b),
                Accum::Replace,
                Complex::new(1.0, 0.0),
            )
            .unwrap();
            let mut x = b.clone();
            ldlt.solve_vec_in_place(
                VectorViewMut::from_slice(&mut x),
                exec,
                MemStack::new(&mut sbuf_h),
            )
            .expect("solve Helmholtz");
            let rr = rel_residual(&helm_mat, &x, &b, ConjTrans::NoTrans);
            let (pos, neg, zero) = ldlt.inertia();

            println!(
                "  [LDLT-HELMHOLTZ] complex indefinite Hermitian (n={n_helm}, inertia=({pos},{neg},{zero}), 2x2_pivots={}): rr={rr:.2e}",
                ldlt.num_2x2_pivots()
            );
            if pos > 0 && neg > 0 && zero == 0 && pos + neg == n_helm && rr < 1e-11 {
                stats.ldlt_pass += 1;
                stats.ldlt_indef_pass += 1;
            } else {
                stats.ldlt_fail += 1;
                stats.failures.push(format!(
                    "[LDLT-HELMHOLTZ] inertia=({pos},{neg},{zero}) rr={rr:.2e}"
                ));
            }
        }
        Err(e) => {
            stats.ldlt_fail += 1;
            stats
                .failures
                .push(format!("[LDLT-HELMHOLTZ] factor failed: {e:?}"));
        }
    }
}

fn collect_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_file() && p.file_name().unwrap() != "README.txt" {
                out.push(p);
            }
        }
    }
    out.sort();
    out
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
    let mut matrices: Vec<LoadedMatrix> = Vec::new();

    for p in collect_files(&base.join("KLU/Matrix")) {
        match parse_mtx(&p) {
            Ok(m) => matrices.push(m),
            Err(e) => eprintln!("skip KLU {:?}: {e}", p.file_name().unwrap()),
        }
    }
    for p in collect_files(&base.join("CXSparse/Matrix")) {
        match parse_cxsparse(&p) {
            Ok(m) => matrices.push(m),
            Err(e) => eprintln!("skip CXSparse {:?}: {e}", p.file_name().unwrap()),
        }
    }
    for p in collect_files(&base.join("SPQR/Matrix")) {
        if p.extension().and_then(|s| s.to_str()) == Some("mtx") {
            match parse_mtx(&p) {
                Ok(m) => matrices.push(m),
                Err(e) => eprintln!("skip SPQR {:?}: {e}", p.file_name().unwrap()),
            }
        }
    }
    for p in collect_files(&base.join("LDL/Matrix")) {
        match parse_ldl_csc(&p) {
            Ok(m) => matrices.push(m),
            Err(e) => eprintln!("skip LDL {:?}: {e}", p.file_name().unwrap()),
        }
    }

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
    let mut square_tested = 0usize;
    let mut rect_tested = 0usize;
    let mut rect_skipped = 0usize;

    for m in matrices {
        match m {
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
                        rect_skipped += 1;
                        continue;
                    }
                    // Transpose wide matrices so every rectangular matrix exercises tall SparseQr.
                    let (qr_rows, qr_cols, transposed) = if nrows >= ncols {
                        (nrows, ncols, false)
                    } else {
                        (ncols, nrows, true)
                    };
                    let mut coo_csc =
                        Coo::<f64, u32>::with_capacity(qr_rows, qr_cols, triplets.len());
                    let mut valid = true;
                    for &(r, c, v) in &triplets {
                        let (rr, cc) = if transposed { (c, r) } else { (r, c) };
                        if coo_csc.try_push(rr, cc, v).is_err() {
                            eprintln!(
                                "skip invalid triplet in {name}: ({rr}, {cc}) for {qr_rows}x{qr_cols}"
                            );
                            valid = false;
                            break;
                        }
                    }
                    if !valid {
                        rect_skipped += 1;
                        continue;
                    }
                    let (csc, _) = coo_csc.compile_csc().expect("compile_csc rect");
                    let label = if transposed {
                        format!("{name}^T")
                    } else {
                        name
                    };
                    rect_tested += 1;
                    test_sparse_qr(&label, &csc, false, &mut stats);
                    continue;
                }
                // Skip huge >10k SPQR Groebner/arrow augmented matrices that are rectangular/singular anyway
                if nrows > 10_000 {
                    println!("  skip huge {name} ({nrows}x{ncols})");
                    continue;
                }
                square_tested += 1;
                let mut coo_csc = Coo::<f64, u32>::with_capacity(nrows, ncols, triplets.len());
                let mut coo_csr = Coo::<f64, u32>::with_capacity(nrows, ncols, triplets.len());
                let mut valid = true;
                for &(r, c, v) in &triplets {
                    if coo_csc.try_push(r, c, v).is_err() || coo_csr.try_push(r, c, v).is_err() {
                        eprintln!("skip invalid triplet in {name}: ({r}, {c}) for {nrows}x{ncols}");
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    continue;
                }
                let (csc, _) = coo_csc.compile_csc().expect("compile_csc");
                let (csr, _) = coo_csr.compile_csr().expect("compile_csr");
                let x_true = make_truth::<f64>(nrows, false);

                test_sparse_lu(&name, &csc, &x_true, exec, &mut stats);

                let is_sym = symmetric_hint || check_symmetric_real(&csc);
                if is_sym {
                    test_symmetric_solvers(&name, &csc, &csr, &x_true, true, exec, &mut stats);
                    test_mixed_pcg_real(&name, &csr, &x_true, exec, &mut stats);
                }
                test_unsymmetric_krylov(&name, &csr, &x_true, exec, &mut stats);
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
                        rect_skipped += 1;
                        continue;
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
                    rect_tested += 1;
                    test_sparse_qr(&label, &csc, true, &mut stats);
                    continue;
                }
                square_tested += 1;
                let mut coo_csc =
                    Coo::<Complex<f64>, u32>::with_capacity(nrows, ncols, triplets.len());
                let mut coo_csr =
                    Coo::<Complex<f64>, u32>::with_capacity(nrows, ncols, triplets.len());
                for &(r, c, v) in &triplets {
                    coo_csc.push(r, c, v);
                    coo_csr.push(r, c, v);
                }
                let (csc, _) = coo_csc.compile_csc().expect("compile_csc");
                let (csr, _) = coo_csr.compile_csr().expect("compile_csr");
                let x_true = make_truth_complex(nrows);

                test_sparse_lu(&name, &csc, &x_true, exec, &mut stats);

                let is_herm = hermitian_hint || check_hermitian_complex(&csc);
                if is_herm {
                    test_symmetric_solvers(&name, &csc, &csr, &x_true, false, exec, &mut stats);
                }
                test_unsymmetric_krylov(&name, &csr, &x_true, exec, &mut stats);
            }
        }
    }

    // Synthetic 3D PDE supernodal SPD + indefinite KKT & complex Helmholtz LDL^H checks.
    test_3d_laplacian_supernodal_cholesky(exec, &mut stats);
    test_indefinite_kkt_and_helmholtz_ldlt(exec, &mut stats);

    println!("\n=== SUITESPARSE OPEN-SOURCE MATRIX SUITE SUMMARY ===");
    println!(
        "Matrices tested: square={square_tested}, rectangular={rect_tested} (large rect skipped: {rect_skipped})"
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

    if square_tested == 0 {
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
