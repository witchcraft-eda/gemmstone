//! SuiteSparse matrix file parsers (MatrixMarket, CXSparse triplets, LDL CSC)
//! and symmetry/Hermitian structure detectors.

use std::fs;
use std::path::{Path, PathBuf};

use gemmstone::sparse::CompressedMat;
use gemmstone::{Complex, Magnitude};

#[derive(Clone, Debug)]
pub(crate) enum LoadedMatrix {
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

pub(crate) fn load_suitesparse_matrices(base: &Path) -> Vec<LoadedMatrix> {
    let mut matrices = Vec::new();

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

    matrices
}

pub(crate) fn check_symmetric_real(mat: &CompressedMat<f64, u32>) -> bool {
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

pub(crate) fn check_hermitian_complex(mat: &CompressedMat<Complex<f64>, u32>) -> bool {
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
