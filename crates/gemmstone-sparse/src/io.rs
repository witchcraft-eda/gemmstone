//! Zero-dependency Matrix Market (`.mtx`) sparse matrix reader and writer supporting
//! `coordinate` and `array` formats, `real`, `complex`, `integer`, and `pattern` fields,
//! and `general`, `symmetric`, `skew-symmetric`, and `hermitian` symmetries.

use crate::compressed::{CompressedMat, CompressedView};
use crate::coo::Coo;
use crate::index::SparseIndex;
use gemmstone_core::{Arithmetic, Float, KernelReal, KernelScalar, SolveError};
use std::io::{BufRead, Write};

/// Matrix Market data layout (`coordinate` sparse or `array` dense column-major).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixMarketFormat {
    /// Sparse 1-based `(row, col, [value])` coordinate entries.
    Coordinate,
    /// Dense column-major value listing.
    Array,
}

/// Matrix Market entry scalar field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixMarketField {
    /// Floating-point real entries.
    Real,
    /// Floating-point complex `(re, im)` pairs.
    Complex,
    /// Integer entries (converted to the target scalar type).
    Integer,
    /// Structural pattern only (all entries materialized as `1`).
    Pattern,
}

/// Matrix Market storage symmetry qualifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatrixMarketSymmetry {
    /// Full matrix without implied reflections.
    General,
    /// Symmetric (`A[j, i] = A[i, j]`), only lower triangle stored.
    Symmetric,
    /// Skew-symmetric (`A[j, i] = -A[i, j]`, zero diagonal), only strict lower triangle stored.
    SkewSymmetric,
    /// Hermitian (`A[j, i] = conj(A[i, j])`), only lower triangle stored.
    Hermitian,
}

/// Parsed Matrix Market banner and dimension metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixMarketHeader {
    /// Coordinate or array representation.
    pub format: MatrixMarketFormat,
    /// Scalar field type stored in the file.
    pub field: MatrixMarketField,
    /// Symmetry qualifier.
    pub symmetry: MatrixMarketSymmetry,
    /// Number of matrix rows.
    pub nrows: usize,
    /// Number of matrix columns.
    pub ncols: usize,
    /// Number of stored coordinate/array entries declared in the file.
    pub stored_entries: usize,
}

/// Errors produced when reading or writing Matrix Market streams.
#[derive(Debug, thiserror::Error)]
pub enum MatrixMarketError {
    /// Underlying I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid or unsupported `%%MatrixMarket` header or size line.
    #[error("invalid Matrix Market header: {0}")]
    InvalidHeader(String),
    /// Incompatible scalar type or symmetry constraint for the requested target type.
    #[error("unsupported Matrix Market type combination: {0}")]
    UnsupportedType(String),
    /// Malformed numeric or coordinate line.
    #[error("parse error on line {line}: {message}")]
    ParseLine {
        /// 1-based source line number.
        line: usize,
        /// Description of the parse failure.
        message: String,
    },
    /// 1-based coordinate fell outside `1..=nrows` or `1..=ncols`.
    #[error("index out of bounds on line {line}: ({row}, {col}) for {nrows}x{ncols} matrix")]
    IndexOutOfBounds {
        /// 1-based source line number.
        line: usize,
        /// 1-based row index from file.
        row: usize,
        /// 1-based column index from file.
        col: usize,
        /// Matrix row count.
        nrows: usize,
        /// Matrix column count.
        ncols: usize,
    },
    /// Entry count in the body did not match the declared header count.
    #[error("entry count mismatch: header declared {expected}, stream contained {actual}")]
    EntryCountMismatch {
        /// Declared entry count.
        expected: usize,
        /// Actual entries read.
        actual: usize,
    },
    /// Sparse matrix construction or validation error.
    #[error("{0}")]
    Solve(#[from] SolveError),
}

fn read_header_with_line<R: BufRead>(
    reader: &mut R,
) -> Result<(MatrixMarketHeader, usize), MatrixMarketError> {
    let mut line_buf = String::new();
    let mut line_no = 0usize;

    // 1. Banner line must be the first line and start with `%%MatrixMarket`.
    let nread = reader.read_line(&mut line_buf)?;
    if nread == 0 {
        return Err(MatrixMarketError::InvalidHeader(
            "unexpected EOF before %%MatrixMarket banner".into(),
        ));
    }
    line_no += 1;

    let parts: Vec<&str> = line_buf.split_whitespace().collect();
    if parts.len() != 5 || parts[0] != "%%MatrixMarket" {
        return Err(MatrixMarketError::InvalidHeader(format!(
            "expected '%%MatrixMarket matrix <format> <field> <symmetry>', got '{}'",
            line_buf.trim()
        )));
    }
    if !parts[1].eq_ignore_ascii_case("matrix") {
        return Err(MatrixMarketError::InvalidHeader(format!(
            "expected object 'matrix', got '{}'",
            parts[1]
        )));
    }

    let format = if parts[2].eq_ignore_ascii_case("coordinate") {
        MatrixMarketFormat::Coordinate
    } else if parts[2].eq_ignore_ascii_case("array") {
        MatrixMarketFormat::Array
    } else {
        return Err(MatrixMarketError::InvalidHeader(format!(
            "unknown format '{}'",
            parts[2]
        )));
    };

    let field = if parts[3].eq_ignore_ascii_case("real") {
        MatrixMarketField::Real
    } else if parts[3].eq_ignore_ascii_case("complex") {
        MatrixMarketField::Complex
    } else if parts[3].eq_ignore_ascii_case("integer") {
        MatrixMarketField::Integer
    } else if parts[3].eq_ignore_ascii_case("pattern") {
        MatrixMarketField::Pattern
    } else {
        return Err(MatrixMarketError::InvalidHeader(format!(
            "unknown field '{}'",
            parts[3]
        )));
    };

    let symmetry = if parts[4].eq_ignore_ascii_case("general") {
        MatrixMarketSymmetry::General
    } else if parts[4].eq_ignore_ascii_case("symmetric") {
        MatrixMarketSymmetry::Symmetric
    } else if parts[4].eq_ignore_ascii_case("skew-symmetric") {
        MatrixMarketSymmetry::SkewSymmetric
    } else if parts[4].eq_ignore_ascii_case("hermitian") {
        MatrixMarketSymmetry::Hermitian
    } else {
        return Err(MatrixMarketError::InvalidHeader(format!(
            "unknown symmetry '{}'",
            parts[4]
        )));
    };

    if format == MatrixMarketFormat::Array && field == MatrixMarketField::Pattern {
        return Err(MatrixMarketError::InvalidHeader(
            "array format cannot use 'pattern' field".into(),
        ));
    }

    // 2. Skip comment (`%...`) and blank lines to reach the size line.
    loop {
        line_buf.clear();
        let n = reader.read_line(&mut line_buf)?;
        if n == 0 {
            return Err(MatrixMarketError::InvalidHeader(
                "unexpected EOF before dimension line".into(),
            ));
        }
        line_no += 1;
        let trimmed = line_buf.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }

        let dims: Vec<&str> = trimmed.split_whitespace().collect();
        match format {
            MatrixMarketFormat::Coordinate => {
                if dims.len() != 3 {
                    return Err(MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: expected 'nrows ncols nnz', got '{trimmed}'"
                    )));
                }
                let nrows = dims[0].parse::<usize>().map_err(|_| {
                    MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: invalid nrows '{}'",
                        dims[0]
                    ))
                })?;
                let ncols = dims[1].parse::<usize>().map_err(|_| {
                    MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: invalid ncols '{}'",
                        dims[1]
                    ))
                })?;
                let stored_entries = dims[2].parse::<usize>().map_err(|_| {
                    MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: invalid nnz '{}'",
                        dims[2]
                    ))
                })?;

                if symmetry != MatrixMarketSymmetry::General && nrows != ncols {
                    return Err(MatrixMarketError::UnsupportedType(format!(
                        "{symmetry:?} matrix must be square, got {nrows}x{ncols}"
                    )));
                }

                return Ok((
                    MatrixMarketHeader {
                        format,
                        field,
                        symmetry,
                        nrows,
                        ncols,
                        stored_entries,
                    },
                    line_no,
                ));
            }
            MatrixMarketFormat::Array => {
                if dims.len() != 2 {
                    return Err(MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: expected 'nrows ncols', got '{trimmed}'"
                    )));
                }
                let nrows = dims[0].parse::<usize>().map_err(|_| {
                    MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: invalid nrows '{}'",
                        dims[0]
                    ))
                })?;
                let ncols = dims[1].parse::<usize>().map_err(|_| {
                    MatrixMarketError::InvalidHeader(format!(
                        "line {line_no}: invalid ncols '{}'",
                        dims[1]
                    ))
                })?;

                if symmetry != MatrixMarketSymmetry::General && nrows != ncols {
                    return Err(MatrixMarketError::UnsupportedType(format!(
                        "{symmetry:?} matrix must be square, got {nrows}x{ncols}"
                    )));
                }

                let stored_entries = match symmetry {
                    MatrixMarketSymmetry::General => nrows.checked_mul(ncols),
                    MatrixMarketSymmetry::Symmetric | MatrixMarketSymmetry::Hermitian => {
                        nrows.checked_mul(nrows.saturating_add(1)).map(|v| v / 2)
                    }
                    MatrixMarketSymmetry::SkewSymmetric => {
                        nrows.checked_mul(nrows.saturating_sub(1)).map(|v| v / 2)
                    }
                }
                .ok_or_else(|| {
                    MatrixMarketError::InvalidHeader("array entry count overflow".into())
                })?;

                return Ok((
                    MatrixMarketHeader {
                        format,
                        field,
                        symmetry,
                        nrows,
                        ncols,
                        stored_entries,
                    },
                    line_no,
                ));
            }
        }
    }
}

/// Read only the [`MatrixMarketHeader`] from a buffered reader, leaving the reader positioned
/// immediately before the first data line.
///
/// # Errors
///
/// Returns [`MatrixMarketError::Io`] on underlying read errors,
/// [`MatrixMarketError::InvalidHeader`] if the `%%MatrixMarket` banner or dimension line is
/// missing, malformed, or uses an invalid format/field/symmetry combination, or
/// [`MatrixMarketError::UnsupportedType`] if a non-`General` symmetry declares non-square
/// dimensions.
pub fn read_matrix_market_header<R: BufRead>(
    reader: &mut R,
) -> Result<MatrixMarketHeader, MatrixMarketError> {
    Ok(read_header_with_line(reader)?.0)
}

fn parse_scalar_tokens<T: KernelScalar>(
    field: MatrixMarketField,
    tokens: &[&str],
    line: usize,
) -> Result<T, MatrixMarketError> {
    match field {
        MatrixMarketField::Pattern => {
            if !tokens.is_empty() {
                return Err(MatrixMarketError::ParseLine {
                    line,
                    message: "pattern entry must not include a numeric value".into(),
                });
            }
            Ok(T::ONE)
        }
        MatrixMarketField::Real => {
            if tokens.len() != 1 {
                return Err(MatrixMarketError::ParseLine {
                    line,
                    message: format!("expected 1 real value, found {}", tokens.len()),
                });
            }
            let v: f64 = tokens[0]
                .parse()
                .map_err(|_| MatrixMarketError::ParseLine {
                    line,
                    message: format!("invalid real value '{}'", tokens[0]),
                })?;
            let r = T::Real::from_f64(v);
            if !r.is_finite() {
                return Err(MatrixMarketError::ParseLine {
                    line,
                    message: format!("non-finite real value '{v}'"),
                });
            }
            Ok(T::from_real(r))
        }
        MatrixMarketField::Integer => {
            if tokens.len() != 1 {
                return Err(MatrixMarketError::ParseLine {
                    line,
                    message: format!("expected 1 integer value, found {}", tokens.len()),
                });
            }
            let v: i64 = tokens[0]
                .parse()
                .map_err(|_| MatrixMarketError::ParseLine {
                    line,
                    message: format!("invalid integer value '{}'", tokens[0]),
                })?;
            let r = T::Real::from_f64(v as f64);
            Ok(T::from_real(r))
        }
        MatrixMarketField::Complex => {
            if T::IS_REAL {
                return Err(MatrixMarketError::UnsupportedType(
                    "cannot read 'complex' Matrix Market data into a real scalar type".into(),
                ));
            }
            if tokens.len() != 2 {
                return Err(MatrixMarketError::ParseLine {
                    line,
                    message: format!("expected 2 complex components, found {}", tokens.len()),
                });
            }
            let re_f: f64 = tokens[0]
                .parse()
                .map_err(|_| MatrixMarketError::ParseLine {
                    line,
                    message: format!("invalid real component '{}'", tokens[0]),
                })?;
            let im_f: f64 = tokens[1]
                .parse()
                .map_err(|_| MatrixMarketError::ParseLine {
                    line,
                    message: format!("invalid imag component '{}'", tokens[1]),
                })?;
            let re = T::Real::from_f64(re_f);
            let im = T::Real::from_f64(im_f);
            if !re.is_finite() || !im.is_finite() {
                return Err(MatrixMarketError::ParseLine {
                    line,
                    message: "non-finite complex value".into(),
                });
            }
            Ok(T::from_real_imag(re, im))
        }
    }
}

fn push_with_symmetry<T: KernelScalar, I: SparseIndex>(
    coo: &mut Coo<T, I>,
    symmetry: MatrixMarketSymmetry,
    row: usize,
    col: usize,
    val: T,
) {
    coo.push(row, col, val);
    if row != col {
        match symmetry {
            MatrixMarketSymmetry::General => {}
            MatrixMarketSymmetry::Symmetric => {
                coo.push(col, row, val);
            }
            MatrixMarketSymmetry::SkewSymmetric => {
                coo.push(col, row, -val);
            }
            MatrixMarketSymmetry::Hermitian => {
                coo.push(col, row, val.conj());
            }
        }
    }
}

/// Read a Matrix Market stream into a [`Coo<T, I>`] builder (expanding `symmetric`,
/// `skew-symmetric`, and `hermitian` triangles into full explicit entries) alongside its parsed
/// [`MatrixMarketHeader`].
///
/// # Errors
///
/// Returns [`MatrixMarketError::Io`] on underlying read errors,
/// [`MatrixMarketError::InvalidHeader`] if the banner or dimension line is malformed,
/// [`MatrixMarketError::UnsupportedType`] if a non-`General` matrix is non-square or a `complex`
/// field is read into a real scalar type, [`MatrixMarketError::ParseLine`] if a data line cannot
/// be parsed or contains non-finite values, [`MatrixMarketError::IndexOutOfBounds`] if a 1-based
/// coordinate falls outside matrix dimensions, or [`MatrixMarketError::EntryCountMismatch`] if the
/// body entry count disagrees with the header.
pub fn read_matrix_market_coo<T: KernelScalar, I: SparseIndex, R: BufRead>(
    mut reader: R,
) -> Result<(Coo<T, I>, MatrixMarketHeader), MatrixMarketError> {
    let (header, mut line_no) = read_header_with_line(&mut reader)?;

    if header.field == MatrixMarketField::Complex && T::IS_REAL {
        return Err(MatrixMarketError::UnsupportedType(
            "cannot read 'complex' Matrix Market data into a real scalar type".into(),
        ));
    }

    let cap = match header.symmetry {
        MatrixMarketSymmetry::General => header.stored_entries,
        _ => header.stored_entries.saturating_mul(2),
    };
    let mut coo = Coo::<T, I>::with_capacity(header.nrows, header.ncols, cap);
    let mut line_buf = String::new();
    let mut count = 0usize;

    match header.format {
        MatrixMarketFormat::Coordinate => loop {
            line_buf.clear();
            let n = reader.read_line(&mut line_buf)?;
            if n == 0 {
                break;
            }
            line_no += 1;
            let trimmed = line_buf.trim();
            if trimmed.is_empty() || trimmed.starts_with('%') {
                continue;
            }

            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if tokens.len() < 2 {
                return Err(MatrixMarketError::ParseLine {
                    line: line_no,
                    message: format!("expected 'row col ...', got '{trimmed}'"),
                });
            }

            let row1 = tokens[0]
                .parse::<usize>()
                .map_err(|_| MatrixMarketError::ParseLine {
                    line: line_no,
                    message: format!("invalid row index '{}'", tokens[0]),
                })?;
            let col1 = tokens[1]
                .parse::<usize>()
                .map_err(|_| MatrixMarketError::ParseLine {
                    line: line_no,
                    message: format!("invalid col index '{}'", tokens[1]),
                })?;

            if row1 == 0 || row1 > header.nrows || col1 == 0 || col1 > header.ncols {
                return Err(MatrixMarketError::IndexOutOfBounds {
                    line: line_no,
                    row: row1,
                    col: col1,
                    nrows: header.nrows,
                    ncols: header.ncols,
                });
            }

            let val = parse_scalar_tokens::<T>(header.field, &tokens[2..], line_no)?;
            push_with_symmetry(&mut coo, header.symmetry, row1 - 1, col1 - 1, val);
            count += 1;
        },
        MatrixMarketFormat::Array => {
            // Array format stores values column-major.
            let mut col = 0usize;
            let mut row = match header.symmetry {
                MatrixMarketSymmetry::SkewSymmetric => 1usize,
                _ => 0usize,
            };

            loop {
                line_buf.clear();
                let n = reader.read_line(&mut line_buf)?;
                if n == 0 {
                    break;
                }
                line_no += 1;
                let trimmed = line_buf.trim();
                if trimmed.is_empty() || trimmed.starts_with('%') {
                    continue;
                }

                if count >= header.stored_entries {
                    count += 1;
                    continue;
                }

                let tokens: Vec<&str> = trimmed.split_whitespace().collect();
                let val = parse_scalar_tokens::<T>(header.field, &tokens, line_no)?;
                if val != T::ZERO {
                    push_with_symmetry(&mut coo, header.symmetry, row, col, val);
                }
                count += 1;

                row += 1;
                if row >= header.nrows {
                    col += 1;
                    row = match header.symmetry {
                        MatrixMarketSymmetry::General => 0,
                        MatrixMarketSymmetry::Symmetric | MatrixMarketSymmetry::Hermitian => col,
                        MatrixMarketSymmetry::SkewSymmetric => col + 1,
                    };
                }
            }
        }
    }

    if count != header.stored_entries {
        return Err(MatrixMarketError::EntryCountMismatch {
            expected: header.stored_entries,
            actual: count,
        });
    }

    Ok((coo, header))
}

/// Read a Matrix Market stream directly into a CSC [`CompressedMat<T, I>`].
///
/// # Errors
///
/// Propagates [`MatrixMarketError`] from [`read_matrix_market_coo`], or returns
/// [`MatrixMarketError::Solve`] if compiling the parsed triplets into CSC fails (e.g., index
/// overflow in `I`).
pub fn read_matrix_market_csc<T: KernelScalar, I: SparseIndex, R: BufRead>(
    reader: R,
) -> Result<(CompressedMat<T, I>, MatrixMarketHeader), MatrixMarketError> {
    let (coo, header) = read_matrix_market_coo::<T, I, R>(reader)?;
    let (mat, _) = coo.compile_csc().map_err(SolveError::from)?;
    Ok((mat, header))
}

/// Read a Matrix Market stream directly into a CSR [`CompressedMat<T, I>`].
///
/// # Errors
///
/// Propagates [`MatrixMarketError`] from [`read_matrix_market_coo`], or returns
/// [`MatrixMarketError::Solve`] if compiling the parsed triplets into CSR fails (e.g., index
/// overflow in `I`).
pub fn read_matrix_market_csr<T: KernelScalar, I: SparseIndex, R: BufRead>(
    reader: R,
) -> Result<(CompressedMat<T, I>, MatrixMarketHeader), MatrixMarketError> {
    let (coo, header) = read_matrix_market_coo::<T, I, R>(reader)?;
    let (mat, _) = coo.compile_csr().map_err(SolveError::from)?;
    Ok((mat, header))
}

/// Write a CSR or CSC [`CompressedView<'_, T, I>`] in Matrix Market coordinate format.
///
/// For `Symmetric` and `Hermitian` outputs, only lower-triangle entries (`row >= col`) are
/// written; for `SkewSymmetric`, only strict lower-triangle entries (`row > col`) are written.
///
/// # Errors
///
/// Returns [`MatrixMarketError::UnsupportedType`] if a non-`General` symmetry is requested for a
/// non-square matrix or [`MatrixMarketSymmetry::Hermitian`] is requested for a real scalar type,
/// or [`MatrixMarketError::Io`] if writing to `writer` fails.
pub fn write_matrix_market<T: KernelScalar, I: SparseIndex, W: Write>(
    writer: &mut W,
    mat: CompressedView<'_, T, I>,
    symmetry: MatrixMarketSymmetry,
) -> Result<(), MatrixMarketError> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();

    if symmetry != MatrixMarketSymmetry::General && nrows != ncols {
        return Err(MatrixMarketError::UnsupportedType(format!(
            "{symmetry:?} output requires a square matrix, got {nrows}x{ncols}"
        )));
    }
    if symmetry == MatrixMarketSymmetry::Hermitian && T::IS_REAL {
        return Err(MatrixMarketError::UnsupportedType(
            "Matrix Market 'hermitian' symmetry requires a complex scalar type (use Symmetric for real matrices)".into(),
        ));
    }

    let field_str = if T::IS_REAL { "real" } else { "complex" };
    let sym_str = match symmetry {
        MatrixMarketSymmetry::General => "general",
        MatrixMarketSymmetry::Symmetric => "symmetric",
        MatrixMarketSymmetry::SkewSymmetric => "skew-symmetric",
        MatrixMarketSymmetry::Hermitian => "hermitian",
    };

    let keep_entry = |row: usize, col: usize| match symmetry {
        MatrixMarketSymmetry::General => true,
        MatrixMarketSymmetry::Symmetric | MatrixMarketSymmetry::Hermitian => row >= col,
        MatrixMarketSymmetry::SkewSymmetric => row > col,
    };

    let mut stored_nnz = 0usize;
    for (row, col, _) in mat.iter() {
        if keep_entry(row, col) {
            stored_nnz += 1;
        }
    }

    writeln!(
        writer,
        "%%MatrixMarket matrix coordinate {field_str} {sym_str}"
    )?;
    writeln!(writer, "{nrows} {ncols} {stored_nnz}")?;

    let is_f32 = T::Real::IS_F32;
    for (row, col, val) in mat.iter() {
        if !keep_entry(row, col) {
            continue;
        }
        let r1 = row + 1;
        let c1 = col + 1;
        if T::IS_REAL {
            let x = val.real().to_f64();
            if is_f32 {
                writeln!(writer, "{r1} {c1} {x:.9e}")?;
            } else {
                writeln!(writer, "{r1} {c1} {x:.17e}")?;
            }
        } else {
            let re = val.real().to_f64();
            let im = val.imag().to_f64();
            if is_f32 {
                writeln!(writer, "{r1} {c1} {re:.9e} {im:.9e}")?;
            } else {
                writeln!(writer, "{r1} {c1} {re:.17e} {im:.17e}")?;
            }
        }
    }

    Ok(())
}
