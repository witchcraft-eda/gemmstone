//! Zero-allocation sparse equilibration (`Ruiz` $\ell_\infty$), `MC64` maximum-product bipartite
//! matching in dual log-weight space, and combined [`StaticPivotScaling`] helpers for severely
//! ill-conditioned multi-physics and circuit systems.
#![forbid(unsafe_code)]

mod static_pivot;

pub use static_pivot::StaticPivotScaling;

use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::btf::{
    max_product_transversal_scratch_req, max_product_transversal_with_duals_into,
};
use gemmstone_core::scaled::Scaled;
use gemmstone_core::{
    Arithmetic, KernelReal, KernelScalar, MemBuffer, MemStack, One, SolveError, StackReq, Zero,
};

const UNMATCHED: usize = usize::MAX;

/// Reusable workspace for [`equilibrate_ruiz`] and [`equilibrate_ruiz_from_initial`].
///
/// Pre-size with [`Self::with_capacity`] (or warm up once) so subsequent calls execute with
/// **zero heap allocations**.
#[derive(Clone, Debug)]
pub struct RuizWork<R: KernelReal> {
    row_scale: Vec<R>,
    col_scale: Vec<R>,
    row_norm: Vec<R>,
    col_norm: Vec<R>,
}

impl<R: KernelReal> Default for RuizWork<R> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<R: KernelReal> RuizWork<R> {
    /// Create an empty workspace without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            row_scale: Vec::new(),
            col_scale: Vec::new(),
            row_norm: Vec::new(),
            col_norm: Vec::new(),
        }
    }

    /// Pre-allocate workspace buffers for matrices up to `nrows × ncols`.
    pub fn with_capacity(nrows: usize, ncols: usize) -> Self {
        Self {
            row_scale: Vec::with_capacity(nrows),
            col_scale: Vec::with_capacity(ncols),
            row_norm: Vec::with_capacity(nrows),
            col_norm: Vec::with_capacity(ncols),
        }
    }

    /// Multiplicative positive row scalers `D_r` computed by the last call (`len == nrows`).
    #[inline]
    pub fn row_scale(&self) -> &[R] {
        &self.row_scale
    }

    /// Multiplicative positive column scalers `D_c` computed by the last call (`len == ncols`).
    #[inline]
    pub fn col_scale(&self) -> &[R] {
        &self.col_scale
    }

    /// Final row infinity norms `||r_i||_∞` of the equilibrated matrix `D_r A D_c`.
    #[inline]
    pub fn row_norms(&self) -> &[R] {
        &self.row_norm
    }

    /// Final column infinity norms `||c_j||_∞` of the equilibrated matrix `D_r A D_c`.
    #[inline]
    pub fn col_norms(&self) -> &[R] {
        &self.col_norm
    }
}

/// Convergence diagnostics returned by [`equilibrate_ruiz`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuizReport<R: KernelReal> {
    /// Number of Ruiz scaling sweeps performed.
    pub iterations: usize,
    /// Whether both `max_row_err < tol` and `max_col_err < tol` were achieved.
    pub converged: bool,
    /// Final `max_i |1 - ||r_i||_∞|` across all nonzero rows.
    pub max_row_err: R,
    /// Final `max_j |1 - ||c_j||_∞|` across all nonzero columns.
    pub max_col_err: R,
}

#[inline]
fn scaled_entry_abs<T: KernelScalar>(val: T, dr: T::Real, dc: T::Real) -> T::Real {
    let a = val.abs();

    if a == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let prod = dr * a * dc;

    if prod.is_finite() && prod > T::Real::ZERO {
        return prod;
    }

    Scaled::new(dr)
        .product(Scaled::new(a))
        .product(Scaled::new(dc))
        .rounded()
}

fn scan_scaled_norms<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    row_scale: &[T::Real],
    col_scale: &[T::Real],
    row_norm: &mut [T::Real],
    col_norm: &mut [T::Real],
) {
    row_norm.fill(T::Real::ZERO);
    col_norm.fill(T::Real::ZERO);

    match mat.major() {
        Major::Col => {
            for (c, &dc) in col_scale.iter().enumerate() {
                let (rows, vals) = mat.lane(c);
                let mut cmax = T::Real::ZERO;

                for (&r_i, &val) in rows.iter().zip(vals.iter()) {
                    let r = r_i.to_usize();
                    let a = scaled_entry_abs(val, row_scale[r], dc);

                    if a > cmax {
                        cmax = a;
                    }

                    if a > row_norm[r] {
                        row_norm[r] = a;
                    }
                }

                col_norm[c] = cmax;
            }
        }
        Major::Row => {
            for (r, &dr) in row_scale.iter().enumerate() {
                let (cols, vals) = mat.lane(r);
                let mut rmax = T::Real::ZERO;

                for (&c_i, &val) in cols.iter().zip(vals.iter()) {
                    let c = c_i.to_usize();
                    let a = scaled_entry_abs(val, dr, col_scale[c]);

                    if a > rmax {
                        rmax = a;
                    }

                    if a > col_norm[c] {
                        col_norm[c] = a;
                    }
                }

                row_norm[r] = rmax;
            }
        }
    }
}

#[inline]
fn norm_deviation<R: KernelReal>(norms: &[R]) -> R {
    let mut max_err = R::ZERO;

    for &v in norms {
        if v > R::ZERO {
            let err = (R::ONE - v).abs();

            if err > max_err {
                max_err = err;
            }
        }
    }

    max_err
}

#[inline]
fn update_ruiz_scales<R: KernelReal>(scales: &mut [R], norms: &[R]) -> Result<(), SolveError> {
    let min_pos = R::MIN_POSITIVE;
    let max_val = R::MAX;

    for (s, &nrm) in scales.iter_mut().zip(norms.iter()) {
        if nrm <= R::ZERO {
            continue;
        }

        let root = nrm.sqrt();

        if !root.is_finite() || root == R::ZERO {
            return Err(SolveError::OutOfRange);
        }

        let next = *s / root;

        if !next.is_finite() {
            *s = max_val;
        } else if next <= min_pos {
            *s = min_pos;
        } else {
            *s = next;
        }
    }

    Ok(())
}

/// Compute iterative Ruiz $\ell_\infty$ equilibration scalers `(D_r, D_c)` on a CSR or CSC matrix
/// `mat` such that `D_r A D_c` converges toward unit row and column infinity norms:
/// `max_i |1 - ||r_i||_∞| < tol` and `max_j |1 - ||c_j||_∞| < tol`.
///
/// Results are written into `work.row_scale()` and `work.col_scale()` with **zero heap
/// allocations** once `work` has sufficient capacity.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `tol` is non-finite or negative,
/// [`SolveError::NonFinite`] if any entry of `mat` is NaN or infinite, or
/// [`SolveError::OutOfRange`] if scaling overflows representable range.
pub fn equilibrate_ruiz<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    max_iters: usize,
    tol: T::Real,
    work: &mut RuizWork<T::Real>,
) -> Result<RuizReport<T::Real>, SolveError> {
    equilibrate_ruiz_from_initial(mat, None, None, max_iters, tol, work)
}

/// Compute iterative Ruiz $\ell_\infty$ equilibration starting from optional initial scalers
/// `(init_row_scale, init_col_scale)` (for example, polishing `MC64` dual scalers) with **zero
/// heap allocations** once `work` has sufficient capacity.
///
/// # Errors
///
/// Returns [`SolveError::InvalidOption`] if `tol` is non-finite or negative or an initial scale
/// is non-positive, [`SolveError::DimensionMismatch`] if an initial scale slice has mismatched
/// length, [`SolveError::NonFinite`] if any matrix entry or initial scale is non-finite, or
/// [`SolveError::OutOfRange`] if scaling overflows representable range.
pub fn equilibrate_ruiz_from_initial<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    init_row_scale: Option<&[T::Real]>,
    init_col_scale: Option<&[T::Real]>,
    max_iters: usize,
    tol: T::Real,
    work: &mut RuizWork<T::Real>,
) -> Result<RuizReport<T::Real>, SolveError> {
    if !tol.is_finite() || tol < T::Real::ZERO {
        return Err(SolveError::InvalidOption {
            name: "tol",
            requirement: "finite and nonnegative",
        });
    }

    let m = mat.nrows();
    let n = mat.ncols();

    if let Some(init_r) = init_row_scale {
        if init_r.len() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, 1),
                actual: (init_r.len(), 1),
            });
        }

        for &s in init_r {
            if !s.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if s <= T::Real::ZERO {
                return Err(SolveError::InvalidOption {
                    name: "init_row_scale",
                    requirement: "strictly positive",
                });
            }
        }
    }

    if let Some(init_c) = init_col_scale {
        if init_c.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (init_c.len(), 1),
            });
        }

        for &s in init_c {
            if !s.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if s <= T::Real::ZERO {
                return Err(SolveError::InvalidOption {
                    name: "init_col_scale",
                    requirement: "strictly positive",
                });
            }
        }
    }

    for &v in mat.values() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }

    work.row_scale.clear();
    work.col_scale.clear();
    work.row_norm.clear();
    work.col_norm.clear();

    if let Some(init_r) = init_row_scale {
        work.row_scale.extend_from_slice(init_r);
    } else {
        work.row_scale.resize(m, T::Real::ONE);
    }

    if let Some(init_c) = init_col_scale {
        work.col_scale.extend_from_slice(init_c);
    } else {
        work.col_scale.resize(n, T::Real::ONE);
    }

    work.row_norm.resize(m, T::Real::ZERO);
    work.col_norm.resize(n, T::Real::ZERO);

    if m == 0 || n == 0 {
        return Ok(RuizReport {
            iterations: 0,
            converged: true,
            max_row_err: T::Real::ZERO,
            max_col_err: T::Real::ZERO,
        });
    }

    let mut iterations = 0usize;

    loop {
        scan_scaled_norms(
            mat,
            &work.row_scale,
            &work.col_scale,
            &mut work.row_norm,
            &mut work.col_norm,
        );

        let max_row_err = norm_deviation(&work.row_norm);
        let max_col_err = norm_deviation(&work.col_norm);

        if max_row_err < tol && max_col_err < tol {
            return Ok(RuizReport {
                iterations,
                converged: true,
                max_row_err,
                max_col_err,
            });
        }

        if iterations >= max_iters {
            return Ok(RuizReport {
                iterations,
                converged: false,
                max_row_err,
                max_col_err,
            });
        }

        update_ruiz_scales(&mut work.row_scale, &work.row_norm)?;
        update_ruiz_scales(&mut work.col_scale, &work.col_norm)?;
        iterations += 1;
    }
}

/// Reusable workspace for [`mc64_matching`].
///
/// Pre-size with [`Self::with_capacity`] (or warm up once) so repeated calls execute with
/// **zero heap allocations**.
pub struct Mc64Work<R: KernelReal> {
    row_match: Vec<usize>,
    col_match: Vec<usize>,
    row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    row_scale: Vec<R>,
    col_scale: Vec<R>,
    u_dual: Vec<f64>,
    v_dual: Vec<f64>,
    scratch: MemBuffer,
}

impl<R: KernelReal> Default for Mc64Work<R> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<R: KernelReal> std::fmt::Debug for Mc64Work<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mc64Work")
            .field("dim", &self.row_perm.len())
            .field("scratch_bytes", &self.scratch.len())
            .finish()
    }
}

impl<R: KernelReal> Mc64Work<R> {
    /// Create an empty workspace without allocating.
    #[inline]
    pub fn new() -> Self {
        Self {
            row_match: Vec::new(),
            col_match: Vec::new(),
            row_perm: Vec::new(),
            col_perm: Vec::new(),
            row_scale: Vec::new(),
            col_scale: Vec::new(),
            u_dual: Vec::new(),
            v_dual: Vec::new(),
            scratch: MemBuffer::new(StackReq::EMPTY),
        }
    }

    /// Pre-allocate all matching, dual, and Dijkstra buffers for an `n × n` matrix with `nnz`
    /// nonzeros.
    pub fn with_capacity(n: usize, nnz: usize) -> Self {
        Self {
            row_match: Vec::with_capacity(n),
            col_match: Vec::with_capacity(n),
            row_perm: Vec::with_capacity(n),
            col_perm: Vec::with_capacity(n),
            row_scale: Vec::with_capacity(n),
            col_scale: Vec::with_capacity(n),
            u_dual: Vec::with_capacity(n),
            v_dual: Vec::with_capacity(n),
            scratch: MemBuffer::new(max_product_transversal_scratch_req(n, nnz)),
        }
    }
}

/// Borrowed view of an `MC64` Duff–Koster maximum-product matching and dual scaling solution.
///
/// For a structurally full-rank `n × n` matrix `A`:
/// - `row_perm[k]` is the original row placed at position `k` so `(P_r D_r A D_c)[k, k]` has
///   magnitude `1` and all off-diagonals have magnitude `<= 1`.
/// - `col_perm[k]` is the original column placed at position `k` so `(D_r A D_c P_c)[k, k]` has
///   magnitude `1` and all off-diagonals have magnitude `<= 1` (`col_perm` is the inverse of
///   `row_perm`).
/// - Dual potentials `(u, v)` satisfy `row_scale[i] = exp(u[i])`, `col_scale[j] = exp(v[j])`, and
///   `exp(u[i]) * |A[i, j]| * exp(v[j]) <= 1` with equality on matched entries.
#[derive(Clone, Copy, Debug)]
pub struct Mc64Matching<'a, R: KernelReal> {
    /// Complete bijection `row_perm[k]` placing matched original rows on the diagonal of `P_r A`.
    pub row_perm: &'a [usize],
    /// Inverse bijection `col_perm[k]` placing matched original columns on the diagonal of `A P_c`.
    pub col_perm: &'a [usize],
    /// Multiplicative positive row scalers `D_r[i] = exp(u[i])`.
    pub row_scale: &'a [R],
    /// Multiplicative positive column scalers `D_c[j] = exp(v[j])`.
    pub col_scale: &'a [R],
    /// Row dual log-scaling potentials `u`.
    pub u: &'a [f64],
    /// Column dual log-scaling potentials `v`.
    pub v: &'a [f64],
    /// Cardinality of the maximum-product matching (`== n` when structurally nonsingular).
    pub structural_rank: usize,
}

impl<R: KernelReal> Mc64Matching<'_, R> {
    /// Whether the matrix has full structural rank (`structural_rank == row_perm.len()`).
    #[inline]
    pub fn is_full_rank(&self) -> bool {
        self.structural_rank == self.row_perm.len()
    }
}

/// Complete a partial matching `(row_match, col_match)` into valid bijections `(row_perm, col_perm)`
/// without allocating.
fn complete_matching_permutations(
    row_match: &[usize],
    col_match: &[usize],
    row_perm: &mut [usize],
    col_perm: &mut [usize],
) {
    let n = row_match.len();
    let mut free_row = 0usize;

    for j in 0..n {
        let r = if col_match[j] != UNMATCHED {
            col_match[j]
        } else {
            while free_row < n && row_match[free_row] != UNMATCHED {
                free_row += 1;
            }
            let picked = free_row;
            free_row += 1;
            picked
        };

        row_perm[j] = r;
        col_perm[r] = j;
    }
}

/// Compute Duff–Koster (`MC64`) maximum-product weighted bipartite matching and dual log-space
/// scalers `(u, v)` on a square `CSC` or `CSR` `(pattern, values)` matrix using caller-owned
/// `work` (**zero heap allocations** on warm calls).
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `pattern` is not square,
/// [`SolveError::Structure`] if `values.len() != pattern.nnz()`, or [`SolveError::NonFinite`] if
/// any entry of `values` is NaN or infinite.
pub fn mc64_matching<'w, T: KernelScalar, I: SparseIndex>(
    pattern: &CompressedPattern<I>,
    values: &[T],
    work: &'w mut Mc64Work<T::Real>,
) -> Result<Mc64Matching<'w, T::Real>, SolveError> {
    let view = CompressedView::from_parts(pattern, values)?;

    if view.nrows() != view.ncols() {
        return Err(SolveError::NonSquare);
    }

    let n = view.nrows();
    let nnz = view.nnz();

    work.row_match.clear();
    work.row_match.resize(n, UNMATCHED);
    work.col_match.clear();
    work.col_match.resize(n, UNMATCHED);
    work.row_perm.clear();
    work.row_perm.resize(n, 0);
    work.col_perm.clear();
    work.col_perm.resize(n, 0);
    work.row_scale.clear();
    work.row_scale.resize(n, T::Real::ONE);
    work.col_scale.clear();
    work.col_scale.resize(n, T::Real::ONE);
    work.u_dual.clear();
    work.u_dual.resize(n, 0.0);
    work.v_dual.clear();
    work.v_dual.resize(n, 0.0);

    let req = max_product_transversal_scratch_req(n, nnz);
    if !MemStack::new(&mut work.scratch).can_hold(req) {
        work.scratch = MemBuffer::new(req);
    }

    let structural_rank = max_product_transversal_with_duals_into::<T, T::Real, I>(
        view,
        &mut work.row_match,
        &mut work.col_match,
        &mut work.row_scale,
        &mut work.col_scale,
        &mut work.u_dual,
        &mut work.v_dual,
        MemStack::new(&mut work.scratch),
    )?;

    complete_matching_permutations(
        &work.row_match,
        &work.col_match,
        &mut work.row_perm,
        &mut work.col_perm,
    );

    Ok(Mc64Matching {
        row_perm: &work.row_perm,
        col_perm: &work.col_perm,
        row_scale: &work.row_scale,
        col_scale: &work.col_scale,
        u: &work.u_dual,
        v: &work.v_dual,
        structural_rank,
    })
}
