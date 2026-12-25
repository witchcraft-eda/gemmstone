//! Union-pattern Block Upper-Triangular Form (`BTF`) generalized Schur (`QZ`) solver
//! (`A x = λ B x`) for sparse and dense matrix pencils.
//!
//! Decomposing the union sparsity graph `A ∪ B` via [`crate::lu::btf_decompose`] isolates
//! irreducible diagonal blocks prior to dense `QZ`, preserving exact multiplicities of repeated
//! cascaded stages and reducing `O(N³)` dense QZ work to `Σ O(m_b³)` across blocks.
use crate::compressed::{CompressedPattern, CompressedView, Major};
use crate::index::SparseIndex;
use crate::lu::btf::btf_decompose;
use gemmstone_core::equilibrate::checked_div_field;
use gemmstone_core::{
    Complex, Executor, Float, KernelReal, KernelScalar, Magnitude, MatrixView, MemBuffer, MemStack,
    One, Scaled, SolveError, StackReq, Zero,
};
use gemmstone_dense::{
    GemmScalar, GeneralizedSchurWorkspace, LuWorkspace, Mat, QzOptions, matrix_norm_1,
};

type EigPair<R> = (Complex<R>, R);

/// Configuration for [`btf_qz`] and [`btf_qz_dense`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BtfQzOptions {
    /// Apply exact power-of-two Ward pencil balancing on each irreducible diagonal block
    /// (`true` by default).
    pub balance: bool,
    /// Check purely algebraic blocks (`B_blk == 0`) via `Lu` + `rcond` and reject indeterminate
    /// `(0, 0)` generalized eigenvalue pairs as [`SolveError::singular`] (`true` by default).
    pub singular_block_check: bool,
}

impl Default for BtfQzOptions {
    fn default() -> Self {
        Self {
            balance: true,
            singular_block_check: true,
        }
    }
}

impl BtfQzOptions {
    /// Return a copy with two-sided power-of-two block balancing enabled or disabled.
    #[inline]
    pub fn with_balance(mut self, balance: bool) -> Self {
        self.balance = balance;
        self
    }

    /// Return a copy with singular/indeterminate block validation enabled or disabled.
    #[inline]
    pub fn with_singular_block_check(mut self, enable: bool) -> Self {
        self.singular_block_check = enable;
        self
    }
}

/// Output of [`btf_qz`] and [`btf_qz_dense`].
#[derive(Clone, Debug, PartialEq)]
pub struct BtfQzResult<R: KernelReal> {
    /// Homogeneous generalized eigenvalue pairs `(alpha, beta)` (`beta >= 0`) collected across
    /// all irreducible BTF diagonal blocks (`lambda = alpha / beta` when `beta > 0`, infinite
    /// when `beta == 0 && alpha != 0`).
    pub eigenvalues: Vec<(Complex<R>, R)>,
    /// Dimensions `m_b` of each irreducible BTF diagonal block in decomposition order.
    pub block_sizes: Vec<usize>,
    /// Structural rank of the union sparsity graph `A ∪ B`.
    pub structural_rank: usize,
}

impl<R: KernelReal> BtfQzResult<R> {
    /// Number of irreducible BTF diagonal blocks solved.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.block_sizes.len()
    }

    /// Largest irreducible diagonal block dimension (`0` for an empty pencil).
    #[inline]
    pub fn max_block_size(&self) -> usize {
        self.block_sizes.iter().copied().max().unwrap_or(0)
    }

    /// Return all finite generalized eigenvalues `λ = α / β` satisfying
    /// `β > max(beta_rtol, 0) × max_j β_j`.
    pub fn finite_eigenvalues(&self, beta_rtol: R) -> Vec<Complex<R>> {
        let mut max_beta = R::ZERO;
        for &(_, beta) in &self.eigenvalues {
            if beta > max_beta {
                max_beta = beta;
            }
        }
        let threshold = Scaled::new(beta_rtol.max(R::ZERO)).product(Scaled::new(max_beta));
        self.eigenvalues
            .iter()
            .filter(move |&&(_, beta)| {
                max_beta > R::ZERO
                    && beta > R::ZERO
                    && Scaled::new(beta).abs_greater_than(threshold)
            })
            .map(|&(alpha, beta)| {
                Complex::from_cartesian(
                    KernelScalar::div_fast(alpha.re, beta),
                    KernelScalar::div_fast(alpha.im, beta),
                )
            })
            .collect()
    }
}

/// Compute generalized eigenvalues of a sparse square pencil `A x = λ B x` by decomposing the
/// union sparsity pattern `A ∪ B` into Block Upper-Triangular Form and solving each irreducible
/// diagonal block with balanced dense `QZ`.
///
/// Accepts CSC or CSR inputs (including mixed orientations between `a` and `b`).
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, either matrix is non-square, `a` and `b`
/// have mismatched dimensions, any entry is non-finite, the union pencil is structurally or
/// numerically singular/indeterminate, or dense `QZ` fails to converge or overflows.
pub fn btf_qz<T, I>(
    a: CompressedView<'_, T, I>,
    b: CompressedView<'_, T, I>,
    options: BtfQzOptions,
    exec: Executor<'_>,
) -> Result<BtfQzResult<T::Real>, SolveError>
where
    T: KernelScalar + GemmScalar,
    I: SparseIndex,
{
    exec.check_cancelled()?;
    if a.nrows() != a.ncols() || b.nrows() != b.ncols() {
        return Err(SolveError::NonSquare);
    }
    if a.shape() != b.shape() {
        return Err(SolveError::DimensionMismatch {
            expected: a.shape(),
            actual: b.shape(),
        });
    }
    let n = a.nrows();
    if n == 0 {
        return Ok(BtfQzResult {
            eigenvalues: Vec::new(),
            block_sizes: Vec::new(),
            structural_rank: 0,
        });
    }

    // 1. Validate finiteness and build CSC union sparsity pattern of nonzero entries in `A ∪ B`.
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    for view in [a, b] {
        match view.major() {
            Major::Col => {
                for (c, col_vec) in col_rows.iter_mut().enumerate() {
                    let (rows, vals) = view.lane(c);
                    for (&r_i, &v) in rows.iter().zip(vals) {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        if v != T::ZERO {
                            col_vec.push(r_i.to_usize());
                        }
                    }
                }
            }
            Major::Row => {
                for r in 0..n {
                    let (cols, vals) = view.lane(r);
                    for (&c_i, &v) in cols.iter().zip(vals) {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        if v != T::ZERO {
                            col_rows[c_i.to_usize()].push(r);
                        }
                    }
                }
            }
        }
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    ptrs.push(0usize);
    for rows in &mut col_rows {
        rows.sort_unstable();
        rows.dedup();
        indices.extend_from_slice(rows);
        ptrs.push(indices.len());
    }
    let pattern = CompressedPattern::new(Major::Col, n, n, ptrs, indices)?;
    let btf = btf_decompose(&pattern)?;
    if btf.structural_rank < n {
        return Err(SolveError::singular(btf.structural_rank));
    }

    let num_blocks = btf.num_blocks();
    let mut block_of = vec![0usize; n];
    let mut local_of = vec![0usize; n];
    let mut block_sizes = Vec::with_capacity(num_blocks);
    for blk in 0..num_blocks {
        let start = btf.block_offsets[blk];
        let end = btf.block_offsets[blk + 1];
        block_sizes.push(end - start);
        for k in start..end {
            block_of[k] = blk;
            local_of[k] = k - start;
        }
    }

    let mut inv_row = vec![0usize; n];
    let mut inv_col = vec![0usize; n];
    for (k, &orig_r) in btf.row_perm.iter().enumerate() {
        inv_row[orig_r] = k;
    }
    for (k, &orig_c) in btf.col_perm.iter().enumerate() {
        inv_col[orig_c] = k;
    }

    // Collect only diagonal-block entries `(local_r, local_c, val)` per block.
    let mut block_a_entries: Vec<Vec<(usize, usize, T)>> = vec![Vec::new(); num_blocks];
    let mut block_b_entries: Vec<Vec<(usize, usize, T)>> = vec![Vec::new(); num_blocks];
    collect_sparse_block_entries(
        a,
        &inv_row,
        &inv_col,
        &block_of,
        &local_of,
        &mut block_a_entries,
    );
    collect_sparse_block_entries(
        b,
        &inv_row,
        &inv_col,
        &block_of,
        &local_of,
        &mut block_b_entries,
    );

    let nontrivial_blocks = block_sizes.iter().filter(|&&m| m > 1).count();
    let use_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && nontrivial_blocks >= 2
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

    let eigenvalues = if use_parallel {
        let mut block_eigs: Vec<Vec<EigPair<T::Real>>> = vec![Vec::new(); num_blocks];
        par_solve_btf_blocks(
            &block_sizes,
            0,
            &mut block_eigs,
            exec,
            MemStack::new(&mut []),
            &|blk_range, out_slice, lane_exec| {
                let mut qz_ws = GeneralizedSchurWorkspace::<T>::new();
                let mut lu_ws = LuWorkspace::<T>::new();
                let mut buf = MemBuffer::new(StackReq::EMPTY);

                for (local_idx, blk) in blk_range.enumerate() {
                    lane_exec.check_cancelled()?;
                    let start = btf.block_offsets[blk];
                    let m = block_sizes[blk];
                    let dst = &mut out_slice[local_idx];

                    if m == 1 {
                        let alpha = block_a_entries[blk].first().map_or(T::ZERO, |&(_, _, v)| v);
                        let beta = block_b_entries[blk].first().map_or(T::ZERO, |&(_, _, v)| v);
                        dst.push(solve_singleton_pair(alpha, beta, start)?);
                        continue;
                    }

                    let mut blk_a = Mat::<T>::zeros(m, m);
                    let mut blk_b = Mat::<T>::zeros(m, m);

                    for &(r, c, v) in &block_a_entries[blk] {
                        blk_a[(r, c)] = v;
                    }

                    for &(r, c, v) in &block_b_entries[blk] {
                        blk_b[(r, c)] = v;
                    }

                    solve_irreducible_block(
                        blk_a.view(),
                        blk_b.view(),
                        start,
                        options,
                        lane_exec,
                        &mut qz_ws,
                        &mut lu_ws,
                        &mut buf,
                        dst,
                    )?;
                }

                Ok(())
            },
        )?;

        let mut merged = Vec::with_capacity(n);

        for eigs in block_eigs {
            merged.extend(eigs);
        }

        merged
    } else {
        let mut merged = Vec::with_capacity(n);
        let mut qz_ws = GeneralizedSchurWorkspace::<T>::new();
        let mut lu_ws = LuWorkspace::<T>::new();
        let mut buf = MemBuffer::new(StackReq::EMPTY);

        for blk in 0..num_blocks {
            exec.check_cancelled()?;
            let start = btf.block_offsets[blk];
            let m = block_sizes[blk];

            if m == 1 {
                let alpha = block_a_entries[blk].first().map_or(T::ZERO, |&(_, _, v)| v);
                let beta = block_b_entries[blk].first().map_or(T::ZERO, |&(_, _, v)| v);
                merged.push(solve_singleton_pair(alpha, beta, start)?);
                continue;
            }

            let mut blk_a = Mat::<T>::zeros(m, m);
            let mut blk_b = Mat::<T>::zeros(m, m);

            for &(r, c, v) in &block_a_entries[blk] {
                blk_a[(r, c)] = v;
            }

            for &(r, c, v) in &block_b_entries[blk] {
                blk_b[(r, c)] = v;
            }

            solve_irreducible_block(
                blk_a.view(),
                blk_b.view(),
                start,
                options,
                exec,
                &mut qz_ws,
                &mut lu_ws,
                &mut buf,
                &mut merged,
            )?;
        }

        merged
    };

    Ok(BtfQzResult {
        eigenvalues,
        block_sizes,
        structural_rank: btf.structural_rank,
    })
}

/// Compute generalized eigenvalues of a dense square pencil `A x = λ B x` by extracting the
/// union sparsity pattern of nonzero entries in `(A, B)`, decomposing into BTF blocks, and
/// solving each irreducible diagonal block with balanced dense `QZ`.
///
/// # Errors
///
/// Returns [`SolveError`] if execution is cancelled, either matrix is non-square, `a` and `b`
/// have mismatched dimensions, any entry is non-finite, the union pencil is structurally or
/// numerically singular/indeterminate, or dense `QZ` fails to converge or overflows.
pub fn btf_qz_dense<T: KernelScalar + GemmScalar>(
    a: MatrixView<'_, T>,
    b: MatrixView<'_, T>,
    options: BtfQzOptions,
    exec: Executor<'_>,
) -> Result<BtfQzResult<T::Real>, SolveError> {
    exec.check_cancelled()?;
    if a.nrows() != a.ncols() || b.nrows() != b.ncols() {
        return Err(SolveError::NonSquare);
    }
    if a.shape() != b.shape() {
        return Err(SolveError::DimensionMismatch {
            expected: a.shape(),
            actual: b.shape(),
        });
    }
    let n = a.nrows();
    if n == 0 {
        return Ok(BtfQzResult {
            eigenvalues: Vec::new(),
            block_sizes: Vec::new(),
            structural_rank: 0,
        });
    }

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    ptrs.push(0usize);
    for col in 0..n {
        for row in 0..n {
            let va = a[(row, col)];
            let vb = b[(row, col)];
            if !va.is_finite() || !vb.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if va != T::ZERO || vb != T::ZERO {
                indices.push(row);
            }
        }
        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Col, n, n, ptrs, indices)?;
    let btf = btf_decompose(&pattern)?;
    if btf.structural_rank < n {
        return Err(SolveError::singular(btf.structural_rank));
    }

    let num_blocks = btf.num_blocks();
    let block_sizes: Vec<usize> = (0..num_blocks)
        .map(|blk| btf.block_offsets[blk + 1] - btf.block_offsets[blk])
        .collect();
    let nontrivial_blocks = block_sizes.iter().filter(|&&m| m > 1).count();
    let use_parallel = exec.lanes() > 1
        && !exec.is_in_parallel_scope()
        && nontrivial_blocks >= 2
        && exec.fission_scratch_req(StackReq::EMPTY).size_bytes() == 0;

    let eigenvalues = if use_parallel {
        let mut block_eigs: Vec<Vec<EigPair<T::Real>>> = vec![Vec::new(); num_blocks];
        par_solve_btf_blocks(
            &block_sizes,
            0,
            &mut block_eigs,
            exec,
            MemStack::new(&mut []),
            &|blk_range, out_slice, lane_exec| {
                let mut qz_ws = GeneralizedSchurWorkspace::<T>::new();
                let mut lu_ws = LuWorkspace::<T>::new();
                let mut buf = MemBuffer::new(StackReq::EMPTY);

                for (local_idx, blk) in blk_range.enumerate() {
                    lane_exec.check_cancelled()?;
                    let start = btf.block_offsets[blk];
                    let m = block_sizes[blk];
                    let dst = &mut out_slice[local_idx];

                    if m == 1 {
                        let orig_r = btf.row_perm[start];
                        let orig_c = btf.col_perm[start];
                        dst.push(solve_singleton_pair(
                            a[(orig_r, orig_c)],
                            b[(orig_r, orig_c)],
                            start,
                        )?);
                        continue;
                    }

                    let mut blk_a = Mat::<T>::zeros(m, m);
                    let mut blk_b = Mat::<T>::zeros(m, m);

                    for lr in 0..m {
                        let orig_r = btf.row_perm[start + lr];

                        for lc in 0..m {
                            let orig_c = btf.col_perm[start + lc];
                            blk_a[(lr, lc)] = a[(orig_r, orig_c)];
                            blk_b[(lr, lc)] = b[(orig_r, orig_c)];
                        }
                    }

                    solve_irreducible_block(
                        blk_a.view(),
                        blk_b.view(),
                        start,
                        options,
                        lane_exec,
                        &mut qz_ws,
                        &mut lu_ws,
                        &mut buf,
                        dst,
                    )?;
                }

                Ok(())
            },
        )?;

        let mut merged = Vec::with_capacity(n);

        for eigs in block_eigs {
            merged.extend(eigs);
        }

        merged
    } else {
        let mut merged = Vec::with_capacity(n);
        let mut qz_ws = GeneralizedSchurWorkspace::<T>::new();
        let mut lu_ws = LuWorkspace::<T>::new();
        let mut buf = MemBuffer::new(StackReq::EMPTY);

        for blk in 0..num_blocks {
            exec.check_cancelled()?;
            let start = btf.block_offsets[blk];
            let m = block_sizes[blk];

            if m == 1 {
                let orig_r = btf.row_perm[start];
                let orig_c = btf.col_perm[start];
                merged.push(solve_singleton_pair(
                    a[(orig_r, orig_c)],
                    b[(orig_r, orig_c)],
                    start,
                )?);
                continue;
            }

            let mut blk_a = Mat::<T>::zeros(m, m);
            let mut blk_b = Mat::<T>::zeros(m, m);

            for lr in 0..m {
                let orig_r = btf.row_perm[start + lr];

                for lc in 0..m {
                    let orig_c = btf.col_perm[start + lc];
                    blk_a[(lr, lc)] = a[(orig_r, orig_c)];
                    blk_b[(lr, lc)] = b[(orig_r, orig_c)];
                }
            }

            solve_irreducible_block(
                blk_a.view(),
                blk_b.view(),
                start,
                options,
                exec,
                &mut qz_ws,
                &mut lu_ws,
                &mut buf,
                &mut merged,
            )?;
        }

        merged
    };

    Ok(BtfQzResult {
        eigenvalues,
        block_sizes,
        structural_rank: btf.structural_rank,
    })
}

/// Deterministic `m³`-weighted binary-fission parallel execution across independent BTF blocks.
fn par_solve_btf_blocks<R, F>(
    block_sizes: &[usize],
    base_blk: usize,
    out: &mut [Vec<EigPair<R>>],
    exec: Executor<'_>,
    stack: &mut MemStack,
    f: &F,
) -> Result<(), SolveError>
where
    R: KernelReal,
    F: Fn(std::ops::Range<usize>, &mut [Vec<EigPair<R>>], Executor<'_>) -> Result<(), SolveError>
        + Sync,
{
    let count = out.len();
    let end_blk = base_blk + count;

    if exec.lanes() <= 1 || count <= 1 {
        return f(base_blk..end_blk, out, exec);
    }

    let weights = &block_sizes[base_blk..end_blk];
    let total_work: u128 = weights
        .iter()
        .map(|&m| {
            let mu = m as u128;
            mu * mu * mu
        })
        .sum();
    let left_lanes = exec.lanes() / 2;
    let target = (total_work * left_lanes as u128) / exec.lanes() as u128;
    let mut acc = 0u128;
    let mut mid = 1usize;

    for (idx, &m) in weights.iter().enumerate().take(count - 1) {
        let mu = m as u128;
        acc += mu * mu * mu;
        mid = idx + 1;

        if acc >= target {
            break;
        }
    }

    let (out_lo, out_hi) = out.split_at_mut(mid);
    let (rl, rr) = exec.join(
        stack,
        |le, ls| par_solve_btf_blocks(block_sizes, base_blk, out_lo, le, ls, f),
        |re, rs| par_solve_btf_blocks(block_sizes, base_blk + mid, out_hi, re, rs, f),
    );
    rl?;
    rr
}

fn collect_sparse_block_entries<T: KernelScalar, I: SparseIndex>(
    view: CompressedView<'_, T, I>,
    inv_row: &[usize],
    inv_col: &[usize],
    block_of: &[usize],
    local_of: &[usize],
    out: &mut [Vec<(usize, usize, T)>],
) {
    match view.major() {
        Major::Col => {
            for (c, &pc) in inv_col.iter().enumerate() {
                let bc = block_of[pc];
                let lc = local_of[pc];
                let (rows, vals) = view.lane(c);
                for (&r_i, &v) in rows.iter().zip(vals) {
                    if v == T::ZERO {
                        continue;
                    }
                    let pr = inv_row[r_i.to_usize()];
                    if block_of[pr] == bc {
                        out[bc].push((local_of[pr], lc, v));
                    }
                }
            }
        }
        Major::Row => {
            for (r, &pr) in inv_row.iter().enumerate() {
                let br = block_of[pr];
                let lr = local_of[pr];
                let (cols, vals) = view.lane(r);
                for (&c_i, &v) in cols.iter().zip(vals) {
                    if v == T::ZERO {
                        continue;
                    }
                    let pc = inv_col[c_i.to_usize()];
                    if block_of[pc] == br {
                        out[br].push((lr, local_of[pc], v));
                    }
                }
            }
        }
    }
}

fn solve_singleton_pair<T: KernelScalar>(
    alpha: T,
    beta: T,
    pivot_idx: usize,
) -> Result<(Complex<T::Real>, T::Real), SolveError> {
    let beta_mag = beta.abs();
    if beta_mag == T::Real::ZERO {
        if alpha == T::ZERO {
            return Err(SolveError::singular(pivot_idx));
        }
        return Ok((
            Complex::from_cartesian(alpha.real(), alpha.imag()),
            T::Real::ZERO,
        ));
    }
    let phase = checked_div_field(beta.conj(), T::from_real(beta_mag))?;
    let alpha_rot = alpha * phase;
    if !alpha_rot.is_finite() {
        return Err(SolveError::OutOfRange);
    }
    Ok((
        Complex::from_cartesian(alpha_rot.real(), alpha_rot.imag()),
        beta_mag,
    ))
}

#[allow(clippy::too_many_arguments)]
fn solve_irreducible_block<T: KernelScalar + GemmScalar>(
    blk_a: MatrixView<'_, T>,
    blk_b: MatrixView<'_, T>,
    block_start: usize,
    options: BtfQzOptions,
    exec: Executor<'_>,
    qz_ws: &mut GeneralizedSchurWorkspace<T>,
    lu_ws: &mut LuWorkspace<T>,
    buf: &mut MemBuffer,
    eigenvalues: &mut Vec<(Complex<T::Real>, T::Real)>,
) -> Result<(), SolveError> {
    let m = blk_a.nrows();
    let mut a_max = T::Real::ZERO;
    let mut b_max = T::Real::ZERO;
    for i in 0..m {
        for j in 0..m {
            let aa = blk_a[(i, j)].abs();
            if aa > a_max {
                a_max = aa;
            }
            let ab = blk_b[(i, j)].abs();
            if ab > b_max {
                b_max = ab;
            }
        }
    }

    if b_max == T::Real::ZERO {
        if a_max == T::Real::ZERO {
            return Err(SolveError::singular(block_start));
        }
        if options.singular_block_check {
            let a_norm1 = matrix_norm_1(blk_a)?;
            let lu = lu_ws
                .factor(blk_a, (exec, &mut *buf))
                .map_err(|_| SolveError::singular(block_start))?;
            let rcond = lu.estimate_rcond_1(a_norm1, exec, &mut *buf)?;
            let tol = T::Real::from_f64(64.0 * m as f64) * T::Real::EPSILON;
            if rcond <= tol {
                return Err(SolveError::singular(block_start));
            }
        }
        for _ in 0..m {
            eigenvalues.push((
                Complex::from_cartesian(T::Real::ONE, T::Real::ZERO),
                T::Real::ZERO,
            ));
        }
        return Ok(());
    }

    let qz = qz_ws.compute_with_options(
        blk_a,
        blk_b,
        QzOptions::default().balance(options.balance),
        (exec, &mut *buf),
    )?;

    if options.singular_block_check {
        let mut s_max = T::Real::ZERO;
        let mut t_max = T::Real::ZERO;
        for i in 0..m {
            for j in 0..m {
                let asv = qz.s()[(i, j)].abs();
                if asv > s_max {
                    s_max = asv;
                }
                let atv = qz.t()[(i, j)].abs();
                if atv > t_max {
                    t_max = atv;
                }
            }
        }
        let max_beta = qz
            .eigenvalues()
            .iter()
            .map(|&(_, beta)| beta)
            .fold(T::Real::ZERO, |acc, v| if v > acc { v } else { acc });
        let eps_m = T::Real::from_f64(256.0 * m as f64) * T::Real::EPSILON;
        let alpha_tol = eps_m * s_max;
        let beta_tol = eps_m * if t_max > max_beta { t_max } else { max_beta };
        for &(alpha, beta) in qz.eigenvalues() {
            if beta <= beta_tol && alpha.abs() <= alpha_tol {
                return Err(SolveError::singular(block_start));
            }
        }
    }

    eigenvalues.extend_from_slice(qz.eigenvalues());
    Ok(())
}
