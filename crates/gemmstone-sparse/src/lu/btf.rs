//! Block Triangular Form (BTF) and `MC64`-style weighted maximum-product transversal:
//! - [`max_transversal`]: structural (`0/1`) maximum transversal via Duff's cheap assignment + DFS.
//! - [`max_product_transversal`]: value-aware weighted maximum-product matching and positive dual
//!   row/column scaling (`MC64` / Duff–Koster shortest augmenting path).
//! - [`btf_decompose`]: maximum transversal followed by iterative Tarjan strongly connected
//!   components producing block upper triangular `P * A * Q`.
use crate::compressed::{CompressedView, Major};
use crate::{CompressedPattern, Scratch, SparseIndex};
use gemmstone_core::Float;
use gemmstone_core::SolveError;
use gemmstone_core::scaled::scale_pow2;
use gemmstone_core::{KernelReal, KernelScalar, MemBuffer, MemStack, One, StackReq};

const UNMATCHED: usize = usize::MAX;

/// Value-aware maximum-product bipartite matching and dual equilibration factors (`MC64`).
///
/// For an `n × n` matrix `A`:
/// - `row_match[i] == j` and `col_match[j] == i` iff entry `(i, j)` is matched (`usize::MAX` if unmatched).
/// - `structural_rank` is the cardinality of the maximum nonzero matching (`== n` when nonsingular).
/// - `row_scale` (`rᵢ > 0`) and `col_scale` (`sⱼ > 0`) are finite positive dual scaling factors
///   satisfying `|rᵢ Aᵢⱼ sⱼ| ≤ 1 + O(ε)` on all entries and
///   `|rᵢ Aᵢⱼ sⱼ| = 1 + O(ε)` on matched entries for full-rank matrices.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedTransversal<R: KernelReal> {
    /// Matched column per row, or `usize::MAX` for an unmatched row.
    pub row_match: Vec<usize>,
    /// Matched row per column, or `usize::MAX` for an unmatched column.
    pub col_match: Vec<usize>,
    /// Number of matched nonzero entries.
    pub structural_rank: usize,
    /// Positive multipliers applied to the original rows.
    pub row_scale: Vec<R>,
    /// Positive multipliers applied to the original columns.
    pub col_scale: Vec<R>,
}

/// Block Upper Triangular decomposition `P * A * Q` with block partition `block_offsets`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BtfDecomposition {
    /// `row_perm[k]` is the original row placed at BTF position `k`.
    pub row_perm: Vec<usize>,
    /// `col_perm[k]` is the original column placed at BTF position `k`.
    pub col_perm: Vec<usize>,
    /// Block boundaries (`len = num_blocks + 1`, `block_offsets[0] == 0`, `block_offsets[last] == n`).
    /// Block `b` covers BTF indices `block_offsets[b]..block_offsets[b + 1]`.
    pub block_offsets: Vec<usize>,
    /// Number of matched entries in the maximum transversal (`== n` iff structurally nonsingular).
    pub structural_rank: usize,
    /// Count of `1 × 1` singleton blocks (solved directly by scalar division without LU).
    pub num_singletons: usize,
    /// Original row indices left unmatched by the maximum transversal (empty when full rank).
    pub unmatched_rows: Vec<usize>,
    /// Original column indices left unmatched by the maximum transversal (empty when full rank).
    pub unmatched_cols: Vec<usize>,
}

impl BtfDecomposition {
    /// Number of diagonal blocks, including singletons.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.block_offsets.len().saturating_sub(1)
    }

    /// Order of the largest diagonal block, or zero for an empty matrix.
    #[inline]
    pub fn max_block_size(&self) -> usize {
        self.block_offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .max()
            .unwrap_or(0)
    }
}

pub(crate) fn transversal_scratch_req(n: usize) -> StackReq {
    if n == 0 {
        StackReq::EMPTY
    } else {
        let idx = StackReq::new::<usize>(n);
        idx.and(idx).and(idx).and(idx).and(idx)
    }
}

fn tarjan_scratch_req(n: usize) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    let idx = StackReq::new::<usize>(n);
    idx.and(idx)
        .and(idx)
        .and(idx)
        .and(idx)
        .and(StackReq::new::<bool>(n))
}

pub(crate) fn btf_scratch_req(n: usize) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    let idx = StackReq::new::<usize>(n);
    idx.and(idx)
        .and(transversal_scratch_req(n).or(tarjan_scratch_req(n)))
}

/// Scratch memory required by [`max_product_transversal_with_scratch`] for an `n × n` matrix
/// with `nnz` structural entries (`CSC` or `CSR`).
pub fn max_product_transversal_scratch_req(n: usize, nnz: usize) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    let ptr_req = StackReq::new::<usize>(n + 1);
    let edge_idx = StackReq::new::<usize>(nnz);
    let edge_cost = StackReq::new::<f64>(nnz);
    let f_n = StackReq::new::<f64>(n);
    let i32_n = StackReq::new::<i32>(n);
    let idx_n = StackReq::new::<usize>(n);

    // Extracted nonzero column graph + column maxima + ordering
    let graph_req = ptr_req
        .and(edge_idx)
        .and(edge_cost)
        .and(f_n)
        .and(i32_n)
        .and(idx_n)
        .and(idx_n);
    // Dual potentials (u, v) + Dijkstra shortest-path + indexed binary min-heap
    let sap_req = f_n
        .and(f_n)
        .and(f_n)
        .and(f_n)
        .and(idx_n)
        .and(idx_n)
        .and(idx_n)
        .and(idx_n)
        .and(idx_n)
        .and(idx_n)
        .and(idx_n);
    graph_req.and(sap_req)
}

pub(crate) fn btf_weighted_scratch_req(n: usize, nnz: usize) -> StackReq {
    if n == 0 {
        return StackReq::EMPTY;
    }
    let idx = StackReq::new::<usize>(n);
    let scales = StackReq::new::<f64>(n).and(StackReq::new::<f64>(n));
    let matching_phase = scales.and(max_product_transversal_scratch_req(n, nnz));
    idx.and(idx).and(
        matching_phase
            .or(transversal_scratch_req(n))
            .or(tarjan_scratch_req(n)),
    )
}

/// Decompose a strictly positive finite `f64` into `(frac, exp2)` with `frac in [1.0, 2.0)`
/// and `x == frac * 2^exp2` (subnormal-safe down to `5e-324`).
#[inline]
fn decompose_pos_f64(x: f64) -> (f64, i32) {
    debug_assert!(x > 0.0 && x.is_finite());
    let bits = x.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    if exp_bits == 0 {
        // Multiply subnormal by 2^64 so its IEEE-754 biased exponent is strictly normal.
        let norm = x * 18_446_744_073_709_551_616.0;
        let nb = norm.to_bits();
        let ne = ((nb >> 52) & 0x7ff) as i32;
        let frac = f64::from_bits((nb & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));
        (frac, ne - 1023 - 64)
    } else {
        let frac = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));
        (frac, exp_bits - 1023)
    }
}

/// Decompose `|v|` for any finite `KernelScalar` scalar into `Some((frac, exp2))` with `frac in [1.0, 2.0)`
/// without underflowing subnormals (`1e-315`) or overflowing near-`MAX` complex magnitudes.
#[inline]
fn decompose_abs_field<T: KernelScalar>(v: T) -> Option<(f64, i32)> {
    if v == T::ZERO {
        return None;
    }
    let ar = v.real().to_f64().abs();
    let ai = v.imag().to_f64().abs();
    if ai == 0.0 {
        if ar == 0.0 {
            None
        } else {
            Some(decompose_pos_f64(ar))
        }
    } else if ar == 0.0 {
        Some(decompose_pos_f64(ai))
    } else {
        let (_, em) = decompose_pos_f64(ar.max(ai));
        let ar_s = scale_pow2(ar, -em);
        let ai_s = scale_pow2(ai, -em);
        let h = ar_s.hypot(ai_s);
        let (hf, he) = decompose_pos_f64(h);
        Some((hf, em + he))
    }
}

#[inline]
fn mag_gt(f1: f64, e1: i32, f2: f64, e2: i32) -> bool {
    if f1 == 0.0 {
        return false;
    }
    if f2 == 0.0 {
        return true;
    }
    e1 > e2 || (e1 == e2 && f1 > f2)
}

/// Compute `c = ln(max_frac × 2^max_exp) − ln(frac × 2^exp) ≥ 0`
/// without catastrophic cancellation across power-of-two boundaries or subnormal exponents.
#[inline]
fn log_ratio_cost(max_frac: f64, max_exp: i32, frac: f64, exp: i32) -> f64 {
    let de = max_exp - exp;
    if de <= 0 {
        if de == 0 && frac < max_frac {
            (max_frac / frac).ln().max(0.0)
        } else {
            0.0
        }
    } else if de == 1 {
        (2.0 * max_frac / frac).ln().max(0.0)
    } else {
        ((max_frac / frac).ln() + (de as f64) * std::f64::consts::LN_2).max(0.0)
    }
}

/// Range-reduced evaluation of `exp(x) / (denom_frac × 2^denom_exp)`
/// clamped safely within the finite normal positive range `[R::MIN_POSITIVE, R::MAX]`.
#[inline]
fn exp_div_clamped<R: KernelReal>(x: f64, denom_frac: f64, denom_exp: i32) -> R {
    const LN2_HI: f64 = 0.693_147_167_563_438_4;
    const LN2_LO: f64 = 1.299_650_689_388_988_9e-8;

    let min_pos = R::MIN_POSITIVE.to_f64();
    let max_val = R::MAX.to_f64();
    if !x.is_finite() {
        return if x.is_sign_negative() {
            R::MIN_POSITIVE
        } else {
            R::MAX
        };
    }
    if x < -1600.0 {
        return R::MIN_POSITIVE;
    }
    if x > 1600.0 {
        return R::MAX;
    }
    let k_f = (x * std::f64::consts::LOG2_E).round();
    let rem = (-k_f).mul_add(LN2_LO, (-k_f).mul_add(LN2_HI, x));
    let base = rem.exp() / denom_frac;
    let total_exp = (k_f as i32).saturating_sub(denom_exp);
    let val = scale_pow2(base, total_exp);
    if !val.is_finite() || val >= max_val {
        R::MAX
    } else if val <= min_pos {
        R::MIN_POSITIVE
    } else {
        R::from_f64(val).max(R::MIN_POSITIVE).min(R::MAX)
    }
}

#[inline]
fn heap_sift_up(heap_rows: &mut [usize], heap_pos: &mut [usize], d_row: &[f64], mut idx: usize) {
    let row = heap_rows[idx];
    let dist = d_row[row];
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        let p_row = heap_rows[parent];
        let p_dist = d_row[p_row];
        if dist < p_dist || (dist == p_dist && row < p_row) {
            heap_rows[idx] = p_row;
            heap_pos[p_row] = idx;
            idx = parent;
        } else {
            break;
        }
    }
    heap_rows[idx] = row;
    heap_pos[row] = idx;
}

#[inline]
fn heap_sift_down(
    heap_rows: &mut [usize],
    heap_pos: &mut [usize],
    d_row: &[f64],
    heap_len: usize,
    mut idx: usize,
) {
    let row = heap_rows[idx];
    let dist = d_row[row];
    loop {
        let left = 2 * idx + 1;
        if left >= heap_len {
            break;
        }
        let right = left + 1;
        let mut best = left;
        let l_row = heap_rows[left];
        let mut best_row = l_row;
        let mut best_dist = d_row[l_row];
        if right < heap_len {
            let r_row = heap_rows[right];
            let r_dist = d_row[r_row];
            if r_dist < best_dist || (r_dist == best_dist && r_row < best_row) {
                best = right;
                best_row = r_row;
                best_dist = r_dist;
            }
        }
        if best_dist < dist || (best_dist == dist && best_row < row) {
            heap_rows[idx] = best_row;
            heap_pos[best_row] = idx;
            idx = best;
        } else {
            break;
        }
    }
    heap_rows[idx] = row;
    heap_pos[row] = idx;
}

#[inline]
fn heap_push_or_decrease(
    heap_rows: &mut [usize],
    heap_pos: &mut [usize],
    heap_len: &mut usize,
    d_row: &[f64],
    row: usize,
) {
    let pos = heap_pos[row];
    if pos == UNMATCHED {
        let idx = *heap_len;
        heap_rows[idx] = row;
        heap_pos[row] = idx;
        *heap_len = idx + 1;
        heap_sift_up(heap_rows, heap_pos, d_row, idx);
    } else {
        heap_sift_up(heap_rows, heap_pos, d_row, pos);
    }
}

#[inline]
fn heap_pop_min(
    heap_rows: &mut [usize],
    heap_pos: &mut [usize],
    heap_len: &mut usize,
    d_row: &[f64],
) -> Option<usize> {
    if *heap_len == 0 {
        return None;
    }
    let min_row = heap_rows[0];
    heap_pos[min_row] = UNMATCHED;
    *heap_len -= 1;
    if *heap_len > 0 {
        let last_row = heap_rows[*heap_len];
        heap_rows[0] = last_row;
        heap_pos[last_row] = 0;
        heap_sift_down(heap_rows, heap_pos, d_row, *heap_len, 0);
    }
    Some(min_row)
}

/// Compute value-aware maximum-product bipartite matching and positive dual equilibration
/// factors (`MC64` / Duff–Koster shortest augmenting path) on a square `CSC` or `CSR` view.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, or [`SolveError::NonFinite`] if any
/// matrix entry is NaN or infinite.
pub fn max_product_transversal<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
) -> Result<WeightedTransversal<T::Real>, SolveError> {
    max_product_transversal_with_scratch(mat, &mut MemBuffer::new(StackReq::EMPTY))
}

/// Compute value-aware maximum-product bipartite matching and positive dual equilibration
/// factors (`MC64`) using the supplied scratch for Dijkstra and dual buffers.
///
/// # Errors
///
/// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if any
/// matrix entry is NaN or infinite, or [`SolveError::InsufficientScratch`] if a fixed scratch
/// buffer is smaller than [`max_product_transversal_scratch_req`].
pub fn max_product_transversal_with_scratch<'s, T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    scratch: impl Into<gemmstone_core::Scratch<'s>>,
) -> Result<WeightedTransversal<T::Real>, SolveError> {
    if mat.nrows() != mat.ncols() {
        return Err(SolveError::NonSquare);
    }
    for &v in mat.values() {
        if !v.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }
    let n = mat.nrows();
    if n == 0 {
        return Ok(WeightedTransversal {
            row_match: Vec::new(),
            col_match: Vec::new(),
            structural_rank: 0,
            row_scale: Vec::new(),
            col_scale: Vec::new(),
        });
    }

    let req = max_product_transversal_scratch_req(n, mat.nnz());
    let mut scratch = scratch.into();
    let stack = scratch.try_as_stack(req)?;

    let mut row_match = vec![UNMATCHED; n];
    let mut col_match = vec![UNMATCHED; n];
    let mut row_scale = vec![T::Real::ONE; n];
    let mut col_scale = vec![T::Real::ONE; n];
    let structural_rank = max_product_transversal_into::<T, T::Real, I>(
        mat,
        &mut row_match,
        &mut col_match,
        Some((&mut row_scale, &mut col_scale)),
        None,
        stack,
    )?;

    Ok(WeightedTransversal {
        row_match,
        col_match,
        structural_rank,
        row_scale,
        col_scale,
    })
}

type DualScales<'a, R> = (&'a mut [R], &'a mut [R]);
type DualPotentials<'a> = (&'a mut [f64], &'a mut [f64]);

#[allow(clippy::too_many_arguments)]
pub(crate) fn max_product_transversal_with_duals_into<
    T: KernelScalar,
    R: KernelReal,
    I: SparseIndex,
>(
    mat: CompressedView<'_, T, I>,
    row_match: &mut [usize],
    col_match: &mut [usize],
    row_scale: &mut [R],
    col_scale: &mut [R],
    u_dual: &mut [f64],
    v_dual: &mut [f64],
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    max_product_transversal_into::<T, R, I>(
        mat,
        row_match,
        col_match,
        Some((row_scale, col_scale)),
        Some((u_dual, v_dual)),
        stack,
    )
}

fn max_product_transversal_into<T: KernelScalar, R: KernelReal, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    row_match: &mut [usize],
    col_match: &mut [usize],
    scales_out: Option<DualScales<'_, R>>,
    duals_out: Option<DualPotentials<'_>>,
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    let n = mat.nrows();
    if mat.ncols() != n {
        return Err(SolveError::NonSquare);
    }
    for &val in mat.values() {
        if !val.is_finite() {
            return Err(SolveError::NonFinite);
        }
    }
    row_match.fill(UNMATCHED);
    col_match.fill(UNMATCHED);
    if n == 0 {
        return Ok(0);
    }

    // Fast path for CSC matrices whose per-column maxima already lie on distinct rows
    // (`matched == n`): this is an exact globally optimal MC64 matching with zero dual
    // potentials (`u = 0, v = 0`), skipping all `O(nnz)` `ln()` calls, column sorting,
    // `exp()` calls, and Dijkstra workspace initialization.
    if mat.major() == Major::Col {
        let min_safe = R::MIN_POSITIVE.to_f64().max(1e-250) * 1e4;
        let max_safe = R::MAX.to_f64().min(1e250) * 1e-4;
        let mut fast_matched = 0usize;
        let mut all_normal = true;

        // Reborrow `scales_out` and `duals_out` mutably so we can write `col_scale`/`v_dual`
        // directly during the scan while keeping both available for the general fallback.
        let mut scales_opt = scales_out;
        let mut duals_opt = duals_out;

        for col in 0..n {
            let (rows, vals) = mat.lane(col);
            let mut best_abs = 0.0_f64;
            let mut best_row = UNMATCHED;

            for (&r_i, &val) in rows.iter().zip(vals) {
                let a = if T::IS_REAL {
                    val.real().to_f64().abs()
                } else {
                    val.abs().to_f64()
                };

                if !a.is_finite() {
                    all_normal = false;
                    break;
                }

                if a > best_abs {
                    best_abs = a;
                    best_row = r_i.to_usize();
                } else if a == best_abs && a > 0.0 && best_row != UNMATCHED {
                    let r = r_i.to_usize();

                    if row_match[best_row] != UNMATCHED && row_match[r] == UNMATCHED {
                        best_row = r;
                    }
                }
            }

            if !all_normal || best_row == UNMATCHED || row_match[best_row] != UNMATCHED {
                all_normal = false;
                break;
            }

            if best_abs < min_safe || best_abs > max_safe {
                all_normal = false;
                break;
            }

            row_match[best_row] = col;
            col_match[col] = best_row;
            fast_matched += 1;

            if let Some((_, ref mut col_scale)) = scales_opt {
                col_scale[col] = R::from_f64(1.0 / best_abs);
            }

            if let Some((_, ref mut v_dual)) = duals_opt {
                v_dual[col] = -best_abs.ln();
            }
        }

        if fast_matched == n && all_normal {
            if let Some((row_scale, _)) = scales_opt {
                row_scale.fill(R::ONE);
            }

            if let Some((u_dual, _)) = duals_opt {
                u_dual.fill(0.0);
            }

            return Ok(n);
        }

        row_match.fill(UNMATCHED);
        col_match.fill(UNMATCHED);
        return max_product_transversal_general::<T, R, I>(
            mat, row_match, col_match, scales_opt, duals_opt, stack,
        );
    }

    max_product_transversal_general::<T, R, I>(
        mat, row_match, col_match, scales_out, duals_out, stack,
    )
}

fn max_product_transversal_general<T: KernelScalar, R: KernelReal, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    row_match: &mut [usize],
    col_match: &mut [usize],
    scales_out: Option<DualScales<'_, R>>,
    duals_out: Option<DualPotentials<'_>>,
    stack: &mut MemStack,
) -> Result<usize, SolveError> {
    let n = mat.nrows();
    let nnz = mat.nnz();
    let (mut col_ptrs, stack) = stack.make_with::<usize>(n + 1, |_| 0);
    let (mut row_idx, stack) = stack.make_with::<usize>(nnz, |_| 0);
    let (mut edge_cost, stack) = stack.make_with::<f64>(nnz, |_| 0.0);
    let (mut col_max_frac, stack) = stack.make_with::<f64>(n, |_| 0.0);
    let (mut col_max_exp, stack) = stack.make_with::<i32>(n, |_| i32::MIN);
    let (mut col_counts, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut col_order, stack) = stack.make_with::<usize>(n, |c| c);

    // 1. Extract strictly nonzero entries (`|A_{i, j}| > 0`) in column-major layout and compute
    //    subnormal-safe reduced log costs `c_{i, j} = ln(max_r |A_{r, j}|) - ln |A_{i, j}| >= 0`.
    let mut non_empty_cols = 0usize;
    match mat.major() {
        Major::Col => {
            let mut nz_pos = 0usize;
            for col in 0..n {
                col_ptrs[col] = nz_pos;
                let (rows, vals) = mat.lane(col);
                let mut max_f = 0.0_f64;
                let mut max_e = i32::MIN;
                for &val in vals {
                    if let Some((f, e)) = decompose_abs_field(val)
                        && mag_gt(f, e, max_f, max_e)
                    {
                        max_f = f;
                        max_e = e;
                    }
                }
                if max_f > 0.0 {
                    non_empty_cols += 1;
                    col_max_frac[col] = max_f;
                    col_max_exp[col] = max_e;
                    for (&r_i, &val) in rows.iter().zip(vals) {
                        if let Some((f, e)) = decompose_abs_field(val) {
                            row_idx[nz_pos] = r_i.to_usize();
                            edge_cost[nz_pos] = log_ratio_cost(max_f, max_e, f, e);
                            nz_pos += 1;
                        }
                    }
                }
            }
            col_ptrs[n] = nz_pos;
        }
        Major::Row => {
            for row in 0..n {
                let (cols, vals) = mat.lane(row);
                for (&c_i, &val) in cols.iter().zip(vals) {
                    if let Some((f, e)) = decompose_abs_field(val) {
                        let c = c_i.to_usize();
                        col_counts[c] += 1;
                        if mag_gt(f, e, col_max_frac[c], col_max_exp[c]) {
                            col_max_frac[c] = f;
                            col_max_exp[c] = e;
                        }
                    }
                }
            }
            for col in 0..n {
                if col_max_frac[col] > 0.0 {
                    non_empty_cols += 1;
                }
                col_ptrs[col + 1] = col_ptrs[col] + col_counts[col];
            }
            col_counts.copy_from_slice(&col_ptrs[..n]);
            for row in 0..n {
                let (cols, vals) = mat.lane(row);
                for (&c_i, &val) in cols.iter().zip(vals) {
                    if let Some((f, e)) = decompose_abs_field(val) {
                        let c = c_i.to_usize();
                        let dst = col_counts[c];
                        row_idx[dst] = row;
                        edge_cost[dst] = log_ratio_cost(col_max_frac[c], col_max_exp[c], f, e);
                        col_counts[c] = dst + 1;
                    }
                }
            }
        }
    }

    // Order columns by descending column maximum magnitude so rank-deficient matrices prefer
    // dominant physical columns over tiny leakage columns.
    col_order.sort_unstable_by(|&a, &b| {
        col_max_exp[b]
            .cmp(&col_max_exp[a])
            .then_with(|| col_max_frac[b].to_bits().cmp(&col_max_frac[a].to_bits()))
            .then_with(|| a.cmp(&b))
    });

    let (mut u, stack) = stack.make_with::<f64>(n, |_| 0.0);
    let (mut v, stack) = stack.make_with::<f64>(n, |_| 0.0);

    // 2. Cheap zero-cost matching pass: match column maxima (`edge_cost == 0.0`) directly
    //    while maintaining `u_i = 0`, `v_j = 0`, and `c_{i, j} - u_i - v_j = c_{i, j} >= 0`.
    let mut matched = 0usize;
    for &col in col_order.iter() {
        if col_max_frac[col] == 0.0 {
            continue;
        }
        for pos in col_ptrs[col]..col_ptrs[col + 1] {
            if edge_cost[pos] == 0.0 {
                let r = row_idx[pos];
                if row_match[r] == UNMATCHED {
                    row_match[r] = col;
                    col_match[col] = r;
                    matched += 1;
                    break;
                }
            }
        }
    }

    // 3. Duff–Koster Dijkstra shortest-augmenting-path search for remaining unmatched columns.
    if matched < non_empty_cols {
        let (mut d_row, stack) = stack.make_with::<f64>(n, |_| 0.0);
        let (mut d_col, stack) = stack.make_with::<f64>(n, |_| 0.0);
        let (mut pred_col, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
        let (mut pred_edge, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut seen_stamp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut settled_stamp, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut settled_rows, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut heap_rows, stack) = stack.make_with::<usize>(n, |_| 0);
        let (mut heap_pos, _) = stack.make_with::<usize>(n, |_| UNMATCHED);

        let mut aug_tag = 0usize;

        for &root_col in col_order.iter() {
            if col_match[root_col] != UNMATCHED || col_max_frac[root_col] == 0.0 {
                continue;
            }
            aug_tag += 1;
            let mut num_settled = 0usize;
            let mut heap_len = 0usize;
            d_col[root_col] = 0.0;

            let mut cur_col = root_col;
            let mut target_row = UNMATCHED;
            let mut path_len = 0.0_f64;

            loop {
                let dc = d_col[cur_col];
                let vc = v[cur_col];
                for pos in col_ptrs[cur_col]..col_ptrs[cur_col + 1] {
                    let r = row_idx[pos];
                    if settled_stamp[r] == aug_tag {
                        continue;
                    }
                    let rc = (edge_cost[pos] - u[r] - vc).max(0.0);
                    let cand = dc + rc;
                    if seen_stamp[r] != aug_tag || cand < d_row[r] {
                        seen_stamp[r] = aug_tag;
                        d_row[r] = cand;
                        pred_col[r] = cur_col;
                        pred_edge[r] = pos;
                        heap_push_or_decrease(
                            &mut heap_rows,
                            &mut heap_pos,
                            &mut heap_len,
                            &d_row,
                            r,
                        );
                    }
                }

                let Some(min_r) =
                    heap_pop_min(&mut heap_rows, &mut heap_pos, &mut heap_len, &d_row)
                else {
                    break;
                };
                let dr = d_row[min_r];
                let next_c = row_match[min_r];
                if next_c == UNMATCHED {
                    target_row = min_r;
                    path_len = dr;
                    break;
                }
                settled_stamp[min_r] = aug_tag;
                settled_rows[num_settled] = min_r;
                num_settled += 1;
                d_col[next_c] = dr;
                cur_col = next_c;
            }

            // Reset `heap_pos` for any rows left in the priority queue in O(heap_len).
            for &rem_r in &heap_rows[..heap_len] {
                heap_pos[rem_r] = UNMATCHED;
            }

            if target_row != UNMATCHED {
                // Update dual potentials on settled alternating-tree vertices so all reduced costs
                // remain `>= 0` and all matched edges retain reduced cost `0`.
                v[root_col] += path_len;
                for &r in &settled_rows[..num_settled] {
                    let delta = (path_len - d_row[r]).max(0.0);
                    let mc = row_match[r];
                    u[r] -= delta;
                    v[mc] += delta;
                }

                // Augment matching along shortest path and snap `v[c] = c_{r, c} - u[r]`.
                let mut r = target_row;
                loop {
                    let c = pred_col[r];
                    let prev_r = col_match[c];
                    let pos = pred_edge[r];
                    row_match[r] = c;
                    col_match[c] = r;
                    v[c] = edge_cost[pos] - u[r];
                    if c == root_col {
                        break;
                    }
                    r = prev_r;
                }
                matched += 1;
            }
        }
    }

    // 4. Materialize positive dual scaling factors `r_i = exp(u_i)` and
    //    `s_j = exp(v_j) / max_r |A_{r, j}|` (balancing common exponent shift only when
    //    subnormal/near-MAX columns would otherwise exceed `[R::MIN_POSITIVE, R::MAX]`),
    //    and optionally export log-scaling dual potentials `(u_dual, v_dual)`.
    if scales_out.is_some() || duals_out.is_some() {
        if non_empty_cols == 0 {
            if let Some((row_scale, col_scale)) = scales_out {
                row_scale.fill(R::ONE);
                col_scale.fill(R::ONE);
            }

            if let Some((u_dual, v_dual)) = duals_out {
                u_dual.fill(0.0);
                v_dual.fill(0.0);
            }
        } else {
            let lo_bound = R::MIN_POSITIVE.to_f64().ln() + 1.0;
            let hi_bound = R::MAX.to_f64().ln() - 1.0;
            let mut min_lr = f64::INFINITY;
            let mut max_lr = f64::NEG_INFINITY;

            for &ui in u.iter() {
                if ui < min_lr {
                    min_lr = ui;
                }
                if ui > max_lr {
                    max_lr = ui;
                }
            }

            let mut min_ls = f64::INFINITY;
            let mut max_ls = f64::NEG_INFINITY;

            for j in 0..n {
                if col_max_frac[j] > 0.0 {
                    let ls = v[j]
                        - (col_max_frac[j].ln() + (col_max_exp[j] as f64) * std::f64::consts::LN_2);
                    if ls < min_ls {
                        min_ls = ls;
                    }
                    if ls > max_ls {
                        max_ls = ls;
                    }
                }
            }

            let shift =
                if min_lr < lo_bound || max_lr > hi_bound || min_ls < lo_bound || max_ls > hi_bound
                {
                    let shift_lo = (lo_bound - min_lr).max(max_ls - hi_bound);
                    let shift_hi = (hi_bound - max_lr).min(min_ls - lo_bound);
                    0.5 * (shift_lo + shift_hi)
                } else {
                    0.0
                };

            if let Some((row_scale, col_scale)) = scales_out {
                for i in 0..n {
                    row_scale[i] = exp_div_clamped::<R>(u[i] + shift, 1.0, 0);
                }

                for j in 0..n {
                    if col_max_frac[j] == 0.0 {
                        col_scale[j] = R::ONE;
                    } else {
                        col_scale[j] =
                            exp_div_clamped::<R>(v[j] - shift, col_max_frac[j], col_max_exp[j]);
                    }
                }
            }

            if let Some((u_dual, v_dual)) = duals_out {
                for i in 0..n {
                    u_dual[i] = u[i] + shift;
                }

                for j in 0..n {
                    if col_max_frac[j] == 0.0 {
                        v_dual[j] = 0.0;
                    } else {
                        v_dual[j] = v[j]
                            - shift
                            - (col_max_frac[j].ln()
                                + (col_max_exp[j] as f64) * std::f64::consts::LN_2);
                    }
                }
            }
        }
    }

    Ok(matched)
}

/// Compute maximum transversal (Duff's cheap-assignment + iterative augmenting-path DFS)
/// on an `n × n` CSC sparsity pattern.
///
/// Returns `(row_match, col_match, structural_rank)` where `row_match[r] = c` iff
/// `(r, c)` is in the matching (or `UNMATCHED`).
///
/// # Errors
///
/// Returns [`SolveError`] if `pattern` is not column-major (`StructureError::WrongMajor`) or
/// [`SolveError::NonSquare`] if `pattern` is not square.
pub fn max_transversal<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<(Vec<usize>, Vec<usize>, usize), SolveError> {
    super::check_square_csc(pattern)?;
    let n = pattern.ncols();
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let mut scratch = Scratch::Growable(&mut buf);
    let stack = scratch.try_as_stack(transversal_scratch_req(n))?;

    let mut row_match = vec![UNMATCHED; n];
    let mut col_match = vec![UNMATCHED; n];
    let rank = max_transversal_into(
        n,
        pattern.ptrs(),
        pattern.indices(),
        &mut row_match,
        &mut col_match,
        stack,
    );
    Ok((row_match, col_match, rank))
}

fn augment_unmatched_structural<I: SparseIndex>(
    ptrs: &[I],
    indices: &[I],
    row_match: &mut [usize],
    col_match: &mut [usize],
    mut matched: usize,
    cheap_ptr: &mut [usize],
    stack: &mut MemStack,
) -> usize {
    let n = cheap_ptr.len();
    if matched == n {
        return matched;
    }

    let (mut visited, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
    let (mut dfs_col, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut dfs_pos, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut dfs_row, _) = stack.make_with::<usize>(n, |_| 0);

    for start_col in 0..n {
        if col_match[start_col] != UNMATCHED {
            continue;
        }

        dfs_col[0] = start_col;
        dfs_pos[0] = ptrs[start_col].to_usize();
        let mut depth = 0usize;
        let mut found_row = UNMATCHED;

        'search: loop {
            let u = dfs_col[depth];
            let end = ptrs[u + 1].to_usize();

            while cheap_ptr[u] < end {
                let r = indices[cheap_ptr[u]].to_usize();
                cheap_ptr[u] += 1;
                if row_match[r] == UNMATCHED {
                    found_row = r;
                    break 'search;
                }
            }

            let mut advanced = false;
            while dfs_pos[depth] < end {
                let r = indices[dfs_pos[depth]].to_usize();
                dfs_pos[depth] += 1;
                if visited[r] != start_col {
                    visited[r] = start_col;
                    let next_col = row_match[r];
                    if next_col == UNMATCHED {
                        found_row = r;
                        break 'search;
                    }
                    dfs_row[depth] = r;
                    depth += 1;
                    dfs_col[depth] = next_col;
                    dfs_pos[depth] = ptrs[next_col].to_usize();
                    advanced = true;
                    break;
                }
            }

            if !advanced {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
        }

        if found_row != UNMATCHED {
            let mut r = found_row;
            loop {
                let u = dfs_col[depth];
                row_match[r] = u;
                col_match[u] = r;
                if depth == 0 {
                    break;
                }
                depth -= 1;
                r = dfs_row[depth];
            }
            matched += 1;
        }
    }

    matched
}

fn max_transversal_into<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    row_match: &mut [usize],
    col_match: &mut [usize],
    stack: &mut MemStack,
) -> usize {
    row_match.fill(UNMATCHED);
    col_match.fill(UNMATCHED);
    if n == 0 {
        return 0;
    }

    let (mut cheap_ptr, stack) = stack.make_with::<usize>(n, |c| ptrs[c].to_usize());

    let mut matched = 0usize;
    for col in 0..n {
        let start = ptrs[col].to_usize();
        let end = ptrs[col + 1].to_usize();
        if let Some(col_idx) = I::try_from_usize(col)
            && indices[start..end].contains(&col_idx)
            && row_match[col] == UNMATCHED
        {
            row_match[col] = col;
            col_match[col] = col;
            matched += 1;
        }
    }

    for col in 0..n {
        if col_match[col] != UNMATCHED {
            continue;
        }
        let end = ptrs[col + 1].to_usize();
        while cheap_ptr[col] < end {
            let row = indices[cheap_ptr[col]].to_usize();
            cheap_ptr[col] += 1;
            if row_match[row] == UNMATCHED {
                row_match[row] = col;
                col_match[col] = row;
                matched += 1;
                break;
            }
        }
    }

    augment_unmatched_structural(
        ptrs,
        indices,
        row_match,
        col_match,
        matched,
        &mut cheap_ptr,
        stack,
    )
}

fn tarjan_btf_from_matching<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    row_match: &mut [usize],
    col_match: &[usize],
    structural_rank: usize,
    stack: &mut MemStack,
) -> BtfDecomposition {
    let mut unmatched_rows = Vec::new();
    let mut unmatched_cols = Vec::new();
    if structural_rank < n {
        let deficit = n - structural_rank;
        unmatched_rows.reserve(deficit);
        unmatched_cols.reserve(deficit);
        for (c, &m) in col_match.iter().enumerate() {
            if m == UNMATCHED {
                unmatched_cols.push(c);
            }
        }
        let mut free_idx = 0usize;
        for (r, slot) in row_match.iter_mut().enumerate() {
            if *slot == UNMATCHED {
                unmatched_rows.push(r);
                *slot = unmatched_cols[free_idx];
                free_idx += 1;
            }
        }
    }

    let (mut disc, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
    let (mut low, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut tarjan_stack, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut call_node, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut call_pos, stack) = stack.make_with::<usize>(n, |_| 0);
    let (mut on_stack, _) = stack.make_with::<bool>(n, |_| false);

    let mut tarjan_len = 0usize;
    let mut call_len = 0usize;
    let mut scc_order = Vec::with_capacity(n);
    let mut block_offsets = Vec::with_capacity(n + 1);
    block_offsets.push(0);
    let mut num_singletons = 0usize;
    let mut timer = 0usize;

    for root in 0..n {
        if disc[root] != UNMATCHED {
            continue;
        }
        disc[root] = timer;
        low[root] = timer;
        timer += 1;
        on_stack[root] = true;
        tarjan_stack[tarjan_len] = root;
        tarjan_len += 1;

        call_node[call_len] = root;
        call_pos[call_len] = ptrs[row_match[root]].to_usize();
        call_len += 1;

        while call_len > 0 {
            let v = call_node[call_len - 1];
            let col_v = row_match[v];
            let end = ptrs[col_v + 1].to_usize();
            let pos = call_pos[call_len - 1];

            if pos < end {
                call_pos[call_len - 1] = pos + 1;
                let u = indices[pos].to_usize();
                if u == v {
                    continue;
                }
                if disc[u] == UNMATCHED {
                    disc[u] = timer;
                    low[u] = timer;
                    timer += 1;
                    on_stack[u] = true;
                    tarjan_stack[tarjan_len] = u;
                    tarjan_len += 1;
                    call_node[call_len] = u;
                    call_pos[call_len] = ptrs[row_match[u]].to_usize();
                    call_len += 1;
                } else if on_stack[u] && disc[u] < low[v] {
                    low[v] = disc[u];
                }
            } else {
                call_len -= 1;
                if call_len > 0 {
                    let parent = call_node[call_len - 1];
                    if low[v] < low[parent] {
                        low[parent] = low[v];
                    }
                }
                if low[v] == disc[v] {
                    let start = scc_order.len();
                    loop {
                        tarjan_len -= 1;
                        let w = tarjan_stack[tarjan_len];
                        on_stack[w] = false;
                        scc_order.push(w);
                        if w == v {
                            break;
                        }
                    }
                    if scc_order.len() - start == 1 {
                        num_singletons += 1;
                    }
                    block_offsets.push(scc_order.len());
                }
            }
        }
    }

    let col_perm: Vec<usize> = scc_order.iter().map(|&v| row_match[v]).collect();
    BtfDecomposition {
        row_perm: scc_order,
        col_perm,
        block_offsets,
        structural_rank,
        num_singletons,
        unmatched_rows,
        unmatched_cols,
    }
}

/// Compute Block Upper Triangular Form (`P * A * Q`) for an `n × n` CSC pattern.
///
/// Uses maximum transversal (`max_transversal`) followed by iterative Tarjan SCCs.
///
/// # Errors
///
/// Returns [`SolveError`] if `pattern` is not column-major (`StructureError::WrongMajor`) or
/// [`SolveError::NonSquare`] if `pattern` is not square.
pub fn btf_decompose<I: SparseIndex>(
    pattern: &CompressedPattern<I>,
) -> Result<BtfDecomposition, SolveError> {
    super::check_square_csc(pattern)?;
    let n = pattern.ncols();
    let mut buf = MemBuffer::new(StackReq::EMPTY);
    let mut scratch = Scratch::Growable(&mut buf);
    let stack = scratch.try_as_stack(btf_scratch_req(n))?;

    Ok(btf_decompose_with_scratch(
        n,
        pattern.ptrs(),
        pattern.indices(),
        stack,
    ))
}

pub(crate) fn btf_decompose_with_scratch<I: SparseIndex>(
    n: usize,
    ptrs: &[I],
    indices: &[I],
    stack: &mut MemStack,
) -> BtfDecomposition {
    if n == 0 {
        return BtfDecomposition {
            row_perm: Vec::new(),
            col_perm: Vec::new(),
            block_offsets: vec![0],
            structural_rank: 0,
            num_singletons: 0,
            unmatched_rows: Vec::new(),
            unmatched_cols: Vec::new(),
        };
    }

    let (mut row_match, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
    let (mut col_match, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
    let structural_rank =
        max_transversal_into(n, ptrs, indices, &mut row_match, &mut col_match, stack);
    tarjan_btf_from_matching(
        n,
        ptrs,
        indices,
        &mut row_match,
        &col_match,
        structural_rank,
        stack,
    )
}

/// Value-aware BTF / transversal analysis for an `n × n` CSC matrix view: runs `MC64` weighted
/// maximum-product transversal and computes dual equilibration scales `(row_scale, col_scale)`
/// (completing any remaining unmatched slots structurally when pre-allocated `0.0` stamp slots exist).
///
/// When `use_btf` is `true`, decomposes into strongly connected Tarjan BTF blocks; when `false`,
/// places the MC64-matched rows directly on the diagonal of a single full `n × n` block.
pub(crate) fn btf_decompose_weighted_with_scratch<T: KernelScalar, I: SparseIndex>(
    mat: CompressedView<'_, T, I>,
    use_btf: bool,
    stack: &mut MemStack,
) -> Result<(BtfDecomposition, Vec<f64>, Vec<f64>), SolveError> {
    let n = mat.nrows();
    if mat.ncols() != n {
        return Err(SolveError::NonSquare);
    }
    if n == 0 {
        return Ok((
            BtfDecomposition {
                row_perm: Vec::new(),
                col_perm: Vec::new(),
                block_offsets: vec![0],
                structural_rank: 0,
                num_singletons: 0,
                unmatched_rows: Vec::new(),
                unmatched_cols: Vec::new(),
            },
            Vec::new(),
            Vec::new(),
        ));
    }

    let ptrs = mat.ptrs();
    let indices = mat.indices();
    let (mut row_match, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
    let (mut col_match, stack) = stack.make_with::<usize>(n, |_| UNMATCHED);
    let mut row_scale = vec![1.0_f64; n];
    let mut col_scale = vec![1.0_f64; n];

    let weighted_rank = max_product_transversal_into::<T, f64, I>(
        mat,
        &mut row_match,
        &mut col_match,
        Some((&mut row_scale, &mut col_scale)),
        None,
        stack,
    )?;
    let structural_rank = if weighted_rank < n {
        let (mut cheap_ptr, sub_stack) = stack.make_with::<usize>(n, |c| ptrs[c].to_usize());
        augment_unmatched_structural(
            ptrs,
            indices,
            &mut row_match,
            &mut col_match,
            weighted_rank,
            &mut cheap_ptr,
            sub_stack,
        )
    } else {
        weighted_rank
    };

    let btf = if use_btf {
        tarjan_btf_from_matching(
            n,
            ptrs,
            indices,
            &mut row_match,
            &col_match,
            structural_rank,
            stack,
        )
    } else {
        let mut unmatched_rows = Vec::new();
        let mut unmatched_cols = Vec::new();
        if structural_rank < n {
            let deficit = n - structural_rank;
            unmatched_rows.reserve(deficit);
            unmatched_cols.reserve(deficit);
            for (r, &m) in row_match.iter().enumerate() {
                if m == UNMATCHED {
                    unmatched_rows.push(r);
                }
            }
            let mut free_idx = 0usize;
            for (c, slot) in col_match.iter_mut().enumerate() {
                if *slot == UNMATCHED {
                    unmatched_cols.push(c);
                    *slot = unmatched_rows[free_idx];
                    free_idx += 1;
                }
            }
        }
        BtfDecomposition {
            row_perm: col_match.to_vec(),
            col_perm: (0..n).collect(),
            block_offsets: vec![0, n],
            structural_rank,
            num_singletons: usize::from(n == 1),
            unmatched_rows,
            unmatched_cols,
        }
    };

    Ok((btf, row_scale, col_scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coo::Coo;
    use gemmstone_core::Magnitude;

    #[test]
    fn btf_decomposes_block_triangular_and_zero_diagonal_matrices() {
        // 6x6 matrix consisting of:
        // - 2x2 strongly connected saddle block (rows 0,1; cols 2,3 -> zero diagonal originally!)
        // - 1x1 singleton (row 2; col 0)
        // - 3x3 strongly connected block (rows 3,4,5; cols 1,4,5)
        // plus one-way couplings between blocks.
        let mut coo = Coo::<f64, u32>::new(6, 6);
        // Block A (rows 0,1; cols 2,3)
        coo.push(0, 2, 1.0);
        coo.push(0, 3, 2.0);
        coo.push(1, 2, 3.0);
        coo.push(1, 3, 4.0);
        // Singleton (row 2; col 0) + coupling to Block A
        coo.push(2, 0, 5.0);
        coo.push(0, 0, 0.5);
        // Block B (rows 3,4,5; cols 1,4,5) + coupling to Singleton
        coo.push(3, 1, 1.0);
        coo.push(4, 1, 1.0);
        coo.push(4, 4, 2.0);
        coo.push(5, 4, 1.0);
        coo.push(5, 5, 3.0);
        coo.push(3, 5, 1.0);
        coo.push(2, 5, 0.25);

        let (mat, _) = coo.compile_csc().unwrap();
        let btf = btf_decompose(mat.pattern()).unwrap();
        assert_eq!(btf.structural_rank, 6);
        assert_eq!(btf.num_singletons, 1);
        assert_eq!(btf.num_blocks(), 3);

        // Verify zero-free diagonal and strict block upper triangularity!
        let mut block_of = [0usize; 6];
        for b in 0..btf.num_blocks() {
            for slot in &mut block_of[btf.block_offsets[b]..btf.block_offsets[b + 1]] {
                *slot = b;
            }
        }
        let mut inv_row = [0usize; 6];
        for (k, &orig_r) in btf.row_perm.iter().enumerate() {
            inv_row[orig_r] = k;
        }
        for k_c in 0..6 {
            let orig_c = btf.col_perm[k_c];
            let (rows, _) = mat.as_view().lane(orig_c);
            let mut has_diag = false;
            for &r_i in rows {
                let k_r = inv_row[r_i.to_usize()];
                assert!(
                    block_of[k_r] <= block_of[k_c],
                    "entry ({k_r},{k_c}) violates block upper triangularity"
                );
                if k_r == k_c {
                    has_diag = true;
                }
            }
            assert!(has_diag, "diagonal ({k_c},{k_c}) is structurally zero");
        }
    }

    #[test]
    fn max_product_transversal_avoids_gmin_trap_and_equilibrates_csc_csr_and_subnormals() {
        // Adversarial 2x2 Gmin matrix: [[1e-14, 1.0], [1.0, 1e-14]]
        let mut coo = Coo::<f64, u32>::new(2, 2);
        coo.push(0, 0, 1e-14);
        coo.push(0, 1, 1.0);
        coo.push(1, 0, 1.0);
        coo.push(1, 1, 1e-14);
        let (csc, _) = coo.clone().compile_csc().unwrap();
        let (csr, _) = coo.compile_csr().unwrap();

        for view in [csc.as_view(), csr.as_view()] {
            let wt = max_product_transversal(view).unwrap();
            assert_eq!(wt.structural_rank, 2);
            assert_eq!(wt.row_match, vec![1, 0]);
            assert_eq!(wt.col_match, vec![1, 0]);
            let dense = view.to_dense();
            for i in 0..2 {
                for j in 0..2 {
                    let scaled = (wt.row_scale[i] * dense[(i, j)] * wt.col_scale[j]).abs();
                    assert!(scaled <= 1.0 + 1e-12, "scaled[{i},{j}] = {scaled}");
                    if wt.row_match[i] == j {
                        assert!((scaled - 1.0).abs() <= 1e-12, "matched[{i},{j}] = {scaled}");
                    }
                }
            }
        }

        // Subnormal 1e-315 matrix requiring multi-step augmenting path
        let mut coo_sub = Coo::<f64, u32>::new(3, 3);
        coo_sub.push(0, 0, 1e-315);
        coo_sub.push(0, 1, 1e-316);
        coo_sub.push(1, 0, 5e-317);
        coo_sub.push(1, 2, 2e-315);
        coo_sub.push(2, 1, 4e-316);
        coo_sub.push(2, 2, 1e-320);
        let (mat_sub, _) = coo_sub.compile_csc().unwrap();
        let wt_sub = max_product_transversal(mat_sub.as_view()).unwrap();
        assert_eq!(wt_sub.structural_rank, 3);
        let d_sub = mat_sub.to_dense();
        for i in 0..3 {
            assert!(wt_sub.row_scale[i].is_finite() && wt_sub.row_scale[i] > 0.0);
            assert!(wt_sub.col_scale[i].is_finite() && wt_sub.col_scale[i] > 0.0);
            for j in 0..3 {
                let s = (wt_sub.row_scale[i] * d_sub[(i, j)] * wt_sub.col_scale[j]).abs();
                assert!(s <= 1.0 + 1e-11, "subnormal scaled[{i},{j}] = {s}");
                if wt_sub.row_match[i] == j {
                    assert!((s - 1.0).abs() <= 1e-11, "subnormal matched[{i},{j}] = {s}");
                }
            }
        }
    }

    #[test]
    fn max_product_transversal_fast_path_matches_general_optimality_bounds() {
        // 1. Diagonally dominant real CSC matrix (triggers zero-ln/zero-exp fast path).
        let n = 16usize;
        let mut coo = Coo::<f64, u32>::new(n, n);

        for i in 0..n {
            coo.push(i, i, 4.0 + (i as f64) * 0.5);

            if i + 1 < n {
                coo.push(i, i + 1, -0.75);
                coo.push(i + 1, i, -0.5);
            }
        }

        let (mat, _) = coo.compile_csc().unwrap();
        let wt = max_product_transversal(mat.as_view()).unwrap();
        let dense = mat.as_view().to_dense();

        assert_eq!(wt.structural_rank, n);

        for i in 0..n {
            assert_eq!(wt.row_match[i], i);
            assert_eq!(wt.col_match[i], i);
            assert_eq!(wt.row_scale[i], 1.0);

            for j in 0..n {
                let scaled = (wt.row_scale[i] * dense[(i, j)] * wt.col_scale[j]).abs();
                assert!(scaled <= 1.0 + 1e-12, "scaled[{i},{j}] = {scaled}");

                if i == j {
                    assert!((scaled - 1.0).abs() <= 1e-12, "diag[{i}] = {scaled}");
                }
            }
        }

        // 2. Tied maxima matrix (every entry equal in magnitude): fast path must break ties onto
        //    unmatched rows and still reach full rank `n`.
        let mut coo_tie = Coo::<f64, u32>::new(4, 4);

        for i in 0..4 {
            for j in 0..4 {
                coo_tie.push(i, j, if (i + j) % 2 == 0 { 3.0 } else { -3.0 });
            }
        }

        let (mat_tie, _) = coo_tie.compile_csc().unwrap();
        let wt_tie = max_product_transversal(mat_tie.as_view()).unwrap();

        assert_eq!(wt_tie.structural_rank, 4);

        for i in 0..4 {
            assert!(wt_tie.row_match[i] < 4);
            assert_eq!(wt_tie.col_match[wt_tie.row_match[i]], i);
            assert!((wt_tie.col_scale[i] - 1.0 / 3.0).abs() <= 1e-12);
        }

        // 3. Complex diagonally dominant CSC matrix.
        let mut coo_c = Coo::<gemmstone_core::Complex<f64>, u32>::new(6, 6);

        for i in 0..6 {
            coo_c.push(
                i,
                i,
                gemmstone_core::Complex::from_cartesian(3.0, 4.0 + i as f64),
            );

            if i + 1 < 6 {
                coo_c.push(
                    i,
                    i + 1,
                    gemmstone_core::Complex::from_cartesian(-0.5, 0.25),
                );
                coo_c.push(
                    i + 1,
                    i,
                    gemmstone_core::Complex::from_cartesian(-0.25, -0.5),
                );
            }
        }

        let (mat_c, _) = coo_c.compile_csc().unwrap();
        let wt_c = max_product_transversal(mat_c.as_view()).unwrap();
        let dense_c = mat_c.as_view().to_dense();

        assert_eq!(wt_c.structural_rank, 6);

        for i in 0..6 {
            assert_eq!(wt_c.row_match[i], i);

            for j in 0..6 {
                let s = (dense_c[(i, j)].abs()) * wt_c.row_scale[i] * wt_c.col_scale[j];
                assert!(s <= 1.0 + 1e-12, "complex scaled[{i},{j}] = {s}");

                if i == j {
                    assert!((s - 1.0).abs() <= 1e-12, "complex diag[{i}] = {s}");
                }
            }
        }
    }
}
