//! Dynamic Bunch–Kaufman factor storage and zero-allocation fixed-pattern left-looking
//! refactorization.

#[cfg(doc)]
use super::SparseLdlt;
use crate::cholesky::symbolic::NONE;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, Magnitude, One, SolveError, Zero,
};

/// Pre-resolved lower-triangle input scatter entry in Bunch–Kaufman elimination coordinates
/// mapping `mat.values()` directly to `A_bk[row, col]` (`row >= col`).
#[derive(Clone, Copy, Debug)]
pub(in crate::cholesky) struct LowerBkEntry {
    pub(in crate::cholesky) row: usize,
    pub(in crate::cholesky) src_offset: usize,
    pub(in crate::cholesky) mirror_offset: usize,
    pub(in crate::cholesky) conj: bool,
    pub(in crate::cholesky) transpose_conj: bool,
    pub(in crate::cholesky) is_diag: bool,
}

#[inline]
fn gather_lower_bk_entry_value<T: KernelScalar>(vals: &[T], entry: &LowerBkEntry) -> T {
    let raw = vals[entry.src_offset];
    let v0 = if entry.conj { raw.conj() } else { raw };

    let b_upper = if entry.mirror_offset != NONE {
        let m_conj = vals[entry.mirror_offset].conj();
        if v0 == m_conj {
            v0
        } else {
            let half = T::Real::from_f64(0.5);
            v0.scale(half) + m_conj.scale(half)
        }
    } else {
        v0
    };

    if entry.transpose_conj {
        b_upper.conj()
    } else {
        b_upper
    }
}

/// Reusable workspace owned by [`DynamicBkFactor`] for zero-allocation fixed-pattern
/// Bunch–Kaufman left-looking refactorization.
#[derive(Clone, Debug)]
pub(in crate::cholesky) struct BkRefactorScratch<T: KernelScalar> {
    acc0: Vec<T>,
    acc1: Vec<T>,
    touched0: Vec<usize>,
    touched1: Vec<usize>,
    touch_mark0: Vec<usize>,
    touch_mark1: Vec<usize>,
    col_head: Vec<usize>,
    col_next: Vec<usize>,
    col_cur: Vec<usize>,
    block_start: Vec<usize>,
    block_mark: Vec<usize>,
    contrib_blocks: Vec<usize>,
    l_at_k0: Vec<T>,
    l_at_k1: Vec<T>,
    col_start_after_k0: Vec<usize>,
    col_start_after_k1: Vec<usize>,
}

impl<T: KernelScalar> BkRefactorScratch<T> {
    fn new(n: usize) -> Self {
        Self {
            acc0: vec![T::ZERO; n],
            acc1: vec![T::ZERO; n],
            touched0: Vec::with_capacity(n),
            touched1: Vec::with_capacity(n),
            touch_mark0: vec![0; n],
            touch_mark1: vec![0; n],
            col_head: vec![NONE; n],
            col_next: vec![NONE; n],
            col_cur: vec![0; n],
            block_start: vec![0; n],
            block_mark: vec![NONE; n],
            contrib_blocks: Vec::with_capacity(n),
            l_at_k0: vec![T::ZERO; n],
            l_at_k1: vec![T::ZERO; n],
            col_start_after_k0: vec![0; n],
            col_start_after_k1: vec![0; n],
        }
    }

    pub(in crate::cholesky) fn reset_for_pivot_sizes(&mut self, n: usize, pivot_size: &[u8]) {
        self.acc0.resize(n, T::ZERO);
        self.acc1.resize(n, T::ZERO);
        self.touch_mark0.resize(n, 0);
        self.touch_mark1.resize(n, 0);
        self.col_head.resize(n, NONE);
        self.col_next.resize(n, NONE);
        self.col_cur.resize(n, 0);
        self.block_start.resize(n, 0);
        self.block_mark.resize(n, NONE);
        self.l_at_k0.resize(n, T::ZERO);
        self.l_at_k1.resize(n, T::ZERO);
        self.col_start_after_k0.resize(n, 0);
        self.col_start_after_k1.resize(n, 0);

        let mut k = 0usize;
        while k < n {
            if pivot_size[k] == 2 {
                self.block_start[k] = k;
                self.block_start[k + 1] = k;
                k += 2;
            } else {
                self.block_start[k] = k;
                k += 1;
            }
        }
    }
}

/// Dynamic sparse symmetric/Hermitian Bunch–Kaufman `P A Pᵀ = L D Lᴴ` factor with
/// `1 × 1` and `2 × 2` Hermitian diagonal blocks, used automatically by [`SparseLdlt`]
/// whenever a zero or numerically unstable `1 × 1` pivot is encountered.
#[derive(Clone, Debug)]
pub(in crate::cholesky) struct DynamicBkFactor<T: KernelScalar> {
    pub(in crate::cholesky) perm: Vec<usize>,
    pub(in crate::cholesky) l_col_ptrs: Vec<usize>,
    pub(in crate::cholesky) l_row_indices: Vec<usize>,
    pub(in crate::cholesky) l_values: Vec<T>,
    pub(in crate::cholesky) d: Vec<T::Real>,
    pub(in crate::cholesky) d_off: Vec<T>,
    pub(in crate::cholesky) pivot_size: Vec<u8>,
    pub(in crate::cholesky) num_2x2: usize,
    pub(in crate::cholesky) a_lower_ptrs: Vec<usize>,
    pub(in crate::cholesky) a_lower_entries: Vec<LowerBkEntry>,
    pub(in crate::cholesky) scratch: BkRefactorScratch<T>,
}

impl<T: KernelScalar> DynamicBkFactor<T> {
    pub(super) fn empty(n: usize) -> Self {
        Self {
            perm: Vec::with_capacity(n),
            l_col_ptrs: Vec::with_capacity(n + 1),
            l_row_indices: Vec::new(),
            l_values: Vec::new(),
            d: vec![T::Real::ZERO; n],
            d_off: vec![T::ZERO; n],
            pivot_size: vec![1u8; n],
            num_2x2: 0,
            a_lower_ptrs: Vec::with_capacity(n + 1),
            a_lower_entries: Vec::new(),
            scratch: BkRefactorScratch::new(n),
        }
    }
}

#[inline]
fn clear_touched<T: KernelScalar>(acc: &mut [T], touched: &[usize]) {
    for &r in touched {
        acc[r] = T::ZERO;
    }
}

/// Fast zero-allocation left-looking `L D Lᴴ` refactorization reusing the exact `1 × 1` / `2 × 2`
/// pivot sequence and CSC sparsity pattern cached in `bk`.
///
/// Returns `Ok(true)` if refactorization succeeded within stability and structural-closure bounds,
/// `Ok(false)` to request full dynamic Bunch–Kaufman re-pivoting, or `Err(...)` on cancellation
/// or non-Hermitian diagonal entries.
pub(super) fn refactor_bk_fixed_pattern<T: KernelScalar>(
    vals: &[T],
    bk: &mut DynamicBkFactor<T>,
    eps_imag_scale: T::Real,
    exec: Executor<'_>,
) -> Result<bool, SolveError> {
    let n = bk.d.len();
    if n == 0 {
        return Ok(true);
    }

    let DynamicBkFactor {
        l_col_ptrs,
        l_row_indices,
        l_values,
        d,
        d_off,
        pivot_size,
        a_lower_ptrs,
        a_lower_entries,
        scratch,
        ..
    } = bk;

    let BkRefactorScratch {
        acc0,
        acc1,
        touched0,
        touched1,
        touch_mark0,
        touch_mark1,
        col_head,
        col_next,
        col_cur,
        block_start,
        block_mark,
        contrib_blocks,
        l_at_k0,
        l_at_k1,
        col_start_after_k0,
        col_start_after_k1,
    } = scratch;

    acc0.fill(T::ZERO);
    acc1.fill(T::ZERO);
    touch_mark0.fill(0);
    touch_mark1.fill(0);
    col_head.fill(NONE);
    col_next.fill(NONE);
    block_mark.fill(NONE);

    col_cur[..n].copy_from_slice(&l_col_ptrs[..n]);

    let inv_sqrt_eps = KernelScalar::div_fast(T::Real::ONE, T::Real::EPSILON.sqrt());
    let growth_cap = inv_sqrt_eps.min(T::Real::from_f64(1e4));
    let tiny_det_tol = T::Real::EPSILON * T::Real::from_f64(1e4);

    let mut stamp = 0usize;
    let mut k = 0usize;

    while k < n {
        if k.is_multiple_of(64) {
            exec.check_cancelled()?;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            touch_mark0.fill(0);
            touch_mark1.fill(0);
            stamp = 1;
        }
        touched0.clear();
        touched1.clear();
        contrib_blocks.clear();

        if pivot_size[k] == 1 {
            let mut diag_imag = T::Real::ZERO;
            let mut col_scale = T::Real::ZERO;

            for entry in &a_lower_entries[a_lower_ptrs[k]..a_lower_ptrs[k + 1]] {
                let v = gather_lower_bk_entry_value(vals, entry);
                let mag = v.abs();
                if mag > col_scale {
                    col_scale = mag;
                }
                if entry.is_diag {
                    diag_imag = v.imag();
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += T::from_real(v.real());
                } else if v != T::ZERO {
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += v;
                }
            }

            if diag_imag != T::Real::ZERO && diag_imag.abs() > eps_imag_scale * col_scale {
                clear_touched(acc0, touched0);
                return Err(SolveError::NotHermitian);
            }

            // Collect all previously factored pivot blocks contributing to row `k`.
            let mut j = col_head[k];
            col_head[k] = NONE;
            while j != NONE {
                let next_j = col_next[j];
                let pos = col_cur[j];
                debug_assert_eq!(l_row_indices[pos], k);

                let b = block_start[j];
                if block_mark[b] != k {
                    block_mark[b] = k;
                    contrib_blocks.push(b);
                    l_at_k0[b] = T::ZERO;
                    col_start_after_k0[b] = col_cur[b];
                    if pivot_size[b] == 2 {
                        l_at_k0[b + 1] = T::ZERO;
                        col_start_after_k0[b + 1] = col_cur[b + 1];
                    }
                }

                l_at_k0[j] = l_values[pos];
                col_start_after_k0[j] = pos;

                let next_pos = pos + 1;
                col_cur[j] = next_pos;
                if next_pos < l_col_ptrs[j + 1] {
                    let next_r = l_row_indices[next_pos];
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }

                j = next_j;
            }

            // Subtract left-looking updates `L[:, b] * D_b * L[k, b]^H` into `acc0`.
            for &b in contrib_blocks.iter() {
                if pivot_size[b] == 1 {
                    let neg_w0 = -l_at_k0[b].conj().scale(d[b]);
                    if neg_w0 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w0, acc0[r]);
                        }
                    }
                } else {
                    let c0 = l_at_k0[b].conj();
                    let c1 = l_at_k0[b + 1].conj();
                    let neg_w0 = -Arithmetic::mul_add(d_off[b].conj(), c1, c0.scale(d[b]));
                    let neg_w1 = -Arithmetic::mul_add(d_off[b], c0, c1.scale(d[b + 1]));

                    if neg_w0 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w0, acc0[r]);
                        }
                    }

                    if neg_w1 != T::ZERO {
                        for pos in col_start_after_k0[b + 1]..l_col_ptrs[b + 2] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w1, acc0[r]);
                        }
                    }
                }
            }

            let d_k = acc0[k].real();
            acc0[k] = T::ZERO;
            if d_k == T::Real::ZERO || !d_k.is_finite() {
                clear_touched(acc0, touched0);
                return Ok(false);
            }

            d[k] = d_k;
            d_off[k] = T::ZERO;
            let dk_t = T::from_real(d_k);

            let c_start = l_col_ptrs[k];
            let c_end = l_col_ptrs[k + 1];
            for pos in c_start..c_end {
                let r = l_row_indices[pos];
                let a_rk = acc0[r];
                acc0[r] = T::ZERO;
                let l_rk = KernelScalar::div_fast(a_rk, dk_t);
                if !l_rk.is_finite() || l_rk.abs() > growth_cap {
                    clear_touched(acc0, touched0);
                    return Ok(false);
                }
                l_values[pos] = l_rk;
            }

            // Ensure no fill occurred outside the cached CSC pattern of column `k`.
            for &r in touched0.iter() {
                if acc0[r] != T::ZERO {
                    clear_touched(acc0, touched0);
                    return Ok(false);
                }
            }

            if c_start < c_end {
                let r0 = l_row_indices[c_start];
                col_next[k] = col_head[r0];
                col_head[r0] = k;
            }

            k += 1;
        } else {
            // 2x2 Hermitian block at `(k, k + 1)`.
            let mut diag_imag0 = T::Real::ZERO;
            let mut diag_imag1 = T::Real::ZERO;
            let mut col_scale0 = T::Real::ZERO;
            let mut col_scale1 = T::Real::ZERO;

            for entry in &a_lower_entries[a_lower_ptrs[k]..a_lower_ptrs[k + 1]] {
                let v = gather_lower_bk_entry_value(vals, entry);
                let mag = v.abs();
                if mag > col_scale0 {
                    col_scale0 = mag;
                }
                if entry.is_diag {
                    diag_imag0 = v.imag();
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += T::from_real(v.real());
                } else if v != T::ZERO {
                    let r = entry.row;
                    if touch_mark0[r] != stamp {
                        touch_mark0[r] = stamp;
                        touched0.push(r);
                    }
                    acc0[r] += v;
                }
            }

            for entry in &a_lower_entries[a_lower_ptrs[k + 1]..a_lower_ptrs[k + 2]] {
                let v = gather_lower_bk_entry_value(vals, entry);
                let mag = v.abs();
                if mag > col_scale1 {
                    col_scale1 = mag;
                }
                if entry.is_diag {
                    diag_imag1 = v.imag();
                    let r = entry.row;
                    if touch_mark1[r] != stamp {
                        touch_mark1[r] = stamp;
                        touched1.push(r);
                    }
                    acc1[r] += T::from_real(v.real());
                } else if v != T::ZERO {
                    let r = entry.row;
                    if touch_mark1[r] != stamp {
                        touch_mark1[r] = stamp;
                        touched1.push(r);
                    }
                    acc1[r] += v;
                }
            }

            if (diag_imag0 != T::Real::ZERO && diag_imag0.abs() > eps_imag_scale * col_scale0)
                || (diag_imag1 != T::Real::ZERO && diag_imag1.abs() > eps_imag_scale * col_scale1)
            {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Err(SolveError::NotHermitian);
            }

            // 1. Pop all previously factored columns touching row `k`.
            let mut j = col_head[k];
            col_head[k] = NONE;
            while j != NONE {
                let next_j = col_next[j];
                let pos = col_cur[j];
                debug_assert_eq!(l_row_indices[pos], k);

                let b = block_start[j];
                if block_mark[b] != k {
                    block_mark[b] = k;
                    contrib_blocks.push(b);
                    l_at_k0[b] = T::ZERO;
                    l_at_k1[b] = T::ZERO;
                    col_start_after_k0[b] = col_cur[b];
                    if pivot_size[b] == 2 {
                        l_at_k0[b + 1] = T::ZERO;
                        l_at_k1[b + 1] = T::ZERO;
                        col_start_after_k0[b + 1] = col_cur[b + 1];
                    }
                }

                l_at_k0[j] = l_values[pos];
                col_start_after_k0[j] = pos;

                let next_pos = pos + 1;
                col_cur[j] = next_pos;
                if next_pos < l_col_ptrs[j + 1] {
                    let next_r = l_row_indices[next_pos];
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }

                j = next_j;
            }

            // Snapshot `col_start_after_k1` for blocks already marked at row `k`.
            for &b in contrib_blocks.iter() {
                col_start_after_k1[b] = col_cur[b];
                if pivot_size[b] == 2 {
                    col_start_after_k1[b + 1] = col_cur[b + 1];
                }
            }

            // 2. Pop all previously factored columns touching row `k + 1`.
            let mut j = col_head[k + 1];
            col_head[k + 1] = NONE;
            while j != NONE {
                let next_j = col_next[j];
                let pos = col_cur[j];
                debug_assert_eq!(l_row_indices[pos], k + 1);

                let b = block_start[j];
                if block_mark[b] != k {
                    block_mark[b] = k;
                    contrib_blocks.push(b);
                    l_at_k0[b] = T::ZERO;
                    l_at_k1[b] = T::ZERO;
                    col_start_after_k0[b] = col_cur[b];
                    col_start_after_k1[b] = col_cur[b];
                    if pivot_size[b] == 2 {
                        l_at_k0[b + 1] = T::ZERO;
                        l_at_k1[b + 1] = T::ZERO;
                        col_start_after_k0[b + 1] = col_cur[b + 1];
                        col_start_after_k1[b + 1] = col_cur[b + 1];
                    }
                }

                l_at_k1[j] = l_values[pos];
                col_start_after_k1[j] = pos;

                let next_pos = pos + 1;
                col_cur[j] = next_pos;
                if next_pos < l_col_ptrs[j + 1] {
                    let next_r = l_row_indices[next_pos];
                    col_next[j] = col_head[next_r];
                    col_head[next_r] = j;
                }

                j = next_j;
            }

            // Subtract left-looking updates into both `acc0` (col `k`) and `acc1` (col `k + 1`).
            for &b in contrib_blocks.iter() {
                if pivot_size[b] == 1 {
                    let db = d[b];
                    let neg_w0 = -l_at_k0[b].conj().scale(db);
                    if neg_w0 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w0, acc0[r]);
                        }
                    }

                    let neg_w1 = -l_at_k1[b].conj().scale(db);
                    if neg_w1 != T::ZERO {
                        for pos in col_start_after_k1[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark1[r] != stamp {
                                touch_mark1[r] = stamp;
                                touched1.push(r);
                            }
                            acc1[r] = Arithmetic::mul_add(l_values[pos], neg_w1, acc1[r]);
                        }
                    }
                } else {
                    let db0 = d[b];
                    let db1 = d[b + 1];
                    let eb = d_off[b];
                    let eb_c = eb.conj();

                    let c00 = l_at_k0[b].conj();
                    let c01 = l_at_k0[b + 1].conj();
                    let neg_w00 = -Arithmetic::mul_add(eb_c, c01, c00.scale(db0));
                    let neg_w01 = -Arithmetic::mul_add(eb, c00, c01.scale(db1));

                    if neg_w00 != T::ZERO {
                        for pos in col_start_after_k0[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w00, acc0[r]);
                        }
                    }
                    if neg_w01 != T::ZERO {
                        for pos in col_start_after_k0[b + 1]..l_col_ptrs[b + 2] {
                            let r = l_row_indices[pos];
                            if touch_mark0[r] != stamp {
                                touch_mark0[r] = stamp;
                                touched0.push(r);
                            }
                            acc0[r] = Arithmetic::mul_add(l_values[pos], neg_w01, acc0[r]);
                        }
                    }

                    let c10 = l_at_k1[b].conj();
                    let c11 = l_at_k1[b + 1].conj();
                    let neg_w10 = -Arithmetic::mul_add(eb_c, c11, c10.scale(db0));
                    let neg_w11 = -Arithmetic::mul_add(eb, c10, c11.scale(db1));

                    if neg_w10 != T::ZERO {
                        for pos in col_start_after_k1[b]..l_col_ptrs[b + 1] {
                            let r = l_row_indices[pos];
                            if touch_mark1[r] != stamp {
                                touch_mark1[r] = stamp;
                                touched1.push(r);
                            }
                            acc1[r] = Arithmetic::mul_add(l_values[pos], neg_w10, acc1[r]);
                        }
                    }
                    if neg_w11 != T::ZERO {
                        for pos in col_start_after_k1[b + 1]..l_col_ptrs[b + 2] {
                            let r = l_row_indices[pos];
                            if touch_mark1[r] != stamp {
                                touch_mark1[r] = stamp;
                                touched1.push(r);
                            }
                            acc1[r] = Arithmetic::mul_add(l_values[pos], neg_w11, acc1[r]);
                        }
                    }
                }
            }

            let d0 = acc0[k].real();
            let e_wu = acc0[k + 1];
            let d1 = acc1[k + 1].real();
            acc0[k] = T::ZERO;
            acc0[k + 1] = T::ZERO;
            acc1[k + 1] = T::ZERO;

            let scale = d0.abs().max(d1.abs()).max(e_wu.abs());
            if scale == T::Real::ZERO || !scale.is_finite() {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Ok(false);
            }

            let inv_s = KernelScalar::div_fast(T::Real::ONE, scale);
            if !inv_s.is_finite() {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Ok(false);
            }

            let a_s = d0 * inv_s;
            let b_s = d1 * inv_s;
            let e_s = e_wu.scale(inv_s);
            let ab_mag = a_s.abs() * b_s.abs();
            let e2 = e_s.abs_sq();
            let det_s = a_s * b_s - e2;
            if !det_s.is_finite() || det_s.abs() <= tiny_det_tol * ab_mag.max(e2) {
                clear_touched(acc0, touched0);
                clear_touched(acc1, touched1);
                return Ok(false);
            }

            d[k] = d0;
            d[k + 1] = d1;
            d_off[k] = e_wu;
            d_off[k + 1] = T::ZERO;

            let det_t = T::from_real(det_s);
            let scale_t = T::from_real(scale);

            let c0_start = l_col_ptrs[k];
            let c0_end = l_col_ptrs[k + 1];
            let c1_start = l_col_ptrs[k + 1];
            let c1_end = l_col_ptrs[k + 2];

            let mut p0 = c0_start;
            let mut p1 = c1_start;

            while p0 < c0_end || p1 < c1_end {
                let r0 = if p0 < c0_end {
                    l_row_indices[p0]
                } else {
                    usize::MAX
                };
                let r1 = if p1 < c1_end {
                    l_row_indices[p1]
                } else {
                    usize::MAX
                };
                let r = r0.min(r1);
                let in0 = r0 == r;
                let in1 = r1 == r;

                let a0 = acc0[r];
                let a1 = acc1[r];
                acc0[r] = T::ZERO;
                acc1[r] = T::ZERO;

                let num0 = Arithmetic::mul_add(-e_s, a1, a0.scale(b_s));
                let num1 = Arithmetic::mul_add(-e_s.conj(), a0, a1.scale(a_s));
                let l0 = KernelScalar::div_fast(KernelScalar::div_fast(num0, det_t), scale_t);
                let l1 = KernelScalar::div_fast(KernelScalar::div_fast(num1, det_t), scale_t);

                if !l0.is_finite()
                    || !l1.is_finite()
                    || l0.abs() > growth_cap
                    || l1.abs() > growth_cap
                {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }

                if in0 {
                    l_values[p0] = l0;
                    p0 += 1;
                } else if l0 != T::ZERO {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }

                if in1 {
                    l_values[p1] = l1;
                    p1 += 1;
                } else if l1 != T::ZERO {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }
            }

            // Ensure no fill occurred outside the cached CSC patterns of columns `k` and `k + 1`.
            for &r in touched0.iter() {
                if acc0[r] != T::ZERO {
                    clear_touched(acc0, touched0);
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }
            }
            for &r in touched1.iter() {
                if acc1[r] != T::ZERO {
                    clear_touched(acc1, touched1);
                    return Ok(false);
                }
            }

            if c0_start < c0_end {
                let r0 = l_row_indices[c0_start];
                col_next[k] = col_head[r0];
                col_head[r0] = k;
            }
            if c1_start < c1_end {
                let r1 = l_row_indices[c1_start];
                col_next[k + 1] = col_head[r1];
                col_head[r1] = k + 1;
            }

            k += 2;
        }
    }

    Ok(true)
}
