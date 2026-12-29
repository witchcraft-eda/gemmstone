//! High-condition-number tiled Tall-Skinny Householder QR (`tsqr_f64`) for `S ∈ ℝ^{m × k}`
//! (`m >= k`, typically `m >> k`).
//!
//! Operates directly on `S` via binary-tree tiled Householder reflections without ever forming
//! normal equations `Sᵀ S`, preserving full `FP64` orthogonality (`||Qᵀ Q - I||_F ~ O(ε)`) and
//! reconstruction accuracy (`||S - Q R||_F / ||S||_F ~ O(ε)`) up to condition numbers
//! `κ(S) ~ 10¹³` with **zero warm-loop heap allocations** via caller-owned [`TsqrWorkspace`].
#![forbid(unsafe_code)]

use crate::error::SolveError;
use crate::mat::Mat;
use alloc::vec::Vec;
use gemmstone_core::{Arithmetic, Elementary, Magnitude, MatrixView, MatrixViewMut};

/// Default minimum leaf tile height for [`tsqr_f64`].
const MIN_TILE_ROWS: usize = 128;

#[derive(Clone, Copy, Debug)]
struct MergeNode {
    left: usize,
    right: usize,
    parent: usize,
    left_rows: usize,
    right_rows: usize,
    factor_offset: usize,
    tau_offset: usize,
}

/// Caller-owned reusable workspace for [`tsqr_f64`] and [`tsqr_f64_r_only`].
///
/// Pre-size with [`Self::for_shape`] (or warm up once) so all subsequent calls execute with
/// **zero heap allocations**.
#[derive(Clone, Debug, Default)]
pub struct TsqrWorkspace {
    tile_factors: Vec<f64>,
    tile_tau: Vec<f64>,
    tree_factors: Vec<f64>,
    tree_tau: Vec<f64>,
    node_r: Vec<f64>,
    node_r_rows: Vec<usize>,
    node_q: Vec<f64>,
    merges: Vec<MergeNode>,
    cur_level: Vec<usize>,
    next_level: Vec<usize>,
    panel_work: Vec<f64>,
    q_merge_scratch: Vec<f64>,
}

impl TsqrWorkspace {
    /// Construct an empty workspace without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            tile_factors: Vec::new(),
            tile_tau: Vec::new(),
            tree_factors: Vec::new(),
            tree_tau: Vec::new(),
            node_r: Vec::new(),
            node_r_rows: Vec::new(),
            node_q: Vec::new(),
            merges: Vec::new(),
            cur_level: Vec::new(),
            next_level: Vec::new(),
            panel_work: Vec::new(),
            q_merge_scratch: Vec::new(),
        }
    }

    /// Pre-allocate all tile and reduction-tree buffers for `m × k` inputs (`need_q` controls
    /// whether full leaf and merge-node reflector storage for thin `Q` reconstruction is
    /// reserved).
    pub fn for_shape(m: usize, k: usize, need_q: bool) -> Self {
        let mut ws = Self::new();
        ws.prepare(m, k, need_q);
        ws
    }

    fn prepare(&mut self, m: usize, k: usize, need_q: bool) {
        if m == 0 || k == 0 {
            return;
        }

        let tile_h = choose_tile_height(m, k);
        let num_tiles = m.div_ceil(tile_h);
        let num_merges = num_tiles.saturating_sub(1);
        let total_nodes = num_tiles + num_merges;
        let kk = k * k;

        let tile_factor_len = if need_q { m * k } else { tile_h * k };
        let tile_tau_len = if need_q { num_tiles * k } else { k };
        let tree_factor_len = if need_q {
            num_merges * (2 * k) * k
        } else {
            (2 * k) * k
        };
        let tree_tau_len = if need_q { num_merges * k } else { k };

        ensure_len_zero(&mut self.tile_factors, tile_factor_len);
        ensure_len_zero(&mut self.tile_tau, tile_tau_len);
        ensure_len_zero(&mut self.tree_factors, tree_factor_len);
        ensure_len_zero(&mut self.tree_tau, tree_tau_len);
        ensure_len_zero(&mut self.node_r, total_nodes * kk);
        ensure_len_usize(&mut self.node_r_rows, total_nodes);

        if need_q {
            ensure_len_zero(&mut self.node_q, total_nodes * kk);
            ensure_len_zero(&mut self.q_merge_scratch, (2 * k) * k);
        }

        if self.merges.capacity() < num_merges {
            self.merges.reserve(num_merges - self.merges.capacity());
        }

        if self.cur_level.capacity() < num_tiles {
            self.cur_level
                .reserve(num_tiles - self.cur_level.capacity());
        }

        if self.next_level.capacity() < num_tiles {
            self.next_level
                .reserve(num_tiles - self.next_level.capacity());
        }

        ensure_len_zero(&mut self.panel_work, k);
    }
}

#[inline]
fn ensure_len_zero(v: &mut Vec<f64>, needed: usize) {
    if v.len() < needed {
        v.resize(needed, 0.0);
    }
}

#[inline]
fn ensure_len_usize(v: &mut Vec<usize>, needed: usize) {
    if v.len() < needed {
        v.resize(needed, 0);
    }
}

#[inline]
fn choose_tile_height(m: usize, k: usize) -> usize {
    (2 * k).max(MIN_TILE_ROWS).min(m.max(1))
}

#[inline]
fn hypot_f64(a: f64, b: f64) -> f64 {
    let aa = Magnitude::abs(a);
    let bb = Magnitude::abs(b);
    let (hi, lo) = if aa >= bb { (aa, bb) } else { (bb, aa) };

    if hi == 0.0 {
        return 0.0;
    }

    let r = lo / hi;
    hi * Elementary::sqrt(1.0 + r * r)
}

/// Overflow/underflow-safe Householder reflector on column `col` of column-major `a` (`rows × cols`),
/// returning `tau` (zero if tail norm is zero) and storing `v[1..]` below diagonal and `beta` on
/// diagonal `a[col * rows + col]`.
fn householder_col_cm(a: &mut [f64], rows: usize, col: usize) -> f64 {
    let base = col * rows;
    let tail_len = rows - col - 1;

    if tail_len == 0 {
        return 0.0;
    }

    // Scaled 2-norm (DLASSQ-style) to avoid overflow/underflow at extreme condition numbers.
    let mut scale = 0.0_f64;
    let mut sumsq = 1.0_f64;

    for r in (col + 1)..rows {
        let abs_v = Magnitude::abs(a[base + r]);

        if abs_v != 0.0 {
            if scale < abs_v {
                let ratio = scale / abs_v;
                sumsq = 1.0 + sumsq * ratio * ratio;
                scale = abs_v;
            } else {
                let ratio = abs_v / scale;
                sumsq += ratio * ratio;
            }
        }
    }

    if scale == 0.0 {
        return 0.0;
    }

    let tail_norm = scale * Elementary::sqrt(sumsq);
    let alpha = a[base + col];
    let x_norm = hypot_f64(alpha, tail_norm);

    if x_norm == 0.0 {
        return 0.0;
    }

    let beta = if alpha >= 0.0 { -x_norm } else { x_norm };
    let v0 = alpha - beta;
    let tau = (beta - alpha) / beta;
    let inv_v0 = 1.0 / v0;

    a[base + col] = beta;

    for r in (col + 1)..rows {
        a[base + r] *= inv_v0;
    }

    tau
}

/// Factor column-major `a` (`rows × cols`) in place into upper-trapezoidal `R` + unit-lower
/// Householder reflectors with coefficients in `tau[0..min(rows, cols)]`.
fn qr_panel_cm(a: &mut [f64], rows: usize, cols: usize, tau: &mut [f64], work: &mut [f64]) {
    let k_max = rows.min(cols);

    for j in 0..k_max {
        let t = householder_col_cm(a, rows, j);
        tau[j] = t;

        if t == 0.0 || j + 1 >= cols {
            continue;
        }

        let trailing = cols - (j + 1);
        let (left, right) = a.split_at_mut((j + 1) * rows);
        let v_col = &left[j * rows..(j + 1) * rows];

        for c in 0..trailing {
            let col_slice = &right[c * rows..(c + 1) * rows];
            let mut dot = col_slice[j];

            for r in (j + 1)..rows {
                dot = Arithmetic::mul_add(v_col[r], col_slice[r], dot);
            }

            work[c] = t * dot;
        }

        for c in 0..trailing {
            let w = work[c];

            if w == 0.0 {
                continue;
            }

            let neg_w = -w;
            let col_slice = &mut right[c * rows..(c + 1) * rows];
            col_slice[j] += neg_w;

            for r in (j + 1)..rows {
                col_slice[r] = Arithmetic::mul_add(v_col[r], neg_w, col_slice[r]);
            }
        }
    }
}

/// Apply stored Householder reflectors `Q = H_0 H_1 ... H_{k_max - 1}` from the left in place to
/// column-major `target` (`rows × ncols`).
fn apply_q_cm(
    factors: &[f64],
    rows: usize,
    k_max: usize,
    tau: &[f64],
    target: &mut [f64],
    ncols: usize,
) {
    for j in (0..k_max).rev() {
        let t = tau[j];

        if t == 0.0 {
            continue;
        }

        let v_col = &factors[j * rows..(j + 1) * rows];

        for c in 0..ncols {
            let col_slice = &mut target[c * rows..(c + 1) * rows];
            let mut dot = col_slice[j];

            for r in (j + 1)..rows {
                dot = Arithmetic::mul_add(v_col[r], col_slice[r], dot);
            }

            let scaled = -t * dot;
            col_slice[j] += scaled;

            for r in (j + 1)..rows {
                col_slice[r] = Arithmetic::mul_add(v_col[r], scaled, col_slice[r]);
            }
        }
    }
}

/// Apply stored Householder reflectors `Q` directly in place to a strided `MatrixViewMut` tile
/// (`rows × ncols`).
fn apply_q_view(
    factors: &[f64],
    rows: usize,
    k_max: usize,
    tau: &[f64],
    mut target: MatrixViewMut<'_, f64>,
) {
    let ncols = target.ncols();

    for j in (0..k_max).rev() {
        let t = tau[j];

        if t == 0.0 {
            continue;
        }

        let v_col = &factors[j * rows..(j + 1) * rows];

        for c in 0..ncols {
            let mut dot = target[(j, c)];

            for r in (j + 1)..rows {
                dot = Arithmetic::mul_add(v_col[r], target[(r, c)], dot);
            }

            let scaled = -t * dot;
            target[(j, c)] += scaled;

            for r in (j + 1)..rows {
                target[(r, c)] = Arithmetic::mul_add(v_col[r], scaled, target[(r, c)]);
            }
        }
    }
}

/// Copy upper-trapezoidal `R` (`r_rows × k`, where `r_rows = rows.min(k)`) from factored column-major
/// tile `src` (`rows × k`) into `dst` (`k × k`, column-major, zeroed below `r_rows`).
fn extract_r_block(src: &[f64], rows: usize, k: usize, dst: &mut [f64]) {
    let r_rows = rows.min(k);
    dst[..k * k].fill(0.0);

    for c in 0..k {
        let max_r = (c + 1).min(r_rows);

        for r in 0..max_r {
            dst[c * k + r] = src[c * rows + r];
        }
    }
}

/// Compute tiled tall-skinny Householder QR (`S = Q R`) directly on `s ∈ ℝ^{m × k}` (`m >= k`),
/// writing upper-triangular `R` into `r_out` (`k × k`) and optionally thin orthonormal `Q` into
/// `q_out` (`m × k`) with **zero warm-loop heap allocations**.
///
/// Remains accurate up to condition numbers `κ(S) ~ 10¹³` where normal equations `Sᵀ S` fail in
/// `f64`.
///
/// # Errors
///
/// Returns [`SolveError::DimensionMismatch`] if `m < k`, `r_out.shape() != (k, k)`, or
/// `q_out` is `Some` with shape `!= (m, k)`, or [`SolveError::NonFinite`] if `s` contains NaN or
/// infinity.
pub fn tsqr_f64(
    s: MatrixView<'_, f64>,
    mut q_out: Option<MatrixViewMut<'_, f64>>,
    mut r_out: MatrixViewMut<'_, f64>,
    work: &mut TsqrWorkspace,
) -> Result<(), SolveError> {
    let (m, k) = s.shape();

    if m < k {
        return Err(SolveError::DimensionMismatch {
            expected: (k, k),
            actual: (m, k),
        });
    }

    if r_out.shape() != (k, k) {
        return Err(SolveError::DimensionMismatch {
            expected: (k, k),
            actual: r_out.shape(),
        });
    }

    if let Some(ref q) = q_out
        && q.shape() != (m, k)
    {
        return Err(SolveError::DimensionMismatch {
            expected: (m, k),
            actual: q.shape(),
        });
    }

    for j in 0..k {
        for i in 0..m {
            if !s[(i, j)].is_finite() {
                return Err(SolveError::NonFinite);
            }
        }
    }

    if k == 0 {
        return Ok(());
    }

    let need_q = q_out.is_some();
    work.prepare(m, k, need_q);

    let tile_h = choose_tile_height(m, k);
    let num_tiles = m.div_ceil(tile_h);
    let kk = k * k;

    // 1. Leaf tile Householder QR pass.
    let mut tile_factor_off = 0usize;
    work.cur_level.clear();
    work.merges.clear();

    for t in 0..num_tiles {
        let r0 = t * tile_h;
        let r1 = (r0 + tile_h).min(m);
        let m_t = r1 - r0;
        let r_t = m_t.min(k);

        let f_off = if need_q { tile_factor_off } else { 0 };
        let tau_off = if need_q { t * k } else { 0 };
        let f_slice = &mut work.tile_factors[f_off..f_off + m_t * k];

        for c in 0..k {
            for r in 0..m_t {
                f_slice[c * m_t + r] = s[(r0 + r, c)];
            }
        }

        qr_panel_cm(
            f_slice,
            m_t,
            k,
            &mut work.tile_tau[tau_off..tau_off + r_t],
            &mut work.panel_work[..k],
        );

        extract_r_block(f_slice, m_t, k, &mut work.node_r[t * kk..(t + 1) * kk]);
        work.node_r_rows[t] = r_t;
        work.cur_level.push(t);

        if need_q {
            tile_factor_off += m_t * k;
        }
    }

    // 2. Binary-tree Householder reduction of stacked R blocks.
    let mut next_node = num_tiles;
    let mut tree_f_cursor = 0usize;
    let mut tree_tau_cursor = 0usize;

    while work.cur_level.len() > 1 {
        work.next_level.clear();
        let level_len = work.cur_level.len();
        let mut idx = 0usize;

        while idx + 1 < level_len {
            let left = work.cur_level[idx];
            let right = work.cur_level[idx + 1];
            let parent = next_node;
            next_node += 1;

            let l_rows = work.node_r_rows[left];
            let r_rows = work.node_r_rows[right];
            let comb_rows = l_rows + r_rows;
            let k_eff = comb_rows.min(k);

            let f_off = if need_q { tree_f_cursor } else { 0 };
            let tau_off = if need_q { tree_tau_cursor } else { 0 };

            {
                let f_slice = &mut work.tree_factors[f_off..f_off + comb_rows * k];
                let r_left = &work.node_r[left * kk..(left + 1) * kk];
                let r_right = &work.node_r[right * kk..(right + 1) * kk];

                for c in 0..k {
                    for r in 0..l_rows {
                        f_slice[c * comb_rows + r] = r_left[c * k + r];
                    }

                    for r in 0..r_rows {
                        f_slice[c * comb_rows + l_rows + r] = r_right[c * k + r];
                    }
                }

                qr_panel_cm(
                    f_slice,
                    comb_rows,
                    k,
                    &mut work.tree_tau[tau_off..tau_off + k_eff],
                    &mut work.panel_work[..k],
                );

                extract_r_block(
                    f_slice,
                    comb_rows,
                    k,
                    &mut work.node_r[parent * kk..(parent + 1) * kk],
                );
            }

            work.node_r_rows[parent] = k_eff;
            work.next_level.push(parent);

            if need_q {
                work.merges.push(MergeNode {
                    left,
                    right,
                    parent,
                    left_rows: l_rows,
                    right_rows: r_rows,
                    factor_offset: f_off,
                    tau_offset: tau_off,
                });
                tree_f_cursor += comb_rows * k;
                tree_tau_cursor += k_eff;
            }

            idx += 2;
        }

        if idx < level_len {
            let carried = work.cur_level[idx];
            work.next_level.push(carried);
        }

        core::mem::swap(&mut work.cur_level, &mut work.next_level);
    }

    let root = work.cur_level[0];
    let root_r = &work.node_r[root * kk..(root + 1) * kk];

    for c in 0..k {
        for r in 0..k {
            r_out[(r, c)] = if r <= c { root_r[c * k + r] } else { 0.0 };
        }
    }

    // 3. Optional top-down thin Q reconstruction (`Q ∈ ℝ^{m × k}`).
    if let Some(ref mut q_mat) = q_out {
        work.node_q[root * kk..(root + 1) * kk].fill(0.0);
        for i in 0..k {
            work.node_q[root * kk + i * k + i] = 1.0;
        }

        for m_idx in (0..work.merges.len()).rev() {
            let node = work.merges[m_idx];
            let comb_rows = node.left_rows + node.right_rows;
            let k_eff = comb_rows.min(k);
            let p_rows = work.node_r_rows[node.parent];

            let scratch = &mut work.q_merge_scratch[..comb_rows * k];
            scratch.fill(0.0);

            {
                let p_q = &work.node_q[node.parent * kk..(node.parent + 1) * kk];

                for c in 0..k {
                    for r in 0..p_rows {
                        scratch[c * comb_rows + r] = p_q[c * k + r];
                    }
                }
            }

            let f_slice =
                &work.tree_factors[node.factor_offset..node.factor_offset + comb_rows * k];
            let tau_slice = &work.tree_tau[node.tau_offset..node.tau_offset + k_eff];
            apply_q_cm(f_slice, comb_rows, k_eff, tau_slice, scratch, k);

            let (l_off, r_off) = (node.left * kk, node.right * kk);
            work.node_q[l_off..l_off + kk].fill(0.0);
            work.node_q[r_off..r_off + kk].fill(0.0);

            for c in 0..k {
                for r in 0..node.left_rows {
                    work.node_q[l_off + c * k + r] = scratch[c * comb_rows + r];
                }

                for r in 0..node.right_rows {
                    work.node_q[r_off + c * k + r] = scratch[c * comb_rows + node.left_rows + r];
                }
            }
        }

        // Apply leaf tile Householder reflectors directly into `q_out` tiles.
        let mut f_off = 0usize;

        for t in 0..num_tiles {
            let r0 = t * tile_h;
            let r1 = (r0 + tile_h).min(m);
            let m_t = r1 - r0;
            let r_t = work.node_r_rows[t];
            let mut q_tile = q_mat.slice_mut(r0..r1, 0..k)?;

            for c in 0..k {
                for r in 0..r_t {
                    q_tile[(r, c)] = work.node_q[t * kk + c * k + r];
                }

                for r in r_t..m_t {
                    q_tile[(r, c)] = 0.0;
                }
            }

            let f_slice = &work.tile_factors[f_off..f_off + m_t * k];
            let tau_slice = &work.tile_tau[t * k..t * k + r_t];
            apply_q_view(f_slice, m_t, r_t, tau_slice, q_tile);
            f_off += m_t * k;
        }
    }

    Ok(())
}

/// Compute only the upper-triangular `k × k` factor `R` via tiled tall-skinny Householder QR with
/// **zero warm-loop heap allocations**.
///
/// # Errors
///
/// Propagates [`SolveError`] from [`tsqr_f64`].
pub fn tsqr_f64_r_only(
    s: MatrixView<'_, f64>,
    r_out: MatrixViewMut<'_, f64>,
    work: &mut TsqrWorkspace,
) -> Result<(), SolveError> {
    tsqr_f64(s, None, r_out, work)
}

/// Convenience allocating wrapper computing thin `(Q, R)` (`Q ∈ ℝ^{m × k}`, `R ∈ ℝ^{k × k}`) via
/// [`tsqr_f64`].
///
/// # Errors
///
/// Propagates [`SolveError`] from [`tsqr_f64`] or matrix allocation.
pub fn tsqr_f64_alloc(s: MatrixView<'_, f64>) -> Result<(Mat<f64>, Mat<f64>), SolveError> {
    let (m, k) = s.shape();
    let mut q = Mat::<f64>::try_zeros(m, k)?;
    let mut r = Mat::<f64>::try_zeros(k, k)?;
    let mut work = TsqrWorkspace::for_shape(m, k, true);
    tsqr_f64(s, Some(q.view_mut()), r.view_mut(), &mut work)?;
    Ok((q, r))
}
