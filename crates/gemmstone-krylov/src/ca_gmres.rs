//! `s`-Step Communication-Avoiding GMRES (`CaGmres` / `CA-GMRES(s, m)`) with Monomial, Newton,
//! and Chebyshev matrix-powers bases and zero-allocation `MemStack`-backed tiled Householder
//! Tall-Skinny QR (`TSQR`) block orthogonalization.
#![forbid(unsafe_code)]

use crate::vec_ops::{
    par_basis_axpy, par_basis_dot_conj, par_dot_conj, par_norm_inf, par_norm2, par_scale_div_real,
};
use crate::{
    IterativeOptions, IterativeOutcome, KrylovError, StoppingNorm, TerminationReason,
    view_stopping_norm,
};
use gemmstone_core::{
    Accum, Arithmetic, Elementary, Executor, Float, Givens, KernelReal, KernelScalar, LANE_ALIGN,
    LinOp, MemBuffer, MemStack, One, Preconditioner, Scratch, SolveError, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_matrix::Col;

/// Polynomial basis used by the `s`-step matrix-powers kernel in [`CaGmres`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CaBasisKind {
    /// Scaled monomial basis `q_{k+1} = (A M^{-1} q_k) / ||A M^{-1} q_k||_2`.
    Monomial,
    /// Shifted Newton basis `q_{k+1} = ((A M^{-1} - theta_k I) q_k) / sigma_k` with Leja-ordered
    /// spectral shifts (default; well-conditioned for `s = 4..8`).
    #[default]
    Newton,
    /// Three-term Chebyshev polynomial basis scaled to `[lambda_min, lambda_max]`.
    Chebyshev,
}

/// Configuration options for [`CaGmres`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CaGmresOptions<R: KernelReal> {
    /// Standard Krylov restart length `m`, iteration budget, tolerances, and stopping norm.
    pub iterative: IterativeOptions<R>,
    /// Matrix-powers block step size `s >= 1` (default `4`).
    pub step_size: usize,
    /// Polynomial basis kind (`Monomial`, `Newton`, or `Chebyshev`; default `Newton`).
    pub basis: CaBasisKind,
    /// Optional explicit spectral bounds `(lambda_min, lambda_max)` for [`CaBasisKind::Chebyshev`]
    /// or [`CaBasisKind::Newton`] shifts (`None` estimates bounds automatically from the operator).
    pub spectral_bounds: Option<(R, R)>,
}

impl<R: KernelReal> Default for CaGmresOptions<R> {
    #[inline]
    fn default() -> Self {
        Self {
            iterative: IterativeOptions::default(),
            step_size: 4,
            basis: CaBasisKind::Newton,
            spectral_bounds: None,
        }
    }
}

impl<R: KernelReal> CaGmresOptions<R> {
    /// Construct [`CaGmresOptions`] from [`IterativeOptions`] with default `s = 4` and Newton basis.
    #[inline]
    pub const fn from_iterative(iterative: IterativeOptions<R>) -> Self {
        Self {
            iterative,
            step_size: 4,
            basis: CaBasisKind::Newton,
            spectral_bounds: None,
        }
    }

    /// Return a copy with [`Self::step_size`] (`s`) updated.
    #[inline]
    pub const fn with_step_size(mut self, step_size: usize) -> Self {
        self.step_size = step_size;
        self
    }

    /// Return a copy with [`Self::basis`] updated.
    #[inline]
    pub const fn with_basis(mut self, basis: CaBasisKind) -> Self {
        self.basis = basis;
        self
    }

    /// Return a copy with [`Self::spectral_bounds`] set to `Some((lambda_min, lambda_max))`.
    #[inline]
    pub const fn with_spectral_bounds(mut self, lambda_min: R, lambda_max: R) -> Self {
        self.spectral_bounds = Some((lambda_min, lambda_max));
        self
    }

    /// Return a copy with [`IterativeOptions::restart`] updated.
    #[inline]
    pub fn with_restart(mut self, restart: usize) -> Self {
        self.iterative.restart = restart;
        self
    }

    /// Return a copy with [`IterativeOptions::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.iterative.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`IterativeOptions::rtol`] updated.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.iterative.rtol = rtol;
        self
    }

    /// Return a copy with [`IterativeOptions::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.iterative.atol = atol;
        self
    }

    /// Return a copy with [`IterativeOptions::norm`] updated.
    #[inline]
    pub fn with_norm(mut self, norm: StoppingNorm) -> Self {
        self.iterative.norm = norm;
        self
    }

    fn validate(&self) -> Result<(), SolveError> {
        self.iterative.validate(true)?;

        if self.step_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "step_size",
                requirement: "at least one",
            });
        }

        if let Some((lo, hi)) = self.spectral_bounds
            && (!lo.is_finite() || !hi.is_finite() || hi < lo)
        {
            return Err(SolveError::InvalidOption {
                name: "spectral_bounds",
                requirement: "finite with lambda_min <= lambda_max",
            });
        }

        Ok(())
    }
}

/// `s`-Step Communication-Avoiding GMRES (`CA-GMRES(s, m)`) solver using tiled binary-tree
/// Householder `TSQR` block orthogonalization with **zero warm-loop heap allocations**.
#[derive(Clone, Copy, Debug, Default)]
pub struct CaGmres;

/// Default minimum leaf tile height for zero-alloc `MemStack` Householder TSQR.
const TSQR_MIN_TILE_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, Default)]
struct TsqrMergeNode {
    left: usize,
    right: usize,
    parent: usize,
    left_rows: usize,
    right_rows: usize,
    factor_offset: usize,
    tau_offset: usize,
}

#[inline]
fn tsqr_tile_height(m: usize, k: usize) -> usize {
    (2 * k).max(TSQR_MIN_TILE_ROWS).min(m.max(1))
}

fn tsqr_block_scratch_req<T: KernelScalar>(m: usize, k: usize) -> StackReq {
    if m == 0 || k == 0 {
        return StackReq::EMPTY;
    }

    let tile_h = tsqr_tile_height(m, k);
    let num_tiles = m.div_ceil(tile_h);
    let num_merges = num_tiles.saturating_sub(1);
    let total_nodes = num_tiles + num_merges;
    let kk = k * k;

    StackReq::new_aligned::<T>(m * k, LANE_ALIGN) // tile_factors
        .and(StackReq::new::<T::Real>(num_tiles * k)) // tile_tau
        .and(StackReq::new_aligned::<T>(
            num_merges * (2 * k) * k,
            LANE_ALIGN,
        )) // tree_factors
        .and(StackReq::new::<T::Real>(num_merges * k)) // tree_tau
        .and(StackReq::new_aligned::<T>(total_nodes * kk, LANE_ALIGN)) // node_r
        .and(StackReq::new::<usize>(total_nodes)) // node_r_rows
        .and(StackReq::new_aligned::<T>(total_nodes * kk, LANE_ALIGN)) // node_q
        .and(StackReq::new::<TsqrMergeNode>(num_merges)) // merges
        .and(StackReq::new::<usize>(num_tiles)) // cur_level
        .and(StackReq::new::<usize>(num_tiles)) // next_level
        .and(StackReq::new_aligned::<T>(k, LANE_ALIGN)) // panel_work
        .and(StackReq::new_aligned::<T>(2 * kk, LANE_ALIGN)) // q_merge_scratch
}

/// Overflow-safe Householder reflector for real or complex column `col` of column-major `a`
/// (`rows × cols`). Returns real `tau` (`0` if tail is zero), stores `beta` at `a[col * rows + col]`,
/// and stores reflector tail `v[1..]` below diagonal.
fn householder_col_cm<T: KernelScalar>(a: &mut [T], rows: usize, col: usize) -> T::Real {
    let base = col * rows;
    let tail_len = rows - col - 1;

    if tail_len == 0 {
        return T::Real::ZERO;
    }

    let mut scale = T::Real::ZERO;
    let mut sumsq = T::Real::ONE;

    for r in (col + 1)..rows {
        let abs_v = a[base + r].abs();

        if abs_v != T::Real::ZERO {
            if scale < abs_v {
                let ratio = KernelScalar::div_fast(scale, abs_v);
                sumsq = T::Real::ONE + sumsq * ratio * ratio;
                scale = abs_v;
            } else {
                let ratio = KernelScalar::div_fast(abs_v, scale);
                sumsq += ratio * ratio;
            }
        }
    }

    if scale == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let tail_norm = scale * sumsq.sqrt();
    let alpha = a[base + col];
    let alpha_abs = alpha.abs();
    let x_norm = alpha_abs.hypot(tail_norm);

    if x_norm == T::Real::ZERO {
        return T::Real::ZERO;
    }

    let beta = if T::IS_REAL {
        if alpha.real() >= T::Real::ZERO {
            T::from_real(-x_norm)
        } else {
            T::from_real(x_norm)
        }
    } else if alpha_abs == T::Real::ZERO {
        T::from_real(-x_norm)
    } else {
        let phase = alpha.scale(KernelScalar::div_fast(T::Real::ONE, alpha_abs));
        -phase.scale(x_norm)
    };

    let v0 = alpha - beta;
    let mut v_sq = T::Real::ONE;

    a[base + col] = beta;

    for r in (col + 1)..rows {
        let vr = KernelScalar::div_fast(a[base + r], v0);
        a[base + r] = vr;
        v_sq += vr.abs_sq();
    }

    KernelScalar::div_fast(T::Real::from_f64(2.0), v_sq)
}

/// Factor column-major `a` (`rows × cols`) in place into upper-trapezoidal `R` + unit-lower
/// Householder reflectors with real coefficients `tau`.
fn qr_panel_cm<T: KernelScalar>(
    a: &mut [T],
    rows: usize,
    cols: usize,
    tau: &mut [T::Real],
    work: &mut [T],
) {
    let k_max = rows.min(cols);

    for j in 0..k_max {
        let t = householder_col_cm(a, rows, j);
        tau[j] = t;

        if t == T::Real::ZERO || j + 1 >= cols {
            continue;
        }

        let trailing = cols - (j + 1);
        let (left, right) = a.split_at_mut((j + 1) * rows);
        let v_col = &left[j * rows..(j + 1) * rows];

        for c in 0..trailing {
            let col_slice = &right[c * rows..(c + 1) * rows];
            let mut dot = col_slice[j];

            for r in (j + 1)..rows {
                dot = Arithmetic::mul_add(v_col[r].conj(), col_slice[r], dot);
            }

            work[c] = dot.scale(t);
        }

        for c in 0..trailing {
            let w = work[c];

            if w == T::ZERO {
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
fn apply_q_cm<T: KernelScalar>(
    factors: &[T],
    rows: usize,
    k_max: usize,
    tau: &[T::Real],
    target: &mut [T],
    ncols: usize,
) {
    for j in (0..k_max).rev() {
        let t = tau[j];

        if t == T::Real::ZERO {
            continue;
        }

        let v_col = &factors[j * rows..(j + 1) * rows];

        for c in 0..ncols {
            let col_slice = &mut target[c * rows..(c + 1) * rows];
            let mut dot = col_slice[j];

            for r in (j + 1)..rows {
                dot = Arithmetic::mul_add(v_col[r].conj(), col_slice[r], dot);
            }

            let scaled = -dot.scale(t);
            col_slice[j] += scaled;

            for r in (j + 1)..rows {
                col_slice[r] = Arithmetic::mul_add(v_col[r], scaled, col_slice[r]);
            }
        }
    }
}

fn extract_r_block<T: KernelScalar>(src: &[T], rows: usize, k: usize, dst: &mut [T]) {
    let r_rows = rows.min(k);
    dst[..k * k].fill(T::ZERO);

    for c in 0..k {
        let max_r = (c + 1).min(r_rows);

        for r in 0..max_r {
            dst[c * k + r] = src[c * rows + r];
        }
    }
}

/// Zero-allocation `MemStack`-backed tiled binary-tree Householder Tall-Skinny QR (`TSQR`) of a
/// column-major `m × k` block (`m >= k`): writes orthonormal thin `Q` in place into `w_cm` and
/// upper-triangular `R` (`k × k`, column-major) into `r_out`.
fn tsqr_block_in_place<T: KernelScalar>(
    w_cm: &mut [T],
    m: usize,
    k: usize,
    r_out: &mut [T],
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if k == 0 || m == 0 {
        return Ok(());
    }

    if m < k {
        return Err(SolveError::DimensionMismatch {
            expected: (k, k),
            actual: (m, k),
        });
    }

    let tile_h = tsqr_tile_height(m, k);
    let num_tiles = m.div_ceil(tile_h);
    let num_merges = num_tiles.saturating_sub(1);
    let total_nodes = num_tiles + num_merges;
    let kk = k * k;

    let (mut tile_factors, stack) = stack.make_aligned_with::<T>(m * k, LANE_ALIGN, |_| T::ZERO);
    let (mut tile_tau, stack) = stack.make_with::<T::Real>(num_tiles * k, |_| T::Real::ZERO);
    let (mut tree_factors, stack) =
        stack.make_aligned_with::<T>(num_merges * (2 * k) * k, LANE_ALIGN, |_| T::ZERO);
    let (mut tree_tau, stack) = stack.make_with::<T::Real>(num_merges * k, |_| T::Real::ZERO);
    let (mut node_r, stack) =
        stack.make_aligned_with::<T>(total_nodes * kk, LANE_ALIGN, |_| T::ZERO);
    let (mut node_r_rows, stack) = stack.make_with::<usize>(total_nodes, |_| 0usize);
    let (mut node_q, stack) =
        stack.make_aligned_with::<T>(total_nodes * kk, LANE_ALIGN, |_| T::ZERO);
    let (mut merges, stack) =
        stack.make_with::<TsqrMergeNode>(num_merges, |_| TsqrMergeNode::default());
    let (mut cur_level, stack) = stack.make_with::<usize>(num_tiles, |_| 0usize);
    let (mut next_level, stack) = stack.make_with::<usize>(num_tiles, |_| 0usize);
    let (mut panel_work, stack) = stack.make_aligned_with::<T>(k, LANE_ALIGN, |_| T::ZERO);
    let (mut q_merge_scratch, _) = stack.make_aligned_with::<T>(2 * kk, LANE_ALIGN, |_| T::ZERO);

    // 1. Leaf tile Householder QR pass.
    let mut tile_factor_off = 0usize;

    for t in 0..num_tiles {
        let r0 = t * tile_h;
        let r1 = (r0 + tile_h).min(m);
        let m_t = r1 - r0;
        let r_t = m_t.min(k);

        let f_slice = &mut tile_factors[tile_factor_off..tile_factor_off + m_t * k];

        for c in 0..k {
            f_slice[c * m_t..(c + 1) * m_t].copy_from_slice(&w_cm[c * m + r0..c * m + r1]);
        }

        qr_panel_cm(
            f_slice,
            m_t,
            k,
            &mut tile_tau[t * k..t * k + r_t],
            &mut panel_work[..k],
        );

        extract_r_block(f_slice, m_t, k, &mut node_r[t * kk..(t + 1) * kk]);
        node_r_rows[t] = r_t;
        cur_level[t] = t;
        tile_factor_off += m_t * k;
    }

    // 2. Binary-tree Householder reduction of stacked R factors.
    let mut cur_len = num_tiles;
    let mut next_node = num_tiles;
    let mut merge_count = 0usize;
    let mut tree_f_cursor = 0usize;
    let mut tree_tau_cursor = 0usize;

    while cur_len > 1 {
        let mut next_len = 0usize;
        let mut idx = 0usize;

        while idx + 1 < cur_len {
            let left = cur_level[idx];
            let right = cur_level[idx + 1];
            let parent = next_node;
            next_node += 1;

            let l_rows = node_r_rows[left];
            let r_rows = node_r_rows[right];
            let comb_rows = l_rows + r_rows;
            let k_eff = comb_rows.min(k);

            let f_slice = &mut tree_factors[tree_f_cursor..tree_f_cursor + comb_rows * k];
            let r_left = &node_r[left * kk..(left + 1) * kk];
            let r_right = &node_r[right * kk..(right + 1) * kk];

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
                &mut tree_tau[tree_tau_cursor..tree_tau_cursor + k_eff],
                &mut panel_work[..k],
            );

            extract_r_block(
                f_slice,
                comb_rows,
                k,
                &mut node_r[parent * kk..(parent + 1) * kk],
            );
            node_r_rows[parent] = k_eff;
            next_level[next_len] = parent;
            next_len += 1;

            merges[merge_count] = TsqrMergeNode {
                left,
                right,
                parent,
                left_rows: l_rows,
                right_rows: r_rows,
                factor_offset: tree_f_cursor,
                tau_offset: tree_tau_cursor,
            };
            merge_count += 1;
            tree_f_cursor += comb_rows * k;
            tree_tau_cursor += k_eff;
            idx += 2;
        }

        if idx < cur_len {
            next_level[next_len] = cur_level[idx];
            next_len += 1;
        }

        cur_level[..next_len].copy_from_slice(&next_level[..next_len]);
        cur_len = next_len;
    }

    let root = cur_level[0];
    let root_r = &node_r[root * kk..(root + 1) * kk];

    for c in 0..k {
        for r in 0..k {
            r_out[c * k + r] = if r <= c { root_r[c * k + r] } else { T::ZERO };
        }
    }

    // 3. Top-down thin Q reconstruction directly back into `w_cm`.
    node_q[root * kk..(root + 1) * kk].fill(T::ZERO);

    for i in 0..k {
        node_q[root * kk + i * k + i] = T::ONE;
    }

    for m_idx in (0..merge_count).rev() {
        let node = merges[m_idx];
        let comb_rows = node.left_rows + node.right_rows;
        let k_eff = comb_rows.min(k);
        let p_rows = node_r_rows[node.parent];

        let scratch_q = &mut q_merge_scratch[..comb_rows * k];
        scratch_q.fill(T::ZERO);

        {
            let p_q = &node_q[node.parent * kk..(node.parent + 1) * kk];

            for c in 0..k {
                for r in 0..p_rows {
                    scratch_q[c * comb_rows + r] = p_q[c * k + r];
                }
            }
        }

        let f_slice = &tree_factors[node.factor_offset..node.factor_offset + comb_rows * k];
        let tau_slice = &tree_tau[node.tau_offset..node.tau_offset + k_eff];
        apply_q_cm(f_slice, comb_rows, k_eff, tau_slice, scratch_q, k);

        let (l_off, r_off) = (node.left * kk, node.right * kk);
        node_q[l_off..l_off + kk].fill(T::ZERO);
        node_q[r_off..r_off + kk].fill(T::ZERO);

        for c in 0..k {
            for r in 0..node.left_rows {
                node_q[l_off + c * k + r] = scratch_q[c * comb_rows + r];
            }

            for r in 0..node.right_rows {
                node_q[r_off + c * k + r] = scratch_q[c * comb_rows + node.left_rows + r];
            }
        }
    }

    let mut f_off = 0usize;

    for t in 0..num_tiles {
        let r0 = t * tile_h;
        let r1 = (r0 + tile_h).min(m);
        let m_t = r1 - r0;
        let r_t = node_r_rows[t];

        // Copy `node_q[t]` into a small tile buffer or directly into `w_cm` (column-major).
        // Apply leaf Householder reflectors using `tile_factors[f_off..]` onto `w_cm` rows r0..r1.
        for c in 0..k {
            let dst_col = &mut w_cm[c * m + r0..c * m + r1];

            for r in 0..r_t {
                dst_col[r] = node_q[t * kk + c * k + r];
            }

            dst_col[r_t..m_t].fill(T::ZERO);
        }

        let f_slice = &tile_factors[f_off..f_off + m_t * k];
        let tau_slice = &tile_tau[t * k..t * k + r_t];

        for j in (0..r_t).rev() {
            let tau_j = tau_slice[j];

            if tau_j == T::Real::ZERO {
                continue;
            }

            let v_col = &f_slice[j * m_t..(j + 1) * m_t];

            for c in 0..k {
                let col_slice = &mut w_cm[c * m + r0..c * m + r1];
                let mut dot = col_slice[j];

                for r in (j + 1)..m_t {
                    dot = Arithmetic::mul_add(v_col[r].conj(), col_slice[r], dot);
                }

                let scaled = -dot.scale(tau_j);
                col_slice[j] += scaled;

                for r in (j + 1)..m_t {
                    col_slice[r] = Arithmetic::mul_add(v_col[r], scaled, col_slice[r]);
                }
            }
        }

        f_off += m_t * k;
    }

    Ok(())
}

/// Generate `s` Leja-ordered shifts on `[center - radius, center + radius]` directly into `shifts`.
fn fill_leja_shifts<R: KernelReal>(center: R, radius: R, shifts: &mut [R]) {
    let s = shifts.len();

    if s == 0 {
        return;
    }

    if s == 1 || radius == R::ZERO {
        shifts.fill(center);
        return;
    }

    // Use Chebyshev points on [-1, 1] ordered by greedy Leja distance maximization.
    // Because `s` is small (`<= 32` in practice), simple O(s^2) greedy selection on the stack
    // avoids any heap allocation.
    let pi = R::from_f64(core::f64::consts::PI);
    let mut nodes = [R::ZERO; 64];
    let mut used = [false; 64];
    let count = s.min(64);

    for (i, node) in nodes.iter_mut().enumerate().take(count) {
        let angle = pi * R::from_f64((2 * i + 1) as f64 / (2 * count) as f64);
        *node = angle.cos();
    }

    // Pick endpoint closest to +1 first, then maximize product of distances to chosen points.
    shifts[0] = center + radius * nodes[0];
    used[0] = true;

    for k in 1..count {
        let mut best_idx = 0usize;
        let mut best_prod = R::from_f64(-1.0);

        for cand in 0..count {
            if used[cand] {
                continue;
            }

            let mut prod = R::ONE;
            let x = center + radius * nodes[cand];

            for &prev in &shifts[..k] {
                prod *= (x - prev).abs();
            }

            if prod > best_prod {
                best_prod = prod;
                best_idx = cand;
            }
        }

        used[best_idx] = true;
        shifts[k] = center + radius * nodes[best_idx];
    }

    shifts[count..s].fill(center);
}

fn apply_givens_col<T: KernelScalar>(
    h_col: &mut [T],
    rotations: &mut [Givens<T>],
    g: &mut [T],
    j: usize,
) -> Result<T::Real, SolveError> {
    for (i, rot) in rotations.iter().copied().enumerate().take(j) {
        let (h0, h1) = rot.apply_2(h_col[i], h_col[i + 1]);
        h_col[i] = h0;
        h_col[i + 1] = h1;
    }

    let (rot_j, r_jj) = Givens::lartg(h_col[j], h_col[j + 1]);

    if !r_jj.is_finite() || !rot_j.c.is_finite() || !rot_j.s.is_finite() {
        return Err(SolveError::NonFinite);
    }

    rotations[j] = rot_j;
    h_col[j] = r_jj;
    h_col[j + 1] = T::ZERO;

    let (g0, g1) = rot_j.apply_2(g[j], g[j + 1]);
    let res = g1.abs();

    if !g0.is_finite() || !res.is_finite() {
        return Err(SolveError::NonFinite);
    }

    g[j] = g0;
    g[j + 1] = g1;
    Ok(res)
}

fn solve_upper_triangular<T: KernelScalar>(
    h_cols: &[T],
    col_stride: usize,
    g: &[T],
    k: usize,
    y: &mut [T],
) -> Result<(), SolveError> {
    for i in (0..k).rev() {
        let mut sum = g[i];

        for col in (i + 1)..k {
            sum = Arithmetic::mul_add(-h_cols[col * col_stride + i], y[col], sum);
        }

        let diag = h_cols[i * col_stride + i];

        if !diag.is_finite() {
            return Err(SolveError::NonFinite);
        }

        if diag == T::ZERO {
            return Err(SolveError::singular(i));
        }

        let yi = KernelScalar::div_fast(sum, diag);

        if !yi.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        y[i] = yi;
    }

    Ok(())
}

impl CaGmres {
    /// Transient scratch required by [`CaGmres::solve_in_place`].
    pub fn scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        restart: usize,
        step_size: usize,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();

        if n == 0 {
            return StackReq::EMPTY;
        }

        let m = restart.max(1).min(n.max(1));
        let s = step_size.max(1).min(m);
        let mp1 = m + 1;
        let sp1 = s + 1;

        let v_basis = StackReq::new_aligned::<T>(n.saturating_mul(mp1), LANE_ALIGN);
        let q_panel = StackReq::new_aligned::<T>(n.saturating_mul(sp1), LANE_ALIGN);
        let w_panel = StackReq::new_aligned::<T>(n.saturating_mul(s), LANE_ALIGN);
        let h_req = StackReq::new_aligned::<T>(mp1.saturating_mul(m), LANE_ALIGN);
        let b_req = StackReq::new_aligned::<T>(sp1.saturating_mul(s), LANE_ALIGN);
        let g_proj = StackReq::new_aligned::<T>(mp1.saturating_mul(s), LANE_ALIGN);
        let r_new = StackReq::new_aligned::<T>(s.saturating_mul(s), LANE_ALIGN);
        let r_ext = StackReq::new_aligned::<T>(mp1.saturating_mul(sp1), LANE_ALIGN);
        let m_work = StackReq::new_aligned::<T>(mp1.saturating_mul(s), LANE_ALIGN);
        let rot_req = StackReq::new::<Givens<T>>(m);
        let vec_m = StackReq::new::<T>(mp1);
        let shifts = StackReq::new::<T::Real>(s);
        let vec_n = StackReq::new_aligned::<T>(n, LANE_ALIGN);

        let sub = op
            .apply_scratch_req(exec)
            .or(precond.apply_scratch_req(exec))
            .or(tsqr_block_scratch_req::<T>(n, s));

        // v_basis, q_panel, w_panel, h_raw, h_rot, b_mat, g_proj, dh_proj, r_new, r_ext,
        // m_work, h_panel, rotations, g_rhs, y_ls, shifts, work_z, work_r, dx
        v_basis
            .and(q_panel)
            .and(w_panel)
            .and(h_req)
            .and(h_req)
            .and(b_req)
            .and(g_proj)
            .and(g_proj)
            .and(r_new)
            .and(r_ext)
            .and(m_work)
            .and(m_work)
            .and(rot_req)
            .and(vec_m)
            .and(vec_m)
            .and(shifts)
            .and(vec_n)
            .and(vec_n)
            .and(vec_n)
            .and(sub)
    }

    /// Solve `A * x = b` in place using `s`-step Communication-Avoiding GMRES with TSQR block
    /// orthogonalization and **zero heap allocations**.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError`] if `op` is non-square, dimensions mismatch, `options` are invalid,
    /// tolerance scaling overflows, scratch is insufficient, execution is cancelled, or `op` /
    /// `precond` fails.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_in_place<
        's,
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
        P: Preconditioner<T> + ?Sized,
    >(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        mut x: VectorViewMut<'_, T>,
        options: CaGmresOptions<T::Real>,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<IterativeOutcome<T::Real>, SolveError> {
        exec.check_cancelled()?;
        let n = op.nrows();

        if op.ncols() != n {
            return Err(SolveError::NonSquare);
        }

        crate::plan::check_length(n, precond.dim())?;
        crate::plan::check_length(n, rhs.len())?;
        crate::plan::check_length(n, x.len())?;
        options.validate()?;

        if n == 0 {
            return Ok(IterativeOutcome::Converged {
                iterations: 0,
                residual: T::Real::ZERO,
            });
        }

        let mut scratch = scratch.into();

        if options.iterative.max_iterations == 0 {
            let stack = scratch.try_as_stack(crate::plan::initial_scratch_req(op, exec))?;
            return crate::plan::check_initial_guess(
                op,
                rhs,
                x.as_view(),
                options.iterative,
                exec,
                stack,
            );
        }

        let m = options.iterative.cycle_len().min(n).max(1);
        let s_max = options.step_size.max(1).min(m);
        let stack = scratch.try_as_stack(Self::scratch_req(op, precond, m, s_max, exec))?;

        let b_norm = view_stopping_norm(rhs, options.iterative.norm);

        if !b_norm.is_finite()
            || rhs.iter().any(|v| !v.is_finite())
            || x.as_view().iter().any(|v| !v.is_finite())
        {
            return Ok(IterativeOutcome::NotConverged {
                reason: TerminationReason::NonFinite,
                iterations: 0,
                last_residual: T::Real::from_f64(f64::NAN),
            });
        }

        let tol = crate::plan::compute_tolerance(options.iterative, b_norm)?;

        let mp1 = m + 1;
        let sp1 = s_max + 1;

        let (mut v_basis, stack) = stack.make_aligned_with::<T>(n * mp1, LANE_ALIGN, |_| T::ZERO);
        let (mut q_panel, stack) = stack.make_aligned_with::<T>(n * sp1, LANE_ALIGN, |_| T::ZERO);
        let (mut w_panel, stack) = stack.make_aligned_with::<T>(n * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut h_raw, stack) = stack.make_aligned_with::<T>(mp1 * m, LANE_ALIGN, |_| T::ZERO);
        let (mut h_rot, stack) = stack.make_aligned_with::<T>(mp1 * m, LANE_ALIGN, |_| T::ZERO);
        let (mut b_mat, stack) = stack.make_aligned_with::<T>(sp1 * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut g_proj, stack) =
            stack.make_aligned_with::<T>(mp1 * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut dh_proj, stack) =
            stack.make_aligned_with::<T>(mp1 * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut r_new, stack) =
            stack.make_aligned_with::<T>(s_max * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut r_ext, stack) = stack.make_aligned_with::<T>(mp1 * sp1, LANE_ALIGN, |_| T::ZERO);
        let (mut m_work, stack) =
            stack.make_aligned_with::<T>(mp1 * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut h_panel, stack) =
            stack.make_aligned_with::<T>(mp1 * s_max, LANE_ALIGN, |_| T::ZERO);
        let (mut rotations, stack) = stack.make_with::<Givens<T>>(m, |_| Givens::IDENTITY);
        let (mut g_rhs, stack) = stack.make_with::<T>(mp1, |_| T::ZERO);
        let (mut y_ls, stack) = stack.make_with::<T>(mp1, |_| T::ZERO);
        let (mut shifts, stack) = stack.make_with::<T::Real>(s_max, |_| T::Real::ZERO);
        let (mut work_z, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut work_r, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
        let (mut dx, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let mut est_bounds = options.spectral_bounds;
        let mut total_iters = 0usize;
        let mut prev_cycle_beta = T::Real::ZERO;
        let mut stagnant_cycles = 0usize;

        loop {
            for i in 0..n {
                work_r[i] = rhs[i];
            }
            op.apply(
                x.as_view(),
                VectorViewMut::from_slice(&mut work_r),
                Accum::Add,
                -T::ONE,
                exec,
                stack,
            )?;

            let beta = par_norm2(&work_r, exec);
            let res_norm = match options.iterative.norm {
                StoppingNorm::L2 => beta,
                StoppingNorm::LInf => par_norm_inf(&work_r, exec),
            };

            if !beta.is_finite() || !res_norm.is_finite() {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: res_norm,
                });
            }

            if res_norm <= tol {
                if x.as_view().iter().any(|v| !v.is_finite()) {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::NonFinite,
                        iterations: total_iters,
                        last_residual: T::Real::from_f64(f64::NAN),
                    });
                }

                return Ok(IterativeOutcome::Converged {
                    iterations: total_iters,
                    residual: res_norm,
                });
            }

            if total_iters >= options.iterative.max_iterations {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::MaxIterations,
                    iterations: total_iters,
                    last_residual: res_norm,
                });
            }

            if total_iters > 0
                && beta
                    >= prev_cycle_beta * (T::Real::ONE - T::Real::EPSILON * T::Real::from_f64(16.0))
            {
                stagnant_cycles += 1;

                if stagnant_cycles >= 3 {
                    return Ok(IterativeOutcome::NotConverged {
                        reason: TerminationReason::Stagnated,
                        iterations: total_iters,
                        last_residual: res_norm,
                    });
                }
            } else {
                stagnant_cycles = 0;
            }

            prev_cycle_beta = beta;
            let last_res = res_norm;

            // Initialize cycle: v_0 = r_0 / beta.
            par_scale_div_real(&work_r, beta, &mut v_basis[..n], exec);
            g_rhs.fill(T::ZERO);
            g_rhs[0] = T::from_real(beta);
            h_raw.fill(T::ZERO);
            h_rot.fill(T::ZERO);

            // Estimate spectral center/radius once for Newton/Chebyshev if not user-provided.
            if est_bounds.is_none()
                && matches!(options.basis, CaBasisKind::Newton | CaBasisKind::Chebyshev)
            {
                precond.apply(
                    VectorView::from_slice(&v_basis[..n]),
                    VectorViewMut::from_slice(&mut work_z),
                    exec,
                    stack,
                )?;
                op.apply(
                    VectorView::from_slice(&work_z),
                    VectorViewMut::from_slice(&mut work_r),
                    Accum::Replace,
                    T::ONE,
                    exec,
                    stack,
                )?;

                if let Ok(rayleigh) = par_dot_conj(&v_basis[..n], &work_r, exec) {
                    let c = rayleigh.real();

                    for i in 0..n {
                        work_r[i] = Arithmetic::mul_add(-T::from_real(c), v_basis[i], work_r[i]);
                    }

                    let spread = par_norm2(&work_r, exec);

                    if c.is_finite() && spread.is_finite() {
                        let rad = (spread * T::Real::from_f64(1.25)).max(T::Real::from_f64(1e-6));
                        est_bounds = Some((c - rad, c + rad));
                    }
                }
            }

            let steps_this_cycle = m.min(options.iterative.max_iterations - total_iters);
            let mut p = 0usize;
            let mut cycle_done = false;

            while p < steps_this_cycle && !cycle_done {
                exec.check_cancelled()?;
                let s = s_max.min(steps_this_cycle - p);
                let b_stride = s + 1;

                // 1. Matrix-powers kernel: generate Q[:, 0..=s] satisfying A M^{-1} Q[:, 0..s] = Q B_s.
                q_panel[..n].copy_from_slice(&v_basis[p * n..(p + 1) * n]);
                b_mat[..b_stride * s].fill(T::ZERO);

                let mut active_basis = options.basis;
                let (center, half_width) = match est_bounds {
                    Some((lo, hi)) => {
                        let c = (lo + hi) * T::Real::from_f64(0.5);
                        let d = ((hi - lo) * T::Real::from_f64(0.5)).max(T::Real::from_f64(1e-6));
                        (c, d)
                    }
                    None => (T::Real::ZERO, T::Real::ONE),
                };

                if active_basis == CaBasisKind::Newton {
                    fill_leja_shifts(center, half_width, &mut shifts[..s]);
                }

                let mut built_s = 0usize;

                for k in 0..s {
                    exec.check_cancelled()?;
                    let qk = &q_panel[k * n..(k + 1) * n];

                    precond.apply(
                        VectorView::from_slice(qk),
                        VectorViewMut::from_slice(&mut work_z),
                        exec,
                        stack,
                    )?;

                    if work_z.iter().any(|v| !v.is_finite()) {
                        return Ok(IterativeOutcome::NotConverged {
                            reason: TerminationReason::NonFinite,
                            iterations: total_iters,
                            last_residual: last_res,
                        });
                    }

                    op.apply(
                        VectorView::from_slice(&work_z),
                        VectorViewMut::from_slice(&mut work_r),
                        Accum::Replace,
                        T::ONE,
                        exec,
                        stack,
                    )?;

                    let q_next = &mut q_panel[(k + 1) * n..(k + 2) * n];

                    match active_basis {
                        CaBasisKind::Monomial => {
                            let sigma = par_norm2(&work_r, exec);

                            if !sigma.is_finite() {
                                return Ok(IterativeOutcome::NotConverged {
                                    reason: TerminationReason::NonFinite,
                                    iterations: total_iters,
                                    last_residual: last_res,
                                });
                            }

                            b_mat[k * b_stride + (k + 1)] = T::from_real(sigma);

                            if sigma > T::Real::ZERO {
                                par_scale_div_real(&work_r, sigma, q_next, exec);
                            } else {
                                q_next.fill(T::ZERO);
                            }
                        }
                        CaBasisKind::Newton => {
                            let theta = T::from_real(shifts[k]);
                            let qk_ref = &q_panel[k * n..(k + 1) * n];

                            for i in 0..n {
                                work_r[i] = Arithmetic::mul_add(-theta, qk_ref[i], work_r[i]);
                            }

                            let sigma = par_norm2(&work_r, exec);

                            if !sigma.is_finite() {
                                return Ok(IterativeOutcome::NotConverged {
                                    reason: TerminationReason::NonFinite,
                                    iterations: total_iters,
                                    last_residual: last_res,
                                });
                            }

                            b_mat[k * b_stride + k] = theta;
                            b_mat[k * b_stride + (k + 1)] = T::from_real(sigma);
                            let q_next = &mut q_panel[(k + 1) * n..(k + 2) * n];

                            if sigma > T::Real::ZERO {
                                par_scale_div_real(&work_r, sigma, q_next, exec);
                            } else {
                                q_next.fill(T::ZERO);
                            }
                        }
                        CaBasisKind::Chebyshev => {
                            let c_t = T::from_real(center);
                            let d_t = T::from_real(half_width);
                            let inv_d = KernelScalar::div_fast(T::Real::ONE, half_width);

                            if k == 0 {
                                let q0 = &q_panel[0..n];

                                for i in 0..n {
                                    work_r[i] =
                                        Arithmetic::mul_add(-c_t, q0[i], work_r[i]).scale(inv_d);
                                }

                                let nrm = par_norm2(&work_r, exec);

                                if !nrm.is_finite() || nrm > T::Real::from_f64(1e6) {
                                    // Fall back cleanly to scaled monomial if Chebyshev bounds overflow.
                                    active_basis = CaBasisKind::Monomial;
                                    // Recompute unshifted monomial step from A M^{-1} q_0.
                                    for i in 0..n {
                                        work_r[i] = Arithmetic::mul_add(
                                            c_t,
                                            q0[i],
                                            work_r[i].scale(half_width),
                                        );
                                    }
                                    let sigma = par_norm2(&work_r, exec);
                                    b_mat[k * b_stride + (k + 1)] = T::from_real(sigma);
                                    let q_next = &mut q_panel[(k + 1) * n..(k + 2) * n];

                                    if sigma > T::Real::ZERO {
                                        par_scale_div_real(&work_r, sigma, q_next, exec);
                                    } else {
                                        q_next.fill(T::ZERO);
                                    }
                                } else {
                                    b_mat[0] = c_t;
                                    b_mat[1] = d_t;
                                    q_panel[n..2 * n].copy_from_slice(&work_r);
                                }
                            } else {
                                let two_inv_d = inv_d * T::Real::from_f64(2.0);
                                let half_d = T::from_real(half_width * T::Real::from_f64(0.5));
                                let qk_ref = &q_panel[k * n..(k + 1) * n];
                                let qprev_ref = &q_panel[(k - 1) * n..k * n];

                                for i in 0..n {
                                    let shifted = Arithmetic::mul_add(-c_t, qk_ref[i], work_r[i]);
                                    work_r[i] = shifted.scale(two_inv_d) - qprev_ref[i];
                                }

                                let nrm = par_norm2(&work_r, exec);

                                if !nrm.is_finite() || nrm > T::Real::from_f64(1e6) {
                                    // Stop panel early here and process the well-scaled prefix.
                                    break;
                                }

                                b_mat[k * b_stride + (k - 1)] = half_d;
                                b_mat[k * b_stride + k] = c_t;
                                b_mat[k * b_stride + (k + 1)] = half_d;
                                q_panel[(k + 1) * n..(k + 2) * n].copy_from_slice(&work_r);
                            }
                        }
                    }

                    built_s = k + 1;
                }

                let s_cur = built_s.max(1);

                // 2. Copy W = Q[:, 1..=s_cur] and orthogonalize against V[:, 0..=p] with 2-pass DGKS.
                let v_cols = p + 1;
                w_panel[..s_cur * n].copy_from_slice(&q_panel[n..(s_cur + 1) * n]);
                g_proj[..v_cols * s_cur].fill(T::ZERO);

                for c in 0..s_cur {
                    let wc = &mut w_panel[c * n..(c + 1) * n];
                    let g_col = &mut g_proj[c * v_cols..(c + 1) * v_cols];
                    let dh_col = &mut dh_proj[..v_cols];

                    for pass in 0..2 {
                        if let Err(err) = par_basis_dot_conj(&v_basis, n, v_cols, wc, dh_col, exec)
                        {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: crate::arnoldi::termination_reason(err),
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }

                        if pass == 0 {
                            g_col.copy_from_slice(dh_col);
                        } else {
                            for (slot, &d) in g_col.iter_mut().zip(dh_col.iter()) {
                                *slot += d;
                            }
                        }

                        par_basis_axpy(&v_basis, n, v_cols, dh_col, true, wc, exec);
                    }
                }

                // 3. Tall-Skinny Householder QR (`TSQR`) on W (`n × s_cur`) -> W = V_new * R_new.
                r_new[..s_cur * s_cur].fill(T::ZERO);
                tsqr_block_in_place(
                    &mut w_panel[..s_cur * n],
                    n,
                    s_cur,
                    &mut r_new[..s_cur * s_cur],
                    stack,
                )?;

                // 4. Assemble R_ext (`(v_cols + s_cur) × (s_cur + 1)`):
                //    col 0 = e_p, col (1 + c) = [G[:, c]; R_new[:, c]].
                let ext_rows = v_cols + s_cur;
                let ext_cols = s_cur + 1;
                r_ext[..ext_rows * ext_cols].fill(T::ZERO);
                r_ext[p] = T::ONE;

                for c in 0..s_cur {
                    let col_off = (c + 1) * ext_rows;
                    r_ext[col_off..col_off + v_cols]
                        .copy_from_slice(&g_proj[c * v_cols..(c + 1) * v_cols]);

                    for r in 0..=c {
                        r_ext[col_off + v_cols + r] = r_new[c * s_cur + r];
                    }
                }

                // Determine numerically stable prefix `r_eff in 1..=s_cur` where `R_tri` diagonal
                // entries are well above breakdown tolerance.
                // `R_tri[r, c] = R_ext[p + r, c]` for `0 <= r, c < s_cur`.
                let rank_tol = T::Real::EPSILON.sqrt() * T::Real::from_f64(1e-2);
                let mut r_eff = 1usize;

                for c in 1..s_cur {
                    let diag_abs = r_ext[c * ext_rows + (p + c)].abs();
                    let mut col_sq = T::Real::ZERO;

                    for r in 0..ext_rows {
                        col_sq += r_ext[c * ext_rows + r].abs_sq();
                    }

                    let col_nrm = col_sq.sqrt();

                    if !diag_abs.is_finite()
                        || !col_nrm.is_finite()
                        || diag_abs <= rank_tol * col_nrm.max(T::Real::ONE)
                    {
                        break;
                    }

                    r_eff = c + 1;
                }

                // 5. Compute M = R_ext[:, 0..=r_eff] * B_s[0..=r_eff, 0..r_eff]
                //              - H_raw[:, 0..p] * G_top[0..p, 0..r_eff]
                //    (dimensions: `panel_rows × r_eff`, where `panel_rows = p + 1 + r_eff`).
                let panel_rows = p + 1 + r_eff;
                m_work[..panel_rows * r_eff].fill(T::ZERO);

                for c in 0..r_eff {
                    for l in 0..=(c + 1).min(r_eff) {
                        let b_lc = b_mat[c * b_stride + l];

                        if b_lc == T::ZERO {
                            continue;
                        }

                        for r in 0..panel_rows {
                            m_work[c * panel_rows + r] = Arithmetic::mul_add(
                                r_ext[l * ext_rows + r],
                                b_lc,
                                m_work[c * panel_rows + r],
                            );
                        }
                    }

                    if p > 0 && c > 0 {
                        // G_top[0..p, c] is stored at r_ext[c * ext_rows + 0..p].
                        for l in 0..p {
                            let g_lc = r_ext[c * ext_rows + l];

                            if g_lc == T::ZERO {
                                continue;
                            }

                            let h_max_r = (l + 2).min(p + 1);

                            for r in 0..h_max_r {
                                m_work[c * panel_rows + r] = Arithmetic::mul_add(
                                    -h_raw[l * mp1 + r],
                                    g_lc,
                                    m_work[c * panel_rows + r],
                                );
                            }
                        }
                    }
                }

                // 6. Solve H_panel * R_tri = M by column-wise forward substitution.
                h_panel[..panel_rows * r_eff].fill(T::ZERO);
                let mut valid_cols = 0usize;

                for c in 0..r_eff {
                    for r in 0..panel_rows {
                        let mut acc = m_work[c * panel_rows + r];

                        for l in 0..c {
                            let r_lc = r_ext[c * ext_rows + (p + l)];
                            acc = Arithmetic::mul_add(-h_panel[l * panel_rows + r], r_lc, acc);
                        }

                        let diag = r_ext[c * ext_rows + (p + c)];
                        let val = KernelScalar::div_fast(acc, diag);

                        if !val.is_finite() {
                            break;
                        }

                        h_panel[c * panel_rows + r] = val;
                    }

                    // Verify Hessenberg structure: entries strictly below subdiagonal must be tiny.
                    let sub_row = p + 1 + c;
                    let mut col_sq = T::Real::ZERO;
                    let mut leak_sq = T::Real::ZERO;

                    for r in 0..panel_rows {
                        let v_sq = h_panel[c * panel_rows + r].abs_sq();

                        if r <= sub_row {
                            col_sq += v_sq;
                        } else {
                            leak_sq += v_sq;
                        }
                    }

                    if !col_sq.is_finite()
                        || !leak_sq.is_finite()
                        || (c > 0 && leak_sq > T::Real::from_f64(1e-12) * col_sq.max(T::Real::ONE))
                    {
                        break;
                    }

                    valid_cols = c + 1;
                }

                let accept = valid_cols.max(1);
                let p_base = p;

                // 7. Commit `accept` orthonormal basis vectors, Hessenberg columns, and Givens.
                for c in 0..accept {
                    let j = p_base + c;
                    total_iters += 1;

                    let sub_val = h_panel[c * panel_rows + (j + 1)];
                    let h_next = sub_val.abs();

                    // Ensure subdiagonal entry is real nonnegative by absorbing phase into V[:, j+1].
                    let phase = if h_next > T::Real::ZERO {
                        sub_val.scale(KernelScalar::div_fast(T::Real::ONE, h_next))
                    } else {
                        T::ONE
                    };

                    let w_src = &w_panel[c * n..(c + 1) * n];
                    let v_dst = &mut v_basis[(j + 1) * n..(j + 2) * n];

                    if phase == T::ONE {
                        v_dst.copy_from_slice(w_src);
                    } else {
                        for (dst, &src) in v_dst.iter_mut().zip(w_src.iter()) {
                            *dst = KernelScalar::mul_fast(src, phase);
                        }

                        // Propagate phase into subsequent columns of `h_panel` if `c + 1 < accept`:
                        // V_new[:, c] was scaled by `phase`, so row `j + 1` of H scales by `conj(phase)`
                        // and column `c + 1` scales by `phase`.
                        let conj_phase = phase.conj();

                        for c2 in (c + 1)..accept {
                            h_panel[c2 * panel_rows + (j + 1)] = KernelScalar::mul_fast(
                                h_panel[c2 * panel_rows + (j + 1)],
                                conj_phase,
                            );
                        }

                        if c + 1 < accept {
                            for r in 0..panel_rows {
                                h_panel[(c + 1) * panel_rows + r] = KernelScalar::mul_fast(
                                    h_panel[(c + 1) * panel_rows + r],
                                    phase,
                                );
                            }
                        }
                    }

                    // Store column `j` in both unrotated `h_raw` and rotated `h_rot`.
                    let raw_col = &mut h_raw[j * mp1..(j + 1) * mp1];
                    let rot_col = &mut h_rot[j * mp1..(j + 1) * mp1];
                    raw_col.fill(T::ZERO);
                    rot_col.fill(T::ZERO);

                    for r in 0..=j {
                        let val = h_panel[c * panel_rows + r];
                        raw_col[r] = val;
                        rot_col[r] = val;
                    }

                    raw_col[j + 1] = T::from_real(h_next);
                    rot_col[j + 1] = T::from_real(h_next);

                    let est_res = match apply_givens_col(rot_col, &mut rotations, &mut g_rhs, j) {
                        Ok(r) => r,
                        Err(err) => {
                            return Ok(IterativeOutcome::NotConverged {
                                reason: crate::arnoldi::termination_reason(err),
                                iterations: total_iters,
                                last_residual: last_res,
                            });
                        }
                    };

                    let mut col_norm_sq = T::Real::ZERO;

                    for &entry in &raw_col[..=(j + 1)] {
                        col_norm_sq += entry.abs_sq();
                    }

                    let happy_breakdown =
                        h_next <= T::Real::EPSILON * col_norm_sq.sqrt().max(T::Real::ONE);
                    p = j + 1;

                    if est_res <= tol
                        || happy_breakdown
                        || total_iters >= options.iterative.max_iterations
                    {
                        cycle_done = true;
                        break;
                    }
                }
            }

            if let Err(err) = solve_upper_triangular(&h_rot, mp1, &g_rhs, p, &mut y_ls) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: crate::arnoldi::termination_reason(err),
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            dx.fill(T::ZERO);
            par_basis_axpy(&v_basis, n, p, &y_ls[..p], false, &mut dx, exec);

            precond.apply(
                VectorView::from_slice(&dx),
                VectorViewMut::from_slice(&mut work_z),
                exec,
                stack,
            )?;

            if work_z.iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }

            for row in 0..n {
                x[row] += work_z[row];
            }

            if x.as_view().iter().any(|v| !v.is_finite()) {
                return Ok(IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    iterations: total_iters,
                    last_residual: last_res,
                });
            }
        }
    }

    /// Start at zero and require convergence.
    ///
    /// # Errors
    ///
    /// Returns [`KrylovError::Solve`] on invalid inputs / operator failure or
    /// [`KrylovError::NotConverged`] if the solve stops without converging.
    pub fn solve<T: KernelScalar, A: LinOp<T> + ?Sized, P: Preconditioner<T> + ?Sized>(
        op: &A,
        precond: &P,
        rhs: VectorView<'_, T>,
        options: CaGmresOptions<T::Real>,
    ) -> Result<Col<T>, KrylovError<T::Real>> {
        let mut x = Col::try_zeros(rhs.len()).map_err(SolveError::from)?;
        let mut buf = MemBuffer::new(Self::scratch_req(
            op,
            precond,
            options.iterative.restart.max(1),
            options.step_size.max(1),
            Executor::Seq,
        ));
        let outcome = Self::solve_in_place(
            op,
            precond,
            rhs,
            x.view_mut(),
            options,
            Executor::Seq,
            &mut buf,
        )?;
        outcome.ensure_converged()?;
        Ok(x)
    }
}
