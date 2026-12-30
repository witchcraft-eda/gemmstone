//! Matrix-free $O(N)$ nested cluster basis construction via proxy surfaces and rank-revealing
//! column-pivoted QR Interpolative Decomposition (ID).
#![forbid(unsafe_code)]

use super::cluster::{H2ClusterNode, H2ClusterTree, StrongBlockPartition};
use alloc::{vec, vec::Vec};
use gemmstone_core::{Arithmetic, Elementary, Executor, Float, KernelScalar, MemStack, SolveError};
use gemmstone_matrix::Mat;

/// Leaf or internal nested cluster basis node storing the interpolation/transfer factors and the
/// original point indices of the selected skeletons.
#[derive(Clone, Debug)]
pub(crate) enum NestedBasisNode<T: KernelScalar> {
    /// Node does not participate in any far-field interaction (`rank == 0`).
    Empty,
    /// Leaf cluster basis `U_tau` (`|I_tau| × k_tau`) and `k_tau` skeleton point indices.
    Leaf { u: Mat<T>, skeletons: Vec<usize> },
    /// Internal cluster transfer matrices `E_left` (`k_left × k_tau`), `E_right`
    /// (`k_right × k_tau`), and `k_tau` skeleton point indices.
    Internal {
        e_left: Mat<T>,
        e_right: Mat<T>,
        skeletons: Vec<usize>,
    },
}

impl<T: KernelScalar> NestedBasisNode<T> {
    /// Skeleton rank `k_tau` of this cluster node.
    #[inline]
    pub(crate) fn rank(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Leaf { skeletons, .. } | Self::Internal { skeletons, .. } => skeletons.len(),
        }
    }

    /// Original point indices of this cluster's skeletons.
    #[inline]
    pub(crate) fn skeletons(&self) -> &[usize] {
        match self {
            Self::Empty => &[],
            Self::Leaf { skeletons, .. } | Self::Internal { skeletons, .. } => skeletons,
        }
    }
}

/// Parameters controlling proxy-surface Interpolative Decomposition.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ProxyIdParams {
    pub(crate) eta: f64,
    pub(crate) tol: f64,
    pub(crate) max_rank: usize,
    pub(crate) proxy_points: usize,
    pub(crate) transpose_kernel: bool,
}

/// Build the complete nested cluster basis tree bottom-up in parallel across each tree level via
/// `Executor`, evaluating only `O(k * proxy_points)` kernel entries per cluster (true `O(N)`
/// total work and memory, never touching the dense `N × N` matrix).
pub(crate) fn build_nested_basis_tree<T, F>(
    tree: &H2ClusterTree,
    points: &[&[f64]],
    partition: &StrongBlockPartition,
    kernel: &F,
    params: ProxyIdParams,
    exec: Executor<'_>,
) -> Result<Vec<NestedBasisNode<T>>, SolveError>
where
    T: KernelScalar,
    F: Fn(&[f64], &[f64]) -> T + Sync,
{
    let num_nodes = tree.nodes().len();
    let mut bases: Vec<NestedBasisNode<T>> = vec![NestedBasisNode::Empty; num_nodes];

    if num_nodes == 0 {
        return Ok(bases);
    }

    // Traverse levels strictly bottom-up so children's skeletons are ready before parents.
    for level in tree.levels().iter().rev() {
        exec.check_cancelled()?;
        let built =
            build_level_bases_rec(level, tree, points, partition, &bases, kernel, params, exec)?;

        for (&node_idx, basis) in level.iter().zip(built) {
            bases[node_idx] = basis;
        }
    }

    Ok(bases)
}

#[allow(clippy::too_many_arguments)]
fn build_level_bases_rec<T, F>(
    level_nodes: &[usize],
    tree: &H2ClusterTree,
    points: &[&[f64]],
    partition: &StrongBlockPartition,
    child_bases: &[NestedBasisNode<T>],
    kernel: &F,
    params: ProxyIdParams,
    exec: Executor<'_>,
) -> Result<Vec<NestedBasisNode<T>>, SolveError>
where
    T: KernelScalar,
    F: Fn(&[f64], &[f64]) -> T + Sync,
{
    let count = level_nodes.len();

    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count <= 2 {
        let mut out = Vec::with_capacity(count);

        for &node_idx in level_nodes {
            exec.check_cancelled()?;
            out.push(build_single_node_basis(
                node_idx,
                tree,
                points,
                partition,
                child_bases,
                kernel,
                params,
            )?);
        }

        return Ok(out);
    }

    let mid = count / 2;
    let (left_ids, right_ids) = level_nodes.split_at(mid);

    let (res_l, res_r) = exec.join(
        MemStack::new(&mut []),
        |le, _| {
            build_level_bases_rec(
                left_ids,
                tree,
                points,
                partition,
                child_bases,
                kernel,
                params,
                le,
            )
        },
        |re, _| {
            build_level_bases_rec(
                right_ids,
                tree,
                points,
                partition,
                child_bases,
                kernel,
                params,
                re,
            )
        },
    );

    let mut out = res_l?;
    out.extend(res_r?);

    Ok(out)
}

fn build_single_node_basis<T, F>(
    node_idx: usize,
    tree: &H2ClusterTree,
    points: &[&[f64]],
    partition: &StrongBlockPartition,
    child_bases: &[NestedBasisNode<T>],
    kernel: &F,
    params: ProxyIdParams,
) -> Result<NestedBasisNode<T>, SolveError>
where
    T: KernelScalar,
    F: Fn(&[f64], &[f64]) -> T + Sync,
{
    if !partition.needs_basis[node_idx] {
        return Ok(NestedBasisNode::Empty);
    }

    let node = &tree.nodes()[node_idx];

    // Collect candidate original point indices: leaf points for leaves, or concatenated child
    // skeletons for internal nodes.
    let (candidates, split_k) = if node.is_leaf() {
        (tree.perm()[node.range.clone()].to_vec(), 0usize)
    } else {
        let left_sk = node.left.map_or(&[][..], |l| child_bases[l].skeletons());
        let right_sk = node.right.map_or(&[][..], |r| child_bases[r].skeletons());
        let mut cands = Vec::with_capacity(left_sk.len() + right_sk.len());
        cands.extend_from_slice(left_sk);
        cands.extend_from_slice(right_sk);

        (cands, left_sk.len())
    };

    let m_cand = candidates.len();

    if m_cand == 0 {
        return Ok(NestedBasisNode::Empty);
    }

    // Degenerate zero-radius cluster (all candidate points coincide): 1 skeleton reproduces all.
    if node.radius == 0.0 {
        let skeletons = vec![candidates[0]];

        if node.is_leaf() {
            let mut u = Mat::try_zeros(m_cand, 1)?;

            for r in 0..m_cand {
                u[(r, 0)] = T::ONE;
            }

            return Ok(NestedBasisNode::Leaf { u, skeletons });
        }

        let right_len = m_cand - split_k;
        let mut e_left = Mat::try_zeros(split_k, 1)?;
        let mut e_right = Mat::try_zeros(right_len, 1)?;

        for r in 0..split_k {
            e_left[(r, 0)] = T::ONE;
        }

        for r in 0..right_len {
            e_right[(r, 0)] = T::ONE;
        }

        return Ok(NestedBasisNode::Internal {
            e_left,
            e_right,
            skeletons,
        });
    }

    // Generate two concentric proxy shells strictly enclosing the cluster box while remaining
    // strictly inside every admissible far-field partner (avoiding 2D log-capacity & Helmholtz
    // single-shell resonances).
    let dim = tree.dim();
    let proxy_pts = generate_proxy_shell_points(
        node,
        dim,
        params.eta,
        partition.min_far_center_dist[node_idx],
        params.proxy_points,
    );
    let n_proxy = proxy_pts.len();

    // Evaluate proxy matrix `M` (`n_proxy × m_cand`, column-major) whose columns correspond to
    // candidate points:
    // - Row basis (`!transpose_kernel`): `M[p, i] = conj(K(x_i, proxy_p))` so `M ≈ M[:, sk] * [I, T]`
    //   implies `K(C, P) = M^H ≈ [I; T^H] * K(sk, P)`.
    // - Column basis (`transpose_kernel`): `M[p, j] = K(proxy_p, x_j)` so `M ≈ M[:, sk] * [I, T]`
    //   implies `K(P, C) ≈ K(P, sk) * [I, T]`, hence `V_tau = [I; T^H]` gives `K(P, C) ≈ K(P, sk) V_tau^H`.
    let mut m_cols = vec![T::ZERO; n_proxy * m_cand];

    for (col_idx, &orig_idx) in candidates.iter().enumerate() {
        let pt = points[orig_idx];
        let base = col_idx * n_proxy;

        for (p_idx, proxy) in proxy_pts.iter().enumerate() {
            let val = if params.transpose_kernel {
                kernel(proxy.as_slice(), pt)
            } else {
                kernel(pt, proxy.as_slice()).conj()
            };

            if !val.is_finite() {
                return Err(SolveError::NonFinite);
            }

            m_cols[base + p_idx] = val;
        }
    }

    // Scale ID tolerance conservatively so nested multi-level errors across O(log N) levels
    // stay strictly below `params.tol`.
    let id_tol = (params.tol * 0.25).max(1e-14);
    let (sk_local, interp_mat) =
        column_pivoted_id(&mut m_cols, n_proxy, m_cand, id_tol, params.max_rank)?;

    let k = sk_local.len();
    let skeletons: Vec<usize> = sk_local.iter().map(|&idx| candidates[idx]).collect();

    if node.is_leaf() {
        return Ok(NestedBasisNode::Leaf {
            u: interp_mat,
            skeletons,
        });
    }

    let right_len = m_cand - split_k;
    let mut e_left = Mat::try_zeros(split_k, k)?;
    let mut e_right = Mat::try_zeros(right_len, k)?;

    for col in 0..k {
        for r in 0..split_k {
            e_left[(r, col)] = interp_mat[(r, col)];
        }

        for r in 0..right_len {
            e_right[(r, col)] = interp_mat[(split_k + r, col)];
        }
    }

    Ok(NestedBasisNode::Internal {
        e_left,
        e_right,
        skeletons,
    })
}

/// Generate deterministic quasi-uniform proxy points on two concentric shells around `node`.
fn generate_proxy_shell_points(
    node: &H2ClusterNode,
    dim: usize,
    eta: f64,
    min_far_center_dist: f64,
    total_points: usize,
) -> Vec<Vec<f64>> {
    let r_box = node.radius;
    // Place inner proxy shell as close to the true admissible far-field boundary as safely
    // possible (0.95 * min_far_center_dist) to maximize multipole decay rate (r_box / r1)^p and
    // keep skeleton ranks compact across all tree levels.
    let fallback_r1 = r_box * (1.0 + 1.8 / eta).max(2.4);
    let r1 = if min_far_center_dist.is_finite() {
        (0.95 * min_far_center_dist).max(1.35 * r_box)
    } else {
        fallback_r1
    };
    let r2 = 1.65 * r1;

    let n_outer = (total_points / 4).max(4).min(total_points);
    let n_inner = total_points.saturating_sub(n_outer).max(1);
    let mut out = Vec::with_capacity(n_inner + n_outer);

    append_shell(&mut out, &node.center, dim, r1, n_inner, 0.0);
    append_shell(&mut out, &node.center, dim, r2, n_outer, 0.37);

    out
}

fn append_shell(
    out: &mut Vec<Vec<f64>>,
    center: &[f64],
    dim: usize,
    radius: f64,
    count: usize,
    phase: f64,
) {
    if count == 0 {
        return;
    }

    match dim {
        1 => {
            // Two sides with geometrically spaced points on `[radius, 1.5 * radius]`.
            let half = count.div_ceil(2);

            for i in 0..half {
                let t = (i as f64) / (half.max(1) as f64);
                let dist = radius * (1.0 + 0.5 * t);
                out.push(vec![center[0] - dist]);

                if out.len() < out.capacity() {
                    out.push(vec![center[0] + dist]);
                }
            }
        }
        2 => {
            let step = core::f64::consts::TAU / (count as f64);

            for i in 0..count {
                let theta = phase + (i as f64) * step;
                let (s, c) = Elementary::sin_cos(theta);
                out.push(vec![center[0] + radius * c, center[1] + radius * s]);
            }
        }
        3 => {
            // Golden-angle Fibonacci lattice on S^2 for quasi-uniform 3D spherical quadrature.
            let golden_angle = core::f64::consts::PI * (3.0 - Elementary::sqrt(5.0));

            for i in 0..count {
                let z = 1.0 - (2.0 * (i as f64) + 1.0) / (count as f64);
                let rho = Elementary::sqrt((1.0 - z * z).max(0.0));
                let phi = phase + golden_angle * (i as f64);
                let (s, c) = Elementary::sin_cos(phi);
                out.push(vec![
                    center[0] + radius * rho * c,
                    center[1] + radius * rho * s,
                    center[2] + radius * z,
                ]);
            }
        }
        _ => {
            // Deterministic Halton/SplitMix normalized directions on S^{d-1}.
            let mut state = 0xD1B5_4A32_D192_ED03_u64 ^ ((count as u64).wrapping_mul(0x9E37_79B9));

            for _ in 0..count {
                let mut pt = vec![0.0_f64; dim];
                let mut norm_sq = 0.0_f64;

                for slot in &mut pt {
                    let g = next_normal_det(&mut state);
                    *slot = g;
                    norm_sq += g * g;
                }

                let inv_norm = if norm_sq > 0.0 {
                    radius / Elementary::sqrt(norm_sq)
                } else {
                    0.0
                };

                for d in 0..dim {
                    pt[d] = center[d] + pt[d] * inv_norm;
                }

                out.push(pt);
            }
        }
    }
}

#[inline]
fn next_u64_det(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_normal_det(state: &mut u64) -> f64 {
    const INV_2_53: f64 = 1.0 / ((1_u64 << 53) as f64);
    let u1 = (((next_u64_det(state) >> 11) + 1) as f64) * INV_2_53;
    let u2 = (((next_u64_det(state) >> 11) + 1) as f64) * INV_2_53;
    let r = Elementary::sqrt(-2.0 * Elementary::ln(u1));
    let (_s, c) = Elementary::sin_cos(core::f64::consts::TAU * u2);
    r * c
}

/// Column-pivoted Modified Gram-Schmidt QR + Interpolative Decomposition on column-major `m_cols`
/// (`n_rows × n_cols`).
///
/// Returns `(skeleton_cols, interp_mat)` where:
/// - `skeleton_cols` has length `k <= min(n_rows, n_cols, max_rank)`,
/// - `interp_mat` has shape `n_cols × k` and satisfies
///   `M_orig ≈ M_orig[:, skeleton_cols] * interp_mat^H`,
///   so `M_orig^H ≈ interp_mat * M_orig[:, skeleton_cols]^H`.
fn column_pivoted_id<T: KernelScalar>(
    m_cols: &mut [T],
    n_rows: usize,
    n_cols: usize,
    tol: f64,
    max_rank: usize,
) -> Result<(Vec<usize>, Mat<T>), SolveError> {
    let k_limit = n_rows.min(n_cols).min(max_rank);

    if k_limit == 0 {
        return Ok((Vec::new(), Mat::try_zeros(n_cols, 0)?));
    }

    let mut perm: Vec<usize> = (0..n_cols).collect();
    let mut col_sq = vec![0.0_f64; n_cols];
    let mut init_sq = vec![0.0_f64; n_cols];

    for j in 0..n_cols {
        let sq = col_norm_sq(&m_cols[j * n_rows..(j + 1) * n_rows]);
        col_sq[j] = sq;
        init_sq[j] = sq;
    }

    let mut r_mat = vec![T::ZERO; k_limit * n_cols];
    let mut rank = 0usize;
    let mut r00 = 0.0_f64;

    for step in 0..k_limit {
        // Select remaining column with largest squared residual norm.
        let mut piv = step;
        let mut best_sq = col_sq[step];

        for (j, &sq) in col_sq.iter().enumerate().take(n_cols).skip(step + 1) {
            if sq > best_sq {
                best_sq = sq;
                piv = j;
            }
        }

        // Recompute exact norm of the pivot candidate to avoid downdate cancellation.
        let exact_sq = col_norm_sq(&m_cols[piv * n_rows..(piv + 1) * n_rows]);
        let piv_norm = Elementary::sqrt(exact_sq);

        if step == 0 {
            if piv_norm == 0.0 || !piv_norm.is_finite() {
                break;
            }

            r00 = piv_norm;
        } else if !piv_norm.is_finite() || piv_norm <= tol * r00 {
            break;
        }

        // Swap columns `step` and `piv` across `m_cols`, `r_mat`, `perm`, `col_sq`, `init_sq`.
        if piv != step {
            perm.swap(step, piv);
            col_sq.swap(step, piv);
            init_sq.swap(step, piv);

            let a_off = step * n_rows;
            let b_off = piv * n_rows;

            for i in 0..n_rows {
                m_cols.swap(a_off + i, b_off + i);
            }

            for prev in 0..step {
                r_mat.swap(prev * n_cols + step, prev * n_cols + piv);
            }
        }

        // Re-orthogonalize pivot column against previous Q columns (second MGS pass for machine
        // precision orthogonality).
        if step > 0 {
            let (left_q, cur_and_right) = m_cols.split_at_mut(step * n_rows);
            let cur_col = &mut cur_and_right[..n_rows];

            for prev in 0..step {
                let q_prev = &left_q[prev * n_rows..(prev + 1) * n_rows];
                let g = dot_conj(q_prev, cur_col);

                if g != T::ZERO {
                    r_mat[prev * n_cols + step] += g;

                    for i in 0..n_rows {
                        cur_col[i] = Arithmetic::mul_add(-g, q_prev[i], cur_col[i]);
                    }
                }
            }
        }

        let cur_norm = Elementary::sqrt(col_norm_sq(&m_cols[step * n_rows..(step + 1) * n_rows]));

        if !cur_norm.is_finite() || (step > 0 && cur_norm <= tol * r00) || cur_norm == 0.0 {
            break;
        }

        r_mat[step * n_cols + step] = T::from_real(T::Real::from_f64(cur_norm));
        let inv_norm = T::Real::from_f64(1.0 / cur_norm);

        for v in &mut m_cols[step * n_rows..(step + 1) * n_rows] {
            *v = v.scale(inv_norm);
        }

        // Project remaining columns `step + 1 .. n_cols` onto `q_step`.
        let (q_and_left, rem_cols) = m_cols.split_at_mut((step + 1) * n_rows);
        let q_step = &q_and_left[step * n_rows..(step + 1) * n_rows];

        for j_rel in 0..(n_cols - (step + 1)) {
            let j = step + 1 + j_rel;
            let dst = &mut rem_cols[j_rel * n_rows..(j_rel + 1) * n_rows];
            let r_val = dot_conj(q_step, dst);
            r_mat[step * n_cols + j] = r_val;

            if r_val != T::ZERO {
                for i in 0..n_rows {
                    dst[i] = Arithmetic::mul_add(-r_val, q_step[i], dst[i]);
                }
            }

            let r_abs = r_val.abs().to_f64();
            let updated = col_sq[j] - r_abs * r_abs;

            if updated <= 1e-4 * init_sq[j] {
                col_sq[j] = col_norm_sq(dst);
                init_sq[j] = col_sq[j];
            } else {
                col_sq[j] = updated;
            }
        }

        rank = step + 1;
    }

    if rank == 0 {
        return Ok((Vec::new(), Mat::try_zeros(n_cols, 0)?));
    }

    // Solve upper-triangular `R_11 * T = R_12` by back-substitution for each non-skeleton column.
    let n_rem = n_cols - rank;
    let mut t_mat = vec![T::ZERO; rank * n_rem];

    for col_rel in 0..n_rem {
        let col = rank + col_rel;

        for row in (0..rank).rev() {
            let mut rhs = r_mat[row * n_cols + col];

            for k in (row + 1)..rank {
                rhs = Arithmetic::mul_add(-r_mat[row * n_cols + k], t_mat[col_rel * rank + k], rhs);
            }

            let diag = r_mat[row * n_cols + row];
            t_mat[col_rel * rank + row] = rhs / diag;
        }
    }

    // Assemble `interp_mat` (`n_cols × rank`) in original candidate ordering:
    // - Skeleton row `perm[c]` (`c < rank`): identity row `e_c^T`.
    // - Redundant row `perm[rank + col_rel]`: `(T[:, col_rel])^H` (conjugated!).
    let mut interp = Mat::try_zeros(n_cols, rank)?;

    for (c, &orig_row) in perm.iter().enumerate().take(rank) {
        interp[(orig_row, c)] = T::ONE;
    }

    for col_rel in 0..n_rem {
        let orig_row = perm[rank + col_rel];

        for c in 0..rank {
            interp[(orig_row, c)] = t_mat[col_rel * rank + c].conj();
        }
    }

    Ok((perm[..rank].to_vec(), interp))
}

#[inline]
fn col_norm_sq<T: KernelScalar>(col: &[T]) -> f64 {
    let mut acc = 0.0_f64;

    for &v in col {
        let a = v.abs().to_f64();
        acc += a * a;
    }

    acc
}

#[inline]
fn dot_conj<T: KernelScalar>(a: &[T], b: &[T]) -> T {
    let mut acc = T::ZERO;

    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = Arithmetic::mul_add(x.conj(), y, acc);
    }

    acc
}
