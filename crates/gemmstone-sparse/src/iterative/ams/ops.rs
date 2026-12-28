//! Sparse matrix algebra, smoothers, and smoothed-aggregation helpers for AMS.

use super::*;

pub(super) fn validate_a_and_grad<I: SparseIndex>(
    a: CompressedView<'_, f64, I>,
    discrete_grad: CompressedView<'_, f64, I>,
) -> Result<(), SolveError> {
    if a.nrows() != a.ncols() {
        return Err(SolveError::NonSquare);
    }

    if discrete_grad.nrows() != a.nrows() {
        return Err(SolveError::DimensionMismatch {
            expected: (a.nrows(), discrete_grad.ncols()),
            actual: (discrete_grad.nrows(), discrete_grad.ncols()),
        });
    }

    if a.values().iter().any(|v| !v.is_finite())
        || discrete_grad.values().iter().any(|v| !v.is_finite())
    {
        return Err(SolveError::NonFinite);
    }

    Ok(())
}

pub(super) fn to_usize_csr<I: SparseIndex>(
    view: CompressedView<'_, f64, I>,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let csr_i = view.to_csr()?;
    let ptrs: Vec<usize> = csr_i
        .pattern()
        .ptrs()
        .iter()
        .map(|p| p.to_usize())
        .collect();
    let indices: Vec<usize> = csr_i
        .pattern()
        .indices()
        .iter()
        .map(|idx| idx.to_usize())
        .collect();
    let pattern = CompressedPattern::new(Major::Row, view.nrows(), view.ncols(), ptrs, indices)?;

    Ok(CompressedMat::from_pattern_and_values(
        pattern,
        csr_i.values().to_vec(),
    )?)
}

pub(super) fn transpose_csr(
    mat: &CompressedMat<f64, usize>,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    Ok(mat.as_view().transpose().to_csr()?)
}

/// Build componentwise Hiptmair–Xu vector interpolation matrices `Π_x, Π_y, Π_z` from the discrete
/// gradient incidence matrix `G` and 3D node coordinates.
///
/// For each oriented edge `e = (i → j)` with `G_{e,i} < 0` and `G_{e,j} > 0`, the tangent vector
/// is `Δx_e = x_j - x_i` and `(Π_c)_{e,k} = 0.5 * |G_{e,k}| * (Δx_e)_c`. Single-endpoint edges
/// (eliminated boundary vertex) gracefully fall back to `0.5 * |G_{e,k}| * avg_edge_len`.
pub(super) fn build_pi_from_grad_and_coords(
    g_csr: &CompressedMat<f64, usize>,
    node_coords: &[[f64; 3]],
) -> Result<[CompressedMat<f64, usize>; 3], SolveError> {
    let n_edges = g_csr.nrows();
    let n_nodes = g_csr.ncols();
    let g_view = g_csr.as_view();

    // Pass 1: compute mean edge length across two-endpoint edges for single-endpoint fallback.
    let mut sum_len = 0.0_f64;
    let mut two_sided_count = 0usize;

    for e in 0..n_edges {
        let (cols, vals) = g_view.lane(e);
        if let Some(dx) = edge_tangent_from_row(cols, vals, node_coords) {
            let len = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
            if len.is_finite() && len > 0.0 {
                sum_len += len;
                two_sided_count += 1;
            }
        }
    }

    let avg_edge_len = if two_sided_count > 0 {
        sum_len / (two_sided_count as f64)
    } else {
        1.0
    };

    // Pass 2: assemble Π_x, Π_y, Π_z in CSR preserving strictly sorted column order from G.
    let mut ptrs = [
        Vec::with_capacity(n_edges + 1),
        Vec::with_capacity(n_edges + 1),
        Vec::with_capacity(n_edges + 1),
    ];
    let mut indices = [
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
    ];
    let mut values = [
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
        Vec::with_capacity(g_csr.nnz()),
    ];

    for p in &mut ptrs {
        p.push(0);
    }

    for e in 0..n_edges {
        let (cols, vals) = g_view.lane(e);
        let dx = edge_tangent_from_row(cols, vals, node_coords).unwrap_or([
            avg_edge_len,
            avg_edge_len,
            avg_edge_len,
        ]);

        for (&col, &g_val) in cols.iter().zip(vals) {
            let weight = 0.5 * g_val.abs();

            if weight == 0.0 {
                continue;
            }

            for c in 0..3 {
                let entry = weight * dx[c];

                if !entry.is_finite() {
                    return Err(SolveError::OutOfRange);
                }

                if entry != 0.0 {
                    indices[c].push(col);
                    values[c].push(entry);
                }
            }
        }

        for c in 0..3 {
            ptrs[c].push(indices[c].len());
        }
    }

    let [p0, p1, p2] = ptrs;
    let [i0, i1, i2] = indices;
    let [v0, v1, v2] = values;

    let pat0 = CompressedPattern::new(Major::Row, n_edges, n_nodes, p0, i0)?;
    let pat1 = CompressedPattern::new(Major::Row, n_edges, n_nodes, p1, i1)?;
    let pat2 = CompressedPattern::new(Major::Row, n_edges, n_nodes, p2, i2)?;

    Ok([
        CompressedMat::from_pattern_and_values(pat0, v0)?,
        CompressedMat::from_pattern_and_values(pat1, v1)?,
        CompressedMat::from_pattern_and_values(pat2, v2)?,
    ])
}

/// Extract oriented edge displacement `x_+ - x_-` from a CSR row of `G`, returning `None` when
/// the row does not contain both positive and negative entries.
pub(super) fn edge_tangent_from_row(
    cols: &[usize],
    vals: &[f64],
    node_coords: &[[f64; 3]],
) -> Option<[f64; 3]> {
    let mut pos_w = 0.0_f64;
    let mut neg_w = 0.0_f64;
    let mut pos_x = [0.0_f64; 3];
    let mut neg_x = [0.0_f64; 3];

    for (&col, &g) in cols.iter().zip(vals) {
        let coord = node_coords[col];

        if g > 0.0 {
            pos_w += g;
            pos_x[0] += g * coord[0];
            pos_x[1] += g * coord[1];
            pos_x[2] += g * coord[2];
        } else if g < 0.0 {
            let ag = -g;
            neg_w += ag;
            neg_x[0] += ag * coord[0];
            neg_x[1] += ag * coord[1];
            neg_x[2] += ag * coord[2];
        }
    }

    if pos_w > 0.0 && neg_w > 0.0 {
        Some([
            pos_x[0] / pos_w - neg_x[0] / neg_w,
            pos_x[1] / pos_w - neg_x[1] / neg_w,
            pos_x[2] / pos_w - neg_x[2] / neg_w,
        ])
    } else {
        None
    }
}

/// Compute exact sparse Galerkin product `Pᵀ A P` symmetrized to `0.5 * (M + Mᵀ)`, along with
/// the maximum diagonal cancellation bound `max_i (|P|ᵀ |A| |P|)_{ii}` for automatic zero-beta
/// detection.
pub(super) fn galerkin_triple_product(
    p_csr: &CompressedMat<f64, usize>,
    pt_csr: &CompressedMat<f64, usize>,
    a_csr: &CompressedMat<f64, usize>,
) -> Result<(CompressedMat<f64, usize>, f64), SolveError> {
    let (ap_csr, ap_abs_vals) = spgemm_csr_with_abs(a_csr, p_csr)?;
    let (raw_csr, max_abs_diag) = spgemm_pt_ap_with_diag_bound(pt_csr, &ap_csr, &ap_abs_vals)?;
    let sym_csr = symmetrize_csr(&raw_csr)?;

    Ok((sym_csr, max_abs_diag))
}

/// Sparse CSR multiplication `C = A * B`, also returning entrywise `(|A| * |B|)` aligned to
/// `C`'s sparsity pattern (entries where `|A| * |B| > 0` are retained for cancellation tracking).
pub(super) fn spgemm_csr_with_abs(
    a: &CompressedMat<f64, usize>,
    b: &CompressedMat<f64, usize>,
) -> Result<(CompressedMat<f64, usize>, Vec<f64>), SolveError> {
    let m = a.nrows();
    let n = b.ncols();
    let a_view = a.as_view();
    let b_view = b.as_view();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(a.nnz().max(b.nnz()));
    let mut values = Vec::with_capacity(a.nnz().max(b.nnz()));
    let mut abs_values = Vec::with_capacity(a.nnz().max(b.nnz()));
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n];
    let mut accum = vec![0.0_f64; n];
    let mut abs_accum = vec![0.0_f64; n];
    let mut touched = Vec::new();

    for i in 0..m {
        touched.clear();
        let (a_cols, a_vals) = a_view.lane(i);

        for (&k, &a_ik) in a_cols.iter().zip(a_vals) {
            if a_ik == 0.0 {
                continue;
            }

            let abs_a = a_ik.abs();
            let (b_cols, b_vals) = b_view.lane(k);

            for (&j, &b_kj) in b_cols.iter().zip(b_vals) {
                let prod = a_ik * b_kj;
                let abs_prod = abs_a * b_kj.abs();

                if marker[j] != i {
                    marker[j] = i;
                    touched.push(j);
                    accum[j] = prod;
                    abs_accum[j] = abs_prod;
                } else {
                    accum[j] += prod;
                    abs_accum[j] += abs_prod;
                }
            }
        }

        touched.sort_unstable();

        for &j in &touched {
            let v = accum[j];
            let av = abs_accum[j];

            if !v.is_finite() || !av.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if v != 0.0 || av != 0.0 {
                indices.push(j);
                values.push(v);
                abs_values.push(av);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, n, ptrs, indices)?;
    let mat = CompressedMat::from_pattern_and_values(pattern, values)?;

    Ok((mat, abs_values))
}

/// Compute `Pᵀ * (A P)` and `max_i (|P|ᵀ |A| |P|)_{ii}`.
pub(super) fn spgemm_pt_ap_with_diag_bound(
    pt: &CompressedMat<f64, usize>,
    ap: &CompressedMat<f64, usize>,
    ap_abs_vals: &[f64],
) -> Result<(CompressedMat<f64, usize>, f64), SolveError> {
    let m = pt.nrows();
    let n = ap.ncols();
    let pt_view = pt.as_view();
    let ap_ptrs = ap.pattern().ptrs();
    let ap_indices = ap.pattern().indices();
    let ap_vals = ap.values();

    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(m * 16);
    let mut values = Vec::with_capacity(m * 16);
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n];
    let mut accum = vec![0.0_f64; n];
    let mut touched = Vec::new();
    let mut max_abs_diag = 0.0_f64;

    for i in 0..m {
        touched.clear();
        let mut diag_abs_sum = 0.0_f64;
        let (pt_cols, pt_vals) = pt_view.lane(i);

        for (&k, &pt_ik) in pt_cols.iter().zip(pt_vals) {
            if pt_ik == 0.0 {
                continue;
            }

            let abs_pt = pt_ik.abs();
            let start = ap_ptrs[k];
            let end = ap_ptrs[k + 1];

            for pos in start..end {
                let j = ap_indices[pos];
                let ap_kj = ap_vals[pos];

                if j == i {
                    diag_abs_sum += abs_pt * ap_abs_vals[pos];
                }

                if ap_kj == 0.0 {
                    continue;
                }

                if marker[j] != i {
                    marker[j] = i;
                    touched.push(j);
                    accum[j] = pt_ik * ap_kj;
                } else {
                    accum[j] += pt_ik * ap_kj;
                }
            }
        }

        if diag_abs_sum > max_abs_diag {
            max_abs_diag = diag_abs_sum;
        }

        touched.sort_unstable();

        for &j in &touched {
            let v = accum[j];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if v != 0.0 || j == i {
                indices.push(j);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, n, ptrs, indices)?;
    let mat = CompressedMat::from_pattern_and_values(pattern, values)?;

    Ok((mat, max_abs_diag))
}

/// Exactly symmetrize a square CSR matrix into `0.5 * (M + Mᵀ)`.
pub(super) fn symmetrize_csr(
    mat: &CompressedMat<f64, usize>,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = mat.nrows();
    let mt = transpose_csr(mat)?;
    let v_a = mat.as_view();
    let v_t = mt.as_view();

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(mat.nnz());
    let mut values = Vec::with_capacity(mat.nnz());
    ptrs.push(0);

    for r in 0..n {
        let (ca, va) = v_a.lane(r);
        let (ct, vt) = v_t.lane(r);
        let mut ia = 0usize;
        let mut it = 0usize;

        while ia < ca.len() || it < ct.len() {
            let (col, val) = match (ca.get(ia), ct.get(it)) {
                (Some(&a_c), Some(&t_c)) if a_c == t_c => {
                    let avg = 0.5 * (va[ia] + vt[it]);
                    ia += 1;
                    it += 1;
                    (a_c, avg)
                }
                (Some(&a_c), Some(&t_c)) if a_c < t_c => {
                    let half = 0.5 * va[ia];
                    ia += 1;
                    (a_c, half)
                }
                (_, Some(&t_c)) => {
                    let half = 0.5 * vt[it];
                    it += 1;
                    (t_c, half)
                }
                (Some(&a_c), None) => {
                    let half = 0.5 * va[ia];
                    ia += 1;
                    (a_c, half)
                }
                (None, None) => break,
            };

            if !val.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if val != 0.0 || col == r {
                indices.push(col);
                values.push(val);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

pub(super) fn scale_csr(
    mat: &CompressedMat<f64, usize>,
    factor: f64,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let mut vals = Vec::with_capacity(mat.nnz());

    for &v in mat.values() {
        let s = v * factor;
        if !s.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        vals.push(s);
    }

    Ok(CompressedMat::from_pattern_and_values(
        mat.pattern().clone(),
        vals,
    )?)
}

pub(super) fn extract_diag(mat: &CompressedMat<f64, usize>) -> Vec<f64> {
    let n = mat.nrows();
    let mut diag = Vec::with_capacity(n);

    for r in 0..n {
        let d = mat
            .pattern()
            .find_offset(r, r)
            .map_or(0.0, |p| mat.values()[p]);
        diag.push(d);
    }

    diag
}

pub(super) fn compute_inv_diag(mat: &CompressedMat<f64, usize>) -> Result<Vec<f64>, SolveError> {
    let n = mat.nrows();
    let mut inv_diag = Vec::with_capacity(n);

    for r in 0..n {
        let d = mat
            .pattern()
            .find_offset(r, r)
            .map_or(0.0, |p| mat.values()[p]);
        let inv = if d > 0.0 { d.recip() } else { 0.0 };

        if !inv.is_finite() {
            return Err(SolveError::OutOfRange);
        }

        inv_diag.push(inv);
    }

    Ok(inv_diag)
}

pub(super) fn restrict_csr_columns(
    mat: &CompressedMat<f64, usize>,
    active_cols: &[usize],
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n_rows = mat.nrows();
    let n_old_cols = mat.ncols();
    let n_new_cols = active_cols.len();
    let mut old_to_new = vec![UNASSIGNED; n_old_cols];

    for (new_c, &old_c) in active_cols.iter().enumerate() {
        old_to_new[old_c] = new_c;
    }

    let view = mat.as_view();
    let mut ptrs = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::with_capacity(mat.nnz());
    let mut values = Vec::with_capacity(mat.nnz());
    ptrs.push(0);

    for r in 0..n_rows {
        let (cols, vals) = view.lane(r);

        for (&c, &v) in cols.iter().zip(vals) {
            let mapped = old_to_new[c];
            if mapped != UNASSIGNED {
                indices.push(mapped);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n_rows, n_new_cols, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

pub(super) fn extract_principal_submatrix_csr(
    mat: &CompressedMat<f64, usize>,
    kept: &[usize],
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = mat.nrows();
    let m = kept.len();
    let mut old_to_new = vec![UNASSIGNED; n];

    for (new_i, &old_i) in kept.iter().enumerate() {
        old_to_new[old_i] = new_i;
    }

    let view = mat.as_view();
    let mut ptrs = Vec::with_capacity(m + 1);
    let mut indices = Vec::with_capacity(mat.nnz());
    let mut values = Vec::with_capacity(mat.nnz());
    ptrs.push(0);

    for &old_r in kept {
        let (cols, vals) = view.lane(old_r);

        for (&old_c, &v) in cols.iter().zip(vals) {
            let new_c = old_to_new[old_c];
            if new_c != UNASSIGNED {
                indices.push(new_c);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, m, m, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}

pub(super) fn extract_principal_submatrix_csc(
    mat: &CompressedMat<f64, usize>,
    kept: &[usize],
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let sub_csr = extract_principal_submatrix_csr(mat, kept)?;
    Ok(sub_csr.to_csc()?)
}

/// Detect floating Neumann connected components (zero row sums) and return the sorted list of
/// unpinned nodes (pinning one node per floating component).
pub(super) fn detect_pinned_kept_nodes(mat: &CompressedMat<f64, usize>) -> Option<Vec<usize>> {
    let n = mat.nrows();
    let view = mat.as_view();
    let mut visited = vec![false; n];
    let mut pinned = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let mut any_pinned = false;

    for start in 0..n {
        if visited[start] {
            continue;
        }

        visited[start] = true;
        queue.push_back(start);
        comp.clear();

        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let (cols, vals) = view.lane(u);

            for (&v, &val) in cols.iter().zip(vals) {
                if val != 0.0 && !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }

        if comp.len() < 2 {
            continue;
        }

        let mut max_diag = 0.0_f64;
        let mut max_row_sum = 0.0_f64;
        let mut pin_node = comp[0];

        for &u in &comp {
            let (cols, vals) = view.lane(u);
            let mut row_sum = 0.0_f64;

            for (&v, &val) in cols.iter().zip(vals) {
                row_sum += val;
                if v == u && val > max_diag {
                    max_diag = val;
                    pin_node = u;
                }
            }

            max_row_sum = max_row_sum.max(row_sum.abs());
        }

        if max_diag > 0.0 && max_row_sum <= 1e-10 * max_diag {
            pinned[pin_node] = true;
            any_pinned = true;
        }
    }

    if !any_pinned {
        return None;
    }

    let kept: Vec<usize> = (0..n).filter(|&i| !pinned[i]).collect();
    Some(kept)
}

pub(super) fn add_relative_diagonal_shift_csc(
    mat: &CompressedMat<f64, usize>,
    tau: f64,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = mat.nrows();
    let view = mat.as_view();
    let diag = extract_diag(mat);
    let d_max = diag.iter().copied().fold(0.0_f64, f64::max);
    let floor_shift = if d_max > 0.0 { tau * d_max } else { tau };

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(mat.nnz() + n);
    let mut values = Vec::with_capacity(mat.nnz() + n);
    ptrs.push(0);

    for (r, &d) in diag.iter().enumerate() {
        let shift = (tau * d.abs()).max(floor_shift);
        let (cols, vals) = view.lane(r);
        let mut inserted = false;

        for (&c, &v) in cols.iter().zip(vals) {
            if !inserted && c > r {
                indices.push(r);
                values.push(shift);
                inserted = true;
            }

            if c == r {
                indices.push(c);
                values.push(v + shift);
                inserted = true;
            } else {
                indices.push(c);
                values.push(v);
            }
        }

        if !inserted {
            indices.push(r);
            values.push(shift);
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, n, ptrs, indices)?;
    let shifted_csr = CompressedMat::from_pattern_and_values(pattern, values)?;
    Ok(shifted_csr.to_csc()?)
}

/// Forward Gauss–Seidel sweeps on a symmetric CSR `FP64` matrix: `(D + L) Δx = rhs - A x`.
pub(super) fn gs_forward_csr(
    a: CompressedView<'_, f64, usize>,
    inv_diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a.nrows();

    for _ in 0..sweeps {
        for r in 0..n {
            if r.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let w = inv_diag[r];
            if w == 0.0 {
                continue;
            }

            let (cols, vals) = a.lane(r);
            let mut sum = rhs[r];

            for (&c, &v) in cols.iter().zip(vals) {
                if c != r {
                    sum -= v * x[c];
                }
            }

            x[r] = sum * w;
        }
    }

    Ok(())
}

/// Backward Gauss–Seidel sweeps on a symmetric CSR `FP64` matrix: `(D + U) Δx = rhs - A x`.
pub(super) fn gs_backward_csr(
    a: CompressedView<'_, f64, usize>,
    inv_diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    let n = a.nrows();

    for _ in 0..sweeps {
        for r in (0..n).rev() {
            if r.is_multiple_of(128) {
                exec.check_cancelled()?;
            }

            let w = inv_diag[r];
            if w == 0.0 {
                continue;
            }

            let (cols, vals) = a.lane(r);
            let mut sum = rhs[r];

            for (&c, &v) in cols.iter().zip(vals) {
                if c != r {
                    sum -= v * x[c];
                }
            }

            x[r] = sum * w;
        }
    }

    Ok(())
}

/// Symmetric Gauss–Seidel sweeps (forward followed by backward) on a symmetric CSR `FP64` matrix.
pub(super) fn sgs_smooth_csr(
    a: CompressedView<'_, f64, usize>,
    inv_diag: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    sweeps: usize,
    exec: Executor<'_>,
) -> Result<(), SolveError> {
    for _ in 0..sweeps {
        gs_forward_csr(a, inv_diag, rhs, x, 1, exec)?;
        gs_backward_csr(a, inv_diag, rhs, x, 1, exec)?;
    }

    Ok(())
}

/// Ruge–Stüben negative off-diagonal strong-connection greedy aggregation.
///
/// Edge `(u, v)` is strong when `-a_{uv} >= theta * max_{k != u} (-a_{uk})`. This handles
/// both 7-point FD stencils, 27-point 3D `Q_1` FEM stencils (where `-a_{uv} / a_{uu} = 1/16`),
/// and anisotropic vector-Poisson operators `Π_cᵀ A Π_c` (automatically semi-coarsening along
/// elliptic negative-coupling planes).
pub(super) fn build_ruge_stuben_aggregates(
    a: &CompressedMat<f64, usize>,
    theta: f64,
) -> (Vec<usize>, usize) {
    let n = a.nrows();
    let view = a.as_view();
    let mut strong_adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    for (u, adj_u) in strong_adj.iter_mut().enumerate() {
        let (cols, vals) = view.lane(u);
        let mut max_neg = 0.0_f64;

        for (&v, &val) in cols.iter().zip(vals) {
            if v != u {
                let neg = -val;
                if neg > max_neg {
                    max_neg = neg;
                }
            }
        }

        if max_neg <= 0.0 {
            continue;
        }

        let cutoff = theta * max_neg;
        for (&v, &val) in cols.iter().zip(vals) {
            if v != u {
                let neg = -val;
                if neg >= cutoff && neg > 0.0 {
                    adj_u.push((v, neg));
                }
            }
        }
    }

    let mut agg_of = vec![UNASSIGNED; n];
    let mut agg_sizes: Vec<usize> = Vec::new();

    // Pass 1: Seed aggregates at unassigned nodes whose strong neighbors are all unassigned.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED || strong_adj[u].is_empty() {
            continue;
        }

        let all_free = strong_adj[u].iter().all(|&(v, _)| agg_of[v] == UNASSIGNED);

        if all_free {
            let id = agg_sizes.len();
            agg_of[u] = id;
            let mut size = 1usize;

            for &(v, _) in &strong_adj[u] {
                if agg_of[v] == UNASSIGNED {
                    agg_of[v] = id;
                    size += 1;
                }
            }

            agg_sizes.push(size);
        }
    }

    // Pass 2: Attach remaining unassigned nodes to their strongest assigned neighbor,
    // balancing aggregate sizes on ties.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }

        let mut best_agg = UNASSIGNED;
        let mut best_score = -1.0_f64;

        for &(v, strength) in &strong_adj[u] {
            let av = agg_of[v];
            if av != UNASSIGNED {
                let score = strength / (agg_sizes[av] as f64);
                if score > best_score {
                    best_score = score;
                    best_agg = av;
                }
            }
        }

        if best_agg != UNASSIGNED {
            agg_of[u] = best_agg;
            agg_sizes[best_agg] += 1;
        }
    }

    // Pass 3: Group leftover unassigned nodes with their remaining unassigned strong neighbors.
    for u in 0..n {
        if agg_of[u] != UNASSIGNED {
            continue;
        }

        let id = agg_sizes.len();
        agg_of[u] = id;
        let mut size = 1usize;

        for &(v, _) in &strong_adj[u] {
            if agg_of[v] == UNASSIGNED {
                agg_of[v] = id;
                size += 1;
            }
        }

        agg_sizes.push(size);
    }

    (agg_of, agg_sizes.len())
}

/// Estimate an upper bound on `ρ(D⁻¹ A)` using 12 deterministic power iterations capped by
/// the Gershgorin bound.
pub(super) fn estimate_d_inv_a_spectral_radius(
    a: &CompressedMat<f64, usize>,
    inv_diag: &[f64],
) -> f64 {
    let n = a.nrows();

    if n == 0 {
        return 0.0;
    }

    let view = a.as_view();
    let mut gersh = 0.0_f64;

    for (i, &w) in inv_diag.iter().enumerate() {
        if w == 0.0 {
            continue;
        }

        let (_, vals) = view.lane(i);
        let row_abs: f64 = vals.iter().map(|v| v.abs()).sum();
        gersh = gersh.max(w * row_abs);
    }

    if !gersh.is_finite() || gersh <= 0.0 {
        return 0.0;
    }

    let mut v: Vec<f64> = (0..n)
        .map(|i| {
            let h = i.wrapping_mul(2_654_435_761).wrapping_add(1_013_904_223);
            let frac = ((h >> 16) & 0xFFFF) as f64 / 32768.0 - 1.0;
            if frac == 0.0 { 0.5 } else { frac }
        })
        .collect();
    let mut w = vec![0.0_f64; n];

    let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm0 > 0.0 {
        for x in &mut v {
            *x /= norm0;
        }
    }

    let mut lambda = 0.0_f64;

    for _ in 0..12 {
        let mut norm_sq = 0.0_f64;

        for i in 0..n {
            let inv_d = inv_diag[i];
            if inv_d == 0.0 {
                w[i] = 0.0;
                continue;
            }

            let (cols, vals) = view.lane(i);
            let mut sum = 0.0_f64;

            for (&c, &val) in cols.iter().zip(vals) {
                sum += val * v[c];
            }

            let val_w = inv_d * sum;
            w[i] = val_w;
            norm_sq += val_w * val_w;
        }

        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 1e-30 {
            break;
        }

        lambda = norm;
        for i in 0..n {
            v[i] = w[i] / norm;
        }
    }

    (1.1 * lambda).min(gersh).max(1.0)
}

/// Build symmetric smoothed-aggregation prolongator `P = (I - ω D⁻¹ A) P_0` (`n × n_coarse` CSR),
/// where `P_0` is the piecewise-constant aggregate indicator (`P_0 1 = 1`).
pub(super) fn build_sa_prolongator(
    a: &CompressedMat<f64, usize>,
    inv_diag: &[f64],
    agg_of: &[usize],
    n_coarse: usize,
    omega: f64,
) -> Result<CompressedMat<f64, usize>, SolveError> {
    let n = a.nrows();
    let view = a.as_view();

    let mut ptrs = Vec::with_capacity(n + 1);
    let mut indices = Vec::with_capacity(a.nnz());
    let mut values = Vec::with_capacity(a.nnz());
    ptrs.push(0);

    let mut marker = vec![UNASSIGNED; n_coarse];
    let mut accum = vec![0.0_f64; n_coarse];
    let mut touched = Vec::new();

    for i in 0..n {
        touched.clear();

        let self_agg = agg_of[i];
        marker[self_agg] = i;
        touched.push(self_agg);
        accum[self_agg] = 1.0;

        let inv_d = inv_diag[i];
        if omega > 0.0 && inv_d > 0.0 {
            let scale = -omega * inv_d;
            let (cols, vals) = view.lane(i);

            for (&j, &a_ij) in cols.iter().zip(vals) {
                let cj = agg_of[j];
                let term = scale * a_ij;

                if marker[cj] != i {
                    marker[cj] = i;
                    touched.push(cj);
                    accum[cj] = term;
                } else {
                    accum[cj] += term;
                }
            }
        }

        touched.sort_unstable();

        for &c in &touched {
            let v = accum[c];

            if !v.is_finite() {
                return Err(SolveError::OutOfRange);
            }

            if v != 0.0 {
                indices.push(c);
                values.push(v);
            }
        }

        ptrs.push(indices.len());
    }

    let pattern = CompressedPattern::new(Major::Row, n, n_coarse, ptrs, indices)?;
    Ok(CompressedMat::from_pattern_and_values(pattern, values)?)
}
