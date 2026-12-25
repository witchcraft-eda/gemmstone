//! Sparse least squares by COLAMD-ordered flat CSR Givens QR.
use crate::lu::ordering::colamd_order_raw;
use crate::{CompressedView, Major, SolveError, SparseIndex};
use gemmstone_core::{NumericError, givens::Givens};

/// COLAMD-ordered sparse QR of a tall, full-column-rank real matrix.
///
/// The factor stores the upper-triangular `R` factor in flat CSR arrays (`r_ptrs`, `r_cols`,
/// `r_vals`) and a flat sequence of Givens plane rotations, without forming normal equations or
/// dense `m × n` copies. Columns are permuted via COLAMD and rows are inserted in George–Heath
/// leading-column order to minimize fill-in; [`Self::solve_into`] runs with zero heap allocations.
#[derive(Debug, Clone)]
pub struct SparseQr {
    rows: usize,
    cols: usize,
    /// `col_perm[k]` is the original column index placed at ordered column `k`.
    col_perm: Vec<usize>,
    /// Elementary transpositions that map a permuted solution `y` back into original column order.
    unperm_swaps: Vec<(usize, usize)>,
    /// Flat CSR row pointers for upper-triangular `R` (`len == cols + 1`).
    r_ptrs: Vec<usize>,
    /// Flat CSR column indices for `R` (`r_cols[r_ptrs[i]] == i` is the diagonal).
    r_cols: Vec<usize>,
    /// Flat CSR numerical values for `R`.
    r_vals: Vec<f64>,
    /// Original row indices of active rows in Givens insertion order.
    row_order: Vec<usize>,
    /// Sorted unique original indices of active rows (for untouched-row residual norm scanning).
    sorted_active_rows: Vec<usize>,
    /// Boundaries into `rotations` for each entry of `row_order` (`len == row_order.len() + 1`).
    rot_ptrs: Vec<usize>,
    /// Plane rotations `(ordered_col_j, givens)` applied during row insertion.
    rotations: Vec<(usize, Givens<f64>)>,
}

/// Decompose the unpermutation `out[orig] = y[inv_col_perm[orig]]` into `< n` in-place swaps.
fn build_unperm_swaps(inv_col_perm: &[usize]) -> Vec<(usize, usize)> {
    let n = inv_col_perm.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut pos: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::new();
    for (i, &want) in inv_col_perm.iter().enumerate() {
        let j = pos[want];
        if i != j {
            swaps.push((i, j));
            let cur_i = cur[i];
            cur.swap(i, j);
            pos[want] = i;
            pos[cur_i] = j;
        }
    }
    swaps
}

impl SparseQr {
    /// Factor a real CSR or CSC matrix. Returns [`NumericError::RankDeficient`]
    /// if the matrix lacks full column rank. Wide matrices are rejected with
    /// [`SolveError::DimensionMismatch`].
    pub fn new<I: SparseIndex>(a: CompressedView<'_, f64, I>) -> Result<Self, SolveError> {
        let (m, n) = (a.nrows(), a.ncols());
        if m < n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, n),
                actual: (m, n),
            });
        }

        // Validate finiteness and collect strictly nonzero entries without allocating O(m) storage
        // (so sparse matrices with arbitrarily many empty rows stay O(nnz + n)).
        let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(a.nnz());
        let mut scale = vec![0.0_f64; n];
        for lane in 0..a.major_dim() {
            let (idx, vals) = a.lane(lane);
            for (&minor, &v) in idx.iter().zip(vals) {
                if !v.is_finite() {
                    return Err(NumericError::NonFinite.into());
                }
                let (i, j) = match a.major() {
                    Major::Row => (lane, minor.to_usize()),
                    Major::Col => (minor.to_usize(), lane),
                };
                if v != 0.0 {
                    triplets.push((i, j, v));
                    scale[j] = scale[j].max(v.abs());
                }
            }
        }

        if n == 0 {
            return Ok(Self {
                rows: m,
                cols: 0,
                col_perm: Vec::new(),
                unperm_swaps: Vec::new(),
                r_ptrs: vec![0],
                r_cols: Vec::new(),
                r_vals: Vec::new(),
                row_order: Vec::new(),
                sorted_active_rows: Vec::new(),
                rot_ptrs: vec![0],
                rotations: Vec::new(),
            });
        }

        // Compact active row indices into `0..active_rows` (preserving ascending original order).
        let mut sorted_active_rows: Vec<usize> = triplets.iter().map(|&(i, _, _)| i).collect();
        sorted_active_rows.sort_unstable();
        sorted_active_rows.dedup();
        let active_rows = sorted_active_rows.len();
        if active_rows == 0 {
            return Err(SolveError::rank_deficient(0, n));
        }

        // Compute fill-reducing COLAMD column ordering on the compact `active_rows × n` CSC graph.
        let col_perm = if n > 2 {
            let mut col_counts = vec![0usize; n];
            for &(_, j, _) in &triplets {
                col_counts[j] += 1;
            }
            let mut csc_ptrs = Vec::with_capacity(n + 1);
            csc_ptrs.push(0usize);
            for &cnt in &col_counts {
                csc_ptrs.push(csc_ptrs.last().unwrap() + cnt);
            }
            let mut cursor = csc_ptrs[..n].to_vec();
            let mut csc_rows = vec![0usize; triplets.len()];
            for &(orig_r, orig_c, _) in &triplets {
                let compact_r = sorted_active_rows
                    .binary_search(&orig_r)
                    .expect("active row recorded");
                let pos = cursor[orig_c];
                csc_rows[pos] = compact_r;
                cursor[orig_c] = pos + 1;
            }
            colamd_order_raw(active_rows, n, &csc_ptrs, &csc_rows)
        } else {
            (0..n).collect()
        };

        let mut inv_col_perm = vec![0usize; n];
        for (ord_c, &orig_c) in col_perm.iter().enumerate() {
            inv_col_perm[orig_c] = ord_c;
        }
        let unperm_swaps = build_unperm_swaps(&inv_col_perm);

        // Build flat CSR over compact active rows in COLAMD column coordinates.
        let mut row_counts = vec![0usize; active_rows];
        let mut compact_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(orig_r, orig_c, v) in &triplets {
            let cr = sorted_active_rows
                .binary_search(&orig_r)
                .expect("active row recorded");
            row_counts[cr] += 1;
            compact_triplets.push((cr, inv_col_perm[orig_c], v));
        }
        let mut in_ptrs = Vec::with_capacity(active_rows + 1);
        in_ptrs.push(0usize);
        for &cnt in &row_counts {
            in_ptrs.push(in_ptrs.last().unwrap() + cnt);
        }
        let mut row_cursor = in_ptrs[..active_rows].to_vec();
        let mut in_entries = vec![(0usize, 0.0_f64); compact_triplets.len()];
        for (cr, ord_c, v) in compact_triplets {
            let pos = row_cursor[cr];
            in_entries[pos] = (ord_c, v);
            row_cursor[cr] = pos + 1;
        }
        for cr in 0..active_rows {
            in_entries[in_ptrs[cr]..in_ptrs[cr + 1]].sort_unstable_by_key(|&(c, _)| c);
        }

        // Order active rows by leading COLAMD column (George–Heath row ordering) to keep
        // intermediate fill low during Givens insertion.
        let mut compact_order: Vec<usize> = (0..active_rows).collect();
        compact_order.sort_unstable_by_key(|&cr| {
            let first_col = in_entries[in_ptrs[cr]].0;
            (first_col, sorted_active_rows[cr])
        });

        let mut row_order = Vec::with_capacity(active_rows);
        let mut rot_ptrs = Vec::with_capacity(active_rows + 1);
        rot_ptrs.push(0usize);
        let mut rotations: Vec<(usize, Givens<f64>)> = Vec::with_capacity(triplets.len());

        let mut upper: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut cur_row: Vec<(usize, f64)> = Vec::new();
        let mut next_row: Vec<(usize, f64)> = Vec::new();
        let mut next_r: Vec<(usize, f64)> = Vec::new();

        for cr in compact_order {
            row_order.push(sorted_active_rows[cr]);
            cur_row.clear();
            cur_row.extend_from_slice(&in_entries[in_ptrs[cr]..in_ptrs[cr + 1]]);
            let mut cur_head = 0usize;

            while cur_head < cur_row.len() {
                let (j, v) = cur_row[cur_head];
                let w_tail = &cur_row[cur_head + 1..];
                let r_row = &mut upper[j];

                let (diag, r_tail) = match r_row.first() {
                    Some(&(c0, d)) if c0 == j => (d, &r_row[1..]),
                    _ => (0.0, &r_row[..]),
                };
                let (rotation, d) = Givens::lartg(diag, v);
                if !d.is_finite() {
                    return Err(NumericError::OutOfRange.into());
                }
                rotations.push((j, rotation));

                next_r.clear();
                next_row.clear();
                if d != 0.0 {
                    next_r.push((j, d));
                }

                // Linear two-pointer merge of `r_tail` and `w_tail` under `rotation`.
                let (mut pr, mut pw) = (0usize, 0usize);
                while pr < r_tail.len() && pw < w_tail.len() {
                    let (kr, xr) = r_tail[pr];
                    let (kw, xw) = w_tail[pw];
                    let (col, u, w) = match kr.cmp(&kw) {
                        std::cmp::Ordering::Less => {
                            pr += 1;
                            let (u, w) = rotation.apply_2(xr, 0.0);
                            (kr, u, w)
                        }
                        std::cmp::Ordering::Greater => {
                            pw += 1;
                            let (u, w) = rotation.apply_2(0.0, xw);
                            (kw, u, w)
                        }
                        std::cmp::Ordering::Equal => {
                            pr += 1;
                            pw += 1;
                            let (u, w) = rotation.apply_2(xr, xw);
                            (kr, u, w)
                        }
                    };
                    if !u.is_finite() || !w.is_finite() {
                        return Err(NumericError::OutOfRange.into());
                    }
                    if u != 0.0 {
                        next_r.push((col, u));
                    }
                    if w != 0.0 {
                        next_row.push((col, w));
                    }
                }
                while pr < r_tail.len() {
                    let (kr, xr) = r_tail[pr];
                    pr += 1;
                    let (u, w) = rotation.apply_2(xr, 0.0);
                    if !u.is_finite() || !w.is_finite() {
                        return Err(NumericError::OutOfRange.into());
                    }
                    if u != 0.0 {
                        next_r.push((kr, u));
                    }
                    if w != 0.0 {
                        next_row.push((kr, w));
                    }
                }
                while pw < w_tail.len() {
                    let (kw, xw) = w_tail[pw];
                    pw += 1;
                    let (u, w) = rotation.apply_2(0.0, xw);
                    if !u.is_finite() || !w.is_finite() {
                        return Err(NumericError::OutOfRange.into());
                    }
                    if u != 0.0 {
                        next_r.push((kw, u));
                    }
                    if w != 0.0 {
                        next_row.push((kw, w));
                    }
                }

                std::mem::swap(r_row, &mut next_r);
                std::mem::swap(&mut cur_row, &mut next_row);
                cur_head = 0;
            }

            rot_ptrs.push(rotations.len());
        }

        // Check numerical full column rank using permuted column norms.
        let mut rank = 0usize;
        let mut total_r_nnz = 0usize;
        for (k, row_r) in upper.iter().enumerate() {
            total_r_nnz += row_r.len();
            let orig_c = col_perm[k];
            let diag = match row_r.first() {
                Some(&(c0, d)) if c0 == k => d,
                _ => 0.0,
            };
            if diag.abs() > f64::EPSILON * (active_rows as f64) * scale[orig_c] {
                rank += 1;
            }
        }
        if rank < n {
            return Err(SolveError::rank_deficient(rank, n));
        }

        // Flatten `upper` into contiguous CSR arrays (`r_ptrs`, `r_cols`, `r_vals`).
        let mut r_ptrs = Vec::with_capacity(n + 1);
        let mut r_cols = Vec::with_capacity(total_r_nnz);
        let mut r_vals = Vec::with_capacity(total_r_nnz);
        r_ptrs.push(0usize);
        for row_r in &upper {
            for &(col, val) in row_r {
                r_cols.push(col);
                r_vals.push(val);
            }
            r_ptrs.push(r_vals.len());
        }

        Ok(Self {
            rows: m,
            cols: n,
            col_perm,
            unperm_swaps,
            r_ptrs,
            r_cols,
            r_vals,
            row_order,
            sorted_active_rows,
            rot_ptrs,
            rotations,
        })
    }

    /// Number of rows `m` of the factored matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.rows
    }

    /// Number of columns `n` of the factored matrix.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.cols
    }

    /// Number of stored nonzeros in the flat CSR upper-triangular factor `R`.
    #[inline]
    pub fn r_nnz(&self) -> usize {
        self.r_vals.len()
    }

    /// Number of stored Givens plane rotations.
    #[inline]
    pub fn num_rotations(&self) -> usize {
        self.rotations.len()
    }

    /// COLAMD column permutation (`col_perm[k]` is the original column at ordered index `k`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Solve `min_x ||A x - rhs||_2` into caller storage with **zero heap allocations**,
    /// returning the optimal residual 2-norm `||A x - rhs||_2`.
    pub fn solve_into(&self, rhs: &[f64], x: &mut [f64]) -> Result<f64, SolveError> {
        if rhs.len() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, 1),
                actual: (rhs.len(), 1),
            });
        }
        if x.len() != self.cols {
            return Err(SolveError::DimensionMismatch {
                expected: (self.cols, 1),
                actual: (x.len(), 1),
            });
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        x.fill(0.0);
        let mut norm = 0.0_f64;

        // 1. Apply stored Givens rotations to every active row in insertion order.
        for (t, &orig_row) in self.row_order.iter().enumerate() {
            let mut residual = rhs[orig_row];
            for &(j, g) in &self.rotations[self.rot_ptrs[t]..self.rot_ptrs[t + 1]] {
                (x[j], residual) = g.apply_2(x[j], residual);
            }
            norm = norm.hypot(residual);
        }

        // 2. Include untouched (empty-in-A) rows in the residual Euclidean norm.
        let mut active_pos = 0usize;
        let num_active = self.sorted_active_rows.len();
        for (i, &value) in rhs.iter().enumerate() {
            if active_pos < num_active && self.sorted_active_rows[active_pos] == i {
                active_pos += 1;
                continue;
            }
            norm = norm.hypot(value);
        }

        // 3. Back-substitute flat CSR `R * y = c_1` in place in `x`.
        for i in (0..self.cols).rev() {
            let start = self.r_ptrs[i];
            let end = self.r_ptrs[i + 1];
            let diag = self.r_vals[start];
            let mut v = x[i];
            for p in (start + 1)..end {
                v = (-self.r_vals[p]).mul_add(x[self.r_cols[p]], v);
            }
            x[i] = gemmstone_core::checked_div_field(v, diag)?;
        }

        // 4. Unpermute `x` from COLAMD order back into original column order in place.
        for &(a, b) in &self.unperm_swaps {
            x.swap(a, b);
        }

        if !norm.is_finite() {
            return Err(NumericError::OutOfRange.into());
        }
        Ok(norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_rows_do_not_require_storage_or_change_rank() {
        let pattern = crate::CompressedPattern::new(
            Major::Col,
            isize::MAX as usize,
            1,
            vec![0usize, 1],
            vec![0],
        )
        .unwrap();
        let a = pattern.filled(1.0);
        SparseQr::new(a.as_view()).unwrap();
    }

    #[test]
    fn invalid_rhs_preserves_output() {
        let pattern =
            crate::CompressedPattern::new(Major::Col, 3, 1, vec![0usize, 1], vec![1]).unwrap();
        let a = pattern.filled(2.0);
        let qr = SparseQr::new(a.as_view()).unwrap();
        let mut x = [42.0];
        assert!(matches!(
            qr.solve_into(&[1., 4., f64::NAN], &mut x),
            Err(SolveError::NonFinite)
        ));
        assert_eq!(x, [42.0]);

        assert_eq!(qr.solve_into(&[3., 4., 4.], &mut x).unwrap(), 5.);
        assert_eq!(x, [2.]);
    }

    #[test]
    fn inconsistent_constraints_and_repeated_rhs() {
        let mut c = crate::Coo::<f64>::new(3, 2);
        for (i, j) in [(0, 0), (1, 1), (2, 0), (2, 1)] {
            c.push(i, j, 1.0);
        }
        let matrix = c.compile_csc().unwrap().0;
        let f = SparseQr::new(matrix.as_view()).unwrap();
        let mut x = [0.0; 2];
        let residual = f.solve_into(&[1.0, 2.0, 6.0], &mut x).unwrap();
        assert!((residual - 3.0_f64.sqrt()).abs() < 1e-14);
        assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        assert!(f.solve_into(&[2.0, 3.0, 5.0], &mut x).unwrap() < 1e-14);
        assert!((x[0] - 2.0).abs() < 1e-14 && (x[1] - 3.0).abs() < 1e-14);
        let mut c = crate::Coo::<f64>::new(2, 2);
        for i in 0..2 {
            for j in 0..2 {
                c.push(i, j, 1.0);
            }
        }
        assert!(matches!(
            SparseQr::new(c.compile_csc().unwrap().0.as_view()),
            Err(SolveError::Numeric(NumericError::RankDeficient {
                rank: 1,
                expected: 2
            }))
        ));
    }

    #[test]
    fn sparse_qr_rejects_silent_solution_underflow_with_out_of_range() {
        let mut c = crate::Coo::<f64>::new(2, 2);
        c.push(0, 0, 1e200);
        c.push(1, 1, 1.0);
        let matrix = c.compile_csc().unwrap().0;
        let qr = SparseQr::new(matrix.as_view()).unwrap();
        let mut x = [0.0_f64; 2];
        assert_eq!(
            qr.solve_into(&[1e-200, 1.0], &mut x),
            Err(SolveError::OutOfRange)
        );
    }

    #[test]
    fn colamd_sparse_qr_solves_overdetermined_arrowhead_mesh_accurately() {
        // Dense first column coupled to 40 diagonal equations + 40 overdetermined observations:
        // COLAMD moves the dense column to the end, preventing O(n^2) fill in R!
        let n = 40usize;
        let m = 2 * n;
        let mut coo = crate::Coo::<f64, u32>::new(m, n);
        for i in 0..n {
            coo.push(i, i, 3.0 + (i % 5) as f64);
            if i > 0 {
                coo.push(i, 0, 0.5);
                coo.push(n + i, i, 1.0);
                coo.push(n + i, i - 1, -0.25);
            } else {
                coo.push(n, 0, 2.0);
            }
        }
        let (mat, _) = coo.compile_csr().unwrap();
        let qr = SparseQr::new(mat.as_view()).unwrap();
        assert_eq!(qr.nrows(), m);
        assert_eq!(qr.ncols(), n);
        // COLAMD keeps fill linear instead of quadratic (`n*(n+1)/2 = 820`).
        assert!(
            qr.r_nnz() < 200,
            "expected COLAMD to prevent dense arrowhead fill, got r_nnz={}",
            qr.r_nnz()
        );

        let x_true: Vec<f64> = (0..n).map(|i| 1.0 + 0.1 * (i as f64)).collect();
        let mut b = vec![0.0_f64; m];
        crate::spmv(
            mat.as_view(),
            gemmstone_core::ConjTrans::NoTrans,
            gemmstone_core::VectorView::from_slice(&x_true),
            gemmstone_core::VectorViewMut::from_slice(&mut b),
            gemmstone_core::Accum::Replace,
            1.0,
        )
        .unwrap();

        let mut x = vec![0.0_f64; n];
        let res = qr.solve_into(&b, &mut x).unwrap();
        assert!(res < 1e-12, "exact RHS residual={res:e}");
        for i in 0..n {
            assert!((x[i] - x_true[i]).abs() < 1e-12, "i={i}");
        }
    }
}
