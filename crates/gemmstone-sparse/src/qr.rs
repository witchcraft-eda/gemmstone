//! Sparse least squares by row insertion and Givens rotations.
use crate::{CompressedView, Major, SolveError, SparseIndex};
use gemmstone_core::{NumericError, givens::Givens};
use std::collections::BTreeMap;

/// Natural-order sparse QR of a tall, full-column-rank real matrix.
/// The factor stores the nonzeros of R and an ordered sequence of plane
/// rotations. No normal equations or dense m-by-n copy are formed. Natural
/// ordering works best on narrow bands. Fill can be substantial on meshes.
#[derive(Debug, Clone)]
pub struct SparseQr {
    rows: usize,
    upper: Vec<BTreeMap<usize, f64>>,
    rotations: Vec<(usize, usize, Givens<f64>)>,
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

        // A CSC matrix can have arbitrarily many empty rows. Keep original
        // row numbers for the RHS, but only store rows that need rotations.
        let mut rows = BTreeMap::<usize, BTreeMap<usize, f64>>::new();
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
                    rows.entry(i).or_default().insert(j, v);
                    scale[j] = scale[j].max(v.abs());
                }
            }
        }

        let active_rows = rows.len();
        let mut upper = vec![BTreeMap::<usize, f64>::new(); n];
        let mut rotations = Vec::new();

        // Insert each observation below an initially empty triangular factor.
        for (i, mut row) in rows {
            while let Some((j, v)) = row.pop_first() {
                let r = &mut upper[j];
                let diag = r.get(&j).copied().unwrap_or(0.0);
                let (rotation, d) = Givens::lartg(diag, v);
                if !d.is_finite() {
                    return Err(NumericError::OutOfRange.into());
                }
                rotations.push((i, j, rotation));
                r.insert(j, d);
                for &k in row.keys() {
                    r.entry(k).or_default();
                }
                for (&k, x) in r.range_mut(j + 1..) {
                    let (u, w) = rotation.apply_2(*x, row.get(&k).copied().unwrap_or(0.0));
                    if !u.is_finite() || !w.is_finite() {
                        return Err(NumericError::OutOfRange.into());
                    }
                    *x = u;
                    if w == 0.0 {
                        row.remove(&k);
                    } else {
                        row.insert(k, w);
                    }
                }
                r.retain(|_, v| *v != 0.0);
            }
        }
        let rank = upper
            .iter()
            .enumerate()
            .filter(|(j, r)| {
                r.get(j)
                    .is_some_and(|d| d.abs() > f64::EPSILON * active_rows as f64 * scale[*j])
            })
            .count();
        if rank < n {
            return Err(SolveError::rank_deficient(rank, n));
        }
        Ok(Self {
            rows: m,
            upper,
            rotations,
        })
    }

    /// Solve into caller storage and return the residual 2-norm.
    pub fn solve_into(&self, rhs: &[f64], x: &mut [f64]) -> Result<f64, SolveError> {
        if rhs.len() != self.rows {
            return Err(SolveError::DimensionMismatch {
                expected: (self.rows, 1),
                actual: (rhs.len(), 1),
            });
        }
        if x.len() != self.upper.len() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.upper.len(), 1),
                actual: (x.len(), 1),
            });
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(NumericError::NonFinite.into());
        }

        x.fill(0.0);
        let mut rotations = self.rotations.iter().peekable();
        let mut norm = 0.0_f64;
        for (i, &value) in rhs.iter().enumerate() {
            let mut residual = value;
            while let Some(&&(row, j, g)) = rotations.peek() {
                if row != i {
                    break;
                }
                (x[j], residual) = g.apply_2(x[j], residual);
                rotations.next();
            }
            norm = norm.hypot(residual);
        }
        for (i, r) in self.upper.iter().enumerate().rev() {
            let mut v = x[i];
            for (&j, &a) in r.range(i + 1..) {
                v = (-a).mul_add(x[j], v);
            }
            x[i] = gemmstone_core::checked_div_field(v, r[&i])?;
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
}
