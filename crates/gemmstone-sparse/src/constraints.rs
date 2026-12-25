//! Structural Jacobian coloring, fixed-size block assembly and contact solves.
use crate::{CompressedPattern, CompressedView, Major, SparseIndex};
use gemmstone_core::{NumericError, SolveError, StructureError};

/// Greedy column groups for a Jacobian in CSC order. Columns of the same
/// color have disjoint row supports, so a directional derivative recovers
/// their entries in one model evaluation. Include every possible nonzero.
#[derive(Clone, Debug)]
pub struct ColumnColoring {
    groups: Vec<Vec<usize>>,
}

impl ColumnColoring {
    /// Color the columns of a CSC pattern in their original order.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::WrongMajor`] if `pattern` is not column-major (`Major::Col`).
    pub fn new<I: SparseIndex>(pattern: &CompressedPattern<I>) -> Result<Self, StructureError> {
        if pattern.major() != Major::Col {
            return Err(StructureError::WrongMajor {
                expected: Major::Col,
                actual: pattern.major(),
            });
        }
        let mut used = vec![Vec::<usize>::new(); pattern.nrows()];
        let mut marks = vec![usize::MAX; pattern.ncols()];
        let mut groups = Vec::<Vec<usize>>::new();
        for j in 0..pattern.ncols() {
            let rows = pattern.lane_indices(j);
            for &row in rows {
                for &c in &used[row.to_usize()] {
                    marks[c] = j;
                }
            }
            let color = marks
                .iter()
                .position(|&m| m != j)
                .expect("at most j previous columns");
            if color == groups.len() {
                groups.push(vec![])
            }
            groups[color].push(j);
            for &row in rows {
                used[row.to_usize()].push(color);
            }
        }
        Ok(Self { groups })
    }

    /// Column indices grouped by color. Each group needs one directional derivative.
    pub fn groups(&self) -> &[Vec<usize>] {
        &self.groups
    }
}

/// Small dense blocks in CSR order. The pattern counts block rows and
/// columns. Values are row-major within each block.
#[derive(Debug, Clone)]
pub struct BlockCsr<const B: usize> {
    pattern: CompressedPattern,
    blocks: Vec<[[f64; B]; B]>,
}

impl<const B: usize> BlockCsr<B> {
    /// Allocate a zero-filled `B × B` block for each stored entry in a CSR pattern.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::WrongMajor`] if `pattern` is not row-major (`Major::Row`), or
    /// [`StructureError::IndexOverflow`] if `B == 0` or `nrows * B` / `ncols * B` overflows
    /// `usize`.
    pub fn zeros(pattern: CompressedPattern) -> Result<Self, StructureError> {
        if pattern.major() != Major::Row {
            return Err(StructureError::WrongMajor {
                expected: Major::Row,
                actual: pattern.major(),
            });
        }
        if B == 0
            || pattern.nrows().checked_mul(B).is_none()
            || pattern.ncols().checked_mul(B).is_none()
        {
            return Err(StructureError::IndexOverflow);
        }
        Ok(Self {
            blocks: vec![[[0.0; B]; B]; pattern.nnz()],
            pattern,
        })
    }

    /// Borrow the dense blocks in the order of the CSR column indices.
    pub fn blocks(&self) -> &[[[f64; B]; B]] {
        &self.blocks
    }

    /// Update the dense blocks without changing their positions.
    pub fn blocks_mut(&mut self) -> &mut [[[f64; B]; B]] {
        &mut self.blocks
    }

    /// Borrow the CSR pattern in block coordinates.
    pub fn pattern(&self) -> &CompressedPattern {
        &self.pattern
    }

    /// Overwrite `y` with the product of this matrix and the block vector `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.len()` does not match
    /// `self.pattern().ncols()` or `y.len()` does not match `self.pattern().nrows()`.
    pub fn apply(&self, x: &[[f64; B]], y: &mut [[f64; B]]) -> Result<(), SolveError> {
        if x.len() != self.pattern.ncols() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.pattern.ncols(), 1),
                actual: (x.len(), 1),
            });
        }
        if y.len() != self.pattern.nrows() {
            return Err(SolveError::DimensionMismatch {
                expected: (self.pattern.nrows(), 1),
                actual: (y.len(), 1),
            });
        }
        for (i, out) in y.iter_mut().enumerate() {
            out.fill(0.0);
            for k in self.pattern.lane_range(i) {
                let input = x[self.pattern.indices()[k]];
                for (y, row) in out.iter_mut().zip(&self.blocks[k]) {
                    for (&a, b) in row.iter().zip(input) {
                        *y = a.mul_add(b, *y);
                    }
                }
            }
        }
        Ok(())
    }

    /// Expand into a scalar CSC for symbolic analysis and direct solves.
    ///
    /// # Errors
    ///
    /// Propagates [`StructureError`] from CSC compilation (such as
    /// [`StructureError::IndexOverflow`]).
    pub fn to_csc(&self) -> Result<crate::CompressedMat<f64>, StructureError> {
        let mut coo = crate::Coo::new(self.pattern.nrows() * B, self.pattern.ncols() * B);
        for i in 0..self.pattern.nrows() {
            for k in self.pattern.lane_range(i) {
                let j = self.pattern.indices()[k];
                for (r, row) in self.blocks[k].iter().enumerate() {
                    for (c, &a) in row.iter().enumerate() {
                        coo.push(i * B + r, j * B + c, a);
                    }
                }
            }
        }
        Ok(coo.compile_csc()?.0)
    }
}

/// Projected Gauss-Seidel for box-constrained convex quadratic problems.
/// Solves 0 ≤ x ⟂ A x + b ≥ 0 when each bound is [0, +∞]. The caller supplies
/// a symmetric positive semidefinite CSR matrix with positive diagonal.
/// Warm-start in x. Returns the last iterate even if the sweep budget expires.
#[derive(Clone, Copy, Debug)]
pub struct ProjectedGaussSeidel {
    /// Maximum number of full sweeps. Zero checks just the initial guess.
    pub max_sweeps: usize,
    /// Finite, nonnegative upper bound on the projected residual for convergence.
    pub tolerance: f64,
}

/// Stopping diagnostics for the iterate returned by [`ProjectedGaussSeidel::solve`].
#[derive(Clone, Copy, Debug)]
#[must_use = "check convergence before using the contact solution"]
pub struct ContactReport {
    /// Number of completed sweeps.
    pub sweeps: usize,
    /// Largest absolute change a projected coordinate update would make
    /// with all other coordinates held at their final values.
    pub projected_residual: f64,
    /// Whether the projected residual met the requested tolerance.
    pub converged: bool,
}

impl ProjectedGaussSeidel {
    /// Minimize `xᵀ A x / 2 + bᵀ x` within the inclusive bounds for each coordinate.
    /// Supply the initial guess in `x`. On return it holds the last iterate,
    /// including when the sweep limit was reached before convergence.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] wrapping [`StructureError::WrongMajor`] if `a` is not
    /// row-major (`Major::Row`), [`SolveError::NonSquare`] if `a` is not square,
    /// [`SolveError::DimensionMismatch`] if `b`, `bounds`, or `x` does not have length
    /// `a.nrows()`, [`SolveError::InvalidOption`] if `self.tolerance` is negative or non-finite or
    /// any bound interval is invalid, or [`SolveError::Numeric`] ([`NumericError::NonFinite`],
    /// [`NumericError::OutOfRange`], or [`SolveError::not_positive_definite`]) if inputs/matrix
    /// entries are non-finite, a diagonal entry is missing or non-positive, or a coordinate update
    /// overflows.
    pub fn solve<I: SparseIndex>(
        &self,
        a: CompressedView<'_, f64, I>,
        b: &[f64],
        bounds: &[(f64, f64)],
        x: &mut [f64],
    ) -> Result<ContactReport, crate::SolveError> {
        let n = a.nrows();
        if a.major() != Major::Row {
            return Err(StructureError::WrongMajor {
                expected: Major::Row,
                actual: a.major(),
            }
            .into());
        }
        if n != a.ncols() {
            return Err(crate::SolveError::NonSquare);
        }
        for len in [b.len(), bounds.len(), x.len()] {
            if len != n {
                return Err(crate::SolveError::DimensionMismatch {
                    expected: (n, 1),
                    actual: (len, 1),
                });
            }
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(crate::SolveError::InvalidOption {
                name: "tolerance",
                requirement: "finite non-negative value",
            });
        }
        for i in 0..n {
            let (lo, hi) = bounds[i];
            if lo > hi
                || lo.is_nan()
                || hi.is_nan()
                || lo == f64::INFINITY
                || hi == f64::NEG_INFINITY
            {
                return Err(crate::SolveError::InvalidOption {
                    name: "bounds",
                    requirement: "lo <= hi with finite non-NaN endpoints (lo != +inf, hi != -inf)",
                });
            }
            if !b[i].is_finite() || !x[i].is_finite() {
                return Err(NumericError::NonFinite.into());
            }
        }
        let project = |i: usize, x: &[f64]| -> Result<f64, crate::SolveError> {
            let (cols, vals) = a.lane(i);
            let mut d = 0.0;
            let mut rhs = -b[i];
            for (&j, &v) in cols.iter().zip(vals) {
                let j = j.to_usize();
                if !v.is_finite() {
                    return Err(NumericError::NonFinite.into());
                }
                if j == i {
                    d = v
                } else {
                    rhs = (-v).mul_add(x[j], rhs)
                }
            }
            if d <= 0.0 {
                return Err(crate::SolveError::not_positive_definite(i));
            }
            let raw = rhs / d;
            if !raw.is_finite() {
                return Err(NumericError::OutOfRange.into());
            }
            Ok(raw.clamp(bounds[i].0, bounds[i].1))
        };
        for sweeps in 0..=self.max_sweeps {
            // Check the simultaneous projected residual, not the last update.
            let mut residual = 0.0_f64;
            for i in 0..n {
                residual = residual.max((x[i] - project(i, x)?).abs());
            }
            let converged = residual <= self.tolerance;
            if converged || sweeps == self.max_sweeps {
                return Ok(ContactReport {
                    sweeps,
                    projected_residual: residual,
                    converged,
                });
            }
            for i in 0..n {
                x[i] = project(i, x)?;
            }
        }
        unreachable!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disjoint_columns() {
        let p = CompressedPattern::new(Major::Col, 2, 3, vec![0, 1, 3, 4], vec![0usize, 0, 1, 1])
            .unwrap();
        assert_eq!(
            ColumnColoring::new(&p).unwrap().groups(),
            [vec![0, 2], vec![1]]
        );
    }

    #[test]
    fn blocks_and_unilateral_constraints() {
        let p = CompressedPattern::new(Major::Row, 1, 1, vec![0, 1], vec![0]).unwrap();
        let mut a = BlockCsr::<2>::zeros(p).unwrap();
        a.blocks_mut()[0] = [[2.0, -1.0], [-1.0, 2.0]];
        let mut y = [[0.0; 2]];
        a.apply(&[[1.0, 2.0]], &mut y).unwrap();
        assert_eq!(y, [[0.0, 3.0]]);
        let csc = a.to_csc().unwrap();
        let mut x = [0.0; 2];
        let solver = ProjectedGaussSeidel {
            max_sweeps: 30,
            tolerance: 1e-10,
        };
        let r = solver
            .solve(
                csc.as_view().transpose(),
                &[-2.0, 2.0],
                &[(0.0, f64::INFINITY); 2],
                &mut x,
            )
            .unwrap();
        assert!(r.converged);
        assert_eq!(x, [1.0, 0.0]);
    }
}
