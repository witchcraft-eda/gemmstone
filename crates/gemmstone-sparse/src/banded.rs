//! Patterns and matrices for scalar bands and block chains. For repeated
//! coefficient updates use BandLuWorkspace or a general SparseLuWorkspace.
use crate::{BlockCsr, CompressedMat, CompressedPattern, Major};
use gemmstone_core::StructureError;

impl CompressedPattern<usize> {
    /// Square band with the specified number of lower and upper diagonals.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError::IndexOverflow`] if reserving pointer storage for `n` lanes fails
    /// or dimensions overflow `usize`, or propagates any validation [`StructureError`] from
    /// [`CompressedPattern::new`].
    pub fn banded(
        major: Major,
        n: usize,
        lower: usize,
        upper: usize,
    ) -> Result<Self, StructureError> {
        let (left, right) = match major {
            Major::Row => (lower, upper),
            Major::Col => (upper, lower),
        };
        let mut ptrs = vec![0];
        let mut indices = vec![];
        ptrs.try_reserve(n)
            .map_err(|_| StructureError::IndexOverflow)?;
        for i in 0..n {
            indices.extend(i.saturating_sub(left)..=i.saturating_add(right).min(n - 1));
            ptrs.push(indices.len());
        }
        Self::new(major, n, n, ptrs, indices)
    }
}

impl CompressedMat<f64> {
    /// Assemble a scalar band in column order. Zero coefficients remain
    /// structural nonzeros. Pass the resulting view to sparse LU or QR.
    ///
    /// # Errors
    ///
    /// Propagates [`StructureError`] from [`CompressedPattern::banded`] (such as
    /// [`StructureError::IndexOverflow`]).
    pub fn banded(
        n: usize,
        lower: usize,
        upper: usize,
        mut f: impl FnMut(usize, usize) -> f64,
    ) -> Result<Self, StructureError> {
        let pattern = CompressedPattern::banded(Major::Col, n, lower, upper)?;
        let mut values = Vec::with_capacity(pattern.nnz());
        for j in 0..n {
            for &i in pattern.lane_indices(j) {
                values.push(f(i, j));
            }
        }
        Self::from_pattern_and_values(pattern, values)
    }
}

impl<const B: usize> BlockCsr<B> {
    /// A block tridiagonal chain, e.g. coupled cars or axial fluid cells.
    ///
    /// # Errors
    ///
    /// Propagates [`StructureError`] from [`CompressedPattern::banded`] or [`BlockCsr::zeros`]
    /// (such as [`StructureError::IndexOverflow`] when `B == 0` or `n * B` overflows `usize`).
    pub fn tridiagonal(
        n: usize,
        mut block: impl FnMut(usize, usize) -> [[f64; B]; B],
    ) -> Result<Self, StructureError> {
        let pattern = CompressedPattern::banded(Major::Row, n, 1, 1)?;
        let mut out = Self::zeros(pattern.clone())?;
        for i in 0..n {
            for k in pattern.lane_range(i) {
                out.blocks_mut()[k] = block(i, pattern.indices()[k]);
            }
        }
        Ok(out)
    }

    /// One-shot pivoted solve. Chains use a compact band, other patterns
    /// use sparse LU. For repeated updates use the corresponding workspace.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SolveError::NonSquare`] if the block pattern is not square, or propagates
    /// [`crate::SolveError`] from band LU or sparse LU factorization (such as non-finite inputs,
    /// zero pivots, out-of-range values, or CSC expansion overflow).
    pub fn factor(&self) -> Result<crate::BlockFactor, crate::SolveError> {
        crate::BlockFactor::new(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn block_chain() {
        let a = BlockCsr::<2>::tridiagonal(3, |i, j| {
            let v = if i == j { 2.0 } else { -1.0 };
            [[v, 0.0], [0.0, v]]
        })
        .unwrap();
        let mut x = [0.0; 6];
        a.factor()
            .unwrap()
            .solve_into(&[1.0, 2.0, 0.0, 0.0, 1.0, 2.0], &mut x)
            .unwrap();
        for (i, v) in x.into_iter().enumerate() {
            assert!((v - (i % 2 + 1) as f64).abs() < 1e-14);
        }
        let band = CompressedMat::banded(4, 1, 0, |i, j| (i + j) as f64).unwrap();
        assert_eq!(band.values(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}
