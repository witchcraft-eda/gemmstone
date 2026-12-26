//! Real symmetric indefinite factorization for constraint and saddle-point systems.
//! Complete symmetric pivot search is intended for small and medium systems.
use crate::{
    ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization, Mat, MatrixView,
    MatrixViewMut, Scratch, Side, SolveError, StackReq,
};
use alloc::{vec, vec::Vec};
use gemmstone_core::NumericError;

/// Eigenvalue signs of a nonsingular symmetric matrix, counted with multiplicity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inertia {
    /// Number of positive eigenvalues.
    pub positive: usize,
    /// Number of negative eigenvalues.
    pub negative: usize,
}

/// P A Pᵀ = L D Lᵀ with unit lower L and 1x1 or 2x2 diagonal blocks.
/// Only the selected triangle of the input is read.
#[derive(Clone, Debug)]
pub struct PivotedLdlt {
    ld: Mat<f64>,
    swaps: Vec<usize>,
    blocks: Vec<(usize, usize)>,
    inertia: Inertia,
}

/// Reusable factor and permutation storage for symmetric indefinite systems.
#[derive(Default, Debug)]
pub struct PivotedLdltWorkspace {
    storage: Option<PivotedLdlt>,
    valid: bool,
}

/// A factor borrowed until the next mutable use of [`PivotedLdltWorkspace`].
pub type PivotedLdltRef<'a> = &'a PivotedLdlt;

/// Reusable storage for the saddle-point system with block rows `[H, Jᵀ]` and `[J, -C]`.
#[derive(Default)]
pub struct SaddleWorkspace {
    matrix: Mat<f64>,
    workspace: PivotedLdltWorkspace,
}

impl SaddleWorkspace {
    /// Create an empty saddle-point workspace without allocating.
    pub const fn new() -> Self {
        Self {
            matrix: Mat::empty(),
            workspace: PivotedLdltWorkspace::new(),
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<PivotedLdltRef<'_>> {
        self.workspace.current()
    }

    /// Assemble and factor the system. Only the lower triangles of `h` and `c` are read.
    /// For an `m × n` Jacobian `j`, supply an `n × n` matrix `h` and either an
    /// `m × m` compliance matrix `c` or `None` for exact constraints.
    ///
    /// # Errors
    /// Returns [`SolveError`] if block dimensions do not match, `n + m` overflows, allocation
    /// fails, the assembled matrix is non-finite or singular, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        h: MatrixView<'_, f64>,
        j: MatrixView<'_, f64>,
        c: Option<MatrixView<'_, f64>>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<PivotedLdltRef<'_>, SolveError> {
        let ctx = ctx.into();
        ctx.exec.check_cancelled()?;
        let (m, n) = j.shape();
        for (expected, actual) in [
            ((n, n), h.shape()),
            ((m, m), c.map_or((m, m), |x| x.shape())),
        ] {
            if actual != expected {
                return Err(SolveError::DimensionMismatch { expected, actual });
            }
        }

        let dim = n.checked_add(m).ok_or(SolveError::OutOfRange)?;
        self.matrix.try_resize_with(dim, dim, |r, k| {
            if r < k {
                0.
            } else if r < n {
                h[(r, k)]
            } else if k < n {
                j[(r - n, k)]
            } else {
                c.map_or(0., |a| -a[(r - n, k - n)])
            }
        })?;

        self.workspace.factor(self.matrix.view(), Side::Lower, ctx)
    }
}

impl PivotedLdltWorkspace {
    /// Create an empty workspace without allocating.
    pub const fn new() -> Self {
        Self {
            storage: None,
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<PivotedLdltRef<'_>> {
        self.valid.then_some(self.storage.as_ref()).flatten()
    }

    /// Factor the selected triangle, borrowing the result until the next update.
    /// The workspace can be reused after a failed factorization.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, allocation fails, or
    /// execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        a: MatrixView<'_, f64>,
        side: Side,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<PivotedLdltRef<'_>, SolveError> {
        let ctx = ctx.into();
        ctx.exec.check_cancelled()?;
        self.valid = false;
        let f = self.storage.get_or_insert_with(PivotedLdlt::empty);
        f.update(a, side)?;
        self.valid = true;
        Ok(f)
    }
}

impl DirectWorkspace for PivotedLdltWorkspace {
    type Scalar = f64;
    type Input<'a> = (MatrixView<'a, f64>, Side);
    type Factor = PivotedLdlt;

    fn factor_with_context(
        &mut self,
        (a, side): (MatrixView<'_, f64>, Side),
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(a, side, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

/// Divide by the symmetric block after scaling out the off-diagonal
/// pivot. Its magnitude exceeds both diagonal magnitudes by design.
fn pair(a: f64, b: f64, c: f64, x: f64, y: f64) -> (f64, f64) {
    let (a, c, x, y) = (a / b, c / b, x / b, y / b);
    let det = gemmstone_core::Arithmetic::mul_add(a, c, -1.0);
    (
        gemmstone_core::Arithmetic::mul_add(c, x, -y) / det,
        gemmstone_core::Arithmetic::mul_add(a, y, -x) / det,
    )
}

impl PivotedLdlt {
    fn empty() -> Self {
        Self {
            ld: Mat::empty(),
            swaps: vec![],
            blocks: vec![],
            inertia: Inertia::default(),
        }
    }

    /// Factor a symmetric matrix using only the triangle selected by `side`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, non-finite, or singular, or if allocation
    /// fails.
    pub fn new(a: MatrixView<'_, f64>, side: Side) -> Result<Self, SolveError> {
        let mut f = Self::empty();
        f.update(a, side)?;
        Ok(f)
    }

    /// Return the eigenvalue sign counts obtained from the diagonal pivot blocks.
    pub fn inertia(&self) -> Inertia {
        self.inertia
    }

    /// Borrow the packed lower-triangular `L` and block-diagonal `D` factor matrix.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, f64> {
        self.ld.view()
    }

    /// Borrow the symmetric pivot swap indices applied during factorization.
    #[inline]
    pub fn swaps(&self) -> &[usize] {
        &self.swaps
    }

    /// Borrow the `(start_col, width)` block descriptors (`width` in `{1, 2}`) of `D`.
    #[inline]
    pub fn blocks(&self) -> &[(usize, usize)] {
        &self.blocks
    }

    fn update(&mut self, a: MatrixView<'_, f64>, side: Side) -> Result<(), SolveError> {
        let n = a.nrows();
        if n != a.ncols() {
            return Err(SolveError::NonSquare);
        }
        self.inertia = Inertia::default();
        crate::owned::reserve(&mut self.blocks, n)?;
        crate::owned::reserve(&mut self.swaps, n)?;
        self.blocks.clear();
        self.swaps.resize(n, 0);
        let m = &mut self.ld;
        m.try_resize_with(n, n, |i, j| {
            if (i >= j) == (side == Side::Lower) {
                a[(i, j)]
            } else {
                a[(j, i)]
            }
        })?;

        let mut k = 0;
        while k < n {
            let (mut d, mut edge) = (k, (k, k));
            let (mut diag, mut off) = (0.0, 0.0);
            for j in k..n {
                for i in j..n {
                    let v = m[(i, j)].abs();
                    if !v.is_finite() {
                        return Err(NumericError::NonFinite.into());
                    }
                    if i == j {
                        if v > diag {
                            d = i;
                            diag = v;
                        }
                    } else if v > off {
                        edge = (j, i);
                        off = v;
                    }
                }
            }
            if diag == 0.0 && off == 0.0 {
                // Undo the preceding symmetric interchanges for the failed pivot.
                let mut pivot = k;
                for (i, &other) in self.swaps[..k].iter().enumerate().rev() {
                    if pivot == other {
                        pivot = i;
                    } else if pivot == i {
                        pivot = other;
                    }
                }
                return Err(SolveError::singular(pivot));
            }
            let width = if off == 0.0 || diag / off >= 0.64 {
                1
            } else {
                2
            };
            self.blocks.push((k, width));
            self.swaps[k] = if width == 1 { d } else { edge.0 };
            // edge.1 > edge.0 >= k, so the first interchange leaves it in place.
            if width == 2 {
                self.swaps[k + 1] = edge.1;
            }
            for i in k..k + width {
                let p = self.swaps[i];
                if p == i {
                    continue;
                }
                for j in 0..n {
                    let t = m[(i, j)];
                    m[(i, j)] = m[(p, j)];
                    m[(p, j)] = t;
                }
                for j in k..n {
                    let t = m[(j, i)];
                    m[(j, i)] = m[(j, p)];
                    m[(j, p)] = t;
                }
            }
            let a = m[(k, k)];
            if width == 2 {
                self.inertia.negative += 1;
                self.inertia.positive += 1;
            } else if a > 0.0 {
                self.inertia.positive += 1
            } else {
                self.inertia.negative += 1
            }
            let next = k + width;
            // Keep the original panel in the upper triangle for the update.
            for i in next..n {
                if width == 1 {
                    m[(i, k)] /= a;
                } else {
                    let (x, y) = pair(
                        a,
                        m[(k + 1, k)],
                        m[(k + 1, k + 1)],
                        m[(i, k)],
                        m[(i, k + 1)],
                    );
                    m[(i, k)] = x;
                    m[(i, k + 1)] = y;
                }
            }
            for j in next..n {
                for i in j..n {
                    let mut value = m[(i, j)];
                    for l in k..next {
                        value = gemmstone_core::Arithmetic::mul_add(-m[(i, l)], m[(l, j)], value);
                    }
                    m[(i, j)] = value;
                    m[(j, i)] = value;
                }
            }
            k = next;
        }
        Ok(())
    }

    /// Solve for each column of `rhs` and return a new matrix of solutions.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows()` does not match the matrix dimension, allocation
    /// fails, or solving fails.
    pub fn solve(&self, rhs: MatrixView<'_, f64>) -> Result<Mat<f64>, SolveError> {
        crate::owned::solve(self, rhs)
    }

    /// Solve for a single right-hand side vector and return the owned solution column.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.len()` does not match the matrix dimension, allocation
    /// fails, or solving fails.
    pub fn solve_vec(
        &self,
        rhs: crate::VectorView<'_, f64>,
    ) -> Result<crate::Col<f64>, SolveError> {
        crate::owned::solve_vec(self, rhs)
    }

    /// Overwrite each column of `rhs` with its solution, reusing the factors.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.nrows()` does not match the matrix
    /// dimension.
    pub fn solve_in_place(&self, rhs: MatrixViewMut<'_, f64>) -> Result<(), SolveError> {
        self.solve_columns(rhs, Executor::Seq)
    }

    fn solve_columns(
        &self,
        mut x: MatrixViewMut<'_, f64>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        if x.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, x.ncols()),
                actual: (x.nrows(), x.ncols()),
            });
        }
        let m = &self.ld;
        for j in 0..x.ncols() {
            exec.check_cancelled()?;
            for i in 0..n {
                let p = self.swaps[i];
                let v = x[(i, j)];
                x[(i, j)] = x[(p, j)];
                x[(p, j)] = v;
            }
            for &(k, w) in &self.blocks {
                if k % 64 < w {
                    exec.check_cancelled()?;
                }
                for i in k + w..n {
                    for l in k..k + w {
                        x[(i, j)] -= m[(i, l)] * x[(l, j)];
                    }
                }
                if w == 1 {
                    x[(k, j)] /= m[(k, k)];
                } else {
                    let (u, v) = pair(
                        m[(k, k)],
                        m[(k + 1, k)],
                        m[(k + 1, k + 1)],
                        x[(k, j)],
                        x[(k + 1, j)],
                    );
                    x[(k, j)] = u;
                    x[(k + 1, j)] = v;
                }
            }
            for &(k, w) in self.blocks.iter().rev() {
                if k % 64 < w {
                    exec.check_cancelled()?;
                }
                for l in k..k + w {
                    for i in k + w..n {
                        x[(l, j)] -= m[(i, l)] * x[(i, j)];
                    }
                }
            }
            for i in (0..n).rev() {
                let p = self.swaps[i];
                let v = x[(i, j)];
                if !v.is_finite() {
                    return Err(NumericError::NonFinite.into());
                }
                x[(i, j)] = x[(p, j)];
                x[(p, j)] = v;
            }
        }
        Ok(())
    }
}

impl Factorization<f64> for PivotedLdlt {
    fn dim(&self) -> usize {
        self.ld.nrows()
    }

    fn solve_scratch_req(&self, _: usize, _: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, f64>,
        _: ConjTrans,
        exec: Executor<'_>,
        _: Scratch<'_>,
    ) -> Result<(), SolveError> {
        self.solve_columns(rhs, exec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SolveWorkspace, mat};
    #[test]
    fn exact_constraint_and_compliance() {
        let mut ws = SaddleWorkspace::new();
        let mut ctx = SolveWorkspace::seq();
        let h = mat![[2.0]];
        let j = mat![[1.0]];
        let b = mat![[4.0], [0.0]];
        let f = ws.factor(h.view(), j.view(), None, &mut ctx).unwrap();
        assert_eq!(f.solve(b.view()).unwrap(), mat![[0.0], [4.0]]);
        let c = mat![[0.5]];
        let g = ws
            .factor(h.view(), j.view(), Some(c.view()), &mut ctx)
            .unwrap();
        assert_eq!(g.solve(b.view()).unwrap(), mat![[1.0], [2.0]]);
    }
    #[test]
    fn zero_diagonal_and_reuse() {
        let mut ws = PivotedLdltWorkspace::new();
        let mut ctx = SolveWorkspace::seq();
        let kkt = mat![[0.0, 2.0], [2.0, 0.0]];
        let f = ws.factor(kkt.view(), Side::Upper, &mut ctx).unwrap();
        assert_eq!(
            f.inertia(),
            Inertia {
                positive: 1,
                negative: 1
            }
        );
        assert_eq!(f.solve(kkt.view()).unwrap(), Mat::identity(2));
        assert!(
            ws.factor(Mat::zeros(3, 3).view(), Side::Lower, &mut ctx)
                .is_err()
        );
        assert!(ws.current().is_none());
        for n in 1..16 {
            let a = Mat::from_fn(n, n, |i, j| {
                ((i.min(j) * 19 + i.max(j) * 13 + 1) as f64).sin() + if i == j { 0.12 } else { 0.0 }
            });
            let x = ws
                .factor(a.view(), Side::Lower, &mut ctx)
                .unwrap()
                .solve(a.view())
                .unwrap();
            for i in 0..n {
                for j in 0..n {
                    assert!((x[(i, j)] - f64::from(i == j)).abs() < 1e-10, "n={n}");
                }
            }
        }
    }
}
