//! Compact real band LU with partial pivoting, including across block boundaries.
use crate::{
    BlockCsr, CompressedMat, CompressedPattern, CompressedView, Major, SparseIndex, SparseLu,
    SparseLuRef, SparseLuWorkspace,
};
use gemmstone_core::{
    Accum, ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization, LinOp, MatrixViewMut,
    MemStack, Scratch, SolveError, StackReq, StructureError, VectorView, VectorViewMut,
};

/// Reusable storage for scalar bands and block chains. Tridiagonal systems
/// use four scalars per row (one extra superdiagonal for pivot fill).
#[derive(Default)]
pub struct BandLuWorkspace {
    data: Vec<f64>,
    swaps: Vec<usize>,
    lower: usize,
    width: usize,
    valid: bool,
}

/// Borrowed, completed factor. Refactorization requires releasing this borrow.
pub struct BandLu<'a>(&'a BandLuWorkspace);

impl BandLuWorkspace {
    /// Create empty band storage with **zero heap allocations**.
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            swaps: Vec::new(),
            lower: 0,
            width: 0,
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<BandLu<'_>> {
        self.valid.then_some(BandLu(self))
    }

    /// Factor a band without constructing a sparse pattern. The callback is
    /// called once per entry in the original band, including structural zeros.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::OutOfRange`] if band storage sizing overflows, allocation fails, or
    /// elimination produces a non-finite value; [`SolveError::NonFinite`] if `entry` returns a
    /// non-finite value; or [`SolveError::singular`] if a zero pivot is encountered.
    pub fn factor(
        &mut self,
        n: usize,
        lower: usize,
        upper: usize,
        mut entry: impl FnMut(usize, usize) -> f64,
    ) -> Result<BandLu<'_>, SolveError> {
        let lower = lower.min(n.saturating_sub(1));
        let upper = upper.min(n.saturating_sub(1));
        let width = lower
            .checked_mul(2)
            .and_then(|v| v.checked_add(upper + 1))
            .ok_or(SolveError::OutOfRange)?;
        let len = n.checked_mul(width).ok_or(SolveError::OutOfRange)?;
        self.data
            .try_reserve(len.saturating_sub(self.data.len()))
            .map_err(|_| SolveError::OutOfRange)?;
        self.valid = false;
        self.data.resize(len, 0.);
        self.data.fill(0.);
        self.swaps.resize(n, 0);
        self.lower = lower;
        self.width = width;
        let at = |i: usize, j: usize| i * width + lower + j - i;
        let a = &mut self.data;
        for i in 0..n {
            for j in i.saturating_sub(lower)..(i + upper + 1).min(n) {
                let v = entry(i, j);
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }
                a[at(i, j)] = v;
            }
        }
        // Keep earlier multipliers in elimination order. Replay swaps at
        // each forward substitution step, in reverse order for A transpose.
        for k in 0..n {
            let end = (k + lower + 1).min(n);
            let stop = (k + lower + upper + 1).min(n);
            let mut p = k;
            for i in k + 1..end {
                if a[at(i, k)].abs() > a[at(p, k)].abs() {
                    p = i;
                }
            }
            if a[at(p, k)] == 0. {
                return Err(SolveError::singular(k));
            }
            self.swaps[k] = p;
            if p != k {
                for j in k..stop {
                    a.swap(at(k, j), at(p, j));
                }
            }
            for i in k + 1..end {
                let m = a[at(i, k)] / a[at(k, k)];
                a[at(i, k)] = m;
                for j in k + 1..stop {
                    let v = (-m).mul_add(a[at(k, j)], a[at(i, j)]);
                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    a[at(i, j)] = v;
                }
            }
        }
        self.valid = true;
        Ok(BandLu(self))
    }

    /// Compute the exact `(lower_bandwidth, upper_bandwidth)` of a square compressed pattern
    /// (`lower = max_{r > c} (r - c)`, `upper = max_{c > r} (c - r)`).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `pattern` is not square.
    pub fn pattern_bandwidth<I: SparseIndex>(
        pattern: &CompressedPattern<I>,
    ) -> Result<(usize, usize), SolveError> {
        if pattern.nrows() != pattern.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = pattern.nrows();
        let mut lower = 0usize;
        let mut upper = 0usize;
        match pattern.major() {
            Major::Row => {
                for r in 0..n {
                    for &c_i in pattern.lane_indices(r) {
                        let c = c_i.to_usize();
                        if r > c {
                            lower = lower.max(r - c);
                        } else if c > r {
                            upper = upper.max(c - r);
                        }
                    }
                }
            }
            Major::Col => {
                for c in 0..n {
                    for &r_i in pattern.lane_indices(c) {
                        let r = r_i.to_usize();
                        if r > c {
                            lower = lower.max(r - c);
                        } else if c > r {
                            upper = upper.max(c - r);
                        }
                    }
                }
            }
        }
        Ok((lower, upper))
    }

    /// Factor a square CSC or CSR sparse matrix directly into compact band storage in one
    /// `O(nnz)` scatter pass, reusing workspace capacity across repeated updates.
    ///
    /// Automatically detects `(lower_bw, upper_bw)` from `mat`. For general sparse matrices with
    /// unknown bandwidth, prefer [`Self::factor_sparse_with_max_bandwidth`] to guard against
    /// unexpectedly wide bands.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains a non-finite value, [`SolveError::OutOfRange`] if band storage sizing
    /// overflows, allocation fails, or elimination produces a non-finite value, or
    /// [`SolveError::singular`] if a zero pivot is encountered.
    pub fn factor_sparse<I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
    ) -> Result<BandLu<'_>, SolveError> {
        self.factor_sparse_with_max_bandwidth(mat, usize::MAX)
    }

    /// Factor a square CSC or CSR sparse matrix into compact band storage if
    /// `max(lower_bw, upper_bw) <= max_bandwidth`, returning [`StructureError::PatternMismatch`]
    /// before allocating band storage if the matrix exceeds `max_bandwidth`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `mat` is not square, [`SolveError::NonFinite`] if
    /// `mat` contains a non-finite value, [`SolveError::Structure`] wrapping
    /// [`StructureError::PatternMismatch`] if the detected bandwidth exceeds `max_bandwidth`,
    /// [`SolveError::OutOfRange`] if band storage sizing overflows, allocation fails, or
    /// elimination produces a non-finite value, or [`SolveError::singular`] if a zero pivot is
    /// encountered.
    pub fn factor_sparse_with_max_bandwidth<I: SparseIndex>(
        &mut self,
        mat: CompressedView<'_, f64, I>,
        max_bandwidth: usize,
    ) -> Result<BandLu<'_>, SolveError> {
        if mat.nrows() != mat.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = mat.nrows();
        let mut lower = 0usize;
        let mut upper = 0usize;
        match mat.major() {
            Major::Row => {
                for r in 0..n {
                    let (cols, vals) = mat.lane(r);
                    for (&c_i, &v) in cols.iter().zip(vals) {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        if v == 0.0 {
                            continue;
                        }
                        let c = c_i.to_usize();
                        if r > c {
                            lower = lower.max(r - c);
                        } else if c > r {
                            upper = upper.max(c - r);
                        }
                    }
                }
            }
            Major::Col => {
                for c in 0..n {
                    let (rows, vals) = mat.lane(c);
                    for (&r_i, &v) in rows.iter().zip(vals) {
                        if !v.is_finite() {
                            return Err(SolveError::NonFinite);
                        }
                        if v == 0.0 {
                            continue;
                        }
                        let r = r_i.to_usize();
                        if r > c {
                            lower = lower.max(r - c);
                        } else if c > r {
                            upper = upper.max(c - r);
                        }
                    }
                }
            }
        }
        if lower.max(upper) > max_bandwidth {
            return Err(StructureError::PatternMismatch.into());
        }

        let width = lower
            .checked_mul(2)
            .and_then(|v| v.checked_add(upper + 1))
            .ok_or(SolveError::OutOfRange)?;
        let len = n.checked_mul(width).ok_or(SolveError::OutOfRange)?;
        self.data
            .try_reserve(len.saturating_sub(self.data.len()))
            .map_err(|_| SolveError::OutOfRange)?;
        self.valid = false;
        self.data.resize(len, 0.0);
        self.data.fill(0.0);
        self.swaps.resize(n, 0);
        self.lower = lower;
        self.width = width;
        let at = |i: usize, j: usize| i * width + lower + j - i;
        let a = &mut self.data;

        match mat.major() {
            Major::Row => {
                for r in 0..n {
                    let (cols, vals) = mat.lane(r);
                    for (&c_i, &v) in cols.iter().zip(vals) {
                        if v != 0.0 {
                            a[at(r, c_i.to_usize())] = v;
                        }
                    }
                }
            }
            Major::Col => {
                for c in 0..n {
                    let (rows, vals) = mat.lane(c);
                    for (&r_i, &v) in rows.iter().zip(vals) {
                        if v != 0.0 {
                            a[at(r_i.to_usize(), c)] = v;
                        }
                    }
                }
            }
        }

        for k in 0..n {
            let end = (k + lower + 1).min(n);
            let stop = (k + lower + upper + 1).min(n);
            let mut p = k;
            for i in k + 1..end {
                if a[at(i, k)].abs() > a[at(p, k)].abs() {
                    p = i;
                }
            }
            if a[at(p, k)] == 0.0 {
                return Err(SolveError::singular(k));
            }
            self.swaps[k] = p;
            if p != k {
                for j in k..stop {
                    a.swap(at(k, j), at(p, j));
                }
            }
            for i in k + 1..end {
                let m = a[at(i, k)] / a[at(k, k)];
                a[at(i, k)] = m;
                for j in k + 1..stop {
                    let v = (-m).mul_add(a[at(k, j)], a[at(i, j)]);
                    if !v.is_finite() {
                        return Err(SolveError::OutOfRange);
                    }
                    a[at(i, j)] = v;
                }
            }
        }
        self.valid = true;
        Ok(BandLu(self))
    }

    /// The lower and upper slices both have length n-1.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `lower.len()` or `upper.len()` is not
    /// `diagonal.len().saturating_sub(1)`, or propagates [`SolveError::NonFinite`],
    /// [`SolveError::OutOfRange`], or [`SolveError::singular`] from [`Self::factor`].
    pub fn tridiagonal(
        &mut self,
        lower: &[f64],
        diagonal: &[f64],
        upper: &[f64],
    ) -> Result<BandLu<'_>, SolveError> {
        let n = diagonal.len();
        let m = n.saturating_sub(1);
        if lower.len() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, 1),
                actual: (lower.len(), 1),
            });
        }
        if upper.len() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, 1),
                actual: (upper.len(), 1),
            });
        }
        self.factor(n, 1, 1, |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Less => upper[i],
            std::cmp::Ordering::Equal => diagonal[i],
            std::cmp::Ordering::Greater => lower[j],
        })
    }

    /// Read block rows directly. Use BlockLuWorkspace for non-banded patterns.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `a`'s block pattern is not square,
    /// [`SolveError::Structure`] wrapping [`StructureError::PatternMismatch`] if any block entry
    /// lies outside the tridiagonal block band (`|j - i| > 1`), or propagates
    /// [`SolveError::NonFinite`], [`SolveError::OutOfRange`], or [`SolveError::singular`] from
    /// [`Self::factor`].
    pub fn block_chain<const B: usize>(
        &mut self,
        a: &BlockCsr<B>,
    ) -> Result<BandLu<'_>, SolveError> {
        let p = a.pattern();
        if p.nrows() != p.ncols() {
            return Err(SolveError::NonSquare);
        }
        for i in 0..p.nrows() {
            if p.lane_indices(i).iter().any(|&j| j.abs_diff(i) > 1) {
                return Err(StructureError::PatternMismatch.into());
            }
        }
        let band = B.saturating_mul(2) - 1;
        self.factor(p.nrows() * B, band, band, |i, j| {
            let row = i / B;
            match p.lane_indices(row).binary_search(&(j / B)) {
                Ok(k) => a.blocks()[p.lane_range(row).start + k][i % B][j % B],
                Err(_) => 0.,
            }
        })
    }
}

impl BandLu<'_> {
    /// Allocation-free single-column solve.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `x.len()` does not match the factored
    /// dimension, [`SolveError::NonFinite`] if `x` contains a non-finite entry,
    /// [`SolveError::OutOfRange`] if substitution overflows or underflows out of range, or
    /// [`SolveError::singular`] if a diagonal pivot is zero.
    pub fn solve_in_place(&self, x: &mut [f64]) -> Result<(), SolveError> {
        let n = x.len();
        self.solve_with_scratch(
            MatrixViewMut::from_col_major(x, n, 1)?,
            ConjTrans::NoTrans,
            Executor::Seq,
            Scratch::Fixed(MemStack::new(&mut [])),
        )
    }
}
impl Factorization<f64> for BandLu<'_> {
    fn dim(&self) -> usize {
        self.0.swaps.len()
    }
    fn solve_scratch_req(&self, _: usize, _: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }
    fn solve_with_scratch(
        &self,
        mut x: MatrixViewMut<'_, f64>,
        mode: ConjTrans,
        exec: Executor<'_>,
        _: Scratch<'_>,
    ) -> Result<(), SolveError> {
        let n = self.dim();
        if x.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, x.ncols()),
                actual: x.shape(),
            });
        }
        exec.check_cancelled()?;
        let w = self.0;
        let at = |i: usize, j: usize| w.data[i * w.width + w.lower + j - i];
        let bottom = |k: usize| (k + w.lower + 1).min(n);
        let right = |k: usize| (k + w.width - w.lower).min(n);
        for c in 0..x.ncols() {
            exec.check_cancelled()?;
            if (0..n).any(|i| !x[(i, c)].is_finite()) {
                return Err(SolveError::NonFinite);
            }
            if mode == ConjTrans::NoTrans {
                for k in 0..n {
                    let p = w.swaps[k];
                    let v = x[(p, c)];
                    x[(p, c)] = x[(k, c)];
                    x[(k, c)] = v;
                    for i in k + 1..bottom(k) {
                        x[(i, c)] = (-at(i, k)).mul_add(v, x[(i, c)]);
                    }
                }
                for k in (0..n).rev() {
                    let mut v = x[(k, c)];
                    for j in k + 1..right(k) {
                        v = (-at(k, j)).mul_add(x[(j, c)], v);
                    }
                    x[(k, c)] = gemmstone_core::checked_div_field(v, at(k, k))?;
                }
            } else {
                for k in 0..n {
                    let v = gemmstone_core::checked_div_field(x[(k, c)], at(k, k))?;
                    x[(k, c)] = v;
                    for j in k + 1..right(k) {
                        x[(j, c)] = (-at(k, j)).mul_add(v, x[(j, c)]);
                    }
                }
                for k in (0..n).rev() {
                    let mut v = x[(k, c)];
                    for i in k + 1..bottom(k) {
                        v = (-at(i, k)).mul_add(x[(i, c)], v);
                    }
                    let p = w.swaps[k];
                    x[(k, c)] = x[(p, c)];
                    x[(p, c)] = v;
                }
            }
            if (0..n).any(|i| !x[(i, c)].is_finite()) {
                return Err(SolveError::OutOfRange);
            }
        }
        Ok(())
    }
}

/// General block sparse fallback. Compile the scalar scatter and symbolic LU
/// once, then update only values when coefficients change.
pub struct BlockLuWorkspace<const B: usize> {
    pattern: CompressedPattern,
    scatter: Vec<usize>,
    matrix: CompressedMat<f64>,
    lu: SparseLuWorkspace<f64>,
}

impl<const B: usize> BlockLuWorkspace<B> {
    /// Expand the block pattern into scalar CSC coordinates and analyze it once.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] if expanding `a` to scalar CSC fails (e.g., index
    /// overflow) or the scatter pattern does not match, or propagates [`SolveError`] from
    /// [`SparseLuWorkspace::analyze`] (such as [`SolveError::NonSquare`]).
    pub fn analyze(a: &BlockCsr<B>) -> Result<Self, SolveError> {
        let matrix = a.to_csc()?;
        let lu = SparseLuWorkspace::analyze(matrix.pattern())?;
        let pattern = a.pattern().clone();
        let mut scatter = Vec::with_capacity(matrix.values().len());
        for i in 0..pattern.nrows() {
            for &j in pattern.lane_indices(i) {
                for r in i * B..(i + 1) * B {
                    for c in j * B..(j + 1) * B {
                        let p = matrix.pattern();
                        let offset = p
                            .lane_indices(c)
                            .binary_search(&r)
                            .map_err(|_| StructureError::PatternMismatch)?;
                        scatter.push(p.lane_range(c).start + offset);
                    }
                }
            }
        }
        Ok(Self {
            pattern,
            scatter,
            matrix,
            lu,
        })
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<SparseLuRef<'_, f64>> {
        self.lu.current()
    }

    /// Scratch required for [`Self::factor`] followed by sequential vector solves.
    pub fn factor_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.lu.factor_scratch_req(exec)
    }

    /// Refactor the current block values using `ctx` (`&mut SolveWorkspace`, `&mut MemBuffer`,
    /// `&mut MemStack`, or `(Executor, scratch)`). The pattern must match [`Self::analyze`].
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Structure`] wrapping [`StructureError::PatternMismatch`] if
    /// `a.pattern()` differs from the analyzed pattern, or propagates [`SolveError`] from
    /// [`SparseLuWorkspace::factor`] (such as [`SolveError::NonFinite`], [`SolveError::singular`],
    /// [`SolveError::OutOfRange`], [`SolveError::InsufficientScratch`], or
    /// [`SolveError::Cancelled`]).
    pub fn factor<'a, 'c>(
        &'a mut self,
        a: &BlockCsr<B>,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<SparseLuRef<'a, f64>, SolveError> {
        if a.pattern() != &self.pattern {
            return Err(StructureError::PatternMismatch.into());
        }
        for (v, &i) in a.blocks().iter().flatten().flatten().zip(&self.scatter) {
            self.matrix.values_mut()[i] = *v;
        }
        self.lu.factor(self.matrix.as_view(), ctx)
    }
}

impl<const B: usize> DirectWorkspace for BlockLuWorkspace<B> {
    type Scalar = f64;
    type Input<'a> = &'a BlockCsr<B>;
    type Factor = SparseLu<f64>;

    fn factor_with_context(
        &mut self,
        input: &BlockCsr<B>,
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(input, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

impl<const B: usize> LinOp<f64> for BlockCsr<B> {
    fn nrows(&self) -> usize {
        self.pattern().nrows() * B
    }
    fn ncols(&self) -> usize {
        self.pattern().ncols() * B
    }
    fn apply(
        &self,
        x: VectorView<'_, f64>,
        y: VectorViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, x, y, accum, alpha, exec, scratch)
    }
    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, f64>,
        mut y: VectorViewMut<'_, f64>,
        accum: Accum,
        alpha: f64,
        exec: Executor<'_>,
        _: &mut MemStack,
    ) -> Result<(), SolveError> {
        let expected = self.shape_for(trans);
        let actual = (y.len(), x.len());
        if expected != actual {
            return Err(SolveError::DimensionMismatch { expected, actual });
        }
        exec.check_cancelled()?;
        if accum == Accum::Replace {
            for i in 0..y.len() {
                y[i] = 0.;
            }
        }
        if alpha == 0. {
            return Ok(());
        }
        for i in 0..self.pattern().nrows() {
            if i % 128 == 0 {
                exec.check_cancelled()?;
            }
            for k in self.pattern().lane_range(i) {
                let j = self.pattern().indices()[k];
                for (r, row) in self.blocks()[k].iter().enumerate() {
                    for (c, &a) in row.iter().enumerate() {
                        let (u, v) = (i * B + r, j * B + c);
                        let (u, v) = if trans == ConjTrans::NoTrans {
                            (u, v)
                        } else {
                            (v, u)
                        };
                        y[u] = a.mul_add(alpha * x[v], y[u]);
                    }
                }
            }
        }
        Ok(())
    }
}

/// A completed one-shot block factorization. The private representation
/// prevents exposing a workspace before a successful factorization.
pub struct BlockFactor(Backend);

enum Backend {
    Chain(BandLuWorkspace),
    General(Box<crate::SparseLu<f64>>),
}

impl BlockFactor {
    pub(crate) fn new<const B: usize>(matrix: &BlockCsr<B>) -> Result<Self, SolveError> {
        let p = matrix.pattern();
        if p.nrows() != p.ncols() {
            return Err(SolveError::NonSquare);
        }
        if (0..p.nrows()).all(|i| p.lane_indices(i).iter().all(|&j| j.abs_diff(i) <= 1)) {
            let mut workspace = BandLuWorkspace::default();
            workspace.block_chain(matrix)?;
            Ok(Self(Backend::Chain(workspace)))
        } else {
            Ok(Self(Backend::General(Box::new(crate::SparseLu::new(
                matrix.to_csc()?.as_view(),
            )?))))
        }
    }

    /// Solve for a single right-hand side in flattened block order, writing into `x`.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::DimensionMismatch`] if `rhs.len()` or `x.len()` does not match
    /// `self.dim()`, or propagates [`SolveError`] from the underlying band or sparse LU solve
    /// (such as [`SolveError::NonFinite`], [`SolveError::OutOfRange`], or
    /// [`SolveError::singular`]).
    pub fn solve_into(&self, rhs: &[f64], x: &mut [f64]) -> Result<(), SolveError> {
        let dim = self.dim();
        if rhs.len() != dim {
            return Err(SolveError::DimensionMismatch {
                expected: (dim, 1),
                actual: (rhs.len(), 1),
            });
        }
        if x.len() != dim {
            return Err(SolveError::DimensionMismatch {
                expected: (dim, 1),
                actual: (x.len(), 1),
            });
        }
        match &self.0 {
            Backend::Chain(ws) => {
                x.copy_from_slice(rhs);
                BandLu(ws).solve_in_place(x)
            }
            Backend::General(lu) => lu.solve_into(rhs, x),
        }
    }
}

impl Factorization<f64> for BlockFactor {
    fn dim(&self) -> usize {
        match &self.0 {
            Backend::Chain(ws) => BandLu(ws).dim(),
            Backend::General(lu) => lu.dim(),
        }
    }
    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        match &self.0 {
            Backend::Chain(_) => StackReq::EMPTY,
            Backend::General(lu) => lu.solve_scratch_req(nrhs, exec),
        }
    }
    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, f64>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        match &self.0 {
            Backend::Chain(ws) => BandLu(ws).solve_with_scratch(rhs, mode, exec, scratch),
            Backend::General(lu) => lu.solve_with_scratch(rhs, mode, exec, scratch),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_lu_rejects_silent_solution_underflow_with_out_of_range() {
        let mut ws = BandLuWorkspace::default();
        let lu = ws.tridiagonal(&[0.0], &[1e200, 1.0], &[0.0]).unwrap();
        let mut x = [1e-200_f64, 1.0];
        assert_eq!(lu.solve_in_place(&mut x), Err(SolveError::OutOfRange));

        let mut x_t = [1e-200_f64, 1.0];
        assert_eq!(
            lu.solve_with_scratch(
                MatrixViewMut::from_col_major(&mut x_t, 2, 1).unwrap(),
                ConjTrans::Trans,
                Executor::Seq,
                Scratch::Fixed(MemStack::new(&mut [])),
            ),
            Err(SolveError::OutOfRange)
        );
    }
}
