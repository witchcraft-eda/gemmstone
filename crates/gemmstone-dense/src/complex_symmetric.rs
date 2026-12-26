//! Dense complex-symmetric (`A = Aᵀ`, non-Hermitian) Bunch–Kaufman / Rook `LDLᵀ` factorization.
//!
//! Computes `P A Pᵀ = L D Lᵀ` where `L` is unit lower-triangular and `D` is block-diagonal
//! complex-symmetric with `1 × 1` and `2 × 2` pivot blocks (**no conjugation anywhere**).
//!
//! Unlike Hermitian `LDLᴴ` factorizations, complex-symmetric `2 × 2` blocks can be singular even
//! when all three entries are nonzero (for example `d₁ = 1, d₂ = -1, e = i ⟹ d₁ d₂ − e² = 0`).
//! This implementation guards every candidate `2 × 2` pivot against determinant breakdown before
//! accepting it.
#![forbid(unsafe_code)]

use crate::col::Col;
use crate::{
    Complex, ConjTrans, DirectWorkspace, ExecContext, Executor, Factorization, Mat, MatrixView,
    MatrixViewMut, Scratch, Side, SolveError, StackReq, VectorView, VectorViewMut,
};
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, KernelReal, KernelScalar, Magnitude, Scaled, checked_div_field, div_entry_field,
};

/// Optimal Bunch–Kaufman / Rook symmetric pivoting threshold `(1 + sqrt(17)) / 8`.
const BK_ALPHA: f64 = 0.640_388_203_202_207_6;

/// Dense complex-symmetric (`A = Aᵀ`, non-Hermitian) `LDLᵀ` factorization:
///
/// `P A Pᵀ = L D Lᵀ`
///
/// with unit lower-triangular `L` and block-diagonal complex-symmetric `D` consisting of `1 × 1`
/// and `2 × 2` pivot blocks. Only the triangle specified by [`Side`] is read during factorization.
///
/// Reuse factor storage through [`ComplexSymmetricLdltWorkspace`].
#[derive(Clone, Debug)]
pub struct ComplexSymmetricLdlt<R: KernelReal> {
    ld: Mat<Complex<R>>,
    pivots: Vec<usize>,
    blocks: Vec<(usize, usize)>,
    num_2x2: usize,
}

/// Reusable factor and permutation storage for [`ComplexSymmetricLdlt`].
///
/// Only a successful factorization makes [`Self::current`] return `Some`.
#[derive(Debug)]
pub struct ComplexSymmetricLdltWorkspace<R: KernelReal> {
    factor: ComplexSymmetricLdlt<R>,
    valid: bool,
}

/// A complex-symmetric `LDLᵀ` factor borrowed until the next mutable use of
/// [`ComplexSymmetricLdltWorkspace`].
pub type ComplexSymmetricLdltRef<'a, R> = &'a ComplexSymmetricLdlt<R>;

impl<R: KernelReal> Default for ComplexSymmetricLdltWorkspace<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: KernelReal> ComplexSymmetricLdltWorkspace<R> {
    /// Create an empty workspace without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            factor: ComplexSymmetricLdlt::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed factor, if any.
    #[inline]
    pub fn current(&self) -> Option<ComplexSymmetricLdltRef<'_, R>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor the selected triangle of `a`, reusing internal storage and borrowing the result
    /// until the next mutable update.
    ///
    /// The workspace remains reusable after a failed factorization (with [`Self::current`]
    /// returning `None` until a subsequent factorization succeeds).
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, contains non-finite entries, is numerically
    /// singular, scratch is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'c>(
        &mut self,
        a: MatrixView<'_, Complex<R>>,
        side: Side,
        ctx: impl Into<ExecContext<'c>>,
    ) -> Result<ComplexSymmetricLdltRef<'_, R>, SolveError> {
        let ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let _stack = scratch.try_as_stack(ComplexSymmetricLdlt::<R>::factor_scratch_req(
            a.nrows(),
            exec,
        ))?;

        self.valid = false;
        self.factor.update(a, side, exec)?;
        self.valid = true;

        Ok(&self.factor)
    }
}

impl<R: KernelReal> DirectWorkspace for ComplexSymmetricLdltWorkspace<R> {
    type Scalar = Complex<R>;
    type Input<'a> = (MatrixView<'a, Complex<R>>, Side);
    type Factor = ComplexSymmetricLdlt<R>;

    fn factor_with_context(
        &mut self,
        (a, side): (MatrixView<'_, Complex<R>>, Side),
        ctx: ExecContext<'_>,
    ) -> Result<&Self::Factor, SolveError> {
        self.factor(a, side, ctx)
    }

    fn current_factor(&self) -> Option<&Self::Factor> {
        self.current()
    }
}

impl<R: KernelReal> ComplexSymmetricLdlt<R> {
    #[inline]
    const fn empty() -> Self {
        Self {
            ld: Mat::empty(),
            pivots: Vec::new(),
            blocks: Vec::new(),
            num_2x2: 0,
        }
    }

    /// Scratch memory required for [`Self::factor`] or [`ComplexSymmetricLdltWorkspace::factor`].
    #[inline]
    pub fn factor_scratch_req(_n: usize, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Scratch memory required for [`Self::solve_in_place`] with dimension `n` and `nrhs`
    /// right-hand side columns before a factor has been constructed.
    #[inline]
    pub fn solve_scratch_req_for(_n: usize, _nrhs: usize, _exec: Executor<'_>) -> StackReq {
        StackReq::EMPTY
    }

    /// Scratch memory required for solving `nrhs` right-hand side columns with this factor.
    #[inline]
    pub fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req_for(self.nrows(), nrhs, exec)
    }

    /// Factor a complex-symmetric matrix reading only the triangle selected by `side`, using
    /// [`Executor::Seq`] and internally managed scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, contains non-finite entries, is numerically
    /// singular, or allocation fails.
    pub fn new(a: MatrixView<'_, Complex<R>>, side: Side) -> Result<Self, SolveError> {
        Self::factor(a, side, Executor::Seq, &mut crate::owned::scratch())
    }

    /// Factor a complex-symmetric matrix reading only the triangle selected by `side`, using an
    /// explicit executor and caller-provided scratch.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `a` is non-square, contains non-finite entries, is numerically
    /// singular, scratch is insufficient, allocation fails, or execution is cancelled.
    pub fn factor<'s>(
        a: MatrixView<'_, Complex<R>>,
        side: Side,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if a.nrows() != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        let mut scratch = scratch.into();
        let _stack = scratch.try_as_stack(Self::factor_scratch_req(a.nrows(), exec))?;

        let mut factor = Self::empty();
        factor.update(a, side, exec)?;

        Ok(factor)
    }

    /// Order `n` of the factorized square matrix.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.ld.nrows()
    }

    /// Number of `2 × 2` pivot blocks selected in `D`.
    #[inline]
    pub fn num_2x2_pivots(&self) -> usize {
        self.num_2x2
    }

    /// Symmetric pivot interchange indices applied during factorization.
    ///
    /// At step `i`, rows/columns `i` and `pivots()[i]` were symmetrically swapped.
    #[inline]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Diagonal block descriptors `(start, width)` (`width` in `{1, 2}`) of `D`.
    #[inline]
    pub fn blocks(&self) -> &[(usize, usize)] {
        &self.blocks
    }

    /// Borrow the packed lower-triangular `L` and block-diagonal `D` factor storage.
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, Complex<R>> {
        self.ld.view()
    }

    /// Compute `det(A) = det(D)` using extended-range [`Scaled`] magnitude products and a
    /// normalized complex phase to prevent premature intermediate overflow or underflow.
    ///
    /// Since `P A Pᵀ = L D Lᵀ`, `det(P) det(Pᵀ) = (+1)` and `det(L) = det(Lᵀ) = 1`, so
    /// `det(A)` equals the product of the `1 × 1` diagonal entries and `2 × 2` block
    /// determinants `d₁ d₂ − e²`.
    pub fn determinant(&self) -> Complex<R> {
        let n = self.nrows();
        if n == 0 {
            return Complex::ONE;
        }

        let mut phase = Complex::<R>::ONE;
        let mut mag = Scaled::new(R::ONE);

        for (step, &(k, w)) in self.blocks.iter().enumerate() {
            if w == 1 {
                let d = self.ld[(k, k)];
                if !d.is_finite() {
                    return d;
                }

                let d_abs = d.abs();
                if d_abs == R::ZERO {
                    return Complex::ZERO;
                }

                mag = mag.product(Scaled::new(d_abs));
                phase = KernelScalar::mul_fast(
                    phase,
                    KernelScalar::div_fast(d, Complex::from_real(d_abs)),
                );
            } else {
                let d1 = self.ld[(k, k)];
                let e = self.ld[(k + 1, k)];
                let d2 = self.ld[(k + 1, k + 1)];
                if !d1.is_finite() || !e.is_finite() || !d2.is_finite() {
                    return Complex::new(R::from_f64(f64::NAN), R::from_f64(f64::NAN));
                }

                let scale = d1.abs().max(d2.abs()).max(e.abs());
                if scale == R::ZERO {
                    return Complex::ZERO;
                }

                let inv_scale = Complex::from_real(scale);
                let a = KernelScalar::div_fast(d1, inv_scale);
                let b = KernelScalar::div_fast(e, inv_scale);
                let c = KernelScalar::div_fast(d2, inv_scale);
                let det_s = Arithmetic::mul_add(a, c, -KernelScalar::mul_fast(b, b));
                let det_s_abs = det_s.abs();
                if det_s_abs == R::ZERO {
                    return Complex::ZERO;
                }

                mag = mag
                    .product(Scaled::new(scale))
                    .product(Scaled::new(scale))
                    .product(Scaled::new(det_s_abs));
                phase = KernelScalar::mul_fast(
                    phase,
                    KernelScalar::div_fast(det_s, Complex::from_real(det_s_abs)),
                );
            }

            if (step & 15) == 15 {
                let pa = phase.abs();
                if pa > R::ZERO {
                    phase = KernelScalar::div_fast(phase, Complex::from_real(pa));
                }
            }
        }

        let re = Scaled::new(phase.re).product(mag).rounded();
        let im = Scaled::new(phase.im).product(mag).rounded();

        Complex::new(re, im)
    }

    /// Solve `A * X = rhs` and return the owned `n × nrhs` solution matrix.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.nrows()`, allocation fails, `rhs` contains
    /// non-finite values, or the solve overflows.
    pub fn solve(&self, rhs: MatrixView<'_, Complex<R>>) -> Result<Mat<Complex<R>>, SolveError> {
        crate::owned::solve(self, rhs)
    }

    /// Solve `A * x = rhs` and return the owned length-`n` solution column vector.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.len() != self.nrows()`, allocation fails, `rhs` contains
    /// non-finite values, or the solve overflows.
    pub fn solve_vec(
        &self,
        rhs: VectorView<'_, Complex<R>>,
    ) -> Result<Col<Complex<R>>, SolveError> {
        crate::owned::solve_vec(self, rhs)
    }

    /// Solve `op(A) * X = B` in place inside `rhs` with **zero heap allocations**.
    ///
    /// - [`ConjTrans::NoTrans`] and [`ConjTrans::Trans`] solve `A X = B` identically (`A = Aᵀ`).
    /// - [`ConjTrans::ConjTrans`] solves `Aᴴ X = conj(A) X = B` via zero-allocation in-place
    ///   conjugation `X = conj(A⁻¹ conj(B))`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `rhs.nrows() != self.nrows()`, scratch is insufficient, `rhs`
    /// contains non-finite entries, the triangular or block-diagonal solve overflows, or execution
    /// is cancelled.
    pub fn solve_in_place<'s>(
        &self,
        mut rhs: MatrixViewMut<'_, Complex<R>>,
        trans: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = self.nrows();
        if rhs.nrows() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, rhs.ncols()),
                actual: rhs.shape(),
            });
        }

        let mut scratch = scratch.into();
        let _stack = scratch.try_as_stack(self.solve_scratch_req(rhs.ncols(), exec))?;

        if n == 0 || rhs.ncols() == 0 {
            return Ok(());
        }

        crate::owned::check_finite(rhs.as_view())?;

        if trans == ConjTrans::ConjTrans {
            for v in rhs.iter_mut() {
                *v = v.conj();
            }

            self.solve_columns_notrans(rhs.reborrow(), exec)?;

            for v in rhs.iter_mut() {
                *v = v.conj();
            }

            return Ok(());
        }

        self.solve_columns_notrans(rhs, exec)
    }

    /// Solve `op(A) * x = b` in place inside `rhs` with **zero heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] under the same conditions as [`Self::solve_in_place`].
    pub fn solve_vec_in_place<'s>(
        &self,
        rhs: VectorViewMut<'_, Complex<R>>,
        trans: ConjTrans,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs.into_matrix(), trans, exec, scratch)
    }

    fn update(
        &mut self,
        a: MatrixView<'_, Complex<R>>,
        side: Side,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;

        let n = a.nrows();
        if n != a.ncols() {
            return Err(SolveError::NonSquare);
        }

        self.num_2x2 = 0;
        crate::owned::reserve(&mut self.blocks, n)?;
        crate::owned::reserve(&mut self.pivots, n)?;
        self.blocks.clear();
        self.pivots.resize(n, 0);

        // Copy only the triangle selected by `side`, mirroring WITHOUT conjugation (`A = Aᵀ`).
        self.ld.try_resize_with(n, n, |i, j| {
            if (i >= j) == (side == Side::Lower) {
                a[(i, j)]
            } else {
                a[(j, i)]
            }
        })?;

        if n == 0 {
            return Ok(());
        }

        let m = &mut self.ld;
        let mut max_norm = R::ZERO;
        for j in 0..n {
            for i in j..n {
                let v = m[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                let mag = v.abs();
                if mag > max_norm {
                    max_norm = mag;
                }
            }
        }

        if max_norm == R::ZERO {
            return Err(SolveError::singular(0));
        }

        let alpha = R::from_f64(BK_ALPHA);
        let factor_scale = R::from_usize(n.max(1).saturating_mul(8)).unwrap_or(R::ONE);
        let piv_tol = R::EPSILON * factor_scale * max_norm;
        let det_rel_tol = R::from_f64(16.0) * R::EPSILON;

        let mut k = 0usize;
        while k < n {
            exec.check_cancelled()?;

            let pivot = select_rook_pivot(m.view(), k, n, alpha, piv_tol, det_rel_tol)
                .ok_or_else(|| SolveError::singular(unpermute_pivot(&self.pivots[..k], k)))?;

            let width = match pivot {
                PivotChoice::One(p) => {
                    self.pivots[k] = p;
                    swap_symmetric_step(m, k, k, p);
                    1
                }
                PivotChoice::Two(p1, p2) => {
                    debug_assert!(k <= p1 && p1 < p2 && p2 < n);
                    self.pivots[k] = p1;
                    self.pivots[k + 1] = p2;
                    swap_symmetric_step(m, k, k, p1);
                    swap_symmetric_step(m, k, k + 1, p2);
                    self.num_2x2 += 1;
                    2
                }
            };

            self.blocks.push((k, width));
            let next = k + width;

            // Compute L[next..n, k..next] = A[next..n, k..next] * D_k^{-1} while preserving the
            // unscaled panel in the upper triangle `m[(k..next), next..n]` for the Schur update.
            if width == 1 {
                let d = m[(k, k)];
                for i in next..n {
                    let l_ik = div_entry_field(m[(i, k)], d)?;
                    m[(i, k)] = l_ik;
                }
            } else {
                let d1 = m[(k, k)];
                let e = m[(k + 1, k)];
                let d2 = m[(k + 1, k + 1)];

                for i in next..n {
                    let (lx, ly) = solve_2x2_sym(d1, e, d2, m[(i, k)], m[(i, k + 1)])?;
                    m[(i, k)] = lx;
                    m[(i, k + 1)] = ly;
                }
            }

            // Symmetric Schur complement update (NO conjugation): A22 -= L21 * W21^T.
            if width == 1 {
                for j in next..n {
                    let w_jk = m[(k, j)];
                    if w_jk == Complex::ZERO {
                        continue;
                    }

                    let neg_w = -w_jk;
                    for i in j..n {
                        let updated = Arithmetic::mul_add(m[(i, k)], neg_w, m[(i, j)]);
                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        m[(i, j)] = updated;
                        m[(j, i)] = updated;
                    }
                }
            } else {
                for j in next..n {
                    let neg_w0 = -m[(k, j)];
                    let neg_w1 = -m[(k + 1, j)];

                    for i in j..n {
                        let v0 = Arithmetic::mul_add(m[(i, k)], neg_w0, m[(i, j)]);
                        let updated = Arithmetic::mul_add(m[(i, k + 1)], neg_w1, v0);
                        if !updated.is_finite() {
                            return Err(SolveError::OutOfRange);
                        }
                        m[(i, j)] = updated;
                        m[(j, i)] = updated;
                    }
                }
            }

            k = next;
        }

        Ok(())
    }

    fn solve_columns_notrans(
        &self,
        mut x: MatrixViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
    ) -> Result<(), SolveError> {
        let n = self.nrows();
        let m = self.ld.view();
        let m_unit = m.layout().row_stride() == 1;

        for j in 0..x.ncols() {
            exec.check_cancelled()?;

            // 1. Apply forward row permutation P.
            for (i, &p) in self.pivots.iter().enumerate() {
                if p != i {
                    let tmp = x[(i, j)];
                    x[(i, j)] = x[(p, j)];
                    x[(p, j)] = tmp;
                }
            }

            // 2. Forward solve L y = P b and diagonal block solve D z = y.
            for &(k, w) in &self.blocks {
                if k % 64 < w {
                    exec.check_cancelled()?;
                }

                let next = k + w;
                if m_unit && x.layout().row_stride() == 1 {
                    let mut x_col_view = x.column_mut(j)?;
                    let x_col = x_col_view.as_mut_slice().expect("unit row stride");

                    for l in k..next {
                        let xl = x_col[l];
                        if xl == Complex::ZERO {
                            continue;
                        }

                        let l_col = m.column(l)?.as_slice().expect("unit row stride");
                        let _ = gemmstone_kernels::panel::axpy_contiguous(
                            -xl,
                            &l_col[next..n],
                            &mut x_col[next..n],
                        );
                    }
                } else {
                    for l in k..next {
                        let xl = x[(l, j)];
                        if xl == Complex::ZERO {
                            continue;
                        }

                        let neg_xl = -xl;
                        for i in next..n {
                            x[(i, j)] = Arithmetic::mul_add(m[(i, l)], neg_xl, x[(i, j)]);
                        }
                    }
                }

                if w == 1 {
                    x[(k, j)] = checked_div_field(x[(k, j)], m[(k, k)])?;
                } else {
                    let (u, v) = solve_2x2_sym(
                        m[(k, k)],
                        m[(k + 1, k)],
                        m[(k + 1, k + 1)],
                        x[(k, j)],
                        x[(k + 1, j)],
                    )?;
                    x[(k, j)] = u;
                    x[(k + 1, j)] = v;
                }
            }

            // 3. Backward solve Lᵀ u = z (UNCONJUGATED transpose).
            for &(k, w) in self.blocks.iter().rev() {
                if k % 64 < w {
                    exec.check_cancelled()?;
                }

                let next = k + w;
                if m_unit && x.layout().row_stride() == 1 {
                    let mut x_col_view = x.column_mut(j)?;
                    let x_col = x_col_view.as_mut_slice().expect("unit row stride");

                    for l in k..next {
                        let l_col = m.column(l)?.as_slice().expect("unit row stride");
                        let mut acc = x_col[l];
                        for i in next..n {
                            acc = Arithmetic::mul_add(-l_col[i], x_col[i], acc);
                        }
                        x_col[l] = acc;
                    }
                } else {
                    for l in k..next {
                        let mut acc = x[(l, j)];
                        for i in next..n {
                            acc = Arithmetic::mul_add(-m[(i, l)], x[(i, j)], acc);
                        }
                        x[(l, j)] = acc;
                    }
                }
            }

            // 4. Apply inverse permutation Pᵀ and verify finiteness.
            for (i, &p) in self.pivots.iter().enumerate().rev() {
                let v = x[(i, j)];
                if !v.is_finite() {
                    return Err(SolveError::NonFinite);
                }

                if p != i {
                    x[(i, j)] = x[(p, j)];
                    x[(p, j)] = v;
                }
            }
        }

        Ok(())
    }
}

impl<R: KernelReal> Factorization<Complex<R>> for ComplexSymmetricLdlt<R> {
    fn dim(&self) -> usize {
        self.nrows()
    }

    fn solve_scratch_req(&self, nrhs: usize, exec: Executor<'_>) -> StackReq {
        Self::solve_scratch_req_for(self.nrows(), nrhs, exec)
    }

    fn solve_with_scratch(
        &self,
        rhs: MatrixViewMut<'_, Complex<R>>,
        mode: ConjTrans,
        exec: Executor<'_>,
        scratch: Scratch<'_>,
    ) -> Result<(), SolveError> {
        self.solve_in_place(rhs, mode, exec, scratch)
    }
}

#[derive(Clone, Copy, Debug)]
enum PivotChoice {
    One(usize),
    Two(usize, usize),
}

/// Undo preceding symmetric interchanges `swaps[..k]` to map local pivot `k` back to the caller's
/// original matrix index.
fn unpermute_pivot(swaps: &[usize], mut pivot: usize) -> usize {
    for (i, &other) in swaps.iter().enumerate().rev() {
        if pivot == other {
            pivot = i;
        } else if pivot == i {
            pivot = other;
        }
    }

    pivot
}

/// Symmetrically swap rows/columns `idx` and `p` (`k <= idx <= p < n`) while updating completed
/// lower-triangular columns `0..k` and keeping the active trailing block `(k..n) × (k..n)`
/// symmetric.
fn swap_symmetric_step<R: KernelReal>(m: &mut Mat<Complex<R>>, k: usize, idx: usize, p: usize) {
    if p == idx {
        return;
    }

    let n = m.nrows();

    // Swap rows `idx` and `p` across completed columns `0..k` AND active columns `k..n`.
    for c in 0..n {
        let tmp = m[(idx, c)];
        m[(idx, c)] = m[(p, c)];
        m[(p, c)] = tmp;
    }

    // Swap columns `idx` and `p` across active rows `k..n`.
    for r in k..n {
        let tmp = m[(r, idx)];
        m[(r, idx)] = m[(r, p)];
        m[(r, p)] = tmp;
    }
}

/// Find the row `r in k..n` (`r != col`) maximizing `|m[(r, col)]|`.
fn col_max_off_diag<R: KernelReal>(
    m: MatrixView<'_, Complex<R>>,
    k: usize,
    n: usize,
    col: usize,
) -> (usize, R) {
    let mut best_row = col;
    let mut best_abs = R::ZERO;

    if m.layout().row_stride() == 1 {
        let slice = m
            .column(col)
            .expect("col in bounds")
            .as_slice()
            .expect("unit stride");
        for (r, &v) in slice.iter().enumerate().take(col).skip(k) {
            let mag = v.abs();
            if mag > best_abs {
                best_abs = mag;
                best_row = r;
            }
        }
        for (r, &v) in slice.iter().enumerate().take(n).skip(col + 1) {
            let mag = v.abs();
            if mag > best_abs {
                best_abs = mag;
                best_row = r;
            }
        }
    } else {
        for r in k..n {
            if r == col {
                continue;
            }

            let mag = m[(r, col)].abs();
            if mag > best_abs {
                best_abs = mag;
                best_row = r;
            }
        }
    }

    (best_row, best_abs)
}

/// Explicit complex-symmetric breakdown guard for a `2 × 2` pivot `[[d1, e], [e, d2]]`.
///
/// Verifies `scale = max(|d1|, |d2|, |e|) > piv_tol`, `|d1 d2 - e²| > det_rel_tol * scale²`,
/// and `scale * |det_s| > piv_tol`. Returns `Some(scale * |det_s|)` when non-degenerate.
fn check_2x2_pivot<R: KernelReal>(
    d1: Complex<R>,
    e: Complex<R>,
    d2: Complex<R>,
    piv_tol: R,
    det_rel_tol: R,
) -> Option<R> {
    let scale = d1.abs().max(d2.abs()).max(e.abs());
    if !scale.is_finite() || scale <= piv_tol {
        return None;
    }

    let inv_scale = Complex::from_real(scale);
    let a = KernelScalar::div_fast(d1, inv_scale);
    let b = KernelScalar::div_fast(e, inv_scale);
    let c = KernelScalar::div_fast(d2, inv_scale);
    let det_s = Arithmetic::mul_add(a, c, -KernelScalar::mul_fast(b, b));
    let rel_det = det_s.abs();

    if !rel_det.is_finite() || rel_det <= det_rel_tol {
        return None;
    }

    let effective_pivot = scale * rel_det;
    if !effective_pivot.is_finite() || effective_pivot <= piv_tol {
        return None;
    }

    Some(effective_pivot)
}

/// Select a `1 × 1` or `2 × 2` symmetric pivot using Bunch–Kaufman / Rook pivoting with an
/// explicit complex-symmetric `2 × 2` determinant breakdown guard and full trailing fallback.
fn select_rook_pivot<R: KernelReal>(
    m: MatrixView<'_, Complex<R>>,
    k: usize,
    n: usize,
    alpha: R,
    piv_tol: R,
    det_rel_tol: R,
) -> Option<PivotChoice> {
    if k + 1 == n {
        return (m[(k, k)].abs() > piv_tol).then_some(PivotChoice::One(k));
    }

    let mut i = k;
    let a_ii = m[(i, i)].abs();
    let (mut r, mut omega_i) = col_max_off_diag(m, k, n, i);

    if a_ii <= piv_tol && omega_i <= piv_tol {
        return None;
    }

    if a_ii >= alpha * omega_i && a_ii > piv_tol {
        return Some(PivotChoice::One(i));
    }

    let mut candidate_2x2: Option<(usize, usize)> = None;
    for _ in k..n {
        let a_rr = m[(r, r)].abs();
        let (p, omega_r) = col_max_off_diag(m, k, n, r);

        if a_rr >= alpha * omega_r && a_rr > piv_tol {
            return Some(PivotChoice::One(r));
        }

        if omega_i >= omega_r {
            let d1 = m[(i, i)];
            let e = m[(r, i)];
            let d2 = m[(r, r)];

            if check_2x2_pivot(d1, e, d2, piv_tol, det_rel_tol).is_some() {
                return Some(PivotChoice::Two(i.min(r), i.max(r)));
            }

            candidate_2x2 = Some((i, r));
            break;
        }

        i = r;
        omega_i = omega_r;
        r = p;
    }

    // Breakdown guard fallback: try a non-degenerate 1x1 pivot from the candidate pair first.
    if let Some((c1, c2)) = candidate_2x2 {
        let a1 = m[(c1, c1)].abs();
        let a2 = m[(c2, c2)].abs();
        if a1 >= a2 && a1 > piv_tol {
            return Some(PivotChoice::One(c1));
        }
        if a2 > piv_tol {
            return Some(PivotChoice::One(c2));
        }
    }

    // Full trailing fallback scan for any non-degenerate 1x1 or 2x2 pivot before declaring
    // singularity.
    let mut best_1x1: Option<(usize, R)> = None;
    for j in k..n {
        let mag = m[(j, j)].abs();
        if mag > piv_tol && best_1x1.is_none_or(|(_, best)| mag > best) {
            best_1x1 = Some((j, mag));
        }
    }

    let mut best_2x2: Option<(usize, usize, R)> = None;
    for c1 in k..n {
        let d1 = m[(c1, c1)];
        for c2 in (c1 + 1)..n {
            let e = m[(c2, c1)];
            if e == Complex::ZERO {
                continue;
            }

            let d2 = m[(c2, c2)];
            if let Some(score) = check_2x2_pivot(d1, e, d2, piv_tol, det_rel_tol)
                && best_2x2.is_none_or(|(_, _, best)| score > best)
            {
                best_2x2 = Some((c1, c2, score));
            }
        }
    }

    match (best_1x1, best_2x2) {
        (Some((idx, mag1)), Some((c1, c2, score2))) => {
            if mag1 >= alpha * score2 {
                Some(PivotChoice::One(idx))
            } else {
                Some(PivotChoice::Two(c1, c2))
            }
        }
        (Some((idx, _)), None) => Some(PivotChoice::One(idx)),
        (None, Some((c1, c2, _))) => Some(PivotChoice::Two(c1, c2)),
        (None, None) => None,
    }
}

/// Solve the complex-symmetric `2 × 2` system `[[d1, e], [e, d2]] [u, v]ᵀ = [x, y]ᵀ`
/// with overflow- and underflow-safe scaling.
fn solve_2x2_sym<R: KernelReal>(
    d1: Complex<R>,
    e: Complex<R>,
    d2: Complex<R>,
    x: Complex<R>,
    y: Complex<R>,
) -> Result<(Complex<R>, Complex<R>), SolveError> {
    let scale = d1.abs().max(d2.abs()).max(e.abs());
    if !scale.is_finite() || scale == R::ZERO {
        return Err(SolveError::OutOfRange);
    }

    let inv_scale = Complex::from_real(scale);
    let a = KernelScalar::div_fast(d1, inv_scale);
    let b = KernelScalar::div_fast(e, inv_scale);
    let c = KernelScalar::div_fast(d2, inv_scale);
    let det = Arithmetic::mul_add(a, c, -KernelScalar::mul_fast(b, b));

    if !det.is_finite() || det == Complex::ZERO {
        return Err(SolveError::OutOfRange);
    }

    let rhs_max = x.abs().max(y.abs());
    if rhs_max == R::ZERO {
        return Ok((Complex::ZERO, Complex::ZERO));
    }

    let quarter_max = R::MAX * R::from_f64(0.25);
    let (xs, ys, rhs_scale) = if rhs_max > quarter_max || rhs_max < R::MIN_POSITIVE {
        let inv_rhs = Complex::from_real(rhs_max);
        (
            KernelScalar::div_fast(x, inv_rhs),
            KernelScalar::div_fast(y, inv_rhs),
            Some(rhs_max),
        )
    } else {
        (x, y, None)
    };

    let num_u = Arithmetic::mul_add(c, xs, -KernelScalar::mul_fast(b, ys));
    let num_v = Arithmetic::mul_add(a, ys, -KernelScalar::mul_fast(b, xs));

    let u_s = checked_div_field(num_u, det)?;
    let v_s = checked_div_field(num_v, det)?;

    let (u, v) = if let Some(rs) = rhs_scale {
        let ratio = KernelScalar::div_fast(rs, scale);
        if ratio.is_finite() && ratio > R::ZERO {
            (u_s.scale(ratio), v_s.scale(ratio))
        } else {
            let u_scaled = KernelScalar::div_fast(u_s.scale(rs), inv_scale);
            let v_scaled = KernelScalar::div_fast(v_s.scale(rs), inv_scale);
            (u_scaled, v_scaled)
        }
    } else {
        (
            KernelScalar::div_fast(u_s, inv_scale),
            KernelScalar::div_fast(v_s, inv_scale),
        )
    };

    if !u.is_finite() || !v.is_finite() {
        return Err(SolveError::OutOfRange);
    }

    Ok((u, v))
}
