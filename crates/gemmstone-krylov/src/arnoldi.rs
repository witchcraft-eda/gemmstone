//! Shared zero-allocation (`MemStack`-backed) Modified Gram–Schmidt Arnoldi basis,
//! public [`Arnoldi`] / [`ArnoldiDecomposition`] matrix-free Krylov factorization,
//! [`shift_invert_eigenpair`] / [`shift_invert_eigenpair_with_inverse`] solvers,
//! unitary Givens Hessenberg triangularization, and upper-triangular least-squares back-substitution
//! powering [`super::Gmres`] and [`super::Fgmres`].

use crate::{
    Gmres, IterativeOptions, IterativeOutcome, TerminationReason, inner_product as dot_conj,
    norm2 as vec_norm2,
};
use alloc::vec;
use gemmstone_core::{
    Accum, Arithmetic, Elementary, Executor, Float, Givens, KernelReal, KernelScalar, LANE_ALIGN,
    LinOp, MatrixView, MemStack, One, Preconditioner, Scratch, SolveError, StackReq, VectorView,
    VectorViewMut, Zero,
};
use gemmstone_matrix::{Col, Mat};

/// Scale `src[0..n]` by `1 / denom` into `dst[0..n]`, multiplying by `denom.recip()` when
/// `denom` is comfortably in normal range and falling back to componentwise division otherwise.
#[inline]
fn scale_div_real<T: KernelScalar>(src: &[T], denom: T::Real, dst: &mut [T]) {
    let min_norm = T::Real::MIN_POSITIVE * T::Real::from_f64(1024.0);
    let inv = denom.recip();

    if inv.is_finite() && denom >= min_norm && inv >= min_norm {
        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = val.scale(inv);
        }
    } else {
        let denom_t = T::from_real(denom);

        for (out, &val) in dst.iter_mut().zip(src.iter()) {
            *out = KernelScalar::div_fast(val, denom_t);
        }
    }
}

/// Compute `dst[r] += sum_{k=0..4} coeffs[k] * cols[k][r]` in a single pass over `dst`.
#[inline]
fn axpy4<T: KernelScalar>(dst: &mut [T], cols: [&[T]; 4], coeffs: [T; 4]) {
    let [v0, v1, v2, v3] = cols;
    let [c0, c1, c2, c3] = coeffs;

    for ((((d, &a0), &a1), &a2), &a3) in dst.iter_mut().zip(v0).zip(v1).zip(v2).zip(v3) {
        let mut acc = *d;
        acc = Arithmetic::mul_add(c0, a0, acc);
        acc = Arithmetic::mul_add(c1, a1, acc);
        acc = Arithmetic::mul_add(c2, a2, acc);
        acc = Arithmetic::mul_add(c3, a3, acc);
        *d = acc;
    }
}

/// Compute 4 Hermitian inner products `(<v0, w>, <v1, w>, <v2, w>, <v3, w>)` in a single pass
/// over `w` with 2-way unrolled accumulators to break FMA latency chains on Apple Silicon.
#[inline]
fn dot4_conj<T: KernelScalar>(w: &[T], v0: &[T], v1: &[T], v2: &[T], v3: &[T]) -> [T; 4] {
    let mut s0a = T::ZERO;
    let mut s0b = T::ZERO;
    let mut s1a = T::ZERO;
    let mut s1b = T::ZERO;
    let mut s2a = T::ZERO;
    let mut s2b = T::ZERO;
    let mut s3a = T::ZERO;
    let mut s3b = T::ZERO;

    let (wc, wr_rem) = w.as_chunks::<2>();
    let (c0, r0) = v0.as_chunks::<2>();
    let (c1, r1) = v1.as_chunks::<2>();
    let (c2, r2) = v2.as_chunks::<2>();
    let (c3, r3) = v3.as_chunks::<2>();

    for ((((&[w0, w1], &[a0, b0]), &[a1, b1]), &[a2, b2]), &[a3, b3]) in
        wc.iter().zip(c0).zip(c1).zip(c2).zip(c3)
    {
        s0a = Arithmetic::mul_add(a0.conj(), w0, s0a);
        s0b = Arithmetic::mul_add(b0.conj(), w1, s0b);
        s1a = Arithmetic::mul_add(a1.conj(), w0, s1a);
        s1b = Arithmetic::mul_add(b1.conj(), w1, s1b);
        s2a = Arithmetic::mul_add(a2.conj(), w0, s2a);
        s2b = Arithmetic::mul_add(b2.conj(), w1, s2b);
        s3a = Arithmetic::mul_add(a3.conj(), w0, s3a);
        s3b = Arithmetic::mul_add(b3.conj(), w1, s3b);
    }

    let mut s0 = s0a + s0b;
    let mut s1 = s1a + s1b;
    let mut s2 = s2a + s2b;
    let mut s3 = s3a + s3b;

    if let (Some(&w0), Some(&a0), Some(&a1), Some(&a2), Some(&a3)) = (
        wr_rem.first(),
        r0.first(),
        r1.first(),
        r2.first(),
        r3.first(),
    ) {
        s0 = Arithmetic::mul_add(a0.conj(), w0, s0);
        s1 = Arithmetic::mul_add(a1.conj(), w0, s1);
        s2 = Arithmetic::mul_add(a2.conj(), w0, s2);
        s3 = Arithmetic::mul_add(a3.conj(), w0, s3);
    }

    [s0, s1, s2, s3]
}

/// Compute one Hermitian inner product `<v, w>` in working precision with 2-way unrolling.
#[inline]
fn dot1_conj<T: KernelScalar>(v: &[T], w: &[T]) -> T {
    let mut sa = T::ZERO;
    let mut sb = T::ZERO;
    let (vc, vr) = v.as_chunks::<2>();
    let (wc, wr) = w.as_chunks::<2>();

    for (&[v0, v1], &[w0, w1]) in vc.iter().zip(wc) {
        sa = Arithmetic::mul_add(v0.conj(), w0, sa);
        sb = Arithmetic::mul_add(v1.conj(), w1, sb);
    }

    let mut s = sa + sb;

    if let (Some(&a), Some(&b)) = (vr.first(), wr.first()) {
        s = Arithmetic::mul_add(a.conj(), b, s);
    }

    s
}

/// Perform two-pass (DGKS) orthogonalization of `w` (`len == n`) against the first `j + 1`
/// orthonormal basis vectors stored column-major in `v_basis` (`(j + 1) * n`), accumulating
/// projections into `h_col[0..=j]` and writing `h_col[j + 1] = ||w_perp||_2`.
///
/// Uses 4-column register-blocked CGS2 (zero heap allocation) when `||w||_2` is safely in
/// working-precision range, and falls back to extended-range adaptive MGS2 on extreme scales.
/// Returns `(input_w_norm, h_next)`. If `h_next > 0`, normalizes `w` into `v_next` (`len == n`).
fn mgs_orthogonalize_column<T: KernelScalar>(
    v_basis: &[T],
    n: usize,
    j: usize,
    w: &mut [T],
    h_col: &mut [T],
    v_next: &mut [T],
) -> Result<(T::Real, T::Real), SolveError> {
    let w_norm = vec_norm2(w);

    if !w_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }

    h_col[..=(j + 1)].fill(T::ZERO);

    let min_safe = T::Real::MIN_POSITIVE.sqrt() * T::Real::from_f64(1e4);
    let max_safe = T::Real::MAX.sqrt() / T::Real::from_f64(1e6);
    let count = j + 1;

    if w_norm >= min_safe && w_norm <= max_safe {
        // DGKS 4-column register-blocked Classical Gram–Schmidt (CGS2) in 128-column chunks
        // (zero heap allocations, 4× less bandwidth on `w`). Runs the second reorthogonalization
        // pass whenever `||w_1||_2 < 1/√2 * ||w_0||_2`, preserving machine-precision orthogonality.
        const CHUNK: usize = 128;
        let dgks_eta = T::Real::from_f64(core::f64::consts::FRAC_1_SQRT_2);
        let mut dh = [T::ZERO; CHUNK];
        let mut h_next = T::Real::ZERO;

        for pass in 0..2 {
            let mut c0 = 0usize;

            while c0 < count {
                let c_len = (count - c0).min(CHUNK);
                let mut offset = 0usize;

                while offset + 4 <= c_len {
                    let i = c0 + offset;
                    let v0 = &v_basis[i * n..(i + 1) * n];
                    let v1 = &v_basis[(i + 1) * n..(i + 2) * n];
                    let v2 = &v_basis[(i + 2) * n..(i + 3) * n];
                    let v3 = &v_basis[(i + 3) * n..(i + 4) * n];
                    let projs = dot4_conj(w, v0, v1, v2, v3);

                    for k in 0..4 {
                        if !projs[k].is_finite() {
                            return Err(SolveError::NonFinite);
                        }

                        dh[offset + k] = projs[k];
                    }

                    offset += 4;
                }

                while offset < c_len {
                    let i = c0 + offset;
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let hij = dot1_conj(vi, w);

                    if !hij.is_finite() {
                        return Err(SolveError::NonFinite);
                    }

                    dh[offset] = hij;
                    offset += 1;
                }

                if pass == 0 {
                    h_col[c0..c0 + c_len].copy_from_slice(&dh[..c_len]);
                } else {
                    for (slot, &d) in h_col[c0..c0 + c_len].iter_mut().zip(&dh[..c_len]) {
                        *slot += d;
                    }
                }

                let mut off_u = 0usize;

                while off_u + 4 <= c_len {
                    let i = c0 + off_u;
                    let v0 = &v_basis[i * n..(i + 1) * n];
                    let v1 = &v_basis[(i + 1) * n..(i + 2) * n];
                    let v2 = &v_basis[(i + 2) * n..(i + 3) * n];
                    let v3 = &v_basis[(i + 3) * n..(i + 4) * n];
                    axpy4(
                        w,
                        [v0, v1, v2, v3],
                        [-dh[off_u], -dh[off_u + 1], -dh[off_u + 2], -dh[off_u + 3]],
                    );
                    off_u += 4;
                }

                while off_u < c_len {
                    let i = c0 + off_u;
                    let vi = &v_basis[i * n..(i + 1) * n];
                    let neg_h = -dh[off_u];

                    for (dst, &a) in w.iter_mut().zip(vi.iter()) {
                        *dst = Arithmetic::mul_add(neg_h, a, *dst);
                    }

                    off_u += 1;
                }

                c0 += c_len;
            }

            h_next = vec_norm2(w);

            if !h_next.is_finite() {
                return Err(SolveError::NonFinite);
            }

            if pass == 0 && h_next >= dgks_eta * w_norm {
                break;
            }
        }

        h_col[j + 1] = T::from_real(h_next);

        if h_next > T::Real::ZERO {
            scale_div_real(w, h_next, v_next);
        }

        return Ok((w_norm, h_next));
    }

    for _pass in 0..2 {
        for i in 0..count {
            let vi = &v_basis[i * n..(i + 1) * n];
            let hij = dot_conj(vi, w)?;

            if !hij.is_finite() {
                return Err(SolveError::NonFinite);
            }

            h_col[i] += hij;
            let neg_h = -hij;

            for (dst, &a) in w.iter_mut().zip(vi.iter()) {
                *dst = Arithmetic::mul_add(neg_h, a, *dst);
            }
        }
    }

    let h_next = vec_norm2(w);

    if !h_next.is_finite() {
        return Err(SolveError::NonFinite);
    }

    h_col[j + 1] = T::from_real(h_next);

    if h_next > T::Real::ZERO {
        scale_div_real(w, h_next, v_next);
    }

    Ok((w_norm, h_next))
}

/// Apply stored Givens rotations `rotations[0..j]` to `h_col[0..=j+1]`, compute and store
/// `rotations[j]` eliminating `h_col[j + 1]`, rotate `(g[j], g[j + 1])`, and return the updated
/// Krylov least-squares residual norm `|g[j + 1]|`.
fn apply_hessenberg_givens<T: KernelScalar>(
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

/// Solve the `k × k` upper-triangular system `R * y = g[0..k]` where column `col` of `R`
/// is stored at `h_cols[col * col_stride .. col * col_stride + k]`.
fn solve_upper_hessenberg_ls<T: KernelScalar>(
    h_cols: &[T],
    col_stride: usize,
    g: &[T],
    k: usize,
    y: &mut [T],
) -> Result<(), SolveError> {
    for i in (0..k).rev() {
        let mut sum = g[i];
        for col in (i + 1)..k {
            sum = gemmstone_core::Arithmetic::mul_add(-h_cols[col * col_stride + i], y[col], sum);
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

/// Outcome of a single Arnoldi orthogonalization + Givens triangularization step.
#[derive(Clone, Copy, Debug)]
pub struct ArnoldiStep<R: KernelReal> {
    /// Estimated residual norm after the rotation.
    pub est_residual: R,
    /// Norm of the orthogonalized vector before normalization.
    pub h_next: R,
    /// Whether the new direction is numerically dependent on the current basis.
    pub happy_breakdown: bool,
}

pub(crate) fn accumulate_columns<T: KernelScalar>(cols: &[T], n: usize, y: &[T], dst: &mut [T]) {
    let mut j = 0usize;
    let m = y.len();

    while j + 4 <= m {
        let v0 = &cols[j * n..(j + 1) * n];
        let v1 = &cols[(j + 1) * n..(j + 2) * n];
        let v2 = &cols[(j + 2) * n..(j + 3) * n];
        let v3 = &cols[(j + 3) * n..(j + 4) * n];
        axpy4(dst, [v0, v1, v2, v3], [y[j], y[j + 1], y[j + 2], y[j + 3]]);
        j += 4;
    }

    while j < m {
        let yj = y[j];
        let col = &cols[j * n..(j + 1) * n];

        for (d, &a) in dst.iter_mut().zip(col.iter()) {
            *d = Arithmetic::mul_add(yj, a, *d);
        }

        j += 1;
    }
}

/// Zero-allocation `MemStack`-backed Arnoldi basis `V_{m+1}` and rotated upper-Hessenberg
/// least-squares workspace shared by restarted `GMRES(m)` and `FGMRES(m)`.
pub(crate) struct ArnoldiHessenberg<'a, T: KernelScalar> {
    n: usize,
    m: usize,
    steps: usize,
    finished: bool,
    v_basis: &'a mut [T],
    h: &'a mut [T],
    rotations: &'a mut [Givens<T>],
    g: &'a mut [T],
    y: &'a mut [T],
}

impl<'a, T: KernelScalar> ArnoldiHessenberg<'a, T> {
    #[inline]
    pub(crate) fn scratch_req(n: usize, m: usize) -> StackReq {
        if n == 0 {
            return StackReq::EMPTY;
        }
        StackReq::new_aligned::<T>(n.saturating_mul(m.saturating_add(1)), LANE_ALIGN)
            .and(StackReq::new_aligned::<T>(
                m.saturating_add(1).saturating_mul(m),
                LANE_ALIGN,
            ))
            .and(StackReq::new::<Givens<T>>(m))
            .and(StackReq::new::<T>(m.saturating_add(1)))
            .and(StackReq::new::<T>(m))
    }

    pub(crate) fn with_stack<R, F>(n: usize, m: usize, stack: &mut MemStack, f: F) -> R
    where
        F: FnOnce(ArnoldiHessenberg<'_, T>, &mut MemStack) -> R,
    {
        let (mut v_basis, stack) =
            stack.make_aligned_with::<T>((m + 1) * n, LANE_ALIGN, |_| T::ZERO);
        let (mut h, stack) = stack.make_aligned_with::<T>((m + 1) * m, LANE_ALIGN, |_| T::ZERO);
        let (mut rotations, stack) = stack.make_with::<Givens<T>>(m, |_| Givens::IDENTITY);
        let (mut g, stack) = stack.make_with::<T>(m + 1, |_| T::ZERO);
        let (mut y, stack) = stack.make_with::<T>(m, |_| T::ZERO);
        let arnoldi = ArnoldiHessenberg {
            n,
            m,
            steps: 0,
            finished: false,
            v_basis: &mut v_basis,
            h: &mut h,
            rotations: &mut rotations,
            g: &mut g,
            y: &mut y,
        };
        f(arnoldi, stack)
    }

    /// Initialize a restart cycle from true residual `r0` with Euclidean norm `beta = ||r0||_2 > 0`.
    pub(crate) fn init_cycle(&mut self, r0: &[T], beta: T::Real) {
        self.steps = 0;
        self.finished = false;

        let beta_t = T::from_real(beta);
        scale_div_real(&r0[..self.n], beta, &mut self.v_basis[..self.n]);
        self.g.fill(T::ZERO);
        self.g[0] = beta_t;
        self.h.fill(T::ZERO);
    }

    pub(crate) fn max_steps(&self) -> usize {
        self.m
    }

    pub(crate) fn steps_done(&self) -> usize {
        self.steps
    }

    pub(crate) fn current_vector(&self) -> Option<&[T]> {
        if self.finished {
            return None;
        }
        let start = self.steps * self.n;
        Some(&self.v_basis[start..start + self.n])
    }

    // Only called after obtaining the current vector. Do not commit the step
    // until the orthogonalization and rotation have both succeeded.
    pub(crate) fn advance_step(&mut self, w: &mut [T]) -> Result<ArnoldiStep<T::Real>, SolveError> {
        let j = self.steps;
        let n = self.n;
        let stride = self.m + 1;
        let (basis, next) = self.v_basis.split_at_mut((j + 1) * n);
        let column = &mut self.h[j * stride..(j + 1) * stride];

        let (w_norm, h_next) = mgs_orthogonalize_column(basis, n, j, w, column, &mut next[..n])?;
        let est_residual = apply_hessenberg_givens(column, self.rotations, self.g, j)?;
        let happy_breakdown = h_next <= T::Real::EPSILON * w_norm;

        self.steps += 1;
        self.finished = happy_breakdown || self.steps == self.m;

        Ok(ArnoldiStep {
            est_residual,
            h_next,
            happy_breakdown,
        })
    }

    pub(crate) fn solve_least_squares(&mut self) -> Result<&[T], SolveError> {
        solve_upper_hessenberg_ls(self.h, self.m + 1, self.g, self.steps, self.y)?;
        Ok(&self.y[..self.steps])
    }

    pub(crate) fn compute_direction(&mut self, dst: &mut [T]) -> Result<(), SolveError> {
        self.solve_least_squares()?;
        dst.fill(T::ZERO);
        accumulate_columns(self.v_basis, self.n, &self.y[..self.steps], dst);
        Ok(())
    }
}

pub(crate) fn termination_reason(error: SolveError) -> TerminationReason {
    match error {
        SolveError::NonFinite => TerminationReason::NonFinite,
        _ => TerminationReason::Breakdown,
    }
}

/// Completed `k`-step Arnoldi decomposition `A V_k = V_{k+1} H_bar` of a matrix-free linear
/// operator `A`, built with two-pass (DGKS) Modified Gram–Schmidt reorthogonalization.
#[derive(Clone, Debug)]
pub struct ArnoldiDecomposition<T: KernelScalar> {
    n: usize,
    steps: usize,
    invariant_subspace: bool,
    basis: Mat<T>,
    hessenberg: Mat<T>,
}

impl<T: KernelScalar> ArnoldiDecomposition<T> {
    /// Dimension `n` of the linear operator.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.n
    }

    /// Number of Arnoldi steps completed (`k <= max_steps`).
    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// `true` if Arnoldi terminated early on an exact Krylov invariant subspace
    /// (`||w_perp||_2 <= eps * ||A v_j||_2`).
    #[inline]
    pub fn invariant_subspace(&self) -> bool {
        self.invariant_subspace
    }

    /// Full `n × (k + 1)` orthonormal basis `V_{k+1}` (column `k` is zero when
    /// [`Self::invariant_subspace`] is `true`).
    #[inline]
    pub fn basis(&self) -> MatrixView<'_, T> {
        self.basis.view()
    }

    /// Leading `n × k` orthonormal basis `V_k`.
    #[inline]
    pub fn basis_k(&self) -> MatrixView<'_, T> {
        self.basis
            .view()
            .slice(0..self.n, 0..self.steps)
            .expect("steps <= basis ncols")
    }

    /// Full `(k + 1) × k` upper-Hessenberg matrix `H_bar` satisfying `A V_k = V_{k+1} H_bar`.
    #[inline]
    pub fn hessenberg(&self) -> MatrixView<'_, T> {
        self.hessenberg.view()
    }

    /// Leading `k × k` square upper-Hessenberg Ritz projection `H_k = V_kᴴ A V_k`.
    #[inline]
    pub fn hessenberg_square(&self) -> MatrixView<'_, T> {
        self.hessenberg
            .view()
            .slice(0..self.steps, 0..self.steps)
            .expect("steps <= hessenberg nrows")
    }

    /// Final subdiagonal Arnoldi residual norm `|H[k, k - 1]|` (`0` when `steps == 0`).
    #[inline]
    pub fn residual_norm(&self) -> T::Real {
        if self.steps == 0 {
            T::Real::ZERO
        } else {
            self.hessenberg[(self.steps, self.steps - 1)].abs()
        }
    }

    /// Consume `self` and return `(basis, hessenberg)`.
    #[inline]
    pub fn into_parts(self) -> (Mat<T>, Mat<T>) {
        (self.basis, self.hessenberg)
    }
}

/// Public matrix-free Arnoldi Krylov factorization driver.
#[derive(Clone, Copy, Debug, Default)]
pub struct Arnoldi;

impl Arnoldi {
    /// Transient scratch required by [`Self::decompose`].
    pub fn decompose_scratch_req<T: KernelScalar, A: LinOp<T> + ?Sized>(
        op: &A,
        exec: Executor<'_>,
    ) -> StackReq {
        let n = op.nrows();
        if n == 0 {
            return StackReq::EMPTY;
        }
        let v = StackReq::new_aligned::<T>(n, LANE_ALIGN);
        v.and(v).and(op.apply_scratch_req(exec))
    }

    /// Build up to `max_steps` Arnoldi steps starting from nonzero seed vector `v0`, producing
    /// `A V_k = V_{k+1} H_bar` with two-pass (DGKS) orthonormal basis columns.
    ///
    /// # Errors
    /// Returns [`SolveError`] if `op` is non-square, `v0` has mismatched length, is zero, or is
    /// non-finite, scratch is insufficient, execution is cancelled, orthogonalization produces a
    /// non-finite value, or `op.apply` fails.
    pub fn decompose<'s, T, A>(
        op: &A,
        v0: VectorView<'_, T>,
        max_steps: usize,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<ArnoldiDecomposition<T>, SolveError>
    where
        T: KernelScalar,
        A: LinOp<T> + ?Sized,
    {
        exec.check_cancelled()?;
        let n = op.nrows();
        if op.ncols() != n {
            return Err(SolveError::NonSquare);
        }
        if v0.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (v0.len(), 1),
            });
        }
        if n == 0 || max_steps == 0 {
            return Ok(ArnoldiDecomposition {
                n,
                steps: 0,
                invariant_subspace: false,
                basis: Mat::zeros(n, usize::from(n > 0)),
                hessenberg: Mat::zeros(usize::from(n > 0), 0),
            });
        }

        let m = max_steps.min(n);
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::decompose_scratch_req(op, exec))?;
        let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| v0[i]);
        let (mut v_next, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

        let v0_norm = vec_norm2(&w);
        if !v0_norm.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if v0_norm == T::Real::ZERO {
            return Err(SolveError::InvalidOption {
                name: "v0",
                requirement: "nonzero initial vector",
            });
        }

        let mut v_flat = vec![T::ZERO; n * (m + 1)];
        let v0_t = T::from_real(v0_norm);
        for i in 0..n {
            v_flat[i] = KernelScalar::div_fast(w[i], v0_t);
        }
        let mut h_flat = vec![T::ZERO; (m + 1) * m];
        let mut steps = 0usize;
        let mut invariant_subspace = false;

        for j in 0..m {
            exec.check_cancelled()?;
            let vj = &v_flat[j * n..(j + 1) * n];
            op.apply(
                VectorView::from_slice(vj),
                VectorViewMut::from_slice(&mut w),
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;

            let h_col = &mut h_flat[j * (m + 1)..(j + 1) * (m + 1)];
            let (w_norm, h_next) =
                mgs_orthogonalize_column(&v_flat[..(j + 1) * n], n, j, &mut w, h_col, &mut v_next)?;
            steps = j + 1;
            let breakdown = h_next <= T::Real::EPSILON * w_norm;
            if breakdown {
                h_col[j + 1] = T::ZERO;
                invariant_subspace = true;
                break;
            }
            v_flat[(j + 1) * n..(j + 2) * n].copy_from_slice(&v_next);
        }

        let mut basis = Mat::<T>::zeros(n, steps + 1);
        for col in 0..=steps {
            for row in 0..n {
                basis[(row, col)] = v_flat[col * n + row];
            }
        }
        let mut hessenberg = Mat::<T>::zeros(steps + 1, steps);
        for col in 0..steps {
            for row in 0..=(col + 1) {
                hessenberg[(row, col)] = h_flat[col * (m + 1) + row];
            }
        }

        Ok(ArnoldiDecomposition {
            n,
            steps,
            invariant_subspace,
            basis,
            hessenberg,
        })
    }
}

/// Configuration for [`shift_invert_eigenpair`] and [`shift_invert_eigenpair_with_inverse`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShiftInvertOptions<R: KernelReal> {
    /// Maximum outer shifted inverse-iteration steps (default `32`).
    pub max_iterations: usize,
    /// Relative eigenpair residual tolerance: converge when
    /// `||A v - λ v||_2 <= max(atol, rtol * max(|λ|, 1))`.
    pub rtol: R,
    /// Absolute eigenpair residual tolerance floor (default `0`).
    pub atol: R,
    /// Inner GMRES configuration used by matrix-free [`shift_invert_eigenpair`].
    pub gmres: IterativeOptions<R>,
}

impl<R: KernelReal> Default for ShiftInvertOptions<R> {
    fn default() -> Self {
        let rtol = (R::EPSILON.sqrt() * R::from_f64(1e-2)).max(R::EPSILON * R::from_f64(64.0));
        Self {
            max_iterations: 32,
            rtol,
            atol: R::ZERO,
            gmres: IterativeOptions::default().with_rtol(R::from_f64(1e-8).max(rtol)),
        }
    }
}

impl<R: KernelReal> ShiftInvertOptions<R> {
    /// Return a copy with [`Self::max_iterations`] updated.
    #[inline]
    pub fn with_max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Return a copy with [`Self::rtol`] updated, tightening `gmres.rtol` if needed so inner
    /// matrix-free solves can reach the requested eigenpair residual.
    #[inline]
    pub fn with_rtol(mut self, rtol: R) -> Self {
        self.rtol = rtol;
        if rtol.is_finite() && rtol > R::ZERO && self.gmres.rtol > rtol {
            self.gmres.rtol = rtol;
        }
        self
    }

    /// Return a copy with [`Self::atol`] updated.
    #[inline]
    pub fn with_atol(mut self, atol: R) -> Self {
        self.atol = atol;
        self
    }

    /// Return a copy with inner [`Self::gmres`] options updated.
    #[inline]
    pub fn with_gmres(mut self, gmres: IterativeOptions<R>) -> Self {
        self.gmres = gmres;
        self
    }

    fn validate(&self) -> Result<(), SolveError> {
        if !self.rtol.is_finite() || self.rtol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "rtol",
                requirement: "finite and nonnegative",
            });
        }
        if !self.atol.is_finite() || self.atol < R::ZERO {
            return Err(SolveError::InvalidOption {
                name: "atol",
                requirement: "finite and nonnegative",
            });
        }
        self.gmres.validate(true)
    }
}

/// Eigenpair `(λ, v)` and residual diagnostics returned by [`shift_invert_eigenpair`] and
/// [`shift_invert_eigenpair_with_inverse`].
#[must_use = "check convergence before accepting the computed eigenpair"]
#[derive(Clone, Debug, PartialEq)]
pub struct EigenpairOutcome<T: KernelScalar> {
    /// Rayleigh quotient eigenvalue estimate `λ = vᴴ A v`.
    pub eigenvalue: T,
    /// Unit-norm eigenvector estimate (`||v||_2 = 1`).
    pub eigenvector: Col<T>,
    /// True residual norm `||A v - λ v||_2`.
    pub residual: T::Real,
    /// Number of outer shifted inverse iterations executed.
    pub iterations: usize,
    /// `true` if `residual <= max(atol, rtol * max(|λ|, 1))`.
    pub converged: bool,
}

struct ShiftedLinOp<'a, T: KernelScalar, A: LinOp<T> + ?Sized> {
    op: &'a A,
    shift: T,
}

impl<T: KernelScalar, A: LinOp<T> + ?Sized> LinOp<T> for ShiftedLinOp<'_, T, A> {
    #[inline]
    fn nrows(&self) -> usize {
        self.op.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.op.ncols()
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.op.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        x: VectorView<'_, T>,
        mut y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.op.apply(x, y.reborrow(), accum, alpha, exec, stack)?;
        if self.shift != T::ZERO && alpha != T::ZERO {
            let neg_alpha_shift = -(alpha * self.shift);
            for (yi, &xi) in y.iter_mut().zip(x.iter()) {
                *yi = gemmstone_core::Arithmetic::mul_add(neg_alpha_shift, xi, *yi);
            }
        }
        Ok(())
    }
}

/// Compute the eigenpair `(λ, v)` of `op` closest to a shift using a pre-factored or custom
/// shifted inverse operator `shifted_inv ≈ (A - σ I)^{-1}` (for example, `Inverse::new(&lu)`).
///
/// # Errors
/// Returns [`SolveError`] if `options` are invalid, `op` is non-square or empty, `shifted_inv` or
/// `v0` has mismatched dimension, `v0` is zero or non-finite, scratch is insufficient, execution
/// is cancelled, any intermediate quantity is non-finite, or `op` / `shifted_inv` fails.
pub fn shift_invert_eigenpair_with_inverse<'s, T, A, P>(
    op: &A,
    shifted_inv: &P,
    v0: VectorView<'_, T>,
    options: ShiftInvertOptions<T::Real>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<EigenpairOutcome<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    exec.check_cancelled()?;
    options.validate()?;
    let n = op.nrows();
    if op.ncols() != n {
        return Err(SolveError::NonSquare);
    }
    if n == 0 {
        return Err(SolveError::InvalidOption {
            name: "dim",
            requirement: "at least one",
        });
    }
    if shifted_inv.dim() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (shifted_inv.dim(), 1),
        });
    }
    if v0.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (v0.len(), 1),
        });
    }

    let sub_req = op
        .apply_scratch_req(exec)
        .or(shifted_inv.apply_scratch_req(exec));
    let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let mut scratch = scratch.into();
    let stack = scratch.try_as_stack(v_req.and(v_req).and(v_req).and(sub_req))?;
    let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| v0[i]);
    let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut av, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    run_shift_invert_loop(
        op,
        &mut v,
        &mut w,
        &mut av,
        options,
        exec,
        stack,
        |rhs, dst, ex, st| shifted_inv.apply(rhs, dst, ex, st),
    )
}

/// Compute the eigenpair `(λ, v)` of a matrix-free linear operator `op` closest to `shift`
/// (`(A - shift * I) w = v`) using restarted [`Gmres`] with preconditioner `precond` for each
/// outer inverse iteration.
///
/// # Errors
/// Returns [`SolveError`] if `shift` is non-finite, `options` are invalid, `op` is non-square or
/// empty, `precond` or `v0` has mismatched dimension, `v0` is zero or non-finite, scratch is
/// insufficient, execution is cancelled, any inner solve or intermediate quantity is non-finite,
/// or `op` / `precond` fails.
#[allow(clippy::too_many_arguments)]
pub fn shift_invert_eigenpair<'s, T, A, P>(
    op: &A,
    precond: &P,
    shift: T,
    v0: VectorView<'_, T>,
    options: ShiftInvertOptions<T::Real>,
    exec: Executor<'_>,
    scratch: impl Into<Scratch<'s>>,
) -> Result<EigenpairOutcome<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    P: Preconditioner<T> + ?Sized,
{
    exec.check_cancelled()?;
    if !shift.is_finite() {
        return Err(SolveError::NonFinite);
    }
    options.validate()?;
    let n = op.nrows();
    if op.ncols() != n {
        return Err(SolveError::NonSquare);
    }
    if n == 0 {
        return Err(SolveError::InvalidOption {
            name: "dim",
            requirement: "at least one",
        });
    }
    if precond.dim() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (precond.dim(), 1),
        });
    }
    if v0.len() != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (v0.len(), 1),
        });
    }

    let shifted_op = ShiftedLinOp { op, shift };
    let gmres_opts = options
        .gmres
        .with_restart(options.gmres.restart.min(n).max(1));
    let sub_req = op.apply_scratch_req(exec).or(Gmres::scratch_req(
        &shifted_op,
        precond,
        gmres_opts.restart,
        exec,
    ));
    let v_req = StackReq::new_aligned::<T>(n, LANE_ALIGN);
    let mut scratch = scratch.into();
    let stack = scratch.try_as_stack(v_req.and(v_req).and(v_req).and(sub_req))?;
    let (mut v, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |i| v0[i]);
    let (mut w, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);
    let (mut av, stack) = stack.make_aligned_with::<T>(n, LANE_ALIGN, |_| T::ZERO);

    run_shift_invert_loop(
        op,
        &mut v,
        &mut w,
        &mut av,
        options,
        exec,
        stack,
        |rhs, mut dst, ex, st| {
            dst.fill(T::ZERO);
            let outcome = Gmres::solve_in_place(
                &shifted_op,
                precond,
                rhs,
                dst,
                gmres_opts,
                ex,
                Scratch::Fixed(st),
            )?;
            if matches!(
                outcome,
                IterativeOutcome::NotConverged {
                    reason: TerminationReason::NonFinite,
                    ..
                }
            ) {
                return Err(SolveError::NonFinite);
            }
            Ok(())
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_shift_invert_loop<T, A, F>(
    op: &A,
    v: &mut [T],
    w: &mut [T],
    av: &mut [T],
    options: ShiftInvertOptions<T::Real>,
    exec: Executor<'_>,
    stack: &mut MemStack,
    mut solve_shifted: F,
) -> Result<EigenpairOutcome<T>, SolveError>
where
    T: KernelScalar,
    A: LinOp<T> + ?Sized,
    F: FnMut(
        VectorView<'_, T>,
        VectorViewMut<'_, T>,
        Executor<'_>,
        &mut MemStack,
    ) -> Result<(), SolveError>,
{
    let n = v.len();
    let init_norm = vec_norm2(v);
    if !init_norm.is_finite() {
        return Err(SolveError::NonFinite);
    }
    if init_norm == T::Real::ZERO {
        return Err(SolveError::InvalidOption {
            name: "v0",
            requirement: "nonzero initial vector",
        });
    }
    let init_t = T::from_real(init_norm);
    for vi in v.iter_mut() {
        *vi = KernelScalar::div_fast(*vi, init_t);
    }

    let eval_rayleigh =
        |v_cur: &[T], av_buf: &mut [T], st: &mut MemStack| -> Result<(T, T::Real), SolveError> {
            op.apply(
                VectorView::from_slice(v_cur),
                VectorViewMut::from_slice(av_buf),
                Accum::Replace,
                T::ONE,
                exec,
                st,
            )?;
            let lambda = dot_conj(v_cur, av_buf)?;
            if !lambda.is_finite() {
                return Err(SolveError::NonFinite);
            }
            let neg_lam = -lambda;
            for (a_i, &v_i) in av_buf.iter_mut().zip(v_cur.iter()) {
                *a_i = gemmstone_core::Arithmetic::mul_add(neg_lam, v_i, *a_i);
            }
            let res = vec_norm2(av_buf);
            if !res.is_finite() {
                return Err(SolveError::NonFinite);
            }
            Ok((lambda, res))
        };

    let (mut best_lambda, mut best_res) = eval_rayleigh(v, av, stack)?;
    let mut best_v = v.to_vec();
    let tol_for = |lam: T| {
        let scale = lam.abs().max(T::Real::ONE);
        options.atol.max(options.rtol * scale)
    };
    if best_res <= tol_for(best_lambda) {
        return Ok(EigenpairOutcome {
            eigenvalue: best_lambda,
            eigenvector: Col::from_slice(&best_v),
            residual: best_res,
            iterations: 0,
            converged: true,
        });
    }

    let mut iterations = 0usize;
    for iter in 1..=options.max_iterations {
        exec.check_cancelled()?;
        iterations = iter;
        solve_shifted(
            VectorView::from_slice(v),
            VectorViewMut::from_slice(w),
            exec,
            stack,
        )?;
        let wn = vec_norm2(w);
        if !wn.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if wn == T::Real::ZERO {
            break;
        }
        let wn_t = T::from_real(wn);
        for i in 0..n {
            v[i] = KernelScalar::div_fast(w[i], wn_t);
        }

        let (lambda, res) = eval_rayleigh(v, av, stack)?;
        if res < best_res {
            best_res = res;
            best_lambda = lambda;
            best_v.copy_from_slice(v);
        }
        if res <= tol_for(lambda) {
            return Ok(EigenpairOutcome {
                eigenvalue: lambda,
                eigenvector: Col::from_slice(v),
                residual: res,
                iterations,
                converged: true,
            });
        }
    }

    Ok(EigenpairOutcome {
        eigenvalue: best_lambda,
        eigenvector: Col::from_slice(&best_v),
        residual: best_res,
        iterations,
        converged: false,
    })
}
