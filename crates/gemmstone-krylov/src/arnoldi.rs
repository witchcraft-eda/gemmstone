//! Shared zero-allocation (`MemStack`-backed) Modified Gram–Schmidt Arnoldi basis,
//! unitary Givens Hessenberg triangularization, and upper-triangular least-squares back-substitution
//! powering both [`super::Gmres`] and [`super::Fgmres`].

use crate::{TerminationReason, inner_product as dot_conj, norm2 as vec_norm2};
use gemmstone_core::{
    Arithmetic, Float, Givens, KernelReal, KernelScalar, LANE_ALIGN, MemStack, SolveError,
    StackReq, Zero,
};

/// Perform two-pass (DGKS) Modified Gram-Schmidt orthogonalization of `w` (`len == n`) against
/// the first `j + 1` orthonormal basis vectors stored column-major in `v_basis` (`(j + 1) * n`),
/// accumulating projections into `h_col[0..=j]` and writing `h_col[j + 1] = ||w_perp||_2`.
///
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
    for _pass in 0..2 {
        for i in 0..=j {
            let vi = &v_basis[i * n..(i + 1) * n];
            let hij = dot_conj(vi, w)?;
            if !hij.is_finite() {
                return Err(SolveError::NonFinite);
            }
            h_col[i] += hij;
            let neg_h = -hij;
            for r in 0..n {
                w[r] = gemmstone_core::Arithmetic::mul_add(neg_h, vi[r], w[r]);
            }
        }
    }
    let h_next = vec_norm2(w);
    if !h_next.is_finite() {
        return Err(SolveError::NonFinite);
    }
    h_col[j + 1] = T::from_real(h_next);
    if h_next > T::Real::ZERO {
        let hn_t = T::from_real(h_next);
        for i in 0..n {
            v_next[i] = KernelScalar::div_fast(w[i], hn_t);
        }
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
    for (j, &yj) in y.iter().enumerate() {
        let col = &cols[j * n..(j + 1) * n];
        for row in 0..n {
            dst[row] = gemmstone_core::Arithmetic::mul_add(yj, col[row], dst[row]);
        }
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
        for i in 0..self.n {
            self.v_basis[i] = KernelScalar::div_fast(r0[i], beta_t);
        }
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
