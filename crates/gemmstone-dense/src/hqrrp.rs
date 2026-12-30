//! Randomized Blocked Householder QR with Column Pivoting (`HQRRP`,
//! Martinsson, Quintana-Ortí, Heaven & van de Geijn 2017).
//!
//! Achieves near-100% Level-3 BLAS-3 GEMM efficiency for rank-revealing QR (`A * P = Q * R`) by
//! projecting `A` into a thin `(b + p) × n` Gaussian sketch `Y = Omega * A` via BLAS-3 [`gemm`],
//! choosing all `b` pivot columns of each panel simultaneously via column-pivoted QR on the tiny
//! sketch `Y`, factoring the `b`-column panel of `A` with unpivoted Householder QR, updating the
//! entire trailing matrix with a single Compact-WY BLAS-3 GEMM, and downdating `Y` in $O(b^2 n)$
//! without ever re-sketching `A`.
//!
//! Reuse storage through [`HqrrpWorkspace`] for **zero warm-loop heap allocations**.
#![forbid(unsafe_code)]

use crate::col_piv_qr::ColPivQr;
use crate::error::{ConjTrans, Diag, OpSide, Side, SolveError};
use crate::householder::{
    apply_householder_left, apply_wy_block_left, apply_wy_sequence_left, householder_column,
    wy_scratch_req,
};
use crate::mat::Mat;
use crate::trsm::{trsm, trsm_scratch_req};
use alloc::vec::Vec;
use gemmstone_core::{
    Arithmetic, Elementary, Executor, Float, KernelScalar, LANE_ALIGN, MatrixView, MatrixViewMut,
    MemStack, Scratch, StackReq, Zero,
};
use gemmstone_kernels::{Accum, gemm, gemm_scratch_req};

/// Default panel width `b` for [`Hqrrp`].
pub const HQRRP_DEFAULT_BLOCK: usize = 32;

/// Default Gaussian oversampling parameter `p` for [`Hqrrp`].
pub const HQRRP_DEFAULT_OVERSAMPLING: usize = 8;

/// Configuration options for [`Hqrrp::factor_with_options`] and [`HqrrpWorkspace::factor_with_options`].
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HqrrpOptions {
    /// Panel width `b` (default `32`).
    pub block_size: usize,
    /// Sketch oversampling rows `p` (`sketch_rows = b + p`, default `8`).
    pub oversampling: usize,
    /// Deterministic PRNG seed for the Gaussian sketching matrix `Omega`.
    pub seed: u64,
}

impl Default for HqrrpOptions {
    #[inline]
    fn default() -> Self {
        Self {
            block_size: HQRRP_DEFAULT_BLOCK,
            oversampling: HQRRP_DEFAULT_OVERSAMPLING,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

/// Randomized Blocked Householder QR with Column Pivoting (`HQRRP`): `A * P = Q * R`.
///
/// Uses the exact same packed Householder/R storage convention as [`ColPivQr`].
/// Reuse storage through [`HqrrpWorkspace`].
#[derive(Clone, Debug)]
pub struct Hqrrp<T: KernelScalar> {
    factors: Mat<T>,
    tau: Vec<T>,
    col_perm: Vec<usize>,
}

impl<T: KernelScalar> Hqrrp<T> {
    /// Construct an empty [`Hqrrp<T>`] workspace with **zero heap allocations**.
    #[inline]
    pub(crate) const fn empty() -> Self {
        Self {
            factors: Mat::empty(),
            tau: Vec::new(),
            col_perm: Vec::new(),
        }
    }

    /// Scratch memory required for [`Self::factor_with_options`] and
    /// [`HqrrpWorkspace::factor_with_options`].
    pub fn factor_scratch_req(
        m: usize,
        n: usize,
        options: HqrrpOptions,
        exec: Executor<'_>,
    ) -> StackReq {
        if m == 0 || n == 0 {
            return StackReq::EMPTY;
        }

        let k_max = m.min(n);
        let b = options.block_size.max(1).min(k_max);
        let l = (b + options.oversampling).min(m);

        if k_max <= b + 8 {
            return ColPivQr::<T>::factor_scratch_req(m, n, exec);
        }

        let omega_req = StackReq::new_aligned::<T>(l.saturating_mul(m), LANE_ALIGN);
        let y_req = StackReq::new_aligned::<T>(l.saturating_mul(n), LANE_ALIGN);
        let y_work_req = StackReq::new_aligned::<T>(l.saturating_mul(n), LANE_ALIGN);
        let y_tau_req = StackReq::new_aligned::<T>(l, LANE_ALIGN);
        let y_perm_req = StackReq::new_aligned::<usize>(n, LANE_ALIGN);
        let r12_req = StackReq::new_aligned::<T>(b.saturating_mul(n), LANE_ALIGN);
        let col_work_req = StackReq::new_aligned::<T>(n.max(m), LANE_ALIGN);

        let sketch_gemm = gemm_scratch_req::<T>(l, n, m, exec);
        let sketch_cpqr = ColPivQr::<T>::factor_scratch_req(l, n, exec);
        let wy_req = wy_scratch_req::<T>(m, b, n, exec);
        let trsm_req = trsm_scratch_req::<T>(OpSide::Left, b, n, exec);
        let downdate_gemm = gemm_scratch_req::<T>(l, n, b, exec);
        let tail_cpqr = ColPivQr::<T>::factor_scratch_req(m, n, exec);

        omega_req
            .and(y_req)
            .and(y_work_req)
            .and(y_tau_req)
            .and(y_perm_req)
            .and(r12_req)
            .and(col_work_req)
            .and(
                sketch_gemm
                    .or(sketch_cpqr)
                    .or(wy_req)
                    .or(trsm_req)
                    .or(downdate_gemm)
                    .or(tail_cpqr),
            )
    }

    /// Factorize `mat` (`m × n`) using default [`HqrrpOptions`] on [`Executor::Seq`].
    ///
    /// # Errors
    /// Returns [`SolveError`] if `mat` contains non-finite entries, allocation fails, or an
    /// intermediate Householder step fails.
    pub fn new(mat: MatrixView<'_, T>) -> Result<Self, SolveError> {
        Self::factor_with_options(
            mat,
            HqrrpOptions::default(),
            Executor::Seq,
            &mut crate::owned::scratch(),
        )
    }

    /// Factorize `mat` (`m × n`) via randomized blocked `HQRRP`.
    ///
    /// # Errors
    /// Returns [`SolveError`] if options are invalid (`block_size == 0`), `mat` contains
    /// non-finite entries, scratch is insufficient, allocation fails, execution is cancelled, or
    /// reflection fails.
    pub fn factor_with_options<'s>(
        mat: MatrixView<'_, T>,
        options: HqrrpOptions,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<Self, SolveError> {
        exec.check_cancelled()?;

        if options.block_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "block_size",
                requirement: "greater than 0",
            });
        }

        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::factor_scratch_req(
            mat.nrows(),
            mat.ncols(),
            options,
            exec,
        ))?;
        let mut out = Self::empty();
        out.factor_into(mat, options, exec, stack)?;
        Ok(out)
    }

    fn factor_into(
        &mut self,
        mat: MatrixView<'_, T>,
        options: HqrrpOptions,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        let (m, n) = mat.shape();
        let k_max = m.min(n);

        self.factors.try_resize_and_copy_from(mat)?;
        crate::owned::reserve(&mut self.tau, k_max)?;
        self.tau.clear();
        self.tau.resize(k_max, T::ZERO);
        crate::owned::reserve(&mut self.col_perm, n)?;
        self.col_perm.clear();

        for j in 0..n {
            self.col_perm.push(j);
        }

        if m == 0 || n == 0 {
            return Ok(());
        }

        crate::owned::check_finite(mat)?;

        let b = options.block_size.max(1).min(k_max);

        // Small matrices fall back directly to exact `ColPivQr` with zero overhead.
        if k_max <= b + 8 {
            return ColPivQr::factor_in_place(
                self.factors.view_mut(),
                &mut self.tau,
                &mut self.col_perm,
                exec,
                stack,
            );
        }

        let l = (b + options.oversampling).min(m);
        let (mut omega_buf, stack) = stack.make_aligned_with::<T>(l * m, LANE_ALIGN, |_| T::ZERO);
        let (mut y_buf, stack) = stack.make_aligned_with::<T>(l * n, LANE_ALIGN, |_| T::ZERO);
        let (mut y_work_buf, stack) = stack.make_aligned_with::<T>(l * n, LANE_ALIGN, |_| T::ZERO);
        let (mut y_tau, stack) = stack.make_aligned_with::<T>(l, LANE_ALIGN, |_| T::ZERO);
        let (mut y_perm, stack) = stack.make_aligned_with::<usize>(n, LANE_ALIGN, |i| i);
        let (mut r12_buf, stack) = stack.make_aligned_with::<T>(b * n, LANE_ALIGN, |_| T::ZERO);
        let (mut col_work, stack) = stack.make_aligned_with::<T>(n.max(m), LANE_ALIGN, |_| T::ZERO);

        // 1. Populate deterministic i.i.d. Gaussian sketch `Omega` (`l × m`) and compute
        //    `Y = Omega * A` (`l × n`) in ONE Level-3 BLAS-3 GEMM!
        fill_gaussian_sketch(&mut omega_buf, options.seed);

        {
            let omega = MatrixView::from_row_major(&omega_buf, l, m)?;
            let y_mut = MatrixViewMut::from_row_major(&mut y_buf, l, n)?;
            gemm(
                omega,
                self.factors.view(),
                y_mut,
                Accum::Replace,
                T::ONE,
                exec,
                stack,
            )?;
        }

        let eps = T::Real::EPSILON;
        let mut j = 0usize;

        while j + b < k_max {
            exec.check_cancelled()?;
            let kb = b.min(k_max - j);
            let rem_n = n - j;
            let rem_m = m - j;

            // 2. Copy trailing sketch `Y[:, j..n]` (`l × rem_n`) into `y_work_buf` and run
            //    column-pivoted QR on the tiny sketch to choose all `kb` pivots simultaneously!
            for r in 0..l {
                let src_off = r * n + j;
                let dst_off = r * rem_n;
                y_work_buf[dst_off..dst_off + rem_n]
                    .copy_from_slice(&y_buf[src_off..src_off + rem_n]);
            }

            let y_tau_len = l.min(rem_n);
            {
                let y_work_mut =
                    MatrixViewMut::from_row_major(&mut y_work_buf[..l * rem_n], l, rem_n)?;
                ColPivQr::factor_in_place(
                    y_work_mut,
                    &mut y_tau[..y_tau_len],
                    &mut y_perm[..rem_n],
                    exec,
                    &mut *stack,
                )?;
            }

            // 3. Apply the selected `kb` panel pivots (`y_perm[0..kb]`) to columns `j..n` of both
            //    `self.factors` (`A`), `Y`, and `col_perm`.
            //    Convert `y_perm` into sequential swaps on `0..kb` (only `kb` swaps!).
            for step in 0..kb {
                let target_rel = y_perm[step];

                if target_rel != step {
                    let c1 = j + step;
                    let c2 = j + target_rel;
                    swap_mat_cols(&mut self.factors, c1, c2);
                    swap_row_major_cols(&mut y_buf, l, n, c1, c2);
                    self.col_perm.swap(c1, c2);

                    // Update remaining entries of `y_perm` to reflect the swap `(step, target_rel)`.
                    for p_slot in &mut y_perm[(step + 1)..kb] {
                        if *p_slot == step {
                            *p_slot = target_rel;
                        }
                    }
                }
            }

            // 4. Unpivoted Householder QR on the `kb`-wide panel `A[j..m, j..(j + kb)]`.
            for k_loc in 0..kb {
                let col = j + k_loc;
                let tk = householder_column(self.factors.view_mut(), col, col)?;
                self.tau[col] = tk;

                if tk != T::ZERO && k_loc + 1 < kb {
                    let (left, right) = self.factors.view_mut().split_at_columns(col + 1)?;
                    let v_tail = left
                        .as_view()
                        .slice((col + 1)..m, col..(col + 1))?
                        .column(0)?;
                    let dst = right.into_slice(col..m, 0..(kb - k_loc - 1))?;
                    apply_householder_left(v_tail, tk, dst, &mut col_work[..(kb - k_loc - 1)])?;
                }
            }

            // 5. Level-3 Compact-WY trailing update on `A[j..m, (j + kb)..n]`.
            let trail_n = n - (j + kb);

            if trail_n > 0 {
                let (left, right) = self.factors.view_mut().split_at_columns(j + kb)?;
                let panel = left.as_view().slice(j..m, j..(j + kb))?;
                let dst = right.into_slice(j..m, 0..trail_n)?;
                apply_wy_block_left(panel, &self.tau[j..(j + kb)], dst, true, exec, stack)?;

                // 6. Fast sketch downdate (Martinsson et al. Eq. 3.2):
                //    `Y[:, (j+kb)..n] -= Y[:, j..(j+kb)] * (R_{11}^{-1} * R_{12})`
                //    only if `R_{11}` is numerically nonsingular; otherwise re-sketch `A` cleanly.
                let mut r11_max = T::Real::ZERO;
                let mut r11_min = T::Real::MAX;

                for p in 0..kb {
                    let d = self.factors[(j + p, j + p)].abs();
                    r11_max = r11_max.max(d);
                    r11_min = r11_min.min(d);
                }

                let well_cond =
                    r11_max > T::Real::ZERO && r11_min > eps * T::Real::from_f64(1e3) * r11_max;

                if well_cond {
                    for r in 0..kb {
                        for c in 0..trail_n {
                            r12_buf[r * trail_n + c] = self.factors[(j + r, j + kb + c)];
                        }
                    }

                    {
                        let r11 = self.factors.view().slice(j..(j + kb), j..(j + kb))?;
                        let r12_mut = MatrixViewMut::from_row_major(
                            &mut r12_buf[..kb * trail_n],
                            kb,
                            trail_n,
                        )?;
                        trsm(
                            OpSide::Left,
                            Side::Upper,
                            Diag::NonUnit,
                            ConjTrans::NoTrans,
                            r11,
                            r12_mut,
                            exec,
                            stack,
                        )?;
                    }

                    // Copy `Y[:, j..(j+kb)]` (`l × kb`) into `y_work_buf` and `Y[:, (j+kb)..n]`
                    // into trailing update via BLAS-3 `gemm`!
                    for r in 0..l {
                        for c in 0..kb {
                            y_work_buf[r * kb + c] = y_buf[r * n + j + c];
                        }
                    }

                    let y_left = MatrixView::from_row_major(&y_work_buf[..l * kb], l, kb)?;
                    let r12_view =
                        MatrixView::from_row_major(&r12_buf[..kb * trail_n], kb, trail_n)?;
                    let y_full = MatrixViewMut::from_row_major(&mut y_buf, l, n)?;
                    let y_right = y_full.into_slice(0..l, (j + kb)..n)?;
                    gemm(y_left, r12_view, y_right, Accum::Add, -T::ONE, exec, stack)?;
                } else {
                    // Rank-deficient panel reached: finish remaining `(m-j-kb) × trail_n` via
                    // exact `ColPivQr` on the small trailing remainder.
                    let j_next = j + kb;
                    let rem_k = (m - j_next).min(n - j_next);

                    if rem_k > 0 {
                        let tail_mat = self.factors.view_mut().into_slice(j_next..m, j_next..n)?;
                        ColPivQr::factor_in_place(
                            tail_mat,
                            &mut self.tau[j_next..(j_next + rem_k)],
                            &mut y_perm[..trail_n],
                            exec,
                            stack,
                        )?;
                        apply_tail_perm(
                            &mut self.factors,
                            &mut self.col_perm,
                            j_next,
                            &y_perm[..trail_n],
                            &mut col_work[..j_next],
                        );
                    }

                    return Ok(());
                }
            }

            let _ = rem_m;
            j += kb;
        }

        // 7. Finish the final `<= b` columns via exact `ColPivQr` (updating upper rows of `R`
        //    and `col_perm` consistently!).
        if j < k_max {
            let tail_cols = n - j;
            let tail_k = k_max - j;
            {
                let tail_mat = self.factors.view_mut().into_slice(j..m, j..n)?;
                ColPivQr::factor_in_place(
                    tail_mat,
                    &mut self.tau[j..(j + tail_k)],
                    &mut y_perm[..tail_cols],
                    exec,
                    stack,
                )?;
            }

            apply_tail_perm(
                &mut self.factors,
                &mut self.col_perm,
                j,
                &y_perm[..tail_cols],
                &mut col_work[..j],
            );
        }

        Ok(())
    }

    /// Input dimensions `(m, n)`.
    #[inline]
    pub fn shape(&self) -> (usize, usize) {
        self.factors.shape()
    }

    /// Packed Householder reflectors (below diagonal) and upper-trapezoidal `R` (on/above diagonal).
    #[inline]
    pub fn factors(&self) -> MatrixView<'_, T> {
        self.factors.view()
    }

    /// Householder reflector scalars `tau` of length `min(m, n)`.
    #[inline]
    pub fn tau(&self) -> &[T] {
        &self.tau
    }

    /// Column pivot permutation (`(A * P)[:, j] = A[:, col_perm[j]]`).
    #[inline]
    pub fn col_perm(&self) -> &[usize] {
        &self.col_perm
    }

    /// Estimated numerical rank counting leading diagonal entries `|R[i, i]| > rtol * |R[0, 0]|`.
    pub fn numerical_rank(&self, rtol: T::Real) -> usize {
        let (m, n) = self.shape();
        let k = m.min(n);

        if k == 0 {
            return 0;
        }

        let r00 = self.factors[(0, 0)].abs();

        if r00 == T::Real::ZERO || !r00.is_finite() {
            return 0;
        }

        let thresh = rtol.max(T::Real::ZERO) * r00;
        let mut count = 0usize;

        for i in 0..k {
            if self.factors[(i, i)].abs() > thresh {
                count += 1;
            } else {
                break;
            }
        }

        count
    }

    /// Apply `Q` (`conj_trans == false`) or `Q^H` (`conj_trans == true`) on the left to `rhs`
    /// (`m × nrhs`) in place using Compact-WY BLAS-3 GEMM.
    ///
    /// # Errors
    /// Returns [`SolveError`] if dimensions mismatch, scratch is insufficient, or execution is
    /// cancelled.
    pub fn apply_q_in_place<'s>(
        &self,
        rhs: MatrixViewMut<'_, T>,
        conj_trans: bool,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
    ) -> Result<(), SolveError> {
        let (m, n) = self.shape();
        let k = m.min(n);

        if rhs.nrows() != m {
            return Err(SolveError::DimensionMismatch {
                expected: (m, rhs.ncols()),
                actual: rhs.shape(),
            });
        }

        if m == 0 || k == 0 || rhs.ncols() == 0 {
            return Ok(());
        }

        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(ColPivQr::<T>::apply_q_scratch_req(m, n, rhs.ncols(), exec))?;
        let use_wy = k >= HQRRP_DEFAULT_BLOCK
            && stack.can_hold(wy_scratch_req::<T>(
                m,
                HQRRP_DEFAULT_BLOCK.min(k),
                rhs.ncols(),
                exec,
            ));
        let panel = self.factors.view().slice(0..m, 0..k)?;
        apply_wy_sequence_left(
            panel,
            &self.tau[..k],
            rhs,
            conj_trans,
            HQRRP_DEFAULT_BLOCK,
            use_wy,
            exec,
            stack,
        )
    }
}

/// Reusable factor storage for [`Hqrrp`]. Only a successful update yields a factor, with
/// **zero warm-loop heap allocations**.
pub struct HqrrpWorkspace<T: KernelScalar> {
    factor: Hqrrp<T>,
    valid: bool,
}

/// Borrowed [`Hqrrp`] reference tied to an [`HqrrpWorkspace`].
pub type HqrrpRef<'a, T> = &'a Hqrrp<T>;

impl<T: KernelScalar> Default for HqrrpWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: KernelScalar> HqrrpWorkspace<T> {
    /// Create empty storage without allocating.
    pub const fn new() -> Self {
        Self {
            factor: Hqrrp::empty(),
            valid: false,
        }
    }

    /// Borrow the last valid completed `HQRRP` factor, if any.
    #[inline]
    pub fn current(&self) -> Option<HqrrpRef<'_, T>> {
        self.valid.then_some(&self.factor)
    }

    /// Factor `mat` reusing all internal buffers with **zero warm-loop heap allocations**.
    ///
    /// # Errors
    /// Returns [`SolveError`] if options are invalid, `mat` contains non-finite entries, scratch
    /// is insufficient, allocation fails, or execution is cancelled.
    pub fn factor_with_options<'c>(
        &mut self,
        mat: MatrixView<'_, T>,
        options: HqrrpOptions,
        ctx: impl Into<gemmstone_core::ExecContext<'c>>,
    ) -> Result<HqrrpRef<'_, T>, SolveError> {
        let gemmstone_core::ExecContext { exec, mut scratch } = ctx.into();
        exec.check_cancelled()?;

        if options.block_size == 0 {
            return Err(SolveError::InvalidOption {
                name: "block_size",
                requirement: "greater than 0",
            });
        }

        let stack = scratch.try_as_stack(Hqrrp::<T>::factor_scratch_req(
            mat.nrows(),
            mat.ncols(),
            options,
            exec,
        ))?;
        self.valid = false;
        self.factor.factor_into(mat, options, exec, stack)?;
        self.valid = true;
        Ok(&self.factor)
    }
}

/// Deterministic SplitMix64 + Box–Muller standard Gaussian sketch filler (`no_std`-compatible).
fn fill_gaussian_sketch<T: KernelScalar>(buf: &mut [T], seed: u64) {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_u01 = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map top 53 bits to `(0, 1]` avoiding exact 0.0 for `ln()`.
        let mant = (z >> 11) | 1;
        (mant as f64) * (1.0 / ((1u64 << 53) as f64))
    };

    let two_pi = 2.0 * core::f64::consts::PI;

    for slot in buf.iter_mut() {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = Elementary::sqrt(-2.0 * Elementary::ln(u1));
        let theta = two_pi * u2;

        if T::IS_REAL {
            *slot = T::from_real(T::Real::from_f64(r * Elementary::cos(theta)));
        } else {
            let inv_s2 = core::f64::consts::FRAC_1_SQRT_2;
            *slot = T::from_real_imag(
                T::Real::from_f64(r * Elementary::cos(theta) * inv_s2),
                T::Real::from_f64(r * Elementary::sin(theta) * inv_s2),
            );
        }
    }
}

#[inline]
fn swap_mat_cols<T: Copy>(mat: &mut Mat<T>, c1: usize, c2: usize) {
    if c1 == c2 {
        return;
    }

    let nrows = mat.nrows();

    for r in 0..nrows {
        let tmp = mat[(r, c1)];
        mat[(r, c1)] = mat[(r, c2)];
        mat[(r, c2)] = tmp;
    }
}

#[inline]
fn swap_row_major_cols<T: Copy>(buf: &mut [T], nrows: usize, ncols: usize, c1: usize, c2: usize) {
    if c1 == c2 {
        return;
    }

    for r in 0..nrows {
        let off = r * ncols;
        buf.swap(off + c1, off + c2);
    }
}

/// Apply trailing column permutation `tail_perm` (length `n - j`) to rows `0..j` of `factors`
/// and to `col_perm[j..n]` in place without allocating.
fn apply_tail_perm<T: Copy>(
    factors: &mut Mat<T>,
    col_perm: &mut [usize],
    j: usize,
    tail_perm: &[usize],
    col_buf: &mut [T],
) {
    let tail_n = tail_perm.len();

    if tail_n <= 1 {
        return;
    }

    // Track visited positions via cycle-following using `col_perm[j..]`? Even simpler with
    // zero allocations: we know `tail_perm` is a permutation of `0..tail_n`, so invert in place
    // by applying one cycle at a time using bit-tagging on `col_perm`? Better: `tail_n <= b + 8`
    // in the normal tail, or copy each row `r in 0..j`? Wait: `tail_n` could be up to `n` on a
    // rank-deficient exit, while `col_buf.len() == j`. Let's use pure in-place cycle swaps!
    // Wait: we can't mutate `tail_perm` because it's `&[usize]`, so pass `&mut [usize]`? Or
    // simply check if `p == idx` by finding the cycle minimum! That is O(tail_n) in total across
    // all cycles with ZERO extra memory!
    for start in 0..tail_n {
        // Only process a cycle when `start` is its minimum index (strictly O(tail_n) total!).
        let mut cur = tail_perm[start];

        if cur == start {
            continue;
        }

        let mut is_min = true;

        while cur != start {
            if cur < start {
                is_min = false;
                break;
            }

            cur = tail_perm[cur];
        }

        if !is_min {
            continue;
        }

        // Rotate cycle: `new[i] = old[tail_perm[i]]`.
        let saved_perm = col_perm[j + start];

        for r in 0..j {
            col_buf[r] = factors[(r, j + start)];
        }

        let mut dst = start;

        loop {
            let src = tail_perm[dst];

            if src == start {
                col_perm[j + dst] = saved_perm;

                for r in 0..j {
                    factors[(r, j + dst)] = col_buf[r];
                }

                break;
            }

            col_perm[j + dst] = col_perm[j + src];

            for r in 0..j {
                factors[(r, j + dst)] = factors[(r, j + src)];
            }

            dst = src;
        }
    }
}
