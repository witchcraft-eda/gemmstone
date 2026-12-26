//! Frequency-domain block-diagonal and block-circulant Harmonic-Balance (`HB`) / Quasi-Periodic
//! Steady-State (`QPSS`) preconditioners with parallel binary-tree [`Executor::try_join`] and
//! [`MemStack`] lane fission.
//!
//! - [`BlockDiagonalPreconditioner`]: wraps `H` decoupled blocks of arbitrary sizes and applies
//!   them concurrently across worker lanes via binary-tree [`Executor::try_join`].
//! - [`CirculantBlockPreconditioner`]: inverts complex block-circulant HB/QPSS operators
//!   `C = (F_Hᴴ ⊗ I_{n_b}) blkdiag(Λ_0, ..., Λ_{H-1}) (F_H ⊗ I_{n_b})` with zero per-apply heap
//!   allocations, supporting `NoTrans`, `Trans`, and `ConjTrans`.
//! - [`RealCirculantBlockPreconditioner`]: applies the same frequency-domain block-circulant
//!   inverse directly to real-valued time-domain HB vectors `x, y ∈ ℝ^{H · n_b}`.
#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::marker::PhantomData;
use gemmstone_core::{
    Arithmetic, Complex, ConjTrans, Elementary, Executor, KernelReal, KernelScalar, LANE_ALIGN,
    MemStack, Preconditioner, Scratch, SolveError, StackReq, VectorView, VectorViewMut,
};

// ---------------------------------------------------------------------------
// Shared binary-tree parallel scratch sizing and dispatch helpers
// ---------------------------------------------------------------------------

fn validate_vec_dims(n: usize, r_len: usize, z_len: usize) -> Result<(), SolveError> {
    if r_len != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (r_len, 1),
        });
    }

    if z_len != n {
        return Err(SolveError::DimensionMismatch {
            expected: (n, 1),
            actual: (z_len, 1),
        });
    }

    Ok(())
}

/// Compute the per-lane [`StackReq`] needed so every leaf in a binary-tree [`Executor::try_join`]
/// recursion over `blocks` fits within its allocated `k * stride` lane-fissioned sub-stack.
fn tree_per_lane_req<T: KernelScalar, B: Preconditioner<T>>(
    blocks: &[B],
    exec: Executor<'_>,
) -> StackReq {
    if blocks.is_empty() {
        return StackReq::EMPTY;
    }

    if blocks.len() == 1 {
        let req = blocks[0].apply_scratch_req(exec);
        let lanes = exec.lanes();

        if lanes <= 1 || req.layout().is_err() {
            return req;
        }

        let align = req.align_bytes().max(LANE_ALIGN);
        let extra = align.saturating_sub(LANE_ALIGN);
        let needed = req.size_bytes().saturating_add(extra);
        let per_lane_bytes = needed.div_ceil(lanes);

        return StackReq::new_aligned::<u8>(per_lane_bytes, align);
    }

    if exec.is_seq() {
        return blocks
            .iter()
            .fold(StackReq::EMPTY, |acc, b| acc.or(b.apply_scratch_req(exec)));
    }

    let mut parts = exec.fission(2);
    let e_lo = parts.next().unwrap_or(Executor::Seq);
    let e_hi = parts.next().unwrap_or(Executor::Seq);
    let mid = blocks.len() / 2;

    tree_per_lane_req(&blocks[..mid], e_lo).or(tree_per_lane_req(&blocks[mid..], e_hi))
}

/// Exact [`StackReq`] for applying `blocks` in parallel via binary-tree [`Executor::try_join`].
fn blocks_tree_scratch_req<T: KernelScalar, B: Preconditioner<T>>(
    blocks: &[B],
    exec: Executor<'_>,
) -> StackReq {
    if blocks.is_empty() {
        return StackReq::EMPTY;
    }

    if blocks.len() == 1 {
        return blocks[0].apply_scratch_req(exec);
    }

    if exec.is_seq() {
        return blocks
            .iter()
            .fold(StackReq::EMPTY, |acc, b| acc.or(b.apply_scratch_req(exec)));
    }

    exec.fission_scratch_req(tree_per_lane_req(blocks, exec))
}

/// Recursively apply variable-size blocks `blocks[..]` (with cumulative `offsets[..=blocks.len()]`)
/// using binary-tree [`Executor::try_join`] and lane-fissioned [`MemStack`].
fn apply_blocks_tree<T: KernelScalar, B: Preconditioner<T> + Sync>(
    blocks: &[B],
    offsets: &[usize],
    trans: ConjTrans,
    r: VectorView<'_, T>,
    z: VectorViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if blocks.is_empty() {
        return Ok(());
    }

    if blocks.len() == 1 {
        return blocks[0].apply_trans(trans, r, z, exec, stack);
    }

    if exec.is_seq() {
        let mut r_rem = r;
        let mut z_rem = z;

        for block in blocks {
            exec.check_cancelled()?;
            let d = block.dim();
            let (r_blk, r_next) = r_rem.split_at(d)?;
            let (z_blk, z_next) = z_rem.split_at(d)?;
            block.apply_trans(trans, r_blk, z_blk, exec, stack)?;
            r_rem = r_next;
            z_rem = z_next;
        }

        return Ok(());
    }

    let mid = blocks.len() / 2;
    let split_elem = offsets[mid] - offsets[0];
    let (b_lo, b_hi) = blocks.split_at(mid);
    let (r_lo, r_hi) = r.split_at(split_elem)?;
    let (z_lo, z_hi) = z.split_at(split_elem)?;
    let off_lo = &offsets[..=mid];
    let off_hi = &offsets[mid..];

    exec.try_join(
        stack,
        |e_lo, s_lo| apply_blocks_tree(b_lo, off_lo, trans, r_lo, z_lo, e_lo, s_lo),
        |e_hi, s_hi| apply_blocks_tree(b_hi, off_hi, trans, r_hi, z_hi, e_hi, s_hi),
    )?;

    Ok(())
}

/// Recursively apply uniform-size (`block_dim`) blocks over contiguous slices using binary-tree
/// [`Executor::try_join`] and lane-fissioned [`MemStack`].
fn apply_uniform_blocks_tree<T: KernelScalar, B: Preconditioner<T> + Sync>(
    blocks: &[B],
    block_dim: usize,
    trans: ConjTrans,
    src: &[T],
    dst: &mut [T],
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    exec.check_cancelled()?;

    if blocks.is_empty() || block_dim == 0 {
        return Ok(());
    }

    if blocks.len() == 1 {
        return blocks[0].apply_trans(
            trans,
            VectorView::from_slice(src),
            VectorViewMut::from_slice(dst),
            exec,
            stack,
        );
    }

    if exec.is_seq() {
        for (h, block) in blocks.iter().enumerate() {
            exec.check_cancelled()?;
            let start = h * block_dim;
            let end = start + block_dim;
            block.apply_trans(
                trans,
                VectorView::from_slice(&src[start..end]),
                VectorViewMut::from_slice(&mut dst[start..end]),
                exec,
                stack,
            )?;
        }

        return Ok(());
    }

    let mid = blocks.len() / 2;
    let split = mid * block_dim;
    let (b_lo, b_hi) = blocks.split_at(mid);
    let (src_lo, src_hi) = src.split_at(split);
    let (dst_lo, dst_hi) = dst.split_at_mut(split);

    exec.try_join(
        stack,
        |e_lo, s_lo| apply_uniform_blocks_tree(b_lo, block_dim, trans, src_lo, dst_lo, e_lo, s_lo),
        |e_hi, s_hi| apply_uniform_blocks_tree(b_hi, block_dim, trans, src_hi, dst_hi, e_hi, s_hi),
    )?;

    Ok(())
}

// ---------------------------------------------------------------------------
// BlockDiagonalPreconditioner
// ---------------------------------------------------------------------------

/// Decoupled block-diagonal preconditioner `blkdiag(M_0⁻¹, ..., M_{H-1}⁻¹)` supporting arbitrary
/// block sizes and parallel binary-tree [`Executor::try_join`] application across all blocks.
#[derive(Clone, Debug)]
pub struct BlockDiagonalPreconditioner<T: KernelScalar, B> {
    blocks: Vec<B>,
    offsets: Vec<usize>,
    total_dim: usize,
    _marker: PhantomData<fn(T) -> T>,
}

impl<T: KernelScalar, B: Preconditioner<T>> BlockDiagonalPreconditioner<T, B> {
    /// Construct a block-diagonal preconditioner from `blocks`, validating that the summed
    /// total dimension does not overflow `usize`.
    ///
    /// # Errors
    /// Returns [`SolveError::OutOfRange`] if the sum of block dimensions overflows `usize`.
    pub fn try_new(blocks: Vec<B>) -> Result<Self, SolveError> {
        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        let mut total_dim = 0usize;
        offsets.push(0);

        for block in &blocks {
            total_dim = total_dim
                .checked_add(block.dim())
                .ok_or(SolveError::OutOfRange)?;
            offsets.push(total_dim);
        }

        Ok(Self {
            blocks,
            offsets,
            total_dim,
            _marker: PhantomData,
        })
    }

    /// Construct a block-diagonal preconditioner from `blocks`.
    ///
    /// # Panics
    /// Panics if the sum of block dimensions overflows `usize`.
    pub fn new(blocks: Vec<B>) -> Self {
        Self::try_new(blocks).expect("block-diagonal total dimension fits in usize")
    }
}

impl<T: KernelScalar, B> BlockDiagonalPreconditioner<T, B> {
    /// Number of diagonal blocks `H`.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow the underlying block preconditioners.
    #[inline]
    pub fn blocks(&self) -> &[B] {
        &self.blocks
    }

    /// Mutably borrow the underlying block preconditioners.
    ///
    /// Note: callers must not change individual block dimensions after construction.
    #[inline]
    pub fn blocks_mut(&mut self) -> &mut [B] {
        &mut self.blocks
    }

    /// Consume the wrapper and return the underlying block preconditioners.
    #[inline]
    pub fn into_blocks(self) -> Vec<B> {
        self.blocks
    }
}

impl<T: KernelScalar, B: Preconditioner<T> + Sync> Preconditioner<T>
    for BlockDiagonalPreconditioner<T, B>
{
    #[inline]
    fn dim(&self) -> usize {
        self.total_dim
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        blocks_tree_scratch_req(&self.blocks, exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        validate_vec_dims(self.total_dim, r.len(), z.len())?;

        if self.blocks.is_empty() {
            return Ok(());
        }

        let req = self.apply_scratch_req(exec);
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(req)?;

        apply_blocks_tree(&self.blocks, &self.offsets, trans, r, z, exec, stack)
    }
}

// ---------------------------------------------------------------------------
// Precomputed zero-allocation normalized H-point DFT / Radix-2 FFT plan
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct DftPlan<R: KernelReal> {
    num_harmonics: usize,
    inv_sqrt_h: R,
    /// `twiddles[m] = exp(-j * 2π * m / H)` for `m in 0..H`.
    twiddles: Vec<Complex<R>>,
}

impl<R: KernelReal> DftPlan<R> {
    fn new(num_harmonics: usize) -> Self {
        if num_harmonics == 0 {
            return Self {
                num_harmonics: 0,
                inv_sqrt_h: R::ONE,
                twiddles: Vec::new(),
            };
        }

        let h_f64 = num_harmonics as f64;
        let inv_sqrt_h = KernelScalar::div_fast(R::ONE, R::from_f64(h_f64).sqrt());
        let mut twiddles = Vec::with_capacity(num_harmonics);

        for m in 0..num_harmonics {
            let angle = R::from_f64(core::f64::consts::TAU * (m as f64) / h_f64);
            let (s, c) = Elementary::sin_cos(angle);
            twiddles.push(Complex::new(c, -s));
        }

        Self {
            num_harmonics,
            inv_sqrt_h,
            twiddles,
        }
    }

    /// Apply unitary normalized DFT (`inverse == false`: `F_H ⊗ I_{nb}`) or inverse DFT
    /// (`inverse == true`: `F_Hᴴ ⊗ I_{nb}`) from complex view `src` into contiguous slice `dst`.
    fn transform_view_to_slice(
        &self,
        src: VectorView<'_, Complex<R>>,
        dst: &mut [Complex<R>],
        nb: usize,
        inverse: bool,
    ) {
        let h = self.num_harmonics;
        if h == 0 || nb == 0 {
            return;
        }

        if h == 1 {
            for i in 0..nb {
                dst[i] = src[i];
            }
            return;
        }

        if h >= 16 && h.is_power_of_two() {
            let log2_h = h.trailing_zeros();

            for k in 0..h {
                let rev = k.reverse_bits() >> (usize::BITS - log2_h);
                let src_base = k * nb;
                let dst_slice = &mut dst[rev * nb..(rev + 1) * nb];

                for i in 0..nb {
                    dst_slice[i] = src[src_base + i];
                }
            }

            self.fft_butterflies_in_place(dst, nb, inverse);
            return;
        }

        for out_h in 0..h {
            let out_slice = &mut dst[out_h * nb..(out_h + 1) * nb];
            out_slice.fill(Complex::ZERO);

            for t in 0..h {
                let w = self.twiddle(out_h, t, inverse);
                let src_base = t * nb;

                for (i, slot) in out_slice.iter_mut().enumerate() {
                    *slot = Arithmetic::mul_add(w, src[src_base + i], *slot);
                }
            }

            let scale = self.inv_sqrt_h;
            for slot in out_slice.iter_mut() {
                *slot = slot.scale(scale);
            }
        }
    }

    /// Apply unitary normalized DFT (`inverse == false`) or inverse DFT (`inverse == true`)
    /// from real time-domain view `src` into complex slice `dst`.
    fn transform_real_view_to_complex_slice(
        &self,
        src: VectorView<'_, R>,
        dst: &mut [Complex<R>],
        nb: usize,
        inverse: bool,
    ) {
        let h = self.num_harmonics;
        if h == 0 || nb == 0 {
            return;
        }

        if h == 1 {
            for i in 0..nb {
                dst[i] = Complex::new(src[i], R::ZERO);
            }
            return;
        }

        if h >= 16 && h.is_power_of_two() {
            let log2_h = h.trailing_zeros();

            for k in 0..h {
                let rev = k.reverse_bits() >> (usize::BITS - log2_h);
                let src_base = k * nb;
                let dst_slice = &mut dst[rev * nb..(rev + 1) * nb];

                for i in 0..nb {
                    dst_slice[i] = Complex::new(src[src_base + i], R::ZERO);
                }
            }

            self.fft_butterflies_in_place(dst, nb, inverse);
            return;
        }

        for out_h in 0..h {
            let out_slice = &mut dst[out_h * nb..(out_h + 1) * nb];
            out_slice.fill(Complex::ZERO);

            for t in 0..h {
                let w = self.twiddle(out_h, t, inverse);
                let src_base = t * nb;

                for (i, slot) in out_slice.iter_mut().enumerate() {
                    let x = src[src_base + i];
                    *slot = Complex::new(
                        Arithmetic::mul_add(w.re, x, slot.re),
                        Arithmetic::mul_add(w.im, x, slot.im),
                    );
                }
            }

            let scale = self.inv_sqrt_h;
            for slot in out_slice.iter_mut() {
                *slot = slot.scale(scale);
            }
        }
    }

    /// Apply unitary normalized DFT (`inverse == false`) or inverse DFT (`inverse == true`)
    /// from contiguous complex slice `src` into complex view `dst` (using `work` if FFT runs).
    fn transform_slice_to_view(
        &self,
        src: &[Complex<R>],
        work: &mut [Complex<R>],
        mut dst: VectorViewMut<'_, Complex<R>>,
        nb: usize,
        inverse: bool,
    ) {
        let h = self.num_harmonics;
        if h == 0 || nb == 0 {
            return;
        }

        if h == 1 {
            for i in 0..nb {
                dst[i] = src[i];
            }
            return;
        }

        if h >= 16 && h.is_power_of_two() {
            let log2_h = h.trailing_zeros();

            for k in 0..h {
                let rev = k.reverse_bits() >> (usize::BITS - log2_h);
                work[rev * nb..(rev + 1) * nb].copy_from_slice(&src[k * nb..(k + 1) * nb]);
            }

            self.fft_butterflies_in_place(work, nb, inverse);

            for (i, &val) in work.iter().enumerate() {
                dst[i] = val;
            }
            return;
        }

        let scale = self.inv_sqrt_h;

        for out_t in 0..h {
            let out_base = out_t * nb;

            for i in 0..nb {
                dst[out_base + i] = Complex::ZERO;
            }

            for k in 0..h {
                let w = self.twiddle(out_t, k, inverse);
                let src_slice = &src[k * nb..(k + 1) * nb];

                for (i, &val) in src_slice.iter().enumerate() {
                    dst[out_base + i] = Arithmetic::mul_add(w, val, dst[out_base + i]);
                }
            }

            for i in 0..nb {
                dst[out_base + i] = dst[out_base + i].scale(scale);
            }
        }
    }

    /// Apply unitary normalized DFT (`inverse == false`) or inverse DFT (`inverse == true`)
    /// from contiguous complex slice `src`, writing the real part into real view `dst`.
    fn transform_complex_slice_to_real_view(
        &self,
        src: &[Complex<R>],
        work: &mut [Complex<R>],
        mut dst: VectorViewMut<'_, R>,
        nb: usize,
        inverse: bool,
    ) {
        let h = self.num_harmonics;
        if h == 0 || nb == 0 {
            return;
        }

        if h == 1 {
            for i in 0..nb {
                dst[i] = src[i].re;
            }
            return;
        }

        if h >= 16 && h.is_power_of_two() {
            let log2_h = h.trailing_zeros();

            for k in 0..h {
                let rev = k.reverse_bits() >> (usize::BITS - log2_h);
                work[rev * nb..(rev + 1) * nb].copy_from_slice(&src[k * nb..(k + 1) * nb]);
            }

            self.fft_butterflies_in_place(work, nb, inverse);

            for (i, &val) in work.iter().enumerate() {
                dst[i] = val.re;
            }
            return;
        }

        let scale = self.inv_sqrt_h;

        for out_t in 0..h {
            let out_base = out_t * nb;

            for i in 0..nb {
                dst[out_base + i] = R::ZERO;
            }

            for k in 0..h {
                let w = self.twiddle(out_t, k, inverse);
                let src_slice = &src[k * nb..(k + 1) * nb];

                for (i, &val) in src_slice.iter().enumerate() {
                    // Re(w * val) = w.re * val.re - w.im * val.im.
                    let re_term = Arithmetic::mul_add(w.re, val.re, -(w.im * val.im));
                    dst[out_base + i] += re_term;
                }
            }

            for i in 0..nb {
                dst[out_base + i] *= scale;
            }
        }
    }

    #[inline]
    fn twiddle(&self, a: usize, b: usize, inverse: bool) -> Complex<R> {
        let idx = ((a as u128 * b as u128) % (self.num_harmonics as u128)) as usize;
        let w = self.twiddles[idx];
        if inverse { w.conj() } else { w }
    }

    fn fft_butterflies_in_place(&self, buf: &mut [Complex<R>], nb: usize, inverse: bool) {
        let h = self.num_harmonics;
        let mut len = 2usize;

        while len <= h {
            let half = len / 2;
            let step = h / len;

            for start in (0..h).step_by(len) {
                let (head_end, _) = buf.split_at_mut((start + len) * nb);
                let stage = &mut head_end[start * nb..];
                let (lo_half, hi_half) = stage.split_at_mut(half * nb);

                for j in 0..half {
                    let raw_w = self.twiddles[j * step];
                    let w = if inverse { raw_w.conj() } else { raw_w };
                    let u_slice = &mut lo_half[j * nb..(j + 1) * nb];
                    let v_slice = &mut hi_half[j * nb..(j + 1) * nb];

                    for (u, v) in u_slice.iter_mut().zip(v_slice.iter_mut()) {
                        let t = KernelScalar::mul_fast(w, *v);
                        let ui = *u;
                        *u = ui + t;
                        *v = ui - t;
                    }
                }
            }

            len *= 2;
        }

        let scale = self.inv_sqrt_h;
        for slot in buf.iter_mut() {
            *slot = slot.scale(scale);
        }
    }
}

// ---------------------------------------------------------------------------
// CirculantBlockPreconditioner (Complex<R>)
// ---------------------------------------------------------------------------

/// Frequency-domain block-circulant preconditioner for complex Harmonic-Balance (`HB`) and
/// `QPSS` Jacobians of dimension `N = H · n_b`:
///
/// ```text
/// M⁻¹ = (F_Hᴴ ⊗ I_{n_b}) blkdiag(Λ_0⁻¹, ..., Λ_{H-1}⁻¹) (F_H ⊗ I_{n_b})
/// ```
///
/// Applies a normalized `H`-point DFT per circuit node, solves all `H` harmonic blocks
/// concurrently via binary-tree [`Executor::try_join`] and [`MemStack`] lane fission, and applies
/// the inverse normalized `H`-point DFT — with **zero per-apply heap allocations**.
///
/// Supports all three transposition modes:
/// - `NoTrans`:   `(F_Hᴴ ⊗ I) blkdiag(Λ_h⁻¹)  (F_H  ⊗ I)`
/// - `ConjTrans`: `(F_Hᴴ ⊗ I) blkdiag(Λ_h⁻ᴴ)  (F_H  ⊗ I)`
/// - `Trans`:     `(F_H  ⊗ I) blkdiag(Λ_h⁻ᵀ)  (F_Hᴴ ⊗ I)`
#[derive(Clone, Debug)]
pub struct CirculantBlockPreconditioner<R: KernelReal, B> {
    num_harmonics: usize,
    block_dim: usize,
    total_dim: usize,
    harmonic_solvers: Vec<B>,
    dft: DftPlan<R>,
}

impl<R: KernelReal, B: Preconditioner<Complex<R>>> CirculantBlockPreconditioner<R, B> {
    /// Construct a block-circulant preconditioner from `H = harmonic_solvers.len()` frequency-domain
    /// block solvers `Λ_0⁻¹, ..., Λ_{H-1}⁻¹` of identical dimension `n_b`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if any two harmonic solvers have different
    /// dimensions, or [`SolveError::OutOfRange`] if `H * n_b` overflows `usize`.
    pub fn try_new(harmonic_solvers: Vec<B>) -> Result<Self, SolveError> {
        let block_dim = harmonic_solvers.first().map_or(0, Preconditioner::dim);

        Self::try_new_with_dim(block_dim, harmonic_solvers)
    }

    /// Construct a block-circulant preconditioner while validating that every harmonic solver has
    /// exact dimension `block_dim`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if any harmonic solver's [`Preconditioner::dim`]
    /// differs from `block_dim`, or [`SolveError::OutOfRange`] if `H * block_dim` overflows
    /// `usize`.
    pub fn try_new_with_dim(
        block_dim: usize,
        harmonic_solvers: Vec<B>,
    ) -> Result<Self, SolveError> {
        let num_harmonics = harmonic_solvers.len();

        for solver in &harmonic_solvers {
            if solver.dim() != block_dim {
                return Err(SolveError::DimensionMismatch {
                    expected: (block_dim, 1),
                    actual: (solver.dim(), 1),
                });
            }
        }

        let total_dim = num_harmonics
            .checked_mul(block_dim)
            .ok_or(SolveError::OutOfRange)?;

        Ok(Self {
            num_harmonics,
            block_dim,
            total_dim,
            harmonic_solvers,
            dft: DftPlan::new(num_harmonics),
        })
    }
}

impl<R: KernelReal, B> CirculantBlockPreconditioner<R, B> {
    /// Number of harmonics / time samples `H`.
    #[inline]
    pub fn num_harmonics(&self) -> usize {
        self.num_harmonics
    }

    /// Number of circuit unknowns `n_b` per harmonic block.
    #[inline]
    pub fn block_dim(&self) -> usize {
        self.block_dim
    }

    /// Borrow the `H` frequency-domain harmonic block solvers.
    #[inline]
    pub fn harmonic_solvers(&self) -> &[B] {
        &self.harmonic_solvers
    }

    /// Mutably borrow the `H` frequency-domain harmonic block solvers.
    #[inline]
    pub fn harmonic_solvers_mut(&mut self) -> &mut [B] {
        &mut self.harmonic_solvers
    }

    /// Consume the preconditioner and return its `H` harmonic block solvers.
    #[inline]
    pub fn into_harmonic_solvers(self) -> Vec<B> {
        self.harmonic_solvers
    }
}

impl<R: KernelReal, B: Preconditioner<Complex<R>> + Sync> Preconditioner<Complex<R>>
    for CirculantBlockPreconditioner<R, B>
{
    #[inline]
    fn dim(&self) -> usize {
        self.total_dim
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        if self.total_dim == 0 {
            return StackReq::EMPTY;
        }

        let vec_req = StackReq::new_aligned::<Complex<R>>(self.total_dim, LANE_ALIGN);
        let block_req = blocks_tree_scratch_req(&self.harmonic_solvers, exec);

        vec_req.and(vec_req).and(block_req)
    }

    fn apply(
        &self,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, Complex<R>>,
        z: VectorViewMut<'_, Complex<R>>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        validate_vec_dims(self.total_dim, r.len(), z.len())?;

        if self.total_dim == 0 {
            return Ok(());
        }

        let req = self.apply_scratch_req(exec);
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(req)?;

        let (mut freq_in, stack) =
            stack.make_aligned_with::<Complex<R>>(self.total_dim, LANE_ALIGN, |_| Complex::ZERO);
        let (mut freq_out, stack) =
            stack.make_aligned_with::<Complex<R>>(self.total_dim, LANE_ALIGN, |_| Complex::ZERO);

        // `NoTrans` / `ConjTrans` use `F_H` first and `F_Hᴴ` second;
        // `Trans` uses `F_Hᴴ` first and `F_H` second since `F_Hᵀ = F_H`.
        let first_inverse = matches!(trans, ConjTrans::Trans);

        self.dft
            .transform_view_to_slice(r, &mut freq_in, self.block_dim, first_inverse);

        apply_uniform_blocks_tree(
            &self.harmonic_solvers,
            self.block_dim,
            trans,
            &freq_in,
            &mut freq_out,
            exec,
            stack,
        )?;

        self.dft.transform_slice_to_view(
            &freq_out,
            &mut freq_in,
            z,
            self.block_dim,
            !first_inverse,
        );

        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RealCirculantBlockPreconditioner (R)
// ---------------------------------------------------------------------------

/// Real-valued time-domain Harmonic-Balance (`HB`) block-circulant preconditioner implementing
/// [`Preconditioner<R>`] for `x, y ∈ ℝ^{H · n_b}`.
///
/// Transforms real time-domain samples into the complex harmonic spectrum via normalized DFT,
/// solves all `H` complex harmonic blocks `Λ_0⁻¹, ..., Λ_{H-1}⁻¹` concurrently via binary-tree
/// [`Executor::try_join`] and [`MemStack`] lane fission, and transforms back via inverse DFT
/// taking the real part — with **zero per-apply heap allocations**.
#[derive(Clone, Debug)]
pub struct RealCirculantBlockPreconditioner<R: KernelReal, B> {
    inner: CirculantBlockPreconditioner<R, B>,
}

impl<R: KernelReal, B: Preconditioner<Complex<R>>> RealCirculantBlockPreconditioner<R, B> {
    /// Construct a real time-domain block-circulant preconditioner from `H` complex frequency-domain
    /// block solvers `Λ_0⁻¹, ..., Λ_{H-1}⁻¹` of identical dimension `n_b`.
    ///
    /// For a real time-domain operator, the harmonic blocks satisfy conjugate symmetry
    /// `Λ_{(-h) mod H} = conj(Λ_h)`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if any two harmonic solvers have different
    /// dimensions, or [`SolveError::OutOfRange`] if `H * n_b` overflows `usize`.
    pub fn try_new(harmonic_solvers: Vec<B>) -> Result<Self, SolveError> {
        Ok(Self {
            inner: CirculantBlockPreconditioner::try_new(harmonic_solvers)?,
        })
    }

    /// Construct a real time-domain block-circulant preconditioner while validating that every
    /// harmonic solver has exact dimension `block_dim`.
    ///
    /// # Errors
    /// Returns [`SolveError::DimensionMismatch`] if any harmonic solver's [`Preconditioner::dim`]
    /// differs from `block_dim`, or [`SolveError::OutOfRange`] if `H * block_dim` overflows
    /// `usize`.
    pub fn try_new_with_dim(
        block_dim: usize,
        harmonic_solvers: Vec<B>,
    ) -> Result<Self, SolveError> {
        Ok(Self {
            inner: CirculantBlockPreconditioner::try_new_with_dim(block_dim, harmonic_solvers)?,
        })
    }

    /// Wrap an existing [`CirculantBlockPreconditioner`] as a real-valued [`Preconditioner<R>`].
    #[inline]
    pub fn from_complex(inner: CirculantBlockPreconditioner<R, B>) -> Self {
        Self { inner }
    }
}

impl<R: KernelReal, B> RealCirculantBlockPreconditioner<R, B> {
    /// Number of harmonics / time samples `H`.
    #[inline]
    pub fn num_harmonics(&self) -> usize {
        self.inner.num_harmonics()
    }

    /// Number of circuit unknowns `n_b` per harmonic block.
    #[inline]
    pub fn block_dim(&self) -> usize {
        self.inner.block_dim()
    }

    /// Borrow the underlying [`CirculantBlockPreconditioner`].
    #[inline]
    pub fn as_complex(&self) -> &CirculantBlockPreconditioner<R, B> {
        &self.inner
    }

    /// Borrow the `H` complex frequency-domain harmonic block solvers.
    #[inline]
    pub fn harmonic_solvers(&self) -> &[B] {
        self.inner.harmonic_solvers()
    }

    /// Mutably borrow the `H` complex frequency-domain harmonic block solvers.
    #[inline]
    pub fn harmonic_solvers_mut(&mut self) -> &mut [B] {
        self.inner.harmonic_solvers_mut()
    }

    /// Consume the preconditioner and return its `H` harmonic block solvers.
    #[inline]
    pub fn into_harmonic_solvers(self) -> Vec<B> {
        self.inner.into_harmonic_solvers()
    }
}

impl<R: KernelReal, B: Preconditioner<Complex<R>> + Sync> Preconditioner<R>
    for RealCirculantBlockPreconditioner<R, B>
{
    #[inline]
    fn dim(&self) -> usize {
        self.inner.total_dim
    }

    #[inline]
    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        self.inner.apply_scratch_req(exec)
    }

    fn apply(
        &self,
        r: VectorView<'_, R>,
        z: VectorViewMut<'_, R>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        self.apply_trans(ConjTrans::NoTrans, r, z, exec, scratch)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        r: VectorView<'_, R>,
        z: VectorViewMut<'_, R>,
        exec: Executor<'_>,
        scratch: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        validate_vec_dims(self.inner.total_dim, r.len(), z.len())?;

        if self.inner.total_dim == 0 {
            return Ok(());
        }

        let req = self.apply_scratch_req(exec);
        let mut fixed = Scratch::Fixed(scratch);
        let stack = fixed.try_as_stack(req)?;

        let (mut freq_in, stack) =
            stack.make_aligned_with::<Complex<R>>(self.inner.total_dim, LANE_ALIGN, |_| {
                Complex::ZERO
            });
        let (mut freq_out, stack) =
            stack.make_aligned_with::<Complex<R>>(self.inner.total_dim, LANE_ALIGN, |_| {
                Complex::ZERO
            });

        let first_inverse = matches!(trans, ConjTrans::Trans);

        self.inner.dft.transform_real_view_to_complex_slice(
            r,
            &mut freq_in,
            self.inner.block_dim,
            first_inverse,
        );

        apply_uniform_blocks_tree(
            &self.inner.harmonic_solvers,
            self.inner.block_dim,
            trans,
            &freq_in,
            &mut freq_out,
            exec,
            stack,
        )?;

        self.inner.dft.transform_complex_slice_to_real_view(
            &freq_out,
            &mut freq_in,
            z,
            self.inner.block_dim,
            !first_inverse,
        );

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use gemmstone_core::{Magnitude, MemBuffer};

    #[test]
    fn dft_plan_is_unitary_for_odd_and_power_of_two_sizes() {
        for h in [1usize, 2, 3, 5, 7, 8, 16, 32] {
            let nb = 3usize;
            let n = h * nb;
            let plan = DftPlan::<f64>::new(h);

            let input: Vec<Complex<f64>> = (0..n)
                .map(|i| Complex::new(((i * 7 + 3) % 13) as f64 - 6.0, ((i * 5 + 1) % 11) as f64))
                .collect();

            let mut freq = vec![Complex::<f64>::ZERO; n];
            let mut work = vec![Complex::<f64>::ZERO; n];
            let mut roundtrip = vec![Complex::<f64>::ZERO; n];

            plan.transform_view_to_slice(VectorView::from_slice(&input), &mut freq, nb, false);
            plan.transform_slice_to_view(
                &freq,
                &mut work,
                VectorViewMut::from_slice(&mut roundtrip),
                nb,
                true,
            );

            for i in 0..n {
                assert!(
                    (roundtrip[i] - input[i]).abs() < 1e-13,
                    "roundtrip mismatch for H={h} at {i}"
                );
            }

            // Parseval energy conservation: ||F x||_2 == ||x||_2.
            let norm_in: f64 = input.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
            let norm_freq: f64 = freq.iter().map(|z| z.abs_sq()).sum::<f64>().sqrt();
            assert!((norm_in - norm_freq).abs() < 1e-12 * norm_in.max(1.0));
        }
    }

    #[test]
    fn block_diagonal_validates_dims_and_handles_empty() {
        let empty = BlockDiagonalPreconditioner::<f64, gemmstone_core::IdentityPreconditioner>::new(
            Vec::new(),
        );
        assert_eq!(empty.dim(), 0);
        assert_eq!(empty.num_blocks(), 0);

        let mut buf = MemBuffer::new(empty.apply_scratch_req(Executor::Seq));
        empty
            .apply(
                VectorView::from_slice(&[]),
                VectorViewMut::from_slice(&mut []),
                Executor::Seq,
                MemStack::new(&mut buf),
            )
            .unwrap();
    }

    #[test]
    fn circulant_rejects_mismatched_block_dims() {
        let blocks = vec![
            gemmstone_core::IdentityPreconditioner::new(3),
            gemmstone_core::IdentityPreconditioner::new(4),
        ];

        let err = CirculantBlockPreconditioner::<f64, _>::try_new(blocks).unwrap_err();
        assert_eq!(
            err,
            SolveError::DimensionMismatch {
                expected: (3, 1),
                actual: (4, 1),
            }
        );
    }
}
