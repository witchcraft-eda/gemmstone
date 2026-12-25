//! Linear operator (`LinOp<T>`) and preconditioner (`Preconditioner<T>`) abstractions
//! shared by Krylov solvers (`Cg`, `Gmres`, `BiCgStab`).
use crate::compressed::{CompressedMat, CompressedView, Major, PatternValues};
use crate::index::SparseIndex;

use crate::spmv::{spmm_with_executor, spmv_with_executor};
use gemmstone_core::{
    ConjTrans, Executor, KernelScalar, MatrixView, MatrixViewMut, MemStack, Scratch, SolveError,
    StackReq, VectorView, VectorViewMut,
};
use gemmstone_kernels::Accum;
use std::marker::PhantomData;

pub use gemmstone_core::{IdentityPreconditioner, LinOp, Preconditioner};
impl<T: KernelScalar, I: SparseIndex> LinOp<T> for CompressedView<'_, T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        (*self).nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        (*self).ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        spmv_with_executor(*self, ConjTrans::NoTrans, x, y, accum, alpha, exec)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_with_executor(*self, trans, x, y, accum, alpha, exec)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_with_executor(*self, trans, x, y, accum, alpha, exec)
    }
}

impl<T: KernelScalar, I: SparseIndex> LinOp<T> for CompressedMat<T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        self.as_view().apply(x, y, accum, alpha, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }
}

impl<T: KernelScalar, I: SparseIndex> LinOp<T> for PatternValues<'_, T, I> {
    #[inline]
    fn nrows(&self) -> usize {
        self.pattern().nrows()
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.pattern().ncols()
    }

    #[inline]
    fn apply(
        &self,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        self.as_view().apply(x, y, accum, alpha, exec, stack)
    }

    fn apply_trans(
        &self,
        trans: ConjTrans,
        x: VectorView<'_, T>,
        y: VectorViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmv_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }

    fn apply_block(
        &self,
        trans: ConjTrans,
        x: MatrixView<'_, T>,
        y: MatrixViewMut<'_, T>,
        accum: Accum,
        alpha: T,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        spmm_with_executor(self.as_view(), trans, x, y, accum, alpha, exec)
    }
}

/// Diagonal (Jacobi) preconditioner `M^{-1} = diag(A)^{-1}`.
#[derive(Clone, Debug)]
pub struct JacobiPreconditioner<T: KernelScalar> {
    inv_diag: Vec<T>,
}

impl<T: KernelScalar> JacobiPreconditioner<T> {
    /// Extract diagonal entries from a square CSC or CSR matrix and invert them.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `view` is not square, [`SolveError::NonFinite`] if a
    /// diagonal entry is non-finite, [`SolveError::singular`] if any diagonal entry is missing or
    /// zero, or [`SolveError::OutOfRange`] if a lane index overflows `I` or inverting a diagonal
    /// entry overflows.
    pub fn from_compressed<I: SparseIndex>(
        view: CompressedView<'_, T, I>,
    ) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = view.nrows();
        let mut diag = vec![T::ZERO; n];
        match view.major() {
            Major::Col | Major::Row => {
                for (lane, slot) in diag.iter_mut().enumerate().take(n) {
                    let (idx, vals) = view.lane(lane);
                    if let Ok(pos) =
                        idx.binary_search(&I::try_from_usize(lane).ok_or(SolveError::OutOfRange)?)
                    {
                        *slot = vals[pos];
                    }
                }
            }
        }
        Self::from_diagonal(&diag)
    }

    /// Extract diagonal entries from a square CSC or CSR matrix and invert them, substituting
    /// `fallback_diag` wherever a diagonal entry is missing or zero (e.g. MNA voltage sources
    /// and inductor branch rows).
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `view` is not square, [`SolveError::NonFinite`] if
    /// `fallback_diag` or any diagonal entry is non-finite, [`SolveError::InvalidOption`] if
    /// `fallback_diag` is zero, or [`SolveError::OutOfRange`] if a lane index overflows `I` or
    /// inverting `fallback_diag` or a diagonal entry overflows.
    pub fn from_compressed_with_fallback<I: SparseIndex>(
        view: CompressedView<'_, T, I>,
        fallback_diag: T,
    ) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = view.nrows();
        let mut diag = vec![T::ZERO; n];
        for (lane, slot) in diag.iter_mut().enumerate().take(n) {
            let (idx, vals) = view.lane(lane);
            if let Ok(pos) =
                idx.binary_search(&I::try_from_usize(lane).ok_or(SolveError::OutOfRange)?)
            {
                *slot = vals[pos];
            }
        }
        Self::from_diagonal_with_fallback(&diag, fallback_diag)
    }

    /// Extract diagonal entries from a square dense matrix and invert them.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonSquare`] if `view` is not square, [`SolveError::NonFinite`] if a
    /// diagonal entry is non-finite, [`SolveError::singular`] if a diagonal entry is zero, or
    /// [`SolveError::OutOfRange`] if inverting a diagonal entry overflows.
    pub fn from_dense(view: MatrixView<'_, T>) -> Result<Self, SolveError> {
        if view.nrows() != view.ncols() {
            return Err(SolveError::NonSquare);
        }
        let n = view.nrows();
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            diag.push(view[(i, i)]);
        }
        Self::from_diagonal(&diag)
    }

    /// Build directly from diagonal entries. Rejects zero or non-finite entries.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if any entry of `diag` is non-finite,
    /// [`SolveError::singular`] if any entry is zero, or [`SolveError::OutOfRange`] if inverting
    /// an entry overflows.
    pub fn from_diagonal(diag: &[T]) -> Result<Self, SolveError> {
        let mut inv_diag = Vec::with_capacity(diag.len());
        for (i, &d) in diag.iter().enumerate() {
            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if d == T::ZERO {
                return Err(SolveError::singular(i));
            }
            let inv = KernelScalar::div_fast(T::ONE, d);
            if !inv.is_finite() {
                return Err(SolveError::OutOfRange);
            }
            inv_diag.push(inv);
        }
        Ok(Self { inv_diag })
    }

    /// Build directly from diagonal entries, substituting `fallback_diag` for zero entries.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::NonFinite`] if `fallback_diag` or any entry of `diag` is non-finite,
    /// [`SolveError::InvalidOption`] if `fallback_diag` is zero, or [`SolveError::OutOfRange`] if
    /// inverting `fallback_diag` or any nonzero diagonal entry overflows.
    pub fn from_diagonal_with_fallback(diag: &[T], fallback_diag: T) -> Result<Self, SolveError> {
        if !fallback_diag.is_finite() {
            return Err(SolveError::NonFinite);
        }
        if fallback_diag == T::ZERO {
            return Err(SolveError::InvalidOption {
                name: "fallback_diag",
                requirement: "nonzero",
            });
        }
        let inv_fallback = KernelScalar::div_fast(T::ONE, fallback_diag);
        if !inv_fallback.is_finite() {
            return Err(SolveError::OutOfRange);
        }
        let mut inv_diag = Vec::with_capacity(diag.len());
        for &d in diag {
            if !d.is_finite() {
                return Err(SolveError::NonFinite);
            }
            if d == T::ZERO {
                inv_diag.push(inv_fallback);
            } else {
                let inv = KernelScalar::div_fast(T::ONE, d);
                if !inv.is_finite() {
                    return Err(SolveError::OutOfRange);
                }
                inv_diag.push(inv);
            }
        }
        Ok(Self { inv_diag })
    }
}

impl<T: KernelScalar> Preconditioner<T> for JacobiPreconditioner<T> {
    #[inline]
    fn dim(&self) -> usize {
        self.inv_diag.len()
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        mut z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        _stack: &mut MemStack,
    ) -> Result<(), gemmstone_core::SolveError> {
        exec.check_cancelled()?;
        let n = self.inv_diag.len();
        if r.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(gemmstone_core::SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        for i in 0..n {
            if i % 1024 == 0 {
                exec.check_cancelled()?;
            }
            z[i] = KernelScalar::mul_fast(self.inv_diag[i], r[i]);
        }
        Ok(())
    }
}

/// Block-diagonal preconditioner composing independent block [`Preconditioner`]s across
/// contiguous slices of a vector of length `sum(block.dim())`.
///
/// Works seamlessly with homogeneous blocks (e.g. `Vec<Ilu0Preconditioner<T, u32>>` or
/// `Vec<SparseLu<T, u32>>`) as well as heterogeneous trait-object blocks
/// (`Vec<Box<dyn Preconditioner<T>>>`). When executed with `exec.lanes() > 1` and multiple blocks,
/// applies blocks concurrently via zero-allocation `Executor::join` binary fission.
#[derive(Clone, Debug)]
pub struct BlockDiagPreconditioner<T, P> {
    blocks: Vec<P>,
    offsets: Vec<usize>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: KernelScalar, P: Preconditioner<T>> BlockDiagPreconditioner<T, P> {
    /// Construct a block-diagonal preconditioner from an ordered list of diagonal block
    /// preconditioners.
    pub fn new(blocks: Vec<P>) -> Self {
        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        offsets.push(0usize);
        let mut total = 0usize;
        for blk in &blocks {
            total = total
                .checked_add(blk.dim())
                .expect("BlockDiagPreconditioner total dimension overflow");
            offsets.push(total);
        }
        Self {
            blocks,
            offsets,
            _marker: PhantomData,
        }
    }

    /// Number of diagonal blocks.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Borrow the underlying block preconditioners.
    #[inline]
    pub fn blocks(&self) -> &[P] {
        &self.blocks
    }

    /// Mutably borrow the underlying block preconditioners (preserving block dimensions).
    #[inline]
    pub fn blocks_mut(&mut self) -> &mut [P] {
        &mut self.blocks
    }

    /// Recover the owned block preconditioners.
    #[inline]
    pub fn into_blocks(self) -> Vec<P> {
        self.blocks
    }

    /// Cumulative start/end offsets of every block (`len == num_blocks() + 1`).
    #[inline]
    pub fn block_offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Scratch requirement for [`Self::try_from_fn_with_scratch`] and
    /// [`Self::try_update_blocks_with_scratch`] given each block's per-lane scratch `per_lane_req`.
    pub fn update_scratch_req(
        num_blocks: usize,
        per_lane_req: StackReq,
        exec: Executor<'_>,
    ) -> StackReq {
        if num_blocks <= 1 || exec.lanes() <= 1 {
            per_lane_req
        } else {
            exec.fission_scratch_req(per_lane_req)
        }
    }

    /// Construct `num_blocks` diagonal preconditioner blocks in parallel via `Executor::join`
    /// binary fission, giving each worker lane its own disjoint `MemStack` slice.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::update_scratch_req`], or propagates the first [`SolveError`] returned by `f`.
    pub fn try_from_fn_with_scratch<'s, F>(
        num_blocks: usize,
        per_lane_req: StackReq,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
        f: F,
    ) -> Result<Self, SolveError>
    where
        P: Send,
        F: Fn(usize, Executor<'_>, &mut MemStack) -> Result<P, SolveError> + Sync,
    {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack =
            scratch.try_as_stack(Self::update_scratch_req(num_blocks, per_lane_req, exec))?;

        let blocks = build_blocks_rec(0, num_blocks, exec, stack, &f)?;
        Ok(Self::new(blocks))
    }

    /// Update all diagonal blocks in place in parallel via `Executor::join` binary fission,
    /// refreshing cached block offsets upon completion.
    ///
    /// # Errors
    ///
    /// Returns [`SolveError::Cancelled`] if execution is cancelled,
    /// [`SolveError::InsufficientScratch`] if fixed scratch is smaller than
    /// [`Self::update_scratch_req`], or propagates the first [`SolveError`] returned by `f`.
    pub fn try_update_blocks_with_scratch<'s, F>(
        &mut self,
        per_lane_req: StackReq,
        exec: Executor<'_>,
        scratch: impl Into<Scratch<'s>>,
        f: F,
    ) -> Result<(), SolveError>
    where
        P: Send,
        F: Fn(usize, &mut P, Executor<'_>, &mut MemStack) -> Result<(), SolveError> + Sync,
    {
        exec.check_cancelled()?;
        let mut scratch = scratch.into();
        let stack = scratch.try_as_stack(Self::update_scratch_req(
            self.blocks.len(),
            per_lane_req,
            exec,
        ))?;

        update_blocks_rec(0, &mut self.blocks, exec, stack, &f)?;
        self.refresh_offsets();
        Ok(())
    }

    fn refresh_offsets(&mut self) {
        self.offsets.clear();
        self.offsets.reserve(self.blocks.len() + 1);
        self.offsets.push(0);
        let mut total = 0usize;

        for blk in &self.blocks {
            total = total
                .checked_add(blk.dim())
                .expect("BlockDiagPreconditioner total dimension overflow");
            self.offsets.push(total);
        }
    }
}

fn build_blocks_rec<P, F>(
    start: usize,
    count: usize,
    exec: Executor<'_>,
    stack: &mut MemStack,
    f: &F,
) -> Result<Vec<P>, SolveError>
where
    P: Send,
    F: Fn(usize, Executor<'_>, &mut MemStack) -> Result<P, SolveError> + Sync,
{
    if count == 0 {
        return Ok(Vec::new());
    }

    if exec.lanes() <= 1 || count == 1 {
        let mut out = Vec::with_capacity(count);

        for idx in start..start + count {
            exec.check_cancelled()?;
            out.push(f(idx, exec, stack)?);
        }

        return Ok(out);
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((count * left_lanes) / exec.lanes()).clamp(1, count - 1);
    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| build_blocks_rec(start, mid, le, ls, f),
        |re, rs| build_blocks_rec(start + mid, count - mid, re, rs, f),
    );
    let mut left = res_l?;
    left.extend(res_r?);
    Ok(left)
}

fn update_blocks_rec<P, F>(
    start: usize,
    blocks: &mut [P],
    exec: Executor<'_>,
    stack: &mut MemStack,
    f: &F,
) -> Result<(), SolveError>
where
    P: Send,
    F: Fn(usize, &mut P, Executor<'_>, &mut MemStack) -> Result<(), SolveError> + Sync,
{
    if blocks.is_empty() {
        return Ok(());
    }

    if exec.lanes() <= 1 || blocks.len() == 1 {
        for (off, blk) in blocks.iter_mut().enumerate() {
            exec.check_cancelled()?;
            f(start + off, blk, exec, stack)?;
        }

        return Ok(());
    }

    let left_lanes = exec.lanes() / 2;
    let mid = ((blocks.len() * left_lanes) / exec.lanes()).clamp(1, blocks.len() - 1);
    let (left, right) = blocks.split_at_mut(mid);
    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| update_blocks_rec(start, left, le, ls, f),
        |re, rs| update_blocks_rec(start + mid, right, re, rs, f),
    );
    res_l?;
    res_r
}

fn apply_blocks_rec<T: KernelScalar, P: Preconditioner<T> + Sync>(
    blocks: &[P],
    r: VectorView<'_, T>,
    z: VectorViewMut<'_, T>,
    exec: Executor<'_>,
    stack: &mut MemStack,
) -> Result<(), SolveError> {
    if blocks.is_empty() {
        return Ok(());
    }
    if blocks.len() == 1 {
        return blocks[0].apply(r, z, exec, stack);
    }
    if exec.lanes() <= 1 {
        let mut rem_r = r;
        let mut rem_z = z;
        for blk in blocks {
            exec.check_cancelled()?;
            let d = blk.dim();
            let (br, next_r) = rem_r.split_at(d)?;
            let (bz, next_z) = rem_z.split_at(d)?;
            blk.apply(br, bz, exec, stack)?;
            rem_r = next_r;
            rem_z = next_z;
        }
        return Ok(());
    }
    let total_dim: usize = blocks.iter().map(Preconditioner::dim).sum();
    let left_lanes = exec.lanes() / 2;
    let target = (total_dim * left_lanes) / exec.lanes();
    let mut acc = 0usize;
    let mut mid = 1usize;

    for (idx, blk) in blocks.iter().enumerate().take(blocks.len() - 1) {
        acc += blk.dim();
        mid = idx + 1;

        if acc >= target {
            break;
        }
    }

    let split_dim: usize = blocks[..mid].iter().map(Preconditioner::dim).sum();
    let (left_b, right_b) = blocks.split_at(mid);
    let (r_left, r_right) = r.split_at(split_dim)?;
    let (z_left, z_right) = z.split_at(split_dim)?;
    let (res_l, res_r) = exec.join(
        stack,
        |le, ls| apply_blocks_rec(left_b, r_left, z_left, le, ls),
        |re, rs| apply_blocks_rec(right_b, r_right, z_right, re, rs),
    );
    res_l?;
    res_r
}

impl<T: KernelScalar, P: Preconditioner<T> + Sync> Preconditioner<T>
    for BlockDiagPreconditioner<T, P>
{
    #[inline]
    fn dim(&self) -> usize {
        *self.offsets.last().unwrap_or(&0)
    }

    fn apply_scratch_req(&self, exec: Executor<'_>) -> StackReq {
        if self.blocks.is_empty() {
            return StackReq::EMPTY;
        }
        if exec.lanes() <= 1 || self.blocks.len() <= 1 {
            let mut req = StackReq::EMPTY;
            for blk in &self.blocks {
                req = req.or(blk.apply_scratch_req(exec));
            }
            req
        } else {
            let mut per_lane = StackReq::EMPTY;
            for blk in &self.blocks {
                per_lane = per_lane.or(blk.apply_scratch_req(Executor::Seq));
            }
            exec.fission_scratch_req(per_lane)
        }
    }

    fn apply(
        &self,
        r: VectorView<'_, T>,
        z: VectorViewMut<'_, T>,
        exec: Executor<'_>,
        stack: &mut MemStack,
    ) -> Result<(), SolveError> {
        exec.check_cancelled()?;
        let n = self.dim();
        if r.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (r.len(), 1),
            });
        }
        if z.len() != n {
            return Err(SolveError::DimensionMismatch {
                expected: (n, 1),
                actual: (z.len(), 1),
            });
        }
        apply_blocks_rec(&self.blocks, r, z, exec, stack)
    }
}
